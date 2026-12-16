#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Deploy ONNX bias sv quantization tests.

仅权重量化 + 有 sv 时 deploy_model.onnx 的 bias 按
deq_scale = scale_w × 2^(sv−29) 量化为 INT32 存储（对齐 amct ONNX）。
无 sv 的 weight-only 层保持跳过（bias FP16）。
"""

import os
import shutil
import tempfile
import unittest

import pytest

import numpy as np
import onnx
import torch
import torch.nn.functional as F

from onnx import numpy_helper

from amct_pytorch.classic.graph_based.amct_pytorch import (
    create_quant_retrain_config,
    create_quant_retrain_model,
    save_quant_retrain_model,
)


pytestmark = [pytest.mark.cpu, pytest.mark.slow]


class NetSv(torch.nn.Module):
    """Conv + fc，K 轴 16 对齐。"""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(16, 32, 3, padding=1)
        self.fc = torch.nn.Linear(32 * 4 * 4, 32)

    def forward(self, x):
        y = F.max_pool2d(self.conv(x), 2)
        return self.fc(y.flatten(1))


def _run_sv_flow(cfg_extra=''):
    work = tempfile.mkdtemp()
    cfg = os.path.join(work, 'r.cfg')
    with open(cfg, 'w', encoding='utf-8') as fid:
        fid.write('batch_num: 1\n')
        fid.write('enable_shift_value: "auto"\n')
        fid.write(cfg_extra)
        fid.write(
            'override_layer_types : {\n    layer_type: "Conv2d"\n'
            '    retrain_weight_quant_config: { arq_retrain: { '
            'channel_wise: true } }\n}\n'
        )
    torch.manual_seed(2026)
    model = NetSv()
    inputs = torch.randn(2, 16, 8, 8)
    cf = os.path.join(work, 'c.json')
    create_quant_retrain_config(cf, model, inputs, cfg)
    qm = create_quant_retrain_model(cf, model, os.path.join(work, 'r.txt'), inputs)
    qm.train()
    opt = torch.optim.SGD(qm.parameters(), lr=1e-3, foreach=False)
    for _ in range(2):
        loss = F.mse_loss(qm(inputs), torch.randn(2, 32))
        opt.zero_grad()
        loss.backward()
        opt.step()
    qm.eval()
    with torch.no_grad():
        qm(inputs)
    sp = os.path.join(work, 'saved')
    save_quant_retrain_model(cf, qm, os.path.join(work, 'r.txt'), sp, inputs)
    deploy = sp + '_deploy_model.onnx'
    return work, deploy


class TestBiasSvQuant(unittest.TestCase):
    """仅权重 + sv 时 deploy bias INT32 量化（对齐 amct ONNX）。"""

    def test_bias_int32_with_sv(self):
        """auto 模式下 weight-only 层 deploy bias = INT32（按 sv 量化）。"""
        work, deploy = _run_sv_flow()
        try:
            m = onnx.load(deploy)
            inits = {i.name: i for i in m.graph.initializer}
            found = 0
            for n in m.graph.node:
                if n.op_type not in ('Conv', 'Gemm'):
                    continue
                bias_names = [inp for inp in n.input[2:] if inp in inits]
                self.assertTrue(bias_names, f'{n.name} 应有 bias initializer')
                bias_array = numpy_helper.to_array(inits[bias_names[0]])
                sv = [a.i for a in n.attribute if a.name == 'fixed_shift_value']
                self.assertEqual(
                    bias_array.dtype, np.int32, f'{n.name} bias 应为 INT32'
                )
                self.assertTrue(sv, f'{n.name} 应有 sv 属性')
                found += 1
            self.assertEqual(found, 2, 'conv + fc 两层都应有 INT32 bias')
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_bias_values_match_formula(self):
        """bias 量化值 = round(bias_fp32 / (scale_w × 2^(sv−29)))，1 LSB 内。

        从 float 模型取回原始 FP32 bias，直接断言 deploy 侧的 INT32 bias
        等于 round(original_bias / deq_scale)。deq_scale 的指数写错（如
        sv-58）或漏乘 scale_w 都会让 assert_allclose 失败——公式本身有
        检出力。found 计数保证用例不是空跑。
        """
        work, deploy = _run_sv_flow()
        try:
            from google.protobuf import text_format
            from amct_pytorch.classic.graph_based.amct_pytorch.proto import (
                scale_offset_record_pytorch_pb2 as record_pb2,
            )

            record_file = os.path.join(work, 'r.txt')
            records = record_pb2.ScaleOffsetRecord()
            text_format.Merge(open(record_file, encoding='utf-8').read(), records)
            rec = {r.key: r.value for r in records.record}

            m = onnx.load(deploy)
            inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

            # 从 fakequant 模型取回原始 FP32 bias（还原后的 float 值）
            fakequant = onnx.load(deploy.replace('deploy_model', 'fake_quant_model'))
            float_inits = {
                i.name: numpy_helper.to_array(i)
                for i in fakequant.graph.initializer
                if numpy_helper.to_array(i).dtype == np.float32
            }

            found = 0
            for n in m.graph.node:
                if n.op_type not in ('Conv', 'Gemm'):
                    continue
                # 只查 weight-only 有 sv 的层
                entry = rec.get(n.name)
                if entry is None or not entry.HasField('fixed_shift_value'):
                    continue
                bias_names = [inp for inp in n.input[2:] if inp in inits]
                if not bias_names:
                    continue
                bias_int32 = inits[bias_names[0]].flatten()
                self.assertEqual(bias_int32.dtype, np.int32, n.name)

                scale_w = np.array(entry.scale_w, dtype=np.float32)
                sv = entry.fixed_shift_value
                deq_scale = scale_w * (2.0 ** (sv - 29))

                # deploy 与 fakequant 的 bias initializer 同名，直接取
                float_bias = float_inits.get(bias_names[0])
                self.assertIsNot(
                    None, float_bias, f'{n.name}: fakequant 模型缺少 FP32 bias'
                )
                float_bias = float_bias.flatten()

                # 公式对拍：bias_int32 ≈ round(original_bias / deq_scale)
                expected = np.round(float_bias / deq_scale)
                np.testing.assert_allclose(
                    bias_int32,
                    expected.astype(np.int32),
                    atol=1,
                    err_msg=(
                        f'{n.name}: bias INT32 应等于 round(bias_fp32 / '
                        f'(scale_w × 2^({sv}-29)))，1 LSB 容差'
                    ),
                )
                found += 1
            self.assertEqual(found, 2, 'conv + fc 两层都应完成公式对拍（全覆盖）')
        finally:
            shutil.rmtree(work, ignore_errors=True)


class TestBiasNoSvSkipped(unittest.TestCase):
    """无 sv 的层不带 sv 属性（存量行为不变，bias 量化行为不变）。"""

    def test_off_mode_no_sv_attr(self):
        """off 模式（无 sv）目标算子不带 sv 属性（存量行为不变）。"""
        work = tempfile.mkdtemp()
        cfg = os.path.join(work, 'r.cfg')
        with open(cfg, 'w', encoding='utf-8') as fid:
            fid.write(
                'batch_num: 1\n'
                'override_layer_types : {\n'
                '    layer_type: "Conv2d"\n'
                '    retrain_weight_quant_config: { arq_retrain: '
                '{ channel_wise: true } }\n'
                '}\n'
            )
        torch.manual_seed(2026)
        model = NetSv()
        inputs = torch.randn(2, 16, 8, 8)
        cf = os.path.join(work, 'c.json')
        create_quant_retrain_config(cf, model, inputs, cfg)
        qm = create_quant_retrain_model(cf, model, os.path.join(work, 'r.txt'), inputs)
        qm.train()
        opt = torch.optim.SGD(qm.parameters(), lr=1e-3, foreach=False)
        for _ in range(2):
            loss = F.mse_loss(qm(inputs), torch.randn(2, 32))
            opt.zero_grad()
            loss.backward()
            opt.step()
        qm.eval()
        with torch.no_grad():
            qm(inputs)
        sp = os.path.join(work, 'saved')
        save_quant_retrain_model(cf, qm, os.path.join(work, 'r.txt'), sp, inputs)
        deploy = sp + '_deploy_model.onnx'
        try:
            m = onnx.load(deploy)
            inits = {i.name: i for i in m.graph.initializer}
            for n in m.graph.node:
                if n.op_type not in ('Conv', 'Gemm'):
                    continue
                bias_names = [inp for inp in n.input[2:] if inp in inits]
                if bias_names:
                    # 全量化路径 bias 可能是 INT32（有 scale_d）或 FP32
                    # 关键验证：无 sv 属性
                    sv = [a.i for a in n.attribute if a.name == 'fixed_shift_value']
                    self.assertFalse(sv, f'{n.name} 不应有 sv 属性（off 模式）')
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
