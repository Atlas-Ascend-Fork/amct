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

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
import os
import shutil
import tempfile
import textwrap
import unittest

import onnx
import torch

from amct_pytorch import create_quant_config, quantize_model, save_model

DEPLOY_MODEL_SUFFIX = '_deploy_model.onnx'


class _LinearNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(64, 32)

    def forward(self, inputs):
        return self.fc(inputs)


class TestPerGroupLinearE2E(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.model = _LinearNet()
        self.input_data = torch.randn(4, 64)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _run_pipeline(self, name, proto_text):
        proto_path = os.path.join(self.temp_dir, name + '.pbtxt')
        with open(proto_path, 'w') as proto_file:
            proto_file.write(textwrap.dedent(proto_text))
        config_path = os.path.join(self.temp_dir, name + '.json')
        modified_onnx = os.path.join(self.temp_dir, name + '_modified.onnx')
        record_path = os.path.join(self.temp_dir, name + '.txt')
        save_prefix = os.path.join(self.temp_dir, name)
        create_quant_config(
            config_path, self.model, self.input_data, config_defination=proto_path
        )
        quant_model = quantize_model(
            config_path,
            modified_onnx,
            record_path,
            self.model,
            self.input_data,
        )
        for _ in range(2):
            quant_model(self.input_data)
        save_model(modified_onnx, record_path, save_prefix)
        return onnx.load(save_prefix + DEPLOY_MODEL_SUFFIX)

    @staticmethod
    def _nodes_by_type(model):
        result = {}
        for node in model.graph.node:
            result.setdefault(node.op_type, []).append(node)
        return result

    def test_a8w4_per_group_deploy(self):
        model = self._run_pipeline(
            'a8w4',
            """
            common_config {
              ifmr_quantize { dst_type: INT8 }
              arq_quantize {
                quant_bits: 4
                quant_strategy: PER_GROUP
                group_size: 64
              }
            }
            """,
        )
        nodes = self._nodes_by_type(model)
        self.assertIn('AscendQuant', nodes)
        self.assertIn('AscendDequant', nodes)
        self.assertIn('MatMul', nodes)
        self.assertIn('Add', nodes)
        weights = {
            init.name: init for init in model.graph.initializer if 'weight' in init.name
        }
        weight = next(iter(weights.values()))
        self.assertEqual(list(weight.dims), [64, 32])
        # TensorProto.INT4 == 22 in newer onnx
        self.assertEqual(weight.data_type, onnx.TensorProto.INT4)
        matmul = nodes['MatMul'][0]
        attr = {a.name: onnx.helper.get_attribute_value(a) for a in matmul.attribute}
        self.assertEqual(attr.get('group_size'), 64)
        dequant_param = next(
            init
            for init in model.graph.initializer
            if init.name.endswith('.dequant.param')
        )
        self.assertEqual(list(dequant_param.dims), [1, 32])

    def test_a16w4_per_group_deploy(self):
        model = self._run_pipeline(
            'a16w4',
            """
            common_config {
              weight_compress_only: true
              arq_quantize {
                quant_bits: 4
                quant_strategy: PER_GROUP
                group_size: 64
              }
            }
            """,
        )
        nodes = self._nodes_by_type(model)
        self.assertIn('AscendAntiQuantV2', nodes)
        self.assertNotIn('AscendQuant', nodes)
        self.assertNotIn('AscendDequant', nodes)
        anti = nodes['AscendAntiQuantV2'][0]
        attr = {a.name: onnx.helper.get_attribute_value(a) for a in anti.attribute}
        self.assertEqual(attr.get('group_size'), 64)
        scale = next(
            i for i in model.graph.initializer if i.name.endswith('.anti_quant.scale')
        )
        offset = next(
            i for i in model.graph.initializer if i.name.endswith('.anti_quant.offset')
        )
        self.assertEqual(list(scale.dims), [1, 32])
        self.assertEqual(scale.data_type, onnx.TensorProto.FLOAT)
        self.assertEqual(offset.data_type, onnx.TensorProto.FLOAT)


if __name__ == '__main__':
    unittest.main()
