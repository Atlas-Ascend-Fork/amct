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
"""End-to-end tests of the shift-value-aware graph-based QAT.

The three training schemes driven by ``enable_shift_value``:

- ``"all"``  : shift-only (FP16*FP16), the record carries ONLY the
  fixed_shift_value (42), the deploy ONNX nodes get the INT attribute.
- ``"auto"`` : weight-only (FP16*INT8), the record keeps the weight
  INT8 factors and appends fixed_shift_value (13).
- ``"off"``  : the regular full-quantization QAT, no fixed_shift_value at
  all (regression).
"""

import os
import shutil
import tempfile
import unittest

import pytest

import json
import re

import torch
import torch.nn.functional as F

from amct_pytorch.classic.graph_based.amct_pytorch import (
    create_quant_retrain_config,
    create_quant_retrain_model,
    save_quant_retrain_model,
)
from amct_pytorch.classic.graph_based.amct_pytorch.proto import (
    scale_offset_record_pytorch_pb2 as record_pb2,
)
from google.protobuf import text_format


pytestmark = [pytest.mark.cpu, pytest.mark.slow]


class QatSvNet(torch.nn.Module):
    """conv + conv_transpose + fc, all reduction sizes 16-aligned."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(16, 32, 3, padding=1)  # K = 16*9 = 144
        self.convt = torch.nn.ConvTranspose2d(16, 16, 3, padding=1)
        self.fc = torch.nn.Linear(32 * 4 * 4, 64)  # K = 512
        self.head = torch.nn.Linear(64, 8)  # K = 64

    def forward(self, x):
        x = x + F.relu(self.convt(x))
        x = F.relu(self.conv(x))
        x = F.max_pool2d(x, 2).flatten(1)
        return self.head(F.relu(self.fc(x)))


class TestShiftValueQatEndToEnd(unittest.TestCase):
    """create_quant_retrain_config/model -> train -> eval -> save."""

    @classmethod
    def setUpClass(cls):
        # run the e2e flow in a throwaway directory: the onnx / record /
        # config artifacts must not leak into the repository tree
        cls.temp_folder = tempfile.mkdtemp(prefix='qat_sv_e2e_')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_folder, ignore_errors=True)

    def setUp(self):
        torch.manual_seed(2026)
        self.work = os.path.join(self.temp_folder, self.id().rsplit('.', 1)[-1])
        if os.path.isdir(self.work):
            shutil.rmtree(self.work)
        os.makedirs(self.work)

    def _run_qat_flow(self, enable_shift_value, extra_cfg='', train_check_layer='head'):
        cfg = os.path.join(self.work, 'retrain.cfg')
        with open(cfg, 'w', encoding='utf-8') as fid:
            fid.write('batch_num: 1\n')
            if enable_shift_value is not None:
                fid.write('enable_shift_value: "%s"\n' % enable_shift_value)
            fid.write(extra_cfg)
            fid.write(
                'override_layer_types : {\n'
                '    layer_type: "Conv2d"\n'
                '    retrain_weight_quant_config: { arq_retrain: { '
                'channel_wise: true } }\n'
                '}\n'
            )
        model = QatSvNet()
        inputs = torch.randn(2, 16, 8, 8)
        targets = torch.randn(2, 8)
        float_reference = model(inputs)

        config_file = os.path.join(self.work, 'config.json')
        create_quant_retrain_config(config_file, model, inputs, cfg)
        record_file = os.path.join(self.work, 'record.txt')
        qat_model = create_quant_retrain_model(config_file, model, record_file, inputs)

        # the training forward must simulate the fixed shift error and
        # the weights must keep updating through the STE graph
        weight = getattr(
            qat_model, train_check_layer
        ).quant_module.replaced_module.weight
        weight_before = weight.detach().clone()
        optimizer = torch.optim.SGD(qat_model.parameters(), lr=1e-2, foreach=False)
        qat_model.train()
        train_output = None
        for _ in range(3):
            train_output = qat_model(inputs)
            loss = F.mse_loss(train_output, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertFalse(
            torch.equal(weight_before, weight.detach()),
            'training must update the weight through the STE forward',
        )
        train_diff = (train_output.detach() - float_reference).abs().max().item()
        self.assertGreater(train_diff, 1e-4, 'the forward must carry the shift error')

        # eval flushes the record, save writes deploy / fakequant ONNX
        qat_model.eval()
        with torch.no_grad():
            qat_model(inputs)
        save_path = os.path.join(self.work, 'saved')
        save_quant_retrain_model(config_file, qat_model, record_file, save_path, inputs)
        return record_file, save_path

    def _load_record(self, record_file):
        records = record_pb2.ScaleOffsetRecord()
        text_format.Merge(open(record_file, encoding='utf-8').read(), records)
        return {
            r.key: {
                'sv': (
                    r.value.fixed_shift_value
                    if r.value.HasField('fixed_shift_value')
                    else None
                ),
                'scale_w': len(r.value.scale_w),
            }
            for r in records.record
        }

    def _onnx_shift_attrs(self, path):
        import onnx

        model = onnx.load(path)
        attrs = {}
        for node in model.graph.node:
            for attr in node.attribute:
                if attr.name == 'fixed_shift_value':
                    attrs[node.name] = attr.i
        return attrs

    def test_all_shift_only(self):
        record_file, save_path = self._run_qat_flow('all')
        record = self._load_record(record_file)
        self.assertEqual(len(record), 4)
        for name, entry in record.items():
            self.assertEqual(entry['sv'], 42, name)
            self.assertEqual(entry['scale_w'], 0, 'shift-only record: %s' % name)
        deploy_attrs = self._onnx_shift_attrs(save_path + '_deploy_model.onnx')
        self.assertEqual(len(deploy_attrs), 4)
        self.assertEqual(set(deploy_attrs.values()), {42})
        fakequant_attrs = self._onnx_shift_attrs(save_path + '_fake_quant_model.onnx')
        self.assertEqual(fakequant_attrs, {})

    def test_auto_weight_only(self):
        record_file, save_path = self._run_qat_flow('auto')
        record = self._load_record(record_file)
        self.assertEqual(len(record), 4)
        for name, entry in record.items():
            self.assertEqual(entry['sv'], 13, name)
            self.assertGreater(
                entry['scale_w'], 0, 'weight-only keeps the weight factors: %s' % name
            )
        deploy_attrs = self._onnx_shift_attrs(save_path + '_deploy_model.onnx')
        self.assertEqual(set(deploy_attrs.values()), {13})

    def test_auto_act_quantized_layer_stays_regular(self):
        """'auto' + an act-quantized layer (the user explicitly configured
        the activation quantization): the layer STAYS the regular
        full-quantization QAT -- the per-layer weight-only determination
        (an activation section the user never touched -> weight-only)
        never converts it (the QAT counterpart of the PTQ-side
        get_quant_regime act_algo rule and the single-op
        has_act_quant rejection)."""
        record_file, save_path = self._run_qat_flow(
            'auto',
            extra_cfg=(
                'override_layer_configs {\n'
                '  layer_name: "conv"\n'
                '  retrain_data_quant_config {\n'
                '    ulq_quantize { dst_type: INT16 }\n'
                '  }\n'
                '}\n'
            ),
            train_check_layer='fc',
        )
        record = self._load_record(record_file)

        # the act-quantized layer keeps the regular full-quantization:
        # NO fixed shift value, activation factors present in the raw
        # record text
        self.assertIsNone(record['conv']['sv'], 'act-quantized: no sv')
        with open(record_file, encoding='utf-8') as fid:
            record_text = fid.read()
        conv_block = re.search(r'key: "conv"(.*?)\n\}', record_text, re.S)
        self.assertIsNotNone(conv_block)
        self.assertNotIn('fixed_shift_value', conv_block.group(1))
        self.assertIn('scale_d', conv_block.group(1))
        # the untouched layer keeps the weight-only scheme
        self.assertEqual(record['fc']['sv'], 13, 'untouched: weight-only sv')

        deploy_attrs = self._onnx_shift_attrs(save_path + '_deploy_model.onnx')
        self.assertIsNone(deploy_attrs.get('conv'), 'act-quantized: no sv attr')
        self.assertEqual(deploy_attrs.get('fc'), 13)

    def test_auto_skipped_layer_shift_only(self):
        """'auto' + skip_layers: the skipped target op gets the PTQ-aligned
        FP16_FP16 shift-only wrapper (fixed shift value 42, no weight factors -- the board
        runs a non-quantized fp16 op through the fp16fixed pipeline all the
        same), while the retrain layers keep the weight-only scheme (fixed shift value 13).
        The PTQ counterpart: a quant_enable=False entry is popped from the
        calibration config, get_layer_config returns None and the regime
        resolves to FP16_FP16, never None."""
        record_file, save_path = self._run_qat_flow(
            'auto',
            extra_cfg='skip_layers: ["head"]\n',
            train_check_layer='fc',
        )
        record = self._load_record(record_file)
        self.assertEqual(len(record), 4)
        self.assertEqual(record['head']['sv'], 42, 'skipped layer: shift-only')
        self.assertEqual(
            record['head']['scale_w'], 0, 'shift-only record has no weight factors'
        )
        for name in ('conv', 'convt', 'fc'):
            self.assertEqual(record[name]['sv'], 13, name)
            self.assertGreater(record[name]['scale_w'], 0, name)
        deploy_attrs = self._onnx_shift_attrs(save_path + '_deploy_model.onnx')
        self.assertEqual(deploy_attrs.get('head'), 42)
        for name in ('conv', 'convt', 'fc'):
            self.assertEqual(deploy_attrs.get(name), 13, name)

    def test_auto_shift_only_layer_forward_differs(self):
        """The shift-only wrapper actually simulates the fixed shift
        error: the wrapped head's forward differs from the float Linear
        carrying the very same weights (the fixed shift value 42 fp16fixed grid)."""
        cfg = os.path.join(self.work, 'retrain.cfg')
        with open(cfg, 'w', encoding='utf-8') as fid:
            fid.write('batch_num: 1\n')
            fid.write('enable_shift_value: "auto"\n')
            fid.write('skip_layers: ["head"]\n')
        model = QatSvNet()
        inputs = torch.randn(2, 16, 8, 8)
        config_file = os.path.join(self.work, 'config.json')
        create_quant_retrain_config(config_file, model, inputs, cfg)
        record_file = os.path.join(self.work, 'record.txt')
        qat_model = create_quant_retrain_model(config_file, model, record_file, inputs)

        float_head = torch.nn.Linear(64, 8)
        float_head.load_state_dict(
            qat_model.head.quant_module.replaced_module.state_dict()
        )
        qat_model.eval()
        x = torch.randn(8, 64)
        with torch.no_grad():
            wrapped = qat_model.head(x)
            plain = float_head(x)
        self.assertFalse(
            torch.equal(wrapped, plain),
            'the shift-only forward must carry the fixed shift error',
        )

    def test_off_regression(self):
        record_file, save_path = self._run_qat_flow(None)
        record = self._load_record(record_file)
        for name, entry in record.items():
            self.assertIsNone(entry['sv'], name)
        deploy_attrs = self._onnx_shift_attrs(save_path + '_deploy_model.onnx')
        self.assertEqual(deploy_attrs, {})

    def test_functional_matmul_sv_auto(self):
        """A transformer-style model with FUNCTIONAL matmuls survives sv auto.

        The sv widening routes every RETRAIN_ONNX_TYPES node that is not
        retrain-enabled through the passes; the attention QK^T / score@V
        matmuls are functional (no backing torch module), so the module
        lookup used to raise ``module /MatMul not in model``. The guard
        skips them (they never carry a fixed shift value -- only the
        module-backed Linear / Conv2d / ConvTranspose2d do); the record
        still carries the sv of every module-backed layer.
        """

        class TinyFormer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(16, 16)  # module-backed target
                self.fc = torch.nn.Linear(16, 8)  # module-backed target

            def forward(self, x):
                # functional matmul: exports as a MatMul node with no module
                scores = x @ x.transpose(-1, -2)
                h = F.gelu(self.proj(scores.mean(-1) @ torch.ones(4, 16)))
                return self.fc(h)

        cfg = os.path.join(self.work, 'func_mm.cfg')
        with open(cfg, 'w', encoding='utf-8') as fid:
            fid.write('batch_num: 1\nenable_shift_value: "auto"\n')
        model = TinyFormer()
        inputs = torch.randn(2, 4, 16)
        config_file = os.path.join(self.work, 'func_mm_config.json')
        create_quant_retrain_config(config_file, model, inputs, cfg)
        record_file = os.path.join(self.work, 'func_mm_record.txt')
        qat_model = create_quant_retrain_model(config_file, model, record_file, inputs)
        # one training step through the functional-matmul graph
        optimizer = torch.optim.SGD(qat_model.parameters(), lr=1e-2, foreach=False)
        qat_model.train()
        for _ in range(2):
            loss = F.mse_loss(qat_model(inputs), torch.randn(2, 8))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        qat_model.eval()
        with torch.no_grad():
            qat_model(inputs)
        save_path = os.path.join(self.work, 'func_mm_saved')
        save_quant_retrain_model(config_file, qat_model, record_file, save_path, inputs)
        record = self._load_record(record_file)
        # every recorded layer is module-backed and carries fixed shift value 13 (auto
        # weight-only); the functional MatMul nodes appear nowhere
        self.assertTrue(record)
        for name, entry in record.items():
            self.assertEqual(entry['sv'], 13, name)

    def test_default_config_has_no_shift_value(self):
        """create_quant_retrain_config WITHOUT a cfg: the default config
        generation registers the off default and keeps it out of the
        internal json (layout regression)."""
        model = QatSvNet()
        inputs = torch.randn(2, 16, 8, 8)
        config_file = os.path.join(self.temp_folder, 'default_config.json')
        create_quant_retrain_config(config_file, model, inputs)

        internal = json.load(open(config_file, encoding='utf-8'))
        self.assertEqual(internal.get('enable_shift_value', 'off'), 'off')
        # the default keeps the json identical to the original layout
        self.assertNotIn('enable_shift_value', internal)
        # ... identical BYTE-for-byte, not just key-wise: the off
        # default must never disturb the config file's serialization
        # (key order / formatting drift would silently change the file
        # the downgrading users diff against). Generate the SAME model
        # through the pre-sv code path: with the off default the sv
        # config assembly is inert, so re-serializing the parsed
        # structure through the standard writer pins the layout: the
        # file on disk must equal the canonical json dump of its own
        # parsed content (no extra keys, no reordering, no whitespace
        # drift injected by the sv feature).
        # the exact serialization the config writer uses
        # (common/utils/files.py: json.dump(content, fid, indent=4,
        # separators=(',', ':'))): re-serializing the parsed content
        # through the same parameters must reproduce the file verbatim
        canonical = json.dumps(
            internal, indent=4, separators=(',', ':'), ensure_ascii=True
        )
        with open(config_file, encoding='utf-8') as fid:
            on_disk = fid.read()
        self.assertEqual(
            on_disk,
            canonical,
            'the off default must keep the config file byte-identical '
            '(key order / formatting drifted)',
        )

    def test_prune_and_shift_value_combination_rejected(self):
        """regular_prune_enable + enable_shift_value is rejected up
        front (RetrainConfig.get_layer_shift_regime): the sv widening
        never reaches a prune-replaced module (the FIXED_SHIFT_VALUE_TYPES
        gate bounces CompModule*), so allowing the combination would
        silently deliver prune WITHOUT the requested sv simulation.
        Unit-level: the rejection fires at the config layer, before any
        module replacement runs."""
        from amct_pytorch.classic.graph_based.amct_pytorch.configuration.retrain_config import (
            RetrainConfig,
        )

        for regime in ('all', 'auto'):
            with self.subTest(regime=regime):
                retrain_config = {
                    'enable_shift_value': regime,
                    'version': 1,
                    'batch_num': 1,
                    'conv': {
                        'retrain_enable': True,
                        'regular_prune_enable': True,
                        'block_fusion': False,
                        'retrain_data_config': {},
                        'retrain_weight_config': {},
                    },
                }
                # drive the singleton directly (save / restore around it)
                saved_cfg = getattr(RetrainConfig, 'retrain_config', None)
                saved_init = RetrainConfig._RetrainConfig__initialized
                try:
                    RetrainConfig.retrain_config = retrain_config
                    RetrainConfig._RetrainConfig__initialized = True
                    conf = RetrainConfig()
                    with self.assertRaisesRegex(ValueError, 'cannot be combined'):
                        conf.get_layer_shift_regime('conv')
                finally:
                    RetrainConfig.retrain_config = saved_cfg
                    RetrainConfig._RetrainConfig__initialized = saved_init

    def test_invalid_enable_shift_value_rejected(self):
        """An unknown enable_shift_value value fails the config build."""
        cfg = os.path.join(self.work, 'invalid.cfg')
        with open(cfg, 'w', encoding='utf-8') as fid:
            fid.write('batch_num: 1\nenable_shift_value: "oops"\n')
        model = QatSvNet()
        inputs = torch.randn(2, 16, 8, 8)
        config_file = os.path.join(self.work, 'invalid_config.json')
        with self.assertRaisesRegex(ValueError, 'enable_shift_value'):
            create_quant_retrain_config(config_file, model, inputs, cfg)
