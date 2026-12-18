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
"""Unit tests of ShiftCalibrationModule."""

import os
import shutil
import unittest

import pytest
from unittest.mock import patch

import torch
from google.protobuf import text_format

from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.quantization import (
    shift_value_kernel,
)
from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.quantization.shift_calibration import (
    ShiftCalibrationModule,
)
from amct_pytorch.classic.graph_based.amct_pytorch.proto import (
    scale_offset_record_pb2,
)

pytestmark = pytest.mark.cpu


CUR_DIR = os.path.split(os.path.realpath(__file__))[0]

PRESET_RECORD = '''
record {
  key: "conv"
  value {
    scale_w: 0.001
    scale_w: 0.002
    wts_type: "INT8"
  }
}
'''


def _read_record(record_file):
    records = scale_offset_record_pb2.ScaleOffsetRecord()
    with open(record_file, 'r') as fid:
        text_format.Merge(fid.read(), records)
    return records


class TestShiftCalibrationModule(unittest.TestCase):
    def setUp(self):
        self.temp_folder = os.path.join(CUR_DIR, 'test_shift_calibration_module')
        if not os.path.isdir(self.temp_folder):
            os.makedirs(self.temp_folder)
        self.record_file = os.path.join(self.temp_folder, 'record.txt')
        with open(self.record_file, 'w') as fid:
            fid.write(PRESET_RECORD)
        self.fc = torch.nn.Linear(8 * 8 * 8, 4)
        self.inputs = torch.randn(2, 8 * 8 * 8)

    def tearDown(self):
        shutil.rmtree(self.temp_folder, ignore_errors=True)

    def _make_module(self, batch_num=2, quant_regime='fp16_fp16', object_module=None):
        return ShiftCalibrationModule(
            object_module=object_module if object_module is not None else self.fc,
            layer_name='fc',
            record_file=self.record_file,
            batch_num=batch_num,
            quant_regime=quant_regime,
        )

    def test_conv_groups_supported(self):
        """groups != 1 Conv2d is calibrated (engine has the full group loop)."""
        conv = torch.nn.Conv2d(6, 8, 3, padding=1, groups=2)
        self.assertTrue(ShiftCalibrationModule._check_module_supported(conv))
        module = self._make_module(object_module=conv)
        self.assertFalse(module.use_default_value)
        with torch.no_grad():
            module(torch.randn(2, 6, 8, 8))
            module(torch.randn(2, 6, 8, 8))
        self.assertIn('fixed_shift_value', open(self.record_file).read())

    def test_convt_groups_and_output_padding_supported(self):
        """groups != 1 / output_padding != 0 ConvTranspose2d are calibrated."""
        convt = torch.nn.ConvTranspose2d(
            6, 8, 3, stride=2, padding=1, output_padding=(1, 0), groups=2
        )
        self.assertTrue(ShiftCalibrationModule._check_module_supported(convt))
        module = self._make_module(object_module=convt)
        self.assertFalse(module.use_default_value)
        with torch.no_grad():
            module(torch.randn(2, 6, 8, 8))
            module(torch.randn(2, 6, 8, 8))
        self.assertIn('fixed_shift_value', open(self.record_file).read())

    def test_invalid_quant_regime(self):
        with self.assertRaises(ValueError):
            self._make_module(quant_regime='int8_int8')

    def test_forward_output_untouched(self):
        """The wrapper keeps the user model numerics untouched."""
        module = self._make_module()
        with torch.no_grad():
            expect = self.fc(self.inputs)
            actual = module(self.inputs)
        self.assertTrue(torch.equal(actual, expect))

    def test_default_value_written_without_kernel(self):
        """Kernel missing (NotImplementedError): the regime default value."""
        with patch.object(
            shift_value_kernel,
            'compute_shift_value_sse',
            side_effect=NotImplementedError,
        ):
            module = self._make_module(batch_num=2)
            with torch.no_grad():
                module(self.inputs)
                # the layer entry is not written before batch_num is reached
                self.assertNotIn(
                    'fc',
                    [item.key for item in _read_record(self.record_file).record],
                )
                module(self.inputs)
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)
        # the preset entry of the other layer is kept untouched
        for actual, expect in zip(record_map['conv'].scale_w, [0.001, 0.002]):
            self.assertAlmostEqual(actual, expect, places=6)
        self.assertEqual(record_map['conv'].wts_type, 'INT8')

    def test_kernel_searched_value_written(self):
        """Kernel plugged in: the argmin of the accumulated SSE is written."""

        def fake_compute(
            input_tensor,
            weight,
            quant_regime,
            calib_module,
            weight_quant_info=None,
            candidates=None,
        ):
            sse = torch.full((10,), 9.0)
            sse[6] = 1.0
            return sse

        with patch.object(shift_value_kernel, 'compute_shift_value_sse', fake_compute):
            module = self._make_module(batch_num=2)
            with torch.no_grad():
                module(self.inputs)
                module(self.inputs)
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        # candidate list is [34, ..., 43], argmin falls on index 6 -> 40
        self.assertEqual(record_map['fc'].fixed_shift_value, 40)

    def test_fp16_int8_default_value(self):
        """fp16_int8 without a record entry for this layer: default 13.

        The preset record only carries the 'conv' entry, so 'fc' has no
        weight quant factors and the kernel falls back.
        """
        module = self._make_module(batch_num=1, quant_regime='fp16_int8')
        with torch.no_grad():
            module(self.inputs)
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 13)

    def test_fp16_int8_search_runs_and_ties_to_default(self):
        """fp16_int8: the search runs (aligned with the amct-graph PR
        #97 -- the dynamic-sv board support is under way) and the fp16
        exit ties resolve to the regime default 13 (the anchor). The
        exact SSE values are irrelevant here: the search probe must be
        invoked and a value from the candidate window written.
        """

        def _write_fc_record(offset_w=0):
            weight = self.fc.weight.detach()
            scale = (weight.abs().amax(dim=1) / 127.0).clamp_min(2.0**-30)
            # leave the fake-quant weight behind, as WeightsCalibrationPass
            # does, so the rebuild recovers the deployed int8 weight
            int8 = torch.round(weight / scale.reshape(-1, 1)).clamp(-127, 127)
            self.fc.weight.data = int8.to(torch.float32) * scale.reshape(-1, 1)
            with open(self.record_file, 'w') as fid:
                fid.write('record {\n  key: "fc"\n  value {\n')
                for entry in scale.tolist():
                    fid.write('    scale_w: {}\n'.format(entry))
                for _ in range(scale.numel()):
                    fid.write('    offset_w: {}\n'.format(offset_w))
                fid.write('    wts_type: "INT8"\n  }\n}\n')

        # a ZERO-input calibration: every candidate SSE is an exact tie,
        # the tie-break rule must resolve to the anchor (the regime
        # default 13) -- the value-level lock of the tie behaviour
        _write_fc_record()
        module = self._make_module(batch_num=1, quant_regime='fp16_int8')
        self.assertFalse(module.use_default_value)
        with patch.object(
            shift_value_kernel,
            'compute_shift_value_sse',
            wraps=shift_value_kernel.compute_shift_value_sse,
        ) as probe_mock:
            with torch.no_grad():
                module(torch.zeros_like(self.inputs))
        probe_mock.assert_called()
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 13)

        # an asymmetric weight quantization falls back to the default
        # value (the int8 rebuild needs symmetric factors)
        _write_fc_record(offset_w=1)
        self.fc.weight.data = torch.randn_like(self.fc.weight.data)
        module = self._make_module(batch_num=1, quant_regime='fp16_int8')
        with torch.no_grad():
            module(self.inputs)
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 13)

    def test_non_finite_input_falls_back(self):
        """inf / nan in the calibration data: the regime default value.

        The fixed point pipeline has no representation for inf / nan
        (raw exponent 31), so the layer falls back instead of searching
        on garbage. A finite fp32 value beyond the fp16 range becomes
        inf in the search domain and falls back too.
        """
        # fp16_fp16: inf input
        module = self._make_module(batch_num=1)
        with torch.no_grad():
            module(torch.full((2, 8 * 8 * 8), float('inf')))
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)

        # fp32 input beyond the fp16 range: inf after the fp16 cast
        module = self._make_module(batch_num=1)
        with torch.no_grad():
            module(torch.full((2, 8 * 8 * 8), 1e5))
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)

        # fp16_int8: nan input
        module = self._make_module(batch_num=1, quant_regime='fp16_int8')
        with torch.no_grad():
            module(torch.full((2, 8 * 8 * 8), float('nan')))
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 13)

    def test_non_finite_weight_falls_back(self):
        """fp16_fp16 with a non-finite weight: the regime default value."""
        self.fc.weight.data[0] = float('inf')
        module = self._make_module(batch_num=1)
        with torch.no_grad():
            module(self.inputs)
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)

    def test_equidistant_tie_takes_the_larger_candidate(self):
        """default=13, candidates 12 and 14 tie equidistantly from the
        anchor: the LARGER candidate (14) wins -- the explicit
        equidistant-tie contract (aligned with the amct-graph
        ShiftCalibration kernel). The existing tie cases only build
        strict-tie scenarios; this pins the distance==distance branch
        of the selection directly, without a full calibration run."""
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.shift_value_search import (
            ShiftValueSearchMixin,
        )

        mixin = ShiftValueSearchMixin.__new__(ShiftValueSearchMixin)
        mixin.candidates = [12, 13, 14]
        # the int8 regime anchor (13) selects the 1e-9 tie-limit branch
        mixin.default_value = 13
        # 12 and 14 share the minimum SSE (an exact tie), 13 is worse:
        # both tie-group members sit at distance 1 from the anchor
        sse = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64)
        self.assertEqual(mixin._select_index(sse), 2)

    def test_tie_breaks_to_regime_default_anchor(self):
        """Equal SSE across candidates: the anchor (regime default) sv is
        written.

        A bias-free module with an all-zero input yields identical SSE
        for every candidate; ``_select_value`` takes the argmin, whose
        tie rule resolves to the anchor (42 for fp16_fp16 -- aligned
        with the amct-graph PR #97: one source of truth with the
        useDefault / no-bias / probe-failure paths, and the larger sv
        buys the accumulator headroom).
        """
        no_bias_fc = torch.nn.Linear(8 * 8 * 8, 4, bias=False)
        module = self._make_module(batch_num=1, object_module=no_bias_fc)
        with torch.no_grad():
            module(torch.zeros(2, 8 * 8 * 8))
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)

    def test_fp16_int8_bias_bound_clamps_the_window(self):
        """fp16_int8 module-level integration of the bias budget: a
        large bias + the record scale_w narrows the candidate window
        from sv_min, the windowed SSE length stays self-consistent with
        the clamped candidates, and the layer stays deployable (the
        written sv is never below sv_min)."""

        weight = self.fc.weight.detach()
        scale = (weight.abs().amax(dim=1) / 127.0).clamp_min(2.0**-30)
        int8 = torch.round(weight / scale.reshape(-1, 1)).clamp(-127, 127)
        self.fc.weight.data = int8.to(torch.float32) * scale.reshape(-1, 1)
        with open(self.record_file, 'w') as fid:
            fid.write('record {\n  key: "fc"\n  value {\n')
            for entry in scale.tolist():
                fid.write('    scale_w: {}\n'.format(entry))
            for _ in range(scale.numel()):
                fid.write('    offset_w: 0\n')
            fid.write('    wts_type: "INT8"\n  }\n}\n')
        # a bias whose ratio needs sv=14 (just inside the window end):
        # |bias| / scale ~ 2**15 -> sv_min = 14 (the hard refusal sits
        # strictly above 2**15)
        self.fc.bias.data.fill_(0.0)
        # ratio just under the 2**15 hard refusal: the budget bound
        # lands on sv_min 13, so the window narrows to {13, 14}
        self.fc.bias.data[0] = float(scale[0]) * (2.0**15 * 0.99)
        module = self._make_module(batch_num=1, quant_regime='fp16_int8')
        self.assertEqual(module.sv_min, 13)
        self.assertEqual(module.candidates, [13, 14])
        with torch.no_grad():
            module(torch.zeros(2, 8 * 8 * 8))
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertGreaterEqual(record_map['fc'].fixed_shift_value, module.sv_min)

    def test_fp16_int8_bias_ratio_above_2e15_refused_with_layer_name(self):
        """The hard refusal (> 2**15) fires at module construction and
        carries the layer name."""
        weight = self.fc.weight.detach()
        scale = (weight.abs().amax(dim=1) / 127.0).clamp_min(2.0**-30)
        with open(self.record_file, 'w') as fid:
            fid.write('record {\n  key: "fc"\n  value {\n')
            for entry in scale.tolist():
                fid.write('    scale_w: {}\n'.format(entry))
            fid.write('    wts_type: "INT8"\n  }\n}\n')
        self.fc.bias.data.fill_(0.0)
        self.fc.bias.data[0] = float(scale[0]) * (2.0**16)
        with self.assertRaisesRegex(ValueError, 'fc'):
            self._make_module(batch_num=1, quant_regime='fp16_int8')

    def test_fp16_int8_fallback_default_respects_sv_min(self):
        """A fallback to the default value (kernel unusable) must not
        write an sv below sv_min. fp16_int8 at ratio exactly 2**15:
        the hard refusal is strictly ABOVE 2**15, so the layer is
        deployable with sv_min = 14 (test_upper_bound_is_fourteen pins
        the bound) while the regime default is 13 -- the fallback must
        write 14, not the default 13 (an int32 bias overflow)."""
        # a per-tensor scale_w of exactly 1.0 (broadcast over the
        # bias) makes the ratio EXACTLY 2**15 on the driven channel:
        # the bias passes the fp16 transit unchanged (32768 is
        # fp16-exact), so the ratio lands on the warn/accept boundary
        # -- an arbitrary per-channel scale would round the fp16 bias
        # off the exact power of two
        with open(self.record_file, 'w') as fid:
            fid.write('record {\n  key: "fc"\n  value {\n')
            fid.write('    scale_w: 1.0\n    offset_w: 0\n')
            fid.write('    wts_type: "INT8"\n  }\n}\n')
        self.fc.bias.data.fill_(0.0)
        self.fc.bias.data[0] = 2.0**15
        module = self._make_module(batch_num=1, quant_regime='fp16_int8')
        self.assertEqual(module.sv_min, 14)
        self.assertEqual(module.candidates, [14])
        module.use_default_value = True  # simulate the kernel fallback
        self.assertEqual(module._select_value(), 14)

    def test_fp16_fp16_bias_bound_clamps_the_window(self):
        """A bias beyond the sv=34 grid (|bias| >= 128 on fp16_fp16)
        clamps the candidate window start: only deployable candidates
        are searched, the tie anchor (42) stays inside the window.
        """
        self.fc.bias.data.fill_(300.0)
        module = self._make_module(batch_num=1)
        self.assertEqual(module.sv_min, 36)
        self.assertEqual(module.candidates[0], 36)
        with torch.no_grad():
            module(torch.zeros(2, 8 * 8 * 8))
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)

    def test_fp16_fp16_bias_beyond_fp16_refused_with_layer_name(self):
        """|bias| beyond the fp16 finite range is refused at module
        construction, the error carries the layer name (a per-layer
        deployability decision the user must act on).
        """
        self.fc.bias.data.fill_(65520.0)
        with self.assertRaisesRegex(ValueError, "Layer 'fc'"):
            self._make_module(batch_num=1)

    def test_no_write_before_batch_num_reached(self):
        module = self._make_module(batch_num=3)
        with torch.no_grad():
            module(self.inputs)
            module(self.inputs)
        self.assertEqual(module.current_batch, 2)
        records = _read_record(self.record_file)
        self.assertNotIn('fc', [item.key for item in records.record])

    def test_write_once_across_extra_batches(self):
        """Extra batches beyond batch_num neither re-write nor duplicate."""
        module = self._make_module(batch_num=1)
        with torch.no_grad():
            module(self.inputs)
            module(self.inputs)
            module(self.inputs)
        records = _read_record(self.record_file)
        keys = [item.key for item in records.record]
        self.assertEqual(keys.count('fc'), 1)

    def test_kernel_selection_by_accumulated_sse(self):
        """The candidate with the minimum accumulated SSE is selected."""
        module = self._make_module(batch_num=2)
        sse_values = [
            torch.full((10,), 5.0),
            torch.full((10,), 5.0),
        ]
        # after two batches candidate index 0 sums to 6.0 (argmin)
        sse_values[0][1] = 1.0
        sse_values[1][1] = 3.0
        # candidate index 2 sums to 8.0
        sse_values[0][2] = 4.0
        sse_values[1][2] = 4.0

        def fake_compute(
            input_tensor,
            weight,
            quant_regime,
            calib_module,
            weight_quant_info=None,
            candidates=None,
        ):
            return sse_values[module.current_batch]

        with patch.object(shift_value_kernel, 'compute_shift_value_sse', fake_compute):
            with torch.no_grad():
                module(self.inputs)
                module(self.inputs)
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        # candidate list is [34, ..., 43], argmin falls on index 1 -> 35
        self.assertEqual(record_map['fc'].fixed_shift_value, 35)

    def test_kernel_sse_length_mismatch(self):
        module = self._make_module(batch_num=1)

        def fake_compute(
            input_tensor,
            weight,
            quant_regime,
            calib_module,
            weight_quant_info=None,
            candidates=None,
        ):
            return torch.zeros(3)

        with patch.object(shift_value_kernel, 'compute_shift_value_sse', fake_compute):
            with torch.no_grad():
                with self.assertRaises(RuntimeError):
                    module(self.inputs)

    def test_module_support_constraints(self):
        """Support constraints: the fp16fixed engines implement the full group
        loop and the conv-transpose output_padding canvas, so those
        first-stage restrictions are lifted (verified against
        F.conv2d / F.conv_transpose2d with groups {1,2,4} and
        output_padding {(0,1),(1,1),(1,0)}).
        """
        group_conv = torch.nn.Conv2d(4, 8, 3, groups=2)
        self.assertTrue(
            ShiftCalibrationModule._check_module_supported(torch.nn.Linear(4, 2))
        )
        self.assertTrue(
            ShiftCalibrationModule._check_module_supported(torch.nn.Conv2d(4, 8, 3))
        )
        self.assertTrue(ShiftCalibrationModule._check_module_supported(group_conv))
        self.assertTrue(
            ShiftCalibrationModule._check_module_supported(
                torch.nn.ConvTranspose2d(4, 8, 3, output_padding=(1, 0))
            )
        )
        self.assertTrue(
            ShiftCalibrationModule._check_module_supported(
                torch.nn.ConvTranspose2d(4, 8, 3)
            )
        )
        self.assertFalse(
            ShiftCalibrationModule._check_module_supported(torch.nn.BatchNorm1d(4))
        )
        # unsupported module falls back to the default value
        module = self._make_module(batch_num=1, object_module=torch.nn.BatchNorm2d(4))
        self.assertTrue(module.use_default_value)
        with torch.no_grad():
            module(torch.randn(1, 4, 8, 8))
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)

    def test_record_field_isolation(self):
        """Only fixed_shift_value is added, other preset fields survive."""
        with open(self.record_file, 'w') as fid:
            fid.write(
                'record {\n  key: "fc"\n  value {\n'
                '    scale_w: 0.5\n    wts_type: "INT8"\n  }\n}\n'
            )
        with patch.object(
            shift_value_kernel,
            'compute_shift_value_sse',
            side_effect=NotImplementedError,
        ):
            module = self._make_module(batch_num=1)
            with torch.no_grad():
                module(self.inputs)
        records = _read_record(self.record_file)
        record_map = {item.key: item.value for item in records.record}
        self.assertEqual(record_map['fc'].fixed_shift_value, 42)
        self.assertEqual(list(record_map['fc'].scale_w), [0.5])
        self.assertEqual(record_map['fc'].wts_type, 'INT8')


if __name__ == '__main__':
    unittest.main()
