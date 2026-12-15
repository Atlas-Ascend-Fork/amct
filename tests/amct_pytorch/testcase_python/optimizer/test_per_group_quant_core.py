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
import unittest

import numpy as np

from amct_pytorch.classic.graph_based.amct_pytorch.custom_op.arq.per_group_quant import (
    get_quant_strategy,
    is_per_group,
    is_per_group_output_dequant,
    is_per_group_weight_dequant,
    per_group_dequantize_axis,
    per_group_weight_calibration_np,
    per_group_weights_dequantize_np,
    per_group_weights_quantize_np,
)
from amct_pytorch.classic.graph_based.amct_pytorch.utils.onnx_initializer_util import (
    pack_int4_to_int8,
    unpack_int8_to_int4,
)


class TestPerGroupQuantCore(unittest.TestCase):
    def test_strategy_resolution(self):
        self.assertEqual(
            get_quant_strategy({'quant_strategy': 'PER_GROUP'}), 'PER_GROUP'
        )
        self.assertEqual(get_quant_strategy({'channel_wise': True}), 'PER_CHANNEL')
        self.assertEqual(get_quant_strategy({'channel_wise': False}), 'PER_TENSOR')
        self.assertTrue(is_per_group({'quant_strategy': 'PER_GROUP'}))
        self.assertFalse(is_per_group({'channel_wise': True}))

    def test_record_dispatch(self):
        output_record = {
            'quantization_strategy': 'PER_GROUP',
            'group_size': 64,
            'weight_compress_only': False,
        }
        weight_record = {
            'quantization_strategy': 'PER_GROUP',
            'group_size': 64,
            'weight_compress_only': True,
        }
        self.assertTrue(is_per_group_output_dequant(output_record))
        self.assertFalse(is_per_group_weight_dequant(output_record))
        self.assertFalse(is_per_group_output_dequant(weight_record))
        self.assertTrue(is_per_group_weight_dequant(weight_record))
        self.assertFalse(
            is_per_group_output_dequant({'quantization_strategy': 'PER_GROUP'})
        )

    def test_calibration_tail_group(self):
        weights = np.arange(64 * 130, dtype=np.float32).reshape(64, 130) / 1000.0
        scale, offset = per_group_weight_calibration_np(weights, 4, 128)
        self.assertEqual(scale.shape, (64, 2))
        self.assertEqual(offset.shape, (64, 2))
        # the short tail group only covers the last 2 columns
        tail_absmax = np.abs(weights[:, 128:130]).max(axis=1)
        np.testing.assert_allclose(scale[:, 1], tail_absmax / 7.0, rtol=1e-6)
        self.assertTrue(np.all(offset == 0))

    def test_calibration_tail_group_k33(self):
        weights = np.arange(2 * 65, dtype=np.float32).reshape(2, 65) / 100.0
        scale, _ = per_group_weight_calibration_np(weights, 4, 64)
        self.assertEqual(scale.shape, (2, 2))
        # second group only covers the single last column
        np.testing.assert_allclose(scale[:, 1], np.abs(weights[:, 64]) / 7.0, rtol=1e-6)

    def test_calibration_zero_group(self):
        weights = np.zeros((2, 128), dtype=np.float32)
        weights[:, :64] = 1.0
        scale, offset = per_group_weight_calibration_np(weights, 4, 64)
        self.assertEqual(scale.shape, (2, 2))
        np.testing.assert_allclose(scale[:, 1], np.ones(2))
        self.assertTrue(np.all(offset[:, 1] == 0))

    def test_quantize_dequantize_w4(self):
        rng = np.random.RandomState(0)
        weights = rng.randn(16, 96).astype(np.float32)
        scale, offset = per_group_weight_calibration_np(weights, 4, 64)
        quantized = per_group_weights_quantize_np(weights, scale, offset, 4, 64)
        self.assertEqual(quantized.shape, weights.shape)
        self.assertGreaterEqual(quantized.min(), -8)
        self.assertLessEqual(quantized.max(), 7)
        dequantized = per_group_weights_dequantize_np(quantized, scale, offset, 64)
        self.assertEqual(dequantized.shape, weights.shape)
        self.assertLess(np.abs(dequantized - weights).mean(), 0.2)

    def test_quantize_dequantize_w8(self):
        rng = np.random.RandomState(1)
        weights = rng.randn(8, 64).astype(np.float32)
        scale, offset = per_group_weight_calibration_np(weights, 8, 64)
        quantized = per_group_weights_quantize_np(weights, scale, offset, 8, 64)
        self.assertGreaterEqual(quantized.min(), -128)
        self.assertLessEqual(quantized.max(), 127)

    def test_asymmetric_calibration(self):
        rng = np.random.RandomState(3)
        weights = rng.randn(1, 32).astype(np.float32)
        scale, offset = per_group_weight_calibration_np(
            weights, 4, 64, with_offset=True
        )
        self.assertEqual(scale.shape, (1, 1))
        self.assertNotEqual(int(offset[0, 0]), 0)
        quantized = per_group_weights_quantize_np(weights, scale, offset, 4, 64)
        dequantized = per_group_weights_dequantize_np(quantized, scale, offset, 64)
        self.assertLess(np.abs(dequantized - weights).max(), 1.0)

    def test_dequantize_axis_klayout(self):
        rng = np.random.RandomState(2)
        logical = rng.randn(8, 64).astype(np.float32)
        scale, offset = per_group_weight_calibration_np(logical, 8, 64)
        quantized = per_group_weights_quantize_np(logical, scale, offset, 8, 64)
        # MatMul deploy layout is [K, N]; reduce axis is 0
        deploy = quantized.transpose(1, 0)
        restored = per_group_dequantize_axis(deploy, scale, offset, 64, 0)
        expected = per_group_weights_dequantize_np(quantized, scale, offset, 64)
        np.testing.assert_allclose(restored, expected.transpose(1, 0), rtol=1e-6)

    def test_invalid_args(self):
        weights = np.zeros((4, 64), dtype=np.float32)
        with self.assertRaises(ValueError):
            per_group_weight_calibration_np(weights, 6, 64)
        with self.assertRaises(ValueError):
            per_group_weight_calibration_np(weights, 4, 48)
        with self.assertRaises(ValueError):
            per_group_weight_calibration_np(np.zeros(64, dtype=np.float32), 4, 64)

    def test_int4_nibble_order(self):
        # even index -> low nibble, odd index -> high nibble (signed two's complement)
        values = np.array([1, -1, 7, -8], dtype=np.int8)
        packed = pack_int4_to_int8(values)
        self.assertEqual(int(packed[0]) & 0x0F, 1)
        self.assertEqual((int(packed[0]) >> 4) & 0x0F, 0x0F)
        restored = unpack_int8_to_int4(packed, values.size)
        np.testing.assert_array_equal(restored, values)


if __name__ == '__main__':
    unittest.main()
