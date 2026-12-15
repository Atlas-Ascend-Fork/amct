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

from amct_pytorch.classic.graph_based.amct_pytorch.common.config.field import (
    GroupSizeField,
    WeightQuantStrategyField,
)
from amct_pytorch.classic.graph_based.amct_pytorch.common.config.proto_config import (
    ProtoConfig,
)
from amct_pytorch.classic.graph_based.amct_pytorch.proto import (
    calibration_config_pb2,
)


def _make_proto_parser():
    # _parser_calibration_config only uses static helpers for an ARQ-only
    # calibration config, so a bare instance is enough without a graph.
    return object.__new__(ProtoConfig)


def _arq_config(
    quant_bits=None,
    quant_strategy=None,
    group_size=None,
    channel_wise=None,
    weight_compress_only=None,
):
    config = calibration_config_pb2.CalibrationConfig()
    arq = config.arq_quantize
    if quant_bits is not None:
        arq.quant_bits = quant_bits
    if quant_strategy is not None:
        arq.quant_strategy = quant_strategy
    if group_size is not None:
        arq.group_size = group_size
    if channel_wise is not None:
        arq.channel_wise = channel_wise
    if weight_compress_only is not None:
        config.weight_compress_only = weight_compress_only
    return config


class TestPerGroupConfig(unittest.TestCase):
    def test_parse_per_group(self):
        config = _arq_config(
            quant_bits=4,
            quant_strategy=calibration_config_pb2.PER_GROUP,
            group_size=128,
        )
        layer_cfg = _make_proto_parser()._parser_calibration_config(config)
        wts = layer_cfg['weight_quant_params']
        self.assertEqual(wts['quant_strategy'], 'PER_GROUP')
        self.assertEqual(wts['group_size'], 128)
        self.assertEqual(wts['num_bits'], 4)
        self.assertNotIn('channel_wise', wts)

    def test_per_group_requires_group_size(self):
        config = _arq_config(
            quant_bits=4,
            quant_strategy=calibration_config_pb2.PER_GROUP,
        )
        with self.assertRaises(ValueError):
            _make_proto_parser()._parser_calibration_config(config)

    def test_per_tensor_disables_channel_wise(self):
        config = _arq_config(
            quant_bits=8, quant_strategy=calibration_config_pb2.PER_TENSOR
        )
        layer_cfg = _make_proto_parser()._parser_calibration_config(config)
        self.assertFalse(layer_cfg['weight_quant_params']['channel_wise'])

    def test_per_channel_enables_channel_wise(self):
        config = _arq_config(
            quant_bits=8, quant_strategy=calibration_config_pb2.PER_CHANNEL
        )
        layer_cfg = _make_proto_parser()._parser_calibration_config(config)
        self.assertTrue(layer_cfg['weight_quant_params']['channel_wise'])

    def test_strategy_and_channel_wise_conflict(self):
        config = _arq_config(
            quant_bits=8,
            quant_strategy=calibration_config_pb2.PER_GROUP,
            group_size=64,
            channel_wise=True,
        )
        with self.assertRaises(ValueError):
            _make_proto_parser()._parser_calibration_config(config)

    def test_group_size_requires_per_group(self):
        config = _arq_config(
            quant_bits=8,
            quant_strategy=calibration_config_pb2.PER_CHANNEL,
            group_size=64,
        )
        with self.assertRaises(ValueError):
            _make_proto_parser()._parser_calibration_config(config)

    def test_group_size_requires_4_or_8_bits(self):
        config = _arq_config(
            quant_bits=6,
            quant_strategy=calibration_config_pb2.PER_GROUP,
            group_size=64,
        )
        with self.assertRaises(ValueError):
            _make_proto_parser()._parser_calibration_config(config)

    def test_weight_compress_only_int4_requires_per_group(self):
        config = _arq_config(
            quant_bits=4,
            quant_strategy=calibration_config_pb2.PER_CHANNEL,
            weight_compress_only=True,
        )
        with self.assertRaises(ValueError):
            _make_proto_parser()._parser_calibration_config(config)

    def test_weight_compress_only_flag_written(self):
        config = _arq_config(
            quant_bits=4,
            quant_strategy=calibration_config_pb2.PER_GROUP,
            group_size=128,
            weight_compress_only=True,
        )
        layer_cfg = _make_proto_parser()._parser_calibration_config(config)
        self.assertTrue(layer_cfg['weight_compress_only'])

    def test_group_size_field_range(self):
        field = GroupSizeField(capacity=None)
        field.check('group_size', 64)
        field.check('group_size', 128)
        field.check('group_size', 256)
        for bad in (32, 48, 96):
            with self.assertRaises(ValueError):
                field.check('group_size', bad)

    def test_strategy_field_values(self):
        field = WeightQuantStrategyField(capacity=None)
        for value in ('PER_TENSOR', 'PER_CHANNEL', 'PER_GROUP'):
            field.check('quant_strategy', value)
        with self.assertRaises(ValueError):
            field.check('quant_strategy', 'PER_BLOCK')


if __name__ == '__main__':
    unittest.main()
