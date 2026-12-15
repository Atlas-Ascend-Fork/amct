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

from amct_pytorch.classic.graph_based.amct_pytorch.common.utils.parse_record_file import (
    RecordManager,
)
from amct_pytorch.classic.graph_based.amct_pytorch.common.utils.record_file_operator import (
    record_weights_scale_offset,
)
from amct_pytorch.classic.graph_based.amct_pytorch.proto import (
    scale_offset_record_pb2,
)


class _DummyCapacity:
    def get(self, name):
        return None


class _FakeRecordManager(RecordManager):
    def __init__(self, entry, channel_length):
        super().__init__(entry, None, _DummyCapacity(), None)
        self._channel_length = channel_length

    def get_possible_length(self, channel_wise=True):
        return [self._channel_length], self._channel_length


class TestPerGroupRecord(unittest.TestCase):
    def _make_record(self, group_size=32, weight_compress_only=True):
        records = scale_offset_record_pb2.ScaleOffsetRecord()
        record_weights_scale_offset(
            records,
            'fc',
            [1.0, 2.0, 3.0, 4.0],
            [0, 0, 0, 0],
            num_bits=4,
            group_size=group_size,
            quantization_strategy='PER_GROUP',
            weight_compress_only=weight_compress_only,
        )
        return records, records.record[0]

    def test_write_metadata(self):
        _, entry = self._make_record()
        value = entry.value
        self.assertEqual(value.group_size, 32)
        self.assertEqual(value.quantization_strategy, 'PER_GROUP')
        self.assertTrue(value.weight_compress_only)
        self.assertEqual(value.wts_type, 'INT4')

    def test_read_metadata(self):
        _, entry = self._make_record()
        manager = RecordManager(entry, None, _DummyCapacity(), None)
        self.assertEqual(manager.get_group_size(), 32)
        self.assertEqual(manager.get_quantization_strategy(), 'PER_GROUP')
        self.assertTrue(manager.get_weight_compress_only())

    def test_missing_metadata_compatible(self):
        records = scale_offset_record_pb2.ScaleOffsetRecord()
        record_weights_scale_offset(records, 'fc', [1.0], [0], num_bits=8)
        manager = RecordManager(records.record[0], None, _DummyCapacity(), None)
        self.assertIsNone(manager.get_group_size())
        self.assertIsNone(manager.get_quantization_strategy())
        self.assertFalse(manager.get_weight_compress_only())

    def test_adjust_per_group_shape(self):
        _, entry = self._make_record()
        manager = _FakeRecordManager(entry, channel_length=2)
        scale = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
        offset = np.array([0, 0, 0, 0], np.int32)
        shift = np.array([], np.uint32)
        scale, offset, shift = manager.adjust_per_group_factors(scale, offset, shift)
        self.assertEqual(scale.shape, (2, 2))
        self.assertEqual(offset.shape, (2, 2))
        self.assertEqual(shift.shape, (2, 2))

    def test_adjust_per_group_requires_group_size(self):
        records = scale_offset_record_pb2.ScaleOffsetRecord()
        record_weights_scale_offset(
            records,
            'fc',
            [1.0, 2.0],
            [0, 0],
            num_bits=4,
            quantization_strategy='PER_GROUP',
        )
        manager = _FakeRecordManager(records.record[0], channel_length=2)
        with self.assertRaises(RuntimeError):
            manager.adjust_per_group_factors(
                np.array([1.0, 2.0], np.float32),
                np.array([0, 0], np.int32),
                np.array([], np.uint32),
            )


if __name__ == '__main__':
    unittest.main()
