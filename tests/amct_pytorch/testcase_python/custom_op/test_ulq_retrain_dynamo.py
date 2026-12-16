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
import unittest
from unittest import mock

import torch

from amct_pytorch.classic.graph_based.amct_pytorch.custom_op.ulq_retrain.ulq_retrain import (
    UlqRetrainFunction,
)


class TestUlqRetrainDynamo(unittest.TestCase):
    def test_forward_dynamo_bypasses_eager_quantization(self):
        params = {
            'acts_scale': torch.ones(1),
            'acts_offset': torch.zeros(1),
            'num_bits': 8,
        }
        with (
            mock.patch(
                'amct_pytorch.classic.graph_based.amct_pytorch.custom_op.ulq_retrain.ulq_retrain.is_dynamo_export',
                return_value=True,
            ),
            mock.patch(
                'amct_pytorch.classic.graph_based.amct_pytorch.custom_op.ulq_retrain.ulq_retrain.qdq_dynamo_supported',
                return_value=True,
            ),
            mock.patch(
                'amct_pytorch.classic.graph_based.amct_pytorch.custom_op.ulq_retrain.ulq_retrain.add_qdq_dynamo',
                return_value=torch.randn(2, 2),
            ) as add_qdq,
        ):
            result = UlqRetrainFunction.forward(
                None,
                torch.randn(2, 2),
                torch.ones(1),
                torch.ones(1),
                torch.ones(1),
                torch.ones(1),
                params,
                None,
                False,
                None,
                1,
            )
        self.assertEqual(len(result), 5)
        add_qdq.assert_called_once()


if __name__ == '__main__':
    unittest.main()
