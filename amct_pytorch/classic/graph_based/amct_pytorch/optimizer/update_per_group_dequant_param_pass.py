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
"""Rewrite the fakequant AscendDequantV2 parameter to the activation scale.

In the fakequant graph the weight has already been dequantized per group by
``WeightFakequantPass``, so the output-side dequant only needs the activation
scale (per-tensor). Rewriting keeps the rest of the fakequant pipeline
(``ReplaceDequantPass``) identical to the non-per-group path. This mirrors the
ONNX ``UpdateAscendDequantPass`` behaviour.
"""

import numpy as np

from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass
from ...amct_pytorch.utils.log import LOGGER
from ...amct_pytorch.utils.onnx_initializer_util import TensorProtoHelper

MODULE_NAME = 'UpdatePerGroupDequantParamPass'


class UpdatePerGroupDequantParamPass(BaseFusionPass):
    """
    Function: Rewrite fakequant AscendDequantV2 param to the activation scale.
    APIs: match_pattern, do_pass
    """

    def __init__(self, records):
        BaseFusionPass.__init__(self)
        self.records = records

    def match_pattern(self, node):
        return node.type == 'AscendDequantV2'

    def do_pass(self, graph, object_node, model=None):
        layer_name = object_node.name.rsplit('.dequant', 1)[0]
        record = self.records.get(layer_name)
        if record is None:
            return
        data_scale_value = record.get('data_scale')
        if data_scale_value is None:
            # Layers without activation quantization (e.g. A16W4 weight-only, or
            # an uncalibrated multi-output dequant) have no data_scale; skip
            # instead of passing None into numpy (which raises TypeError).
            LOGGER.logw(
                'Skip per-group dequant param rewrite for "{}": data_scale is '
                'missing in the record.'.format(layer_name),
                MODULE_NAME,
            )
            return
        param_producer, _ = object_node.get_producer(1)
        if param_producer is None:
            return
        helper = TensorProtoHelper(param_producer.proto, param_producer.model_path)
        data_scale = np.asarray(data_scale_value, dtype=np.float32).reshape(-1)
        if data_scale.size == 0:
            LOGGER.logw(
                'Skip per-group dequant param rewrite for "{}": data_scale is '
                'empty.'.format(layer_name),
                MODULE_NAME,
            )
            return
        helper.clear_data()
        helper.set_data(data_scale.tolist(), 'FLOAT', dims=[data_scale.size])
