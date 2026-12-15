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
"""Convert AscendAntiQuantV2 integer offsets to float on the deploy graph.

The fakequant graph uses an int32 offset to express the A16W4 asymmetric
quantizer. The CANN deploy operator only accepts a float/bfloat16 offset, so
the deploy graph materializes the same values as float32.
"""

import numpy as np

from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass
from ...amct_pytorch.utils.log import LOGGER
from ...amct_pytorch.utils.onnx_initializer_util import TensorProtoHelper
from ...amct_pytorch.utils.quant_node import QuantOpInfo

MODULE_NAME = 'ConvertAntiQuantOffsetForDeployPass'


class ConvertAntiQuantOffsetForDeployPass(BaseFusionPass):
    """
    Function: Convert AscendAntiQuantV2 int32 offset initializer to float32.
    APIs: match_pattern, do_pass
    """

    def match_pattern(self, node):
        return node.type == 'AscendAntiQuantV2'

    def do_pass(self, graph, object_node, model=None):
        if len(object_node.input_anchors) < 3:
            return
        offset_producer, _ = object_node.get_producer(2)
        if offset_producer is None:
            return
        if offset_producer.type not in ('initializer', 'Constant'):
            return
        # 'initializer' proto is a TensorProto while 'Constant' keeps the tensor
        # inside its 'value' attribute; get_node_tensor returns the TensorProto
        # for both, so the offset can be rewritten in place uniformly.
        tensor = QuantOpInfo.get_node_tensor(offset_producer)
        helper = TensorProtoHelper(tensor, offset_producer.model_path)
        offset = helper.get_data()
        if not np.issubdtype(np.asarray(offset).dtype, np.integer):
            return
        dims = list(getattr(tensor, 'dims', []))
        helper.clear_data()
        helper.set_data(
            np.asarray(offset, dtype=np.float32).reshape(-1).tolist(),
            'FLOAT',
            dims=dims if dims else None,
        )
        LOGGER.logd(
            f'Converted AscendAntiQuantV2 offset "{offset_producer.name}" to float32.',
            MODULE_NAME,
        )
