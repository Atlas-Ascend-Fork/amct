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
"""Write ``group_size`` on deploy per-group MatMul nodes.

The Ascend MatMul operator needs the group size to know how to interpret the
per-group dequant scale. The value cannot be inferred from the graph, so AMCT
writes it explicitly. This only runs on the deploy graph: the fakequant graph
uses a plain ONNX MatMul which rejects unknown attributes.
"""

from ...amct_pytorch.common.utils.onnx_node_util import AttributeProtoHelper
from ...amct_pytorch.custom_op.arq.per_group_quant import (
    is_per_group_output_dequant,
)
from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass


class SetMatMulGroupSizePass(BaseFusionPass):
    """
    Function: Set ``group_size`` attribute on per-group deploy MatMul nodes.
    APIs: match_pattern, do_pass
    """

    def __init__(self, records):
        BaseFusionPass.__init__(self)
        self.records = records

    def match_pattern(self, node):
        if node.type != 'MatMul':
            return False
        return is_per_group_output_dequant(self.records.get(node.name))

    def do_pass(self, graph, object_node, model=None):
        record = self.records.get(object_node.name)
        group_size = int(record.get('group_size'))
        attr_helper = AttributeProtoHelper(object_node.proto)
        attr_helper.set_attr_value('group_size', 'INT', group_size)
