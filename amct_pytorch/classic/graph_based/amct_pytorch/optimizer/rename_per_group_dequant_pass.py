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
"""Rename the fakequant-only AscendDequantV2 node to AscendDequant on deploy.

The fakequant graph needs a distinct op whose second input is a float scale;
the deploy graph reuses the existing CANN AscendDequant operator (extended to
accept a float32 per-group ``[S, N]`` scale). This mirrors the ONNX
implementation so both frontends emit the same deploy operator.
"""

from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass


class RenamePerGroupDequantPass(BaseFusionPass):
    """
    Function: Rename AscendDequantV2 to AscendDequant in the deploy graph.
    APIs: match_pattern, do_pass
    """

    def match_pattern(self, node):
        return node.type == 'AscendDequantV2'

    def do_pass(self, graph, object_node, model=None):
        object_node.proto.op_type = 'AscendDequant'
        # keep the node's cached basic info in sync so later passes see the
        # renamed type as well
        object_node._basic_info['type'] = 'AscendDequant'
