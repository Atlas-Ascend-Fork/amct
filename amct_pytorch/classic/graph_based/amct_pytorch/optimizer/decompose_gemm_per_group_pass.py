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
"""Decompose per-group A8W8/A8W4 Gemm into MatMul (+ Add).

The per-group dequant scale is ``[S, N]`` and varies along the reduce axis K,
so a pre-scaled int32 bias cannot represent ``beta * C``. The bias Add must
therefore run in float *after* the per-group dequant. This requires splitting
``Gemm(A, B, C)`` into ``MatMul(alpha * A * B)`` followed by ``Add(beta * C)``.

The MatMul keeps the original Gemm name so config/record stay keyed correctly.
``GemmTransBOptimizePass`` must have folded ``transB=1`` into a ``[K, N]``
weight before this pass runs.
"""

import math

from onnx import onnx_pb  # pylint: disable=import-error

from ...amct_pytorch.common.utils.onnx_node_util import AttributeProtoHelper
from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass
from ...amct_pytorch.utils.log import LOGGER

MODULE_NAME = 'DecomposeGemmPerGroupPass'


def _read_attr(helper, name, default):
    if helper.has_attr(name):
        return helper.get_attr_value(name)
    return default


class DecomposeGemmPerGroupPass(BaseFusionPass):
    """
    Function: Decompose a per-group A8W8/A8W4 Gemm into MatMul (+ Add).
    APIs: match_pattern, do_pass
    """

    def __init__(self, records):
        BaseFusionPass.__init__(self)
        self.records = records

    @staticmethod
    def _is_per_group_output(record):
        return (
            record is not None
            and record.get('quantization_strategy') == 'PER_GROUP'
            and bool(record.get('group_size'))
            and not record.get('weight_compress_only')
        )

    def match_pattern(self, node):
        if node.type != 'Gemm':
            return False
        record = self.records.get(node.name)
        if not self._is_per_group_output(record):
            return False
        helper = AttributeProtoHelper(node.proto)
        alpha = _read_attr(helper, 'alpha', 1.0)
        beta = _read_attr(helper, 'beta', 1.0)
        if not math.isclose(alpha, 1.0) or not math.isclose(beta, 1.0):
            raise RuntimeError(
                f'Per-group Gemm "{node.name}" cannot be decomposed: alpha and beta '
                f'must be 1, but got alpha={alpha}, beta={beta}.'
            )
        if _read_attr(helper, 'transA', 0) != 0:
            raise RuntimeError(
                f'Per-group Gemm "{node.name}" cannot be decomposed: transA must be 0.'
            )
        if _read_attr(helper, 'transB', 0) != 0:
            raise RuntimeError(
                f'Per-group Gemm "{node.name}" cannot be decomposed: transB=1 must be '
                'folded to transB=0 by GemmTransBOptimizePass first.'
            )
        return True

    @staticmethod
    def _free_node_name(graph, name):
        node_ids = getattr(graph, '_node_ids', None)
        if node_ids is not None and name in node_ids:
            node_ids.remove(name)

    def do_pass(self, graph, object_node, model=None):
        """Replace the Gemm by MatMul (+ Add) keeping the original name."""
        node = object_node
        input_count = len(node.input_anchors)
        # Onnx represents an omitted optional Gemm input (the bias C) as an empty
        # string, so len(input_anchors) can be 3 while input[2] does not exist.
        # Only inputs whose name is non-empty are real connections.
        has_bias = input_count >= 3 and bool(node.input_anchors[2].name)
        real_input_idxs = [
            index for index in range(input_count) if node.input_anchors[index].name
        ]
        producers = {index: node.get_producer(index) for index in real_input_idxs}
        out_name = node.get_output_anchor(0).name
        consumers, consumer_in_idxs = node.get_consumers(0)

        for index in real_input_idxs:
            producer, producer_idx = producers[index]
            graph.remove_edge(producer, producer_idx, node, index)
        for consumer, consumer_idx in zip(consumers, consumer_in_idxs):
            graph.remove_edge(node, 0, consumer, consumer_idx)
        graph.remove_node(node)
        self._free_node_name(graph, node.name)

        matmul_out = (node.name + '.matmul_out') if has_bias else out_name
        matmul_proto = onnx_pb.NodeProto()
        matmul_proto.op_type = 'MatMul'
        matmul_proto.name = node.name
        matmul_proto.input.extend(
            [node.name + '.matmul.input0', node.name + '.matmul.input1']
        )
        matmul_proto.output.extend([matmul_out])
        matmul_node = graph.add_node(matmul_proto)
        graph.add_edge(producers[0][0], producers[0][1], matmul_node, 0)
        graph.add_edge(producers[1][0], producers[1][1], matmul_node, 1)

        final_node = matmul_node
        if has_bias:
            add_proto = onnx_pb.NodeProto()
            add_proto.op_type = 'Add'
            add_proto.name = node.name + '.add'
            add_proto.input.extend([matmul_out, node.name + '.add.input1'])
            add_proto.output.extend([out_name])
            add_node = graph.add_node(add_proto)
            graph.add_edge(matmul_node, 0, add_node, 0)
            graph.add_edge(producers[2][0], producers[2][1], add_node, 1)
            final_node = add_node

        for consumer, consumer_idx in zip(consumers, consumer_in_idxs):
            graph.add_edge(final_node, 0, consumer, consumer_idx)

        LOGGER.logd(
            'Decomposed per-group Gemm "{}" into MatMul{}.'.format(
                node.name, '+Add' if has_bias else ''
            ),
            MODULE_NAME,
        )
