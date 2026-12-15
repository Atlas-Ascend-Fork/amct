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
import numpy as np

from onnx import onnx_pb  # pylint: disable=import-error
from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass

from ...amct_pytorch.utils.log import LOGGER
from ...amct_pytorch.utils.onnx_initializer_util import TensorProtoHelper
from ...amct_pytorch.common.utils.onnx_node_util import AttributeProtoHelper
from ...amct_pytorch.common.utils.vars_util import RNN_LAYER_TYPE
from ...amct_pytorch.common.utils.util import cast_to_s19
from ...amct_pytorch.utils.quant_node import QuantOpInfo
from ...amct_pytorch.utils.vars import MATMUL_DEQUANT_AFTER_ADD
from ...amct_pytorch.custom_op.arq.per_group_quant import (
    is_per_group_output_dequant,
)
from ...amct_pytorch.custom_op.arq.per_group_quant import (
    is_per_group_weight_dequant,
)


class InsertDequantPass(BaseFusionPass):
    """
    Function: Insert AscendDequant
    APIs: match_pattern, do_pass
    """

    def __init__(self, records):
        """
        Function: init object
        Parameter:
            records: dict including quant factors such as scale_w
        Return: None
        """
        BaseFusionPass.__init__(self)
        self.records = records

    def match_pattern(self, node):
        """
        Function: Match pattern of node to be quantized in graph
        Parameters: node: node in graph to be matched
        Return: True: matched
                False: mismatch
        """
        if node.name not in self.records:
            return False
        if node.type in RNN_LAYER_TYPE:
            return False
        record = self.records.get(node.name)
        if is_per_group_weight_dequant(record):
            # A16W4: dequantize the weight through AscendAntiQuantV2 even
            # though the activation carries no scale.
            return True
        if record.get('data_scale') is None:
            # weight-only (no activation quant factors): the
            # activation is carried unquantized, no AscendDequant
            return False
        return True

    def do_pass(self, graph, object_node, model=None):
        """
        Function: Do actually inserting AscendDequant.
        Parameters:
            graph: graph structure
            object_node: node to process
            model: torch.nn.Module, the model to be modified. if it's
                None, the graph will be modified.
        Return: None
        """
        record = self.records.get(object_node.name)
        if is_per_group_weight_dequant(record):
            self.insert_anti_quant(graph, object_node, record)
            return
        # Step1: add dequant_node and dequant_param in graph
        dequant_node, dequant_param = self.insert_layer(graph, object_node)
        insert_node = object_node
        per_group = is_per_group_output_dequant(record)
        # if 'MatMul' has 'Add' bias, insert dequant after 'Add'
        if (
            MATMUL_DEQUANT_AFTER_ADD
            and object_node.type == 'MatMul'
            and QuantOpInfo.get_bias_node(object_node) is not None
            and not per_group
        ):
            insert_node = object_node.get_consumers(0)[0][0]
        # Step2: Relink nodes in th graph
        output_anchor = insert_node.get_output_anchor(0)
        peer_input_anchors = list()
        for input_anchor in output_anchor.get_peer_input_anchor():
            peer_input_anchors.append(input_anchor)

        for input_anchor in peer_input_anchors:
            peer_input_node = input_anchor.node
            input_index = input_anchor.index
            graph.remove_edge(insert_node, 0, peer_input_node, input_index)
            graph.add_edge(dequant_node, 0, peer_input_node, input_index)
            # If peer_input_node is graph.output, rename insert_node name
            # and set dequant output name to graph.output.name
            if peer_input_node.type == 'graph_anchor':
                insert_node.get_output_anchor(0).set_name(
                    '{}_output0'.format(insert_node.name)
                )
                dequant_node.get_output_anchor(0).set_name(peer_input_node.name)

        graph.add_edge(insert_node, 0, dequant_node, 0)
        graph.add_edge(dequant_param, 0, dequant_node, 1)

        LOGGER.logd(
            f'Add dequant "{dequant_node.name}" to "{object_node.name}" success.',
            'InsertDequantPass',
        )

    def insert_layer(self, graph, object_node):
        """
        Function: Insert a node for dequant_param in the graph.
        Parameters:
            graph: graph structure
            layer_name: a string, name of layer for dequant_param
        Returns:
            dequant_node: a dequant node
            dequant_param: a node containing dequant_param
        """
        record = self.records.get(object_node.name)
        if is_per_group_output_dequant(record):
            return self.insert_per_group_dequant(graph, object_node, record)
        # concat dequant param to uint64
        deq_scale = self.records.get(object_node.name).get(
            'weight_scale'
        ) * self.records.get(object_node.name).get('data_scale')
        if (
            self.records.get(object_node.name).get('fakequant_precision_mode')
            == 'FORCE_FP16_QUANT'
        ):
            deq_scale = np.vectorize(cast_to_s19)(deq_scale).astype(np.float32)
        quant_param = fuse_dequant_param(
            deq_scale, self.records.get(object_node.name).get('weight_offset')
        )
        # add quant_param as initializer in graph
        if object_node.has_attr('op_data_type'):
            op_data_type = object_node.get_attr('op_data_type')
        else:
            op_data_type = 'float32'
        dtype = AttributeProtoHelper.ge_dtype_map.get(op_data_type, 0)
        initializer_proto = construct_dequant_param(quant_param, object_node.name)
        dequant_param = graph.add_node(initializer_proto)
        # add dequant ad node in graph
        node_proto = construct_dequant_node(
            inputs=[
                object_node.name + '.dequant.input0',
                object_node.name + '.dequant.param',
            ],
            outputs=[object_node.name + '.dequant.output0'],
            layer_name=object_node.name,
            dtype=dtype,
        )
        dequant_node = graph.add_node(node_proto)

        return dequant_node, dequant_param

    def insert_per_group_dequant(self, graph, object_node, record):
        """Insert AscendDequantV2 with a float32 per-group ``[S, N]`` scale.

        The record stores ``weight_scale`` as ``[N, S]``; the deploy operator
        expects ``deq_scale = (weight_scale * data_scale)`` transposed to
        ``[S, N]``. No UINT64 fused parameter is used.
        """
        weight_scale = np.asarray(record.get('weight_scale'), dtype=np.float32)
        raw_data_scale = record.get('data_scale')
        if raw_data_scale is None:
            raise ValueError(
                'Per-group output dequant for "{}" requires data_scale, but it '
                'is missing in the record.'.format(object_node.name)
            )
        data_scale = np.asarray(raw_data_scale, dtype=np.float32).reshape(-1)
        num_channels = weight_scale.shape[0]
        if data_scale.size == 1:
            # per-tensor activation scale (A8W8/A8W4 per-group convention)
            deq_scale = weight_scale * float(data_scale[0])
        elif data_scale.size == num_channels:
            # per-channel activation scale: broadcast along the group axis
            deq_scale = weight_scale * data_scale.reshape(num_channels, 1)
        else:
            raise ValueError(
                'Per-group output dequant for "{}": data_scale size {} must be 1 '
                '(per-tensor) or {} (per-channel).'.format(
                    object_node.name, data_scale.size, num_channels
                )
            )
        deq_scale = deq_scale.transpose(1, 0).astype(np.float32)
        if record.get('fakequant_precision_mode') == 'FORCE_FP16_QUANT':
            deq_scale = np.vectorize(cast_to_s19)(deq_scale).astype(np.float32)
        param_name = object_node.name + '.dequant.param'
        initializer_proto = construct_typed_initializer(
            param_name, deq_scale, 'FLOAT', list(deq_scale.shape)
        )
        dequant_param = graph.add_node(initializer_proto)

        dtype = _get_op_dtype(object_node)
        node_proto = construct_dequant_node(
            inputs=[
                object_node.name + '.dequant.input0',
                param_name,
            ],
            outputs=[object_node.name + '.dequant.output0'],
            layer_name=object_node.name,
            dtype=dtype,
            op_type='AscendDequantV2',
        )
        dequant_node = graph.add_node(node_proto)
        return dequant_node, dequant_param

    def insert_anti_quant(self, graph, object_node, record):
        """Insert AscendAntiQuantV2 before the per-group A16W4 weight input."""
        weight_index = QuantOpInfo.get_quant_index(object_node).get('weight_index')
        if weight_index is None:
            LOGGER.logw(
                'Skip AscendAntiQuantV2 for "{}": unknown weight_index.'.format(
                    object_node.name
                ),
                'InsertDequantPass',
            )
            return
        peer_output_anchor = object_node.get_input_anchor(
            weight_index
        ).get_peer_output_anchor()
        if peer_output_anchor is None:
            LOGGER.logw(
                'Skip AscendAntiQuantV2 for "{}": weight input is not a '
                'constant connection.'.format(object_node.name),
                'InsertDequantPass',
            )
            return
        # Insert the anti-quant on the actual weight tensor feeding MatMul/Gemm.
        # This also covers MatMul(data, Transpose(weights)) where the weight is
        # reached through a Transpose: the Transpose output is the [K, N] tensor
        # that the operator must dequantize.
        weight_producer = peer_output_anchor.node
        weight_out_idx = peer_output_anchor.index
        weight_tensor_name = peer_output_anchor.name
        weight_scale = np.asarray(record.get('weight_scale'), dtype=np.float32)
        weight_offset = np.asarray(record.get('weight_offset'), dtype=np.int32)
        scale = weight_scale.transpose(1, 0).astype(np.float32)
        offset = weight_offset.transpose(1, 0).astype(np.int32)

        scale_name = object_node.name + '.anti_quant.scale'
        offset_name = object_node.name + '.anti_quant.offset'
        scale_node = graph.add_node(
            construct_typed_initializer(scale_name, scale, 'FLOAT', list(scale.shape))
        )
        offset_node = graph.add_node(
            construct_typed_initializer(
                offset_name, offset, 'INT32', list(offset.shape)
            )
        )

        node_proto = construct_anti_quant_node(
            inputs=[weight_tensor_name, scale_name, offset_name],
            outputs=[object_node.name + '.anti_quant.output0'],
            layer_name=object_node.name,
            dtype=_get_op_dtype(object_node),
            group_size=int(record.get('group_size')),
        )
        anti_node = graph.add_node(node_proto)

        graph.remove_edge(weight_producer, weight_out_idx, object_node, weight_index)
        graph.add_edge(weight_producer, weight_out_idx, anti_node, 0)
        graph.add_edge(scale_node, 0, anti_node, 1)
        graph.add_edge(offset_node, 0, anti_node, 2)
        graph.add_edge(anti_node, 0, object_node, weight_index)
        LOGGER.logd(
            'Add AscendAntiQuantV2 "{}" before weight of "{}" success.'.format(
                anti_node.name, object_node.name
            ),
            'InsertDequantPass',
        )


def _get_op_dtype(object_node):
    if object_node.has_attr('op_data_type'):
        op_data_type = object_node.get_attr('op_data_type')
    else:
        op_data_type = 'float32'
    return AttributeProtoHelper.ge_dtype_map.get(op_data_type, 0)


def construct_typed_initializer(name, data, type_string, dims):
    """Construct a TensorProto initializer with the given data and shape."""
    initializer_proto = onnx_pb.TensorProto()
    initializer_proto.name = name
    tensor_helper = TensorProtoHelper(initializer_proto)
    tensor_helper.set_data(
        np.asarray(data).reshape(-1).tolist(), type_string, dims=dims
    )
    return initializer_proto


def construct_anti_quant_node(inputs, outputs, layer_name, dtype, group_size):
    """Construct an AscendAntiQuantV2 node (weight, scale, offset)."""
    node_proto = onnx_pb.NodeProto()
    node_proto.name = layer_name + '.anti_quant'
    node_proto.op_type = 'AscendAntiQuantV2'
    node_proto.input.extend(inputs)
    node_proto.output.extend(outputs)
    attr_helper = AttributeProtoHelper(node_proto)
    attr_helper.set_attr_value('dst_type', 'INT', dtype)
    attr_helper.set_attr_value('group_size', 'INT', group_size)
    return node_proto


def fuse_dequant_param(float32_deq_scale, int8_offset_w):
    """Fused dequant scale, offset_w and shift_bits to uint64 data"""
    uint32_deq_scale = np.frombuffer(float32_deq_scale, np.uint32)
    uint8_offset_w = np.frombuffer(int8_offset_w, np.uint8)

    # fuse parameter
    # |-----------------|47:40|--------------------------|31:0|
    #                  offset_w [8]                   deq_scale [32]
    scale_length = float32_deq_scale.size
    quant_param = np.zeros(scale_length, dtype=np.uint64)
    for index in range(scale_length):
        quant_param[index] = uint8_offset_w[index]
        quant_param[index] = (quant_param[index] << np.uint32(32)) + uint32_deq_scale[
            index
        ]
    return quant_param


def construct_dequant_param(
    dequant_param,  # pylint: disable=no-member
    layer_name,
):
    """Construct a initializer for dequant_param"""
    initializer_proto = onnx_pb.TensorProto()
    initializer_proto.name = layer_name + '.dequant.param'
    tensor_helper = TensorProtoHelper(initializer_proto)
    tensor_helper.set_data(dequant_param, 'UINT64', [len(dequant_param)])

    return initializer_proto


def construct_dequant_node(
    inputs,  # pylint: disable=no-member
    outputs,
    layer_name,
    dtype,
    op_type='AscendDequant',
):
    """
    Function: construct quant node in onnx
    Inputs:
        input: a list of inputs' name
        output: a list of outputs' name
        quantize_layer: a string, layer to be quantized
    Return: node_proto: AscendDequant's onnx_pb.NodeProto
    """
    node_proto = onnx_pb.NodeProto()

    node_proto.name = layer_name + '.dequant'
    node_proto.op_type = op_type

    node_proto.input.extend(inputs)  # pylint: disable=E1101
    node_proto.output.extend(outputs)  # pylint: disable=E1101
    attr_helper = AttributeProtoHelper(node_proto)
    attr_helper.set_attr_value('dtype', 'INT', dtype)
    return node_proto
