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

from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass

from ...amct_pytorch.utils.log import LOGGER
from ...amct_pytorch.utils.onnx_initializer_util import TensorProtoHelper
from ...amct_pytorch.utils.quant_node import QuantOpInfo
from ...amct_pytorch.utils.weight_quant_api import get_deconv_group
from ...amct_pytorch.utils.weight_quant_api import adjust_deconv_weight_shape
from ...amct_pytorch.common.utils.vars_util import RNN_LAYER_TYPE
from ...amct_pytorch.common.utils.onnx_node_util import AttributeProtoHelper
from ...amct_pytorch.custom_op.arq.per_group_quant import (
    per_group_dequantize_axis,
)

WTS_FAKEQUANT_NUM_BITS = (4, 6, 7, 8)


class WeightFakequantPass(BaseFusionPass):
    """
    Function: Fakequant weight from int8 to int9
    APIs: match_pattern, do_pass
    """

    def __init__(self, records):
        """
        Function: init object
        Parameter:
            records: dict including quant factors such as scale_w
            num_bits: int number indicating the bit to be quanted such as 8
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
        if node.type == 'AveragePool':
            return False

        if node.name not in self.records:
            return False

        # Determine the quantization type based on the value of dst_type and obtain the corresponding num_bits
        if self.records.get(node.name).get('dst_type') == 'UNSET':
            num_bits = QuantOpInfo.get_dst_num_bits(self.records, node.name, 'wts')
        else:
            num_bits = QuantOpInfo.get_dst_num_bits(self.records, node.name)
        if num_bits not in WTS_FAKEQUANT_NUM_BITS:
            return False
        return True

    def do_pass(self, graph, object_node, model=None):
        """
        Function: Do actual quantization and node's weight is changed to int9.
        Parameters:
            graph: graph structure
            object_node: node to process
            model: torch.nn.Module, the model to be modified. if it's
                None, the graph will be modified.
        Return: None
        """
        if object_node.type in RNN_LAYER_TYPE:
            self.dequant_weight(object_node)
            self.dequant_weight(object_node, True)
            return
        record = self.records.get(object_node.name)
        if record.get('quantization_strategy') == 'PER_GROUP':
            self.dequant_per_group_weight(graph, object_node, record)
            return
        weight_param = QuantOpInfo.get_weight_node(object_node)
        weight_helper = TensorProtoHelper(weight_param.proto, weight_param.model_path)
        # get data
        quant_weight = weight_helper.get_data()
        if object_node.type == 'ConvTranspose' and get_deconv_group(object_node) > 1:
            group = get_deconv_group(object_node)
            quant_weight = adjust_deconv_weight_shape(group, quant_weight)
            trans_axes = (1, 0, 2, 3, 4)[: len(quant_weight.shape)]
            quant_weight = np.transpose(quant_weight, trans_axes)
        weight_helper.clear_data()

        weight_offset = self.records.get(object_node.name).get('weight_offset')
        fp_weight = quant_weight.astype(np.float32)
        if not np.all(weight_offset == 0):
            weight_offset = weight_offset.astype(np.float32)
            if (
                object_node.type == 'MatMul'
                and object_node.has_attr('with_weights_trans')
                and object_node.get_attr('with_weights_trans')
            ):
                weight_offset = weight_offset.reshape([-1, 1])
            fp_weight = fp_weight - weight_offset

        if object_node.type == 'ConvTranspose' and get_deconv_group(object_node) > 1:
            group = get_deconv_group(object_node)
            trans_axes = (1, 0, 2, 3, 4)[: len(fp_weight.shape)]
            fp_weight = np.transpose(fp_weight, trans_axes)
            fp_weight = adjust_deconv_weight_shape(group, fp_weight)

        fp_weight = fp_weight.reshape([-1])

        weight_helper.set_data(fp_weight, 'FLOAT')

        LOGGER.logd(
            "Fakequant (dequant) weight to float for layer '{}' success!".format(
                object_node.name
            ),
            'WeightFakequantPass',
        )

    @staticmethod
    def _per_group_reduce_axis(object_node):
        if object_node.type == 'Gemm':
            helper = AttributeProtoHelper(object_node.proto)
            trans_b = (
                1
                if (helper.has_attr('transB') and helper.get_attr_value('transB') == 1)
                else 0
            )
            return 1 if trans_b == 1 else 0
        if object_node.type == 'MatMul':
            with_trans = object_node.has_attr(
                'with_weights_trans'
            ) and object_node.get_attr('with_weights_trans')
            return 1 if with_trans else 0
        return 1

    def dequant_per_group_weight(self, graph, object_node, record):
        """Dequantize a per-group weight to float in the fakequant graph.

        Both A8W8/A8W4 and A16W4 write back ``(q - offset) * scale`` as a float
        initializer. For A16W4 the deploy-only ``AscendAntiQuantV2`` node that
        used to dequantize the weight at runtime is bypassed here, so the
        fakequant model contains only standard ONNX ops and can be evaluated on
        a plain ONNX Runtime (no custom op).
        """
        anti_node = None
        weight_param = QuantOpInfo.get_weight_node(object_node)
        if weight_param is not None and weight_param.type == 'AscendAntiQuantV2':
            # A16W4: the weight initializer feeds AscendAntiQuantV2; read the
            # original (quantized) initializer from its input 0.
            anti_node = weight_param
            weight_param, _ = weight_param.get_producer(0)
        if weight_param is not None and weight_param.type == 'Transpose':
            # weight reached through a Transpose (MatMul(data, Transpose(w))):
            # follow to the underlying [N, K] initializer and mark the node so
            # _per_group_reduce_axis groups along axis 1 (K) instead of axis 0.
            object_node.set_attr('with_weights_trans', True)
            weight_param, _ = weight_param.get_producer(0)
        if weight_param is None or weight_param.type not in ('initializer', 'Constant'):
            LOGGER.logw(
                'Skip per-group fakequant for "{}": weight is not a constant '
                'initializer.'.format(object_node.name),
                'WeightFakequantPass',
            )
            return
        weight_tensor = QuantOpInfo.get_node_tensor(weight_param)
        weight_helper = TensorProtoHelper(weight_tensor, weight_param.model_path)
        quant_weight = weight_helper.get_data()
        dims = list(getattr(weight_tensor, 'dims', [])) or list(quant_weight.shape)
        dequantized = per_group_dequantize_axis(
            quant_weight,
            record.get('weight_scale'),
            record.get('weight_offset'),
            int(record.get('group_size')),
            self._per_group_reduce_axis(object_node),
        )
        weight_helper.clear_data()
        weight_helper.set_data(dequantized.reshape([-1]), 'FLOAT', dims=dims)
        if anti_node is not None:
            self._bypass_anti_quant(graph, object_node, anti_node)
        LOGGER.logd(
            "Fakequant (per-group dequant) weight for layer '{}' success!".format(
                object_node.name
            ),
            'WeightFakequantPass',
        )

    @staticmethod
    def _bypass_anti_quant(graph, object_node, anti_node):
        """Rewire the weight input from AscendAntiQuantV2 to its float init.

        After ``dequant_per_group_weight`` rewrites the (quantized) initializer
        to dequantized float, the AscendAntiQuantV2 node must be removed so the
        fakequant graph has no custom op and matches the float weight directly.
        """
        weight_index = QuantOpInfo.get_quant_index(object_node).get('weight_index')
        if weight_index is None:
            return
        init_node, init_idx = anti_node.get_producer(0)
        if init_node is None:
            return
        graph.remove_edge(anti_node, 0, object_node, weight_index)
        graph.add_edge(init_node, init_idx, object_node, weight_index)
        # Remove the anti-quant's scale(1)/offset(2) producers so they are not
        # dumped as unused initializers in the fakequant model. Only remove a
        # producer when it has no other consumer (mirrors replace_dequant_pass).
        for param_index in (1, 2):
            if param_index >= len(anti_node.input_anchors):
                continue
            peer = anti_node.get_input_anchor(param_index).get_peer_output_anchor()
            if peer is None:
                continue
            param_node = peer.node
            graph.remove_edge(param_node, peer.index, anti_node, param_index)
            if not peer.get_peer_input_anchor():
                graph.remove_node(param_node)
        graph.remove_node(anti_node)

    def dequant_weight(self, object_node, is_recurrence_weight=False):
        """
        Function: dequant weight of rnn node to convert it to float32
        Parameters:
            object_node: node to process
        Return: None
        """
        if not is_recurrence_weight:
            weight_node = QuantOpInfo.get_weight_node(object_node)
            scale = self.records.get(object_node.name).get('weight_scale')
            offset = self.records.get(object_node.name).get('weight_offset')
        else:
            weight_node = QuantOpInfo.get_recurrence_weight_node(object_node)
            scale = self.records.get(object_node.name).get('recurrence_weight_scale')
            offset = self.records.get(object_node.name).get('recurrence_weight_offset')
        weight_tensor = QuantOpInfo.get_node_tensor(weight_node)
        weight_helper = TensorProtoHelper(
            weight_tensor, model_path=weight_node.model_path
        )
        weight = weight_helper.get_data().astype(np.float32)
        weight_helper.clear_data()

        if weight.shape[1] != scale.size or len(scale.shape) != 3:
            scale = np.repeat(scale, weight.shape[1] // scale.size)
            scale = scale.reshape(1, scale.size, 1)
            offset = np.repeat(offset, weight.shape[1] // offset.size)
            offset = offset.reshape(1, offset.size, 1)

        # Dequant w to fp32 to introduce quant error
        weight = (weight - offset) * scale.astype(np.float32)
        weight_helper.set_data(weight.reshape(-1), 'FLOAT')
