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
import torch  # pylint: disable=E0401

from ...amct_pytorch.common.utils.vars_util import RNN_LAYER_TYPE
from ...amct_pytorch.configuration.retrain_config import RetrainConfig as Configuration
from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass
from ...amct_pytorch.common.shift_value.const import RNN_NODE_TYPES
from ...amct_pytorch.custom_op.comp_module.comp_module_base import COMP_ALG_QUANT
from ...amct_pytorch.custom_op.retrain_quant import RetrainQuant
from ...amct_pytorch.custom_op.rnn_retrain_quant import RNNRetrainQuant
from ...amct_pytorch.utils.model_util import ModuleHelper
from ...amct_pytorch.utils.vars import RETRAIN_ONNX_TYPES
from ...amct_pytorch.utils.log import LOGGER


class InsertRetrainQuantPass(BaseFusionPass):
    """
    Function: Insert some module about retrain quantization.
    APIs: match_pattern, do_pass
    """

    def __init__(self, torch_recorder, device='cpu'):
        """
        Function: init object
        Parameter: None
        Return: None
        """
        BaseFusionPass.__init__(self)
        self.conf = Configuration()
        self.record_module = torch_recorder
        self.device = device

    def match_pattern(self, node):
        """
        Function: Match the node to be retrain quantized in graph
        Parameters: node: node in graph to be matched
        Return: True: matched
                False: mismatch
        """
        if node.type not in RETRAIN_ONNX_TYPES:
            return False
        if not self.conf.retrain_enable(node.name):
            # shift-value widening (mirrors InsertRetrainPass): under the
            # enable_shift_value switch the NON-retrain fp16fixed target
            # ops get the shift-only (FP16_FP16) CompModule wrapper and
            # need the RetrainQuant record carrier to flush their
            # fixed_shift_value; the module-class gate lives in
            # InsertRetrainPass.do_pass -- a plain module that survived
            # it is bailed below in do_pass.
            if self.conf.get_layer_shift_regime(node.name) is None:
                return False
            if node.type in RNN_NODE_TYPES:
                return False
            return True

        return True

    def do_pass(self, graph, object_node, model=None):
        """
        Function: Insert some module about retrain quantization.
        Parameters: graph: graph structure
                    object_node: node to process
                    model: torch.nn.Module, the model to be modified. if it's
                        None, the graph will be modified.
        Return: None
        """
        model_helper = ModuleHelper(model)
        object_node_name = object_node.name
        # sv widening guard (mirrors InsertRetrainPass): a FUNCTIONAL op
        # node (attention QK^T / score@V matmul, functional add ...) has
        # no backing torch module and the name lookup below raises. It
        # has no RetrainQuant record to flush (no module, no common_config)
        # and the widening only routes it here under the sv switch; skip
        # before the lookup instead of crashing.
        if (
            self.conf.get_layer_shift_regime(object_node_name) is not None
            and not self.conf.retrain_enable(object_node_name)
            and object_node_name not in model_helper.named_module_dict
        ):
            return
        object_module = model_helper.get_module(object_node_name)
        parent_module = model_helper.get_parent_module(object_node_name)

        common_config = getattr(object_module, 'common_config', None)
        if not isinstance(common_config, dict):
            # not a CompModule at all (a plain module the sv widening
            # let through match_pattern): no record carrier duties
            return
        comp_algs = getattr(object_module, 'comp_algs', None) or []
        if (
            common_config.get('shift_value_regime') is None
            and COMP_ALG_QUANT not in comp_algs
        ):
            # a module carrying neither the sv regime nor the quant
            # algorithm -- e.g. a prune-only CompModule (common_config
            # exists, comp_algs carries only prune): RetrainQuant would
            # write a bogus record entry for it. The sv-wrapped modules
            # carry the regime; the regular retrain-quant modules carry
            # the quant algorithm; everything else bails.
            return

        is_next_node_bn = False
        bn_module = None
        bn_module_name = None
        if len(object_node.output_anchors) == 1:
            output_anchor = object_node.get_output_anchor(0)
            if len(output_anchor.get_peer_input_anchor()) == 1:
                next_node = output_anchor.get_peer_input_anchor()[0].node
                if (
                    next_node.type == "BatchNormalization"
                    and object_node.type == "Conv"
                ):
                    is_next_node_bn = True
                    bn_module_name = next_node.name
                    bn_module = model_helper.get_module(bn_module_name)
        if object_node.type in RNN_LAYER_TYPE:
            new_module = RNNRetrainQuant(object_module, self.record_module)
        else:
            new_module = RetrainQuant(
                object_module, self.record_module, bn_module, bn_module_name
            )
        setattr(parent_module, object_node_name.split('.')[-1], new_module)
        if is_next_node_bn:
            bn_parent_module = model_helper.get_parent_module(next_node.name)
            setattr(
                bn_parent_module, next_node.name.split(".")[-1], torch.nn.Identity()
            )

        LOGGER.logd(
            "Insert RetrainQuant module to '{}' success!".format(object_node.name),
            "InsertRetrainQuantPass",
        )
