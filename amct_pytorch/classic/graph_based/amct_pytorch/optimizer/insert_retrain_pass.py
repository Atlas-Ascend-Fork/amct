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
from ...amct_pytorch.common.config.field import DEFAULT_NUM_BITS
from ...amct_pytorch.configuration.retrain_config import RetrainConfig as Configuration
from ...amct_pytorch.optimizer.base_fusion_pass import BaseFusionPass
from ...amct_pytorch.custom_op.comp_module.comp_module_conv1d import CompModuleConv1d
from ...amct_pytorch.custom_op.comp_module.comp_module_conv2d import CompModuleConv2d
from ...amct_pytorch.custom_op.comp_module.comp_module_conv3d import CompModuleConv3d
from ...amct_pytorch.custom_op.comp_module.comp_module_linear import CompModuleLinear
from ...amct_pytorch.custom_op.comp_module.comp_module_conv_transpose1d import (
    CompModuleConvTranspose1d,
)
from ...amct_pytorch.custom_op.comp_module.comp_module_conv_transpose2d import (
    CompModuleConvTranspose2d,
)
from ...amct_pytorch.custom_op.comp_module.comp_module_conv_transpose3d import (
    CompModuleConvTranspose3d,
)
from ...amct_pytorch.custom_op.comp_module.comp_module_rnn import CompModuleRNN
from ...amct_pytorch.utils.model_util import ModuleHelper
from ...amct_pytorch.utils.vars import FIXED_SHIFT_VALUE_TYPES
from ...amct_pytorch.utils.vars import RETRAIN_ONNX_TYPES
from ...amct_pytorch.utils.log import LOGGER
from ...amct_pytorch.custom_op.comp_module.comp_module_base import COMP_ALG_QUANT
from ...amct_pytorch.common.utils.onnx_node_util import AttributeProtoHelper
from ...amct_pytorch.common.shift_value.const import RNN_NODE_TYPES
from ...amct_pytorch.common.shift_value.const import default_shift_value
from ...amct_pytorch.utils.vars import FIXED_MIN, H_FIXED_MIN
from ...amct_pytorch.utils.vars import NUM_BITS, NUM_BITS_MAP
from ...amct_pytorch.utils.quant_node import QuantOpInfo
from ...amct_pytorch.common.utils.vars_util import INITIAL_H_INDEX

REPLACE_DICT = {
    'Conv1d': CompModuleConv1d,
    'Conv2d': CompModuleConv2d,
    'Conv3d': CompModuleConv3d,
    'Gemm': CompModuleLinear,
    'MatMul': CompModuleLinear,
    'ConvTranspose1d': CompModuleConvTranspose1d,
    'ConvTranspose2d': CompModuleConvTranspose2d,
    'ConvTranspose3d': CompModuleConvTranspose3d,
    'LSTM': CompModuleRNN,
    'GRU': CompModuleRNN,
}


class InsertRetrainPass(BaseFusionPass):
    """
    Function: Insert some module about retrain quantization.
    APIs: match_pattern, do_pass
    """

    def __init__(self, device='cpu'):
        """
        Function: init object
        Parameter: None
        Return: None
        """
        BaseFusionPass.__init__(self)
        self.conf = Configuration()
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
            # shift-value widening: under the enable_shift_value switch a
            # NON-retrain target-op layer still enters the pass to get
            # the shift-only (FP16_FP16) wrapper -- the PTQ 'auto' rule
            # (a target-op layer not in the quant config, or with
            # quant_enable=False -- the config entry is popped either
            # way, so get_layer_config returns None -- gets FP16_FP16
            # shift-only calibration, never None). The fp16fixed module
            # classes (Linear / Conv2d / ConvTranspose2d) are re-checked
            # in do_pass where the module is reachable; LSTM / GRU never
            # carry a fixed shift value.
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
        # Step1: find module and its parent
        object_node_name = object_node.name
        model_helper = ModuleHelper(model)
        # sv widening guard: a FUNCTIONAL op node (the attention QK^T /
        # score@V matmuls of a transformer, functional add ...) has no
        # backing torch module, so the name lookup below raises. Such
        # nodes never carry a fixed shift value anyway (the
        # FIXED_SHIFT_VALUE_TYPES gate below only wraps module-backed
        # Linear / Conv2d / ConvTranspose2d), so under the sv switch
        # they are skipped BEFORE the lookup instead of crashing; with
        # the switch off the widening never routes them here (the
        # retrain-enabled nodes always resolve, so the guard is inert).
        if (
            self.conf.get_layer_shift_regime(object_node_name) is not None
            and not self.conf.retrain_enable(object_node_name)
            and object_node_name not in model_helper.named_module_dict
        ):
            return
        object_module = model_helper.get_module(object_node_name)
        parent_module = model_helper.get_parent_module(object_node_name)

        # Step2: shift-only wrapper for the NON-retrain target op (the
        # PTQ 'auto' rule alignment): a target-op layer the user skipped
        # (skip_layers / quant_skip_types / no-config compress mode) is
        # not INT8-quantized, but the board still runs it through the
        # fp16fixed pipeline, so it gets the FP16_FP16 shift-only
        # simulation with the regime default sv (42). Never None.
        if not self.conf.retrain_enable(object_node_name):
            if self.conf.get_layer_shift_regime(object_node_name) is None:
                # match_pattern widening is keyed on the switch; keep a
                # defensive bail for direct do_pass calls
                return
            if type(object_module).__name__ not in FIXED_SHIFT_VALUE_TYPES:
                # the widening lets every ONNX-quant type through; only
                # the fp16fixed classes (Linear / Conv2d /
                # ConvTranspose2d) carry a fixed shift value -- Conv1d /
                # Conv3d / ConvT1d / ConvT3d / RNN keep the regular path
                return
            layer_regime = self.conf.get_layer_shift_regime(object_node_name)
            common_config = {
                'layers_name': [object_node_name],
                'node_type': object_node.type,
                'device': self.device,
                'batch_num': self.conf.retrain_config.get('batch_num'),
                'fakequant_precision_mode': self.conf.retrain_config.get(
                    'fakequant_precision_mode'
                ),
                'shift_value_regime': layer_regime,
                'fixed_shift_value': default_shift_value(layer_regime),
            }
            # a prune-replaced module never reaches here: the
            # FIXED_SHIFT_VALUE_TYPES gate above bounces CompModule*, and
            # the enable_shift_value + regular_prune combination is
            # rejected at the config layer (RetrainConfig.
            # get_layer_shift_regime) -- no prune-aware sv installation
            # branch exists
            # plain module: wrap it with the CompModule QAT wrapper; the
            # FP16_FP16 forward reads no act / weight quant config, the
            # minimal dicts keep the constructor contracts only
            object_node_type = get_node_onnx_type(object_node)
            if not REPLACE_DICT.get(object_node_type):
                return
            act_wts_qat_module = REPLACE_DICT.get(object_node_type)(
                object_module, dict(), dict(), common_config
            )
            setattr(parent_module, object_node_name.split('.')[-1], act_wts_qat_module)
            LOGGER.logd(
                "Insert the shift-only shift-value module to '{}' success!".format(
                    object_node.name
                ),
                'InsertRetrainPass',
            )
            return

        # Step3: construct a new module
        # activation quant config
        act_config = self._get_act_config(object_node)
        # weights quant config
        wts_config = self.conf.get_retrain_config(object_node_name)[
            'retrain_weight_config'
        ]
        if wts_config.get('channel_wise') is None:
            wts_config['channel_wise'] = False
        wts_config[NUM_BITS] = 4 if wts_config.get('dst_type') == 'INT4' else 8
        wts_config['s_rec_flag'] = False

        # common quant config
        shift_value_regime = self.conf.get_layer_shift_regime(object_node_name)
        if shift_value_regime is not None and (
            type(object_module).__name__ not in FIXED_SHIFT_VALUE_TYPES
        ):
            # the fixed-shift STE only wraps Linear / Conv2d /
            # ConvTranspose2d (the fp16fixed-supported module types, the
            # same gate as insert_shift_calibration_module_pass, which
            # also matches on the MODULE class name); other replaceable
            # types (Conv1d/3d, ConvT1d/3d, RNN...) keep the regular
            # full-quantization QAT and must NOT carry a regime
            shift_value_regime = None
        common_config = {
            'layers_name': [object_node_name],
            'node_type': object_node.type,
            'device': self.device,
            'batch_num': self.conf.retrain_config.get('batch_num'),
            'fakequant_precision_mode': self.conf.retrain_config.get(
                'fakequant_precision_mode'
            ),
            'shift_value_regime': shift_value_regime,
            'fixed_shift_value': (
                default_shift_value(shift_value_regime)
                if shift_value_regime is not None
                else None
            ),
        }

        if hasattr(object_module, 'comp_algs') and object_module.comp_algs:
            wts_config['n_out_of_m_type'] = object_module.wts_config['n_out_of_m_type']
            wts_config['prune_axis'] = object_module.wts_config['prune_axis']
            wts_config['update_freq'] = object_module.wts_config['update_freq']
            wts_config['prune_algo'] = object_module.wts_config['prune_algo']
            wts_config['layer_name'] = object_module.wts_config['layer_name']
            object_module.comp_algs.append(COMP_ALG_QUANT)
            object_module.act_config = act_config
            object_module.wts_config = wts_config
            object_module.common_config = common_config
            setattr(parent_module, object_node_name.split('.')[-1], object_module)
            LOGGER.logd(
                "The current module has already been replaced. Enable quant retraining "
                "for '{}'.".format(object_node.name),
                'InsertRetrainPass',
            )
            return

        object_node_type = get_node_onnx_type(object_node)
        if REPLACE_DICT.get(object_node_type):
            act_wts_qat_module = REPLACE_DICT.get(object_node_type)(
                object_module, act_config, wts_config, common_config
            )

            act_wts_qat_module.comp_algs.append(COMP_ALG_QUANT)
            setattr(parent_module, object_node_name.split('.')[-1], act_wts_qat_module)
            LOGGER.logd(
                "Insert ActivationQAT and WeightQAT module to '{}' success!".format(
                    object_node.name
                ),
                'InsertRetrainPass',
            )

    def _get_act_config(self, object_node):
        """
        Function: Get the config of activation.
        """
        act_config = self.conf.get_retrain_config(object_node.name)[
            'retrain_data_config'
        ]
        act_config['ifmr_init'] = False
        if act_config.get('clip_min') is None or act_config.get('clip_max') is None:
            act_config['ifmr_init'] = True
        pre_node = object_node.get_input_anchor(0).get_peer_output_anchor().node
        h_index = QuantOpInfo.get_quant_index(object_node).get(INITIAL_H_INDEX)
        h_pre_node = (
            object_node.get_input_anchor(h_index).get_peer_output_anchor().node
            if h_index is not None
            else None
        )
        act_config[H_FIXED_MIN] = act_config.get(FIXED_MIN)
        if act_config.get(FIXED_MIN) is None:
            if pre_node.type == 'Relu':
                act_config[FIXED_MIN] = True
            else:
                act_config[FIXED_MIN] = False
            if h_pre_node is not None and h_pre_node.type == 'Relu':
                act_config[H_FIXED_MIN] = True
            else:
                act_config[H_FIXED_MIN] = False
        act_config[NUM_BITS] = NUM_BITS_MAP.get(
            act_config.get('dst_type'), DEFAULT_NUM_BITS
        )

        return act_config


def get_node_onnx_type(node):
    node_type = node.type
    if node_type not in ['Conv', 'ConvTranspose']:
        return node_type

    kernel_shape = AttributeProtoHelper(node.proto).get_attr_value('kernel_shape')
    if len(kernel_shape) not in [1, 2, 3]:
        raise RuntimeError("not support node type '{}'".format(node_type))

    node_type += str(len(kernel_shape)) + 'd'
    return node_type
