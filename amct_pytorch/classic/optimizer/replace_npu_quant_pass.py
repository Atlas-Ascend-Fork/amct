# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

from amct_pytorch.classic.optimizer.base_module_fusion_pass import BaseModuleFusionPass
from amct_pytorch.classic.optimizer.external_reparam import reparameterize_ln
from amct_pytorch.common.utils.log import LOGGER
from amct_pytorch.common.utils.model_util import ModuleHelper
from amct_pytorch.classic.deploy_op import NpuQuantizationLinear
from amct_pytorch.classic.deploy_op import NpuWeightQuantizedLinear
from amct_pytorch.classic.deploy_op import NpuQuantizationConv2d
from amct_pytorch.algorithms import AlgorithmRegistry


def _apply_external_reparam(model, object_name, host_name, trans):
    """Execute one declared external reparam: find the host module by
    walking up from object_name, then merge.

    host_name is the attribute of the layer that owns object_module,
    e.g. 'input_layernorm' for attention ln_trans, 'post_attention_layernorm'
    for MLP up_gate_trans."""
    # object_name like 'model.layers.0.self_attn' -> layer path is the parent
    parent_path = object_name.rsplit('.', 1)[0]
    layer = model
    for part in parent_path.split('.'):
        layer = getattr(layer, part)
    host = getattr(layer, host_name, None)
    if host is None or not hasattr(host, 'weight'):
        raise RuntimeError(
            f'external reparam host {parent_path}.{host_name} not found '
            f'for {object_name}'
        )
    reparameterize_ln(host, trans)


class ReplaceNpuQuantModulePass(BaseModuleFusionPass):
    """
    Function: Replace npu quant module in graph.
    APIs: match_pattern, do_pass
    """

    def __init__(self):
        """
        Function: init object
        Parameter: None
        Return: None
        """
        super().__init__()

    @staticmethod
    def _resolve_deploy_ops(module_type):
        """查找并归一化部署算子，缺失时给出注册提示。"""
        deploy_ops = AlgorithmRegistry.quant_to_deploy.get(module_type)
        if deploy_ops is None:
            deploy_ops = AlgorithmRegistry.quant_to_deploy.get(module_type.__name__)
        if isinstance(deploy_ops, list):
            deploy_ops = [op for op in deploy_ops if op is not None]
        elif deploy_ops is not None:
            deploy_ops = [deploy_ops]
        if not deploy_ops:
            raise RuntimeError(
                f"The deploy_op for {module_type.__name__} is None! "
                "pls invoke algorithm_register to register deploy_op!"
            )
        return deploy_ops

    @staticmethod
    def match_pattern(module, name):
        """
        Function:Match layers to replace to npu quantization op
        Parameters:
            module: module to be matched
            name: module's name
        Return: True: matched
                False: mismatch
        """
        module_type = type(module)
        if (
            module_type in AlgorithmRegistry.quant_to_deploy.keys()
            or module_type.__name__ in AlgorithmRegistry.quant_to_deploy.keys()
        ):
            return True

        return False

    def do_pass(self, model, object_module, object_name):
        """
        Function: Replace npu quantization op
        Parameters: model: torch.nn.Module, the model to be modified.
                    object_module: module to process
                    object_name: name of object_module
        Return: None
        """
        module_type = type(object_module)
        deploy_ops = self._resolve_deploy_ops(module_type)

        if isinstance(object_module, deploy_ops[0]):
            LOGGER.logd(f'{module_type.__name__} does not need to invoke convert')
            return

        # external side effects first: a calibration module may
        # declare out-of-module modifications (e.g. flatquant's diag scale
        # merges into the preceding Norm weight); the Pass executes them.
        declared = getattr(object_module, 'get_external_reparam', None)
        if callable(declared):
            for host_name, trans in declared():
                _apply_external_reparam(model, object_name, host_name, trans)

        npu_module = self._get_deploy_module(object_module, module_type)

        ModuleHelper.replace_module_by_name(model, object_name, npu_module)
        LOGGER.logd(
            "Replace npu module to '{}' success!".format(object_name),
            'ReplaceNpuQuantPass',
        )

    def _get_deploy_module(self, object_module, module_type):
        """
        Function: Get deploy module based on object type
        Parameters: object_module: module to process
                    module_type: type of object_module
        Return: deploy module
        """
        deploy_ops = self._resolve_deploy_ops(module_type)
        for deploy_op in deploy_ops:
            if self._should_use_deploy_op(object_module, deploy_op):
                return deploy_op(object_module)
        return deploy_ops[0](object_module)

    def _should_use_deploy_op(self, object_module, deploy_op):
        """
        Function: Check if should use specific deploy op based on object module attributes
        Parameters: object_module: module to process
                    deploy_op: deploy op function
        Return: bool
        """
        if (
            hasattr(object_module, 'ori_module_type')
            and object_module.ori_module_type == 'Conv2d'
        ):
            return deploy_op in [NpuQuantizationConv2d]
        elif hasattr(object_module, 'dynamic') and object_module.dynamic is True:
            return deploy_op == NpuQuantizationLinear
        elif hasattr(object_module, 'scale_d') and object_module.scale_d is not None:
            return deploy_op == NpuQuantizationLinear
        elif getattr(object_module, 'lac_is_per_tensor', None) is not None:
            # Trained LAC clip state requires the deploy linear with clip.
            return deploy_op == NpuQuantizationLinear
        elif not hasattr(object_module, 'scale_d') or object_module.scale_d is None:
            return deploy_op == NpuWeightQuantizedLinear
        return False
