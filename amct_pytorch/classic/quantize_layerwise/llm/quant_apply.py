# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

from inspect import Parameter, signature

from amct_pytorch.classic.quantize_layerwise.llm.helpers import shared_expert_args
from amct_pytorch.common.models.llm.common.quant_apply import apply_quant_to_attn

__all__ = ['apply_quant_to_attn', 'apply_quant_to_moe_mlp']


def _build_quant_wrapper(cls, args, module, group):
    """Instantiate ``cls`` with ``group`` when its signature accepts it."""
    parameters = signature(cls.__init__).parameters
    accepts_group = 'group' in parameters or any(
        parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if accepts_group:
        return cls(args, module, group=group)
    return cls(args, module)


def apply_quant_to_moe_mlp(args, model, cls=None):
    """Apply MLP wrappers while preserving layerwise shared-expert recipes."""
    for name, module in model.named_children():
        if name == "mlp" and not hasattr(module, "experts"):
            setattr(model, name, _build_quant_wrapper(cls, args, module, "mlp"))
            break

        if name == "experts":
            for index, expert in enumerate(module):
                if expert is not None:
                    module[index] = _build_quant_wrapper(
                        cls, args, expert, "moe.routed"
                    )

        if name == "shared_experts":
            setattr(
                model,
                name,
                _build_quant_wrapper(
                    cls, shared_expert_args(args), module, "moe.shared"
                ),
            )

        if len(list(module.children())) > 0:
            apply_quant_to_moe_mlp(args, module, cls=cls)
    return model
