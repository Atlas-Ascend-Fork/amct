# coding=utf-8
# Adapted from
# https://github.com/ruikangliu/FlatQuant/blob/main/flatquant/flat_linear.py
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Copyright (c) 2024 ruikangliu. Licensed under MIT.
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

import weakref

import torch.nn as nn
import torch.nn.functional as F


from amct_pytorch.common.utils.log import LOGGER
from amct_pytorch.quantization.modules.quant_base import WeightQuantizer


def _transform_ref(transform):
    if transform is None:
        return None
    try:
        return weakref.ref(transform)
    except TypeError:
        LOGGER.logd(
            "Transform %s cannot be weakly referenced. QuantLinear will rebuild the weight on each call."
            % type(transform).__name__
        )
        return None


class _Identity(nn.Identity):
    """Identity placeholder that ignores extra positional and keyword arguments."""

    def forward(self, x, *args, **kwargs):
        return x


class QuantLinear(nn.Module):
    def __init__(
        self,
        args,
        linear: nn.Linear,
        w_bits: int = None,
        name: str = None,
        *,
        a_bits: int,
        structure=None,
        activation=None,
    ):
        super(QuantLinear, self).__init__()
        self.args = args
        self.name = name
        self.linear = linear
        self.args.w_size = self.linear.weight.data.shape
        self.w_bits = w_bits if w_bits is not None else args.w_bits
        self.a_bits = a_bits
        self.weight_quantizer = WeightQuantizer(self.args, w_bits=self.w_bits)
        self.eval_mode = False
        self.cached_eval_weight = None
        self._cached_transform_key = None
        self._cached_transform_ref = None
        # Non-owning algorithm modules for forward/export; a plain dict keeps them out of state_dict.
        self.algo_refs = {
            "structure": structure if structure is not None else _Identity(),
            "activation": activation if activation is not None else nn.Identity(),
        }

    def __getstate__(self):
        state = super().__getstate__()
        # Weak references are process-local and cannot be pickled.
        state["_cached_transform_ref"] = None
        return state

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        # Quantized weights are derived from the parameters' device and dtype.
        self.cached_eval_weight = None
        self._cached_transform_key = None
        self._cached_transform_ref = None
        return result

    def _load_from_state_dict(self, *args, **kwargs):
        # Derived weights must be rebuilt after checkpoint parameters are loaded.
        self.cached_eval_weight = None
        self._cached_transform_key = None
        self._cached_transform_ref = None
        return super()._load_from_state_dict(*args, **kwargs)

    def forward(self, hidden_states):
        structure = self.algo_refs["structure"]
        activation = self.algo_refs["activation"]
        hidden_states = activation(structure(hidden_states))
        if self.eval_mode:
            transform_key = id(structure)
            # Python may reuse an id once a temporary transform is released.
            cached_ref = getattr(self, "_cached_transform_ref", None)
            same_transform = cached_ref is not None and cached_ref() is structure
            if (
                self.cached_eval_weight is None
                or self._cached_transform_key != transform_key
                or not same_transform
            ):
                weight = structure(self.linear.weight, inv_t=True, name=self.name)
                self.cached_eval_weight = self.weight_quantizer(weight).detach()
                self._cached_transform_key = transform_key
                self._cached_transform_ref = _transform_ref(structure)
            weight = self.cached_eval_weight
        else:
            weight = structure(self.linear.weight, inv_t=True, name=self.name)
            self.weight_quantizer.observe_input(hidden_states, weight)
            weight = self.weight_quantizer(weight)
        bias = self.linear.bias
        output = F.linear(hidden_states, weight, bias)
        return output

    def export_deploy(self):
        structure = self.algo_refs["structure"]
        weight = structure(self.linear.weight, inv_t=True, name=self.name)
        payload = self.weight_quantizer.export_deploy(weight)
        if not isinstance(structure, nn.Identity):
            payload.update(structure.export_deploy_params())
        activation = self.algo_refs["activation"]
        if not isinstance(activation, nn.Identity):
            payload.update(activation.export_deploy_params())
        return payload

    def deploy_a_bits(self):
        return int(self.a_bits)

    def algo_names(self):
        names = []
        structure = self.algo_refs["structure"]
        if self.w_bits != 16 and not isinstance(structure, nn.Identity):
            name = getattr(structure, "algo_name", None)
            if name:
                names.append(name)
        activation = self.algo_refs["activation"]
        if not isinstance(activation, nn.Identity):
            names.extend(activation.algo_names)
        return tuple(names)
