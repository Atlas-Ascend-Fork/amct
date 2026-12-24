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

import torch

from amct_pytorch.algorithms.quant.base import QuantAlgorithmBase
from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY
from amct_pytorch.classic.quantize_op.utils import (
    calculate_int_channel_scale,
    calculate_scale_offset,
    get_weight_min_max_by_granularity,
)
from amct_pytorch.common.utils.activation_clip import apply_activation_clip


# Gradient algorithms reload through GenericLinearQuant.
@ALGO_REGISTRY.register(
    name="lwc",
    description="Learnable weight clipping",
    targets=("weight",),
    classic_algorithm="lwc",
    requires_activations=False,
    requires_training=True,
)
class LWC(QuantAlgorithmBase):
    def __init__(self, args, w_bits=None, context=None):
        super().__init__()
        self.args = args
        # ``None`` on the command-line path, which builds these before any layer
        # exists. The layerwise path supplies it so this algorithm can export
        # the weight it clipped instead of only the clip factors.
        self.context = context
        self.w_size = args.w_size
        self.quant_dtype = args.quant_dtype
        self.init_value = 4.0
        self._update_clip_dim()
        self.sigmoid = torch.nn.Sigmoid()
        self.clip_factor_max = torch.nn.Parameter(
            torch.ones((self.clip_dim, 1)) * self.init_value, requires_grad=True
        )
        self.clip_factor_min = torch.nn.Parameter(
            torch.ones((self.clip_dim, 1)) * self.init_value, requires_grad=True
        )

    def apply_clip(self, x):
        ori_shape = x.shape
        if self.quant_dtype == "mxfp":
            x = x.view(-1, 32)
        cur_min, cur_max = x.min(1, keepdim=True)[0], x.max(1, keepdim=True)[0]
        cur_max *= self.sigmoid(self.clip_factor_max.to(x.device))
        cur_min *= self.sigmoid(self.clip_factor_min.to(x.device))
        x = torch.clamp(x, min=cur_min, max=cur_max)
        return x.view(*ori_shape)

    def forward(self, x):
        return self.apply_clip(x)

    def export_deploy_params(self):
        """What a reload needs: the clipped weight and the factors derived from it."""
        weight = self._current_weight()
        if weight is None:
            return None
        clipped = self.apply_clip(weight)
        quant_config = self._quant_config()
        weights_cfg = quant_config['weights_cfg']
        quant_type = weights_cfg.get('quant_type')
        if (
            weights_cfg.get('strategy') == 'channel'
            and weights_cfg.get('symmetric') is True
            and quant_type in ('int4', 'int8')
        ):
            bits = 4 if quant_type == 'int4' else 8
            scale_w = calculate_int_channel_scale(clipped, bits).to(torch.float32)
            offset_w = None
        else:
            weight_min, weight_max = get_weight_min_max_by_granularity(
                clipped, quant_config
            )
            scale_w, offset_w = calculate_scale_offset(
                weight_max,
                weight_min,
                weights_cfg.get('symmetric'),
                quant_type,
            )
        tensors = {'weight': clipped.detach().cpu(), 'scale_w': scale_w}
        if offset_w is not None:
            tensors['offset_w'] = offset_w
        return tensors, {}

    def _current_weight(self):
        """The weight being clipped: the layer's own, when one is attached."""
        context = getattr(self, 'context', None)
        module = getattr(context, 'ori_module', None)
        return None if module is None else module.weight

    def _quant_config(self):
        context = getattr(self, 'context', None)
        config = getattr(context, 'quant_config', None)
        if config is None:
            raise RuntimeError(
                "lwc cannot export deploy parameters without a per-layer recipe; "
                'the artifact records the granularity and dtype it was solved '
                'with.'
            )
        return config

    def _update_clip_dim(self):
        if self.quant_dtype == "mxfp":
            self.clip_dim = self.w_size[0] * self.w_size[1] // 32
        else:
            self.clip_dim = self.w_size[0]


@ALGO_REGISTRY.register(
    name="lac",
    description="Learnable activation clipping",
    targets=("activation",),
    classic_algorithm="lac",
    requires_activations=True,
    requires_training=True,
)
class LAC(QuantAlgorithmBase):
    """Learnable activation clipping on the activation a Linear consumes."""

    def __init__(self, args, context=None):
        super().__init__()
        self.args = args
        self.context = context
        self.is_per_tensor = bool(getattr(args, "is_per_tensor", False))
        self.init_value = 4.0
        self.clip_factor_max = torch.nn.Parameter(
            torch.ones((1,)) * self.init_value, requires_grad=True
        )
        self.clip_factor_min = torch.nn.Parameter(
            torch.ones((1,)) * self.init_value, requires_grad=True
        )
        self.register_buffer("maxval", torch.zeros((1,), dtype=torch.float32))
        self.register_buffer("minval", torch.zeros((1,), dtype=torch.float32))
        self._clipped_max = None
        self._clipped_min = None

    def export_ptq_params(self):
        return {
            "clip_factor_min": self.clip_factor_min.detach().cpu(),
            "clip_factor_max": self.clip_factor_max.detach().cpu(),
            "maxval": self.maxval.detach().to("cpu", copy=True),
            "minval": self.minval.detach().to("cpu", copy=True),
        }

    def load_ptq_params(self, params):
        self.clip_factor_min.data.copy_(
            params["clip_factor_min"].to(
                device=self.clip_factor_min.device, dtype=self.clip_factor_min.dtype
            )
        )
        self.clip_factor_max.data.copy_(
            params["clip_factor_max"].to(
                device=self.clip_factor_max.device, dtype=self.clip_factor_max.dtype
            )
        )
        self.maxval.copy_(
            params["maxval"].to(device=self.maxval.device, dtype=self.maxval.dtype)
        )
        self.minval.copy_(
            params["minval"].to(device=self.minval.device, dtype=self.minval.dtype)
        )

    def _quant_config(self):
        return getattr(self.context, "quant_config", None) if self.context else None

    def _bounds(self, device, detach=True):
        factor_min = self.clip_factor_min.detach() if detach else self.clip_factor_min
        factor_max = self.clip_factor_max.detach() if detach else self.clip_factor_max
        return (
            factor_min.float().to(device),
            factor_max.float().to(device),
            self.maxval.detach().float().to(device),
            self.minval.detach().float().to(device),
        )

    def apply_clip(self, x, detach_factors=True):
        factor_min, factor_max, maxval, minval = self._bounds(
            x.device, detach=detach_factors
        )
        return apply_activation_clip(
            x,
            factor_min,
            factor_max,
            maxval,
            minval,
            is_per_tensor=self.is_per_tensor,
        )

    def forward(self, x):
        # Record pre-clip extrema; the clipped range is derived at export time
        # with the final learned factors.
        if x.numel() and self._needs_clipped_range():
            self._accumulate_clipped_range(x.detach())
        return self.apply_clip(x, detach_factors=False)

    def _input_strategy(self):
        """The activation granularity of the layer this clip belongs to."""
        inputs_cfg = (self._quant_config() or {}).get("inputs_cfg") or {}
        strategy = inputs_cfg.get("strategy")
        dynamic = inputs_cfg.get("dynamic")
        if strategy is None:
            strategy = getattr(self.args, "input_strategy", None)
        if dynamic is None:
            dynamic = getattr(self.args, "input_dynamic", None)
        return strategy, dynamic

    def _needs_clipped_range(self):
        strategy, dynamic = self._input_strategy()
        if strategy is None:
            return False
        # Dynamic per-token deploy computes its scale at inference; the
        # artifact stores no static ``scale_d`` for it.
        return not (strategy == "token" and dynamic is True)

    def _accumulate_clipped_range(self, activation):
        """Record the pre-clip activation extrema in the recipe's granularity."""
        strategy, _ = self._input_strategy()
        activation = activation.to(torch.float32)
        if strategy == "tensor":
            batch_max = activation.max().reshape(1)
            batch_min = activation.min().reshape(1)
        else:
            axes = list(range(activation.dim()))
            axes.pop(-2)
            batch_max = activation.amax(dim=tuple(axes), keepdim=True)
            batch_min = activation.amin(dim=tuple(axes), keepdim=True)
        if self._clipped_max is None or tuple(self._clipped_max.shape) != tuple(
            batch_max.shape
        ):
            self._clipped_max = batch_max
            self._clipped_min = batch_min
        else:
            self._clipped_max = torch.maximum(
                self._clipped_max.to(batch_max.device), batch_max
            )
            self._clipped_min = torch.minimum(
                self._clipped_min.to(batch_min.device), batch_min
            )

    @torch.no_grad()
    def calib_forward(self, x, *args, **kwargs):
        if getattr(self, "_observe_frozen", False):
            return x
        if x.numel():
            # Keep extrema float32 so bf16/fp16 inputs cannot change the buffer dtype.
            x_max = x.max().detach().float().cpu().reshape(1)
            x_min = x.min().detach().float().cpu().reshape(1)
            if x_max > self.maxval.cpu():
                self.maxval.data.copy_(x_max)
            if x_min < self.minval.cpu():
                self.minval.data.copy_(x_min)
        return x

    def _clip_state(self):
        return {
            "clip_factor_min": self.clip_factor_min.detach().float().cpu().reshape(1),
            "clip_factor_max": self.clip_factor_max.detach().float().cpu().reshape(1),
            "maxval": self.maxval.detach().float().cpu().reshape(1),
            "minval": self.minval.detach().float().cpu().reshape(1),
        }

    def _clipped_range(self):
        """The range the trained clip actually keeps, as float32 CPU tensors."""
        state = self._clip_state()
        if self.is_per_tensor or self._clipped_max is None:
            # Per-tensor clip, or per-token without a recorded range.
            data_max = state["maxval"] * torch.sigmoid(state["clip_factor_max"])
            data_min = state["minval"] * torch.sigmoid(state["clip_factor_min"])
            return data_max, data_min
        # Per-token: scale each row's own extrema by the final factors.
        raw_max = self._clipped_max.detach().to(torch.float32).cpu()
        raw_min = self._clipped_min.detach().to(torch.float32).cpu()
        data_max = torch.maximum(raw_max, torch.zeros_like(raw_max)) * torch.sigmoid(
            state["clip_factor_max"]
        )
        data_min = torch.minimum(raw_min, torch.zeros_like(raw_min)) * torch.sigmoid(
            state["clip_factor_min"]
        )
        return data_max, data_min

    def export_deploy_params(self):
        linear = getattr(self.context, "ori_module", None)
        quant_config = getattr(self.context, "quant_config", None)
        if linear is None or quant_config is None:
            return None
        from amct_pytorch.classic.quantize_op.utils import (
            calculate_scale_offset,
            get_weight_min_max_by_granularity,
        )

        weights_cfg = quant_config["weights_cfg"]
        weight = linear.weight
        tensors = self._clip_state()
        if (
            weights_cfg.get("quant_type") == "float4_e2m1"
            and (quant_config.get("inputs_cfg") or {}).get("quant_type")
            == "float8_e4m3fn"
        ):
            from amct_pytorch.classic.quantize_op.utils import (
                calculate_progressive_weights_scale_factor,
            )

            scale_w1, scale_w2 = calculate_progressive_weights_scale_factor(
                weight.data, group_size=weights_cfg.get("group_size")
            )
            tensors["scale_w1"] = scale_w1
            tensors["scale_w2"] = scale_w2
        else:
            weight_min, weight_max = get_weight_min_max_by_granularity(
                weight.data, quant_config
            )
            scale_w, offset_w = calculate_scale_offset(
                weight_max,
                weight_min,
                weights_cfg.get("symmetric"),
                weights_cfg.get("quant_type"),
            )
            tensors["scale_w"] = scale_w
            if offset_w is not None:
                tensors["offset_w"] = offset_w

        inputs_cfg = quant_config.get("inputs_cfg") or {}
        if inputs_cfg.get("enable_quant") is False or not inputs_cfg:
            return tensors, {}
        if inputs_cfg.get("strategy") == "token" and inputs_cfg.get("dynamic") is True:
            # Dynamic per-token deployment computes its scale at inference;
            # the reload declares no static scale for this path.
            return tensors, {}
        data_max, data_min = self._clipped_range()
        scale_d, offset_d = calculate_scale_offset(
            data_max,
            data_min,
            inputs_cfg.get("symmetric"),
            inputs_cfg.get("quant_type"),
        )
        tensors["scale_d"] = scale_d
        if offset_d is not None:
            tensors["offset_d"] = offset_d
        return tensors, {}
