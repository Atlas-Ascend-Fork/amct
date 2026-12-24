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

import torch
import torch.nn.functional as F

from amct_pytorch.classic.quantize_op.quant_result_mixin import QuantResultSupportMixin
from amct_pytorch.classic.quantize_op.utils import (
    apply_progressive_quant_dequant,
    calculate_progressive_weights_scale_factor,
    calculate_scale_offset,
    get_weight_min_max_by_granularity,
)
from amct_pytorch.common.utils.activation_clip import apply_activation_clip
from amct_pytorch.common.utils.data_utils import check_linear_input_dim
from amct_pytorch.common.utils.log import LOGGER
from amct_pytorch.common.utils.quant_util import (
    apply_smooth_weight,
    quant_dequant_tensor,
    quant_dequant_weight,
)
from amct_pytorch.common.utils.vars import (
    FLOAT4_E2M1,
    FLOAT8_E4M3FN,
    INT32_MAX,
    INT32_MIN,
    INT8,
)
from amct_pytorch.quantization.dtypes.int_impl import dynamic_per_token_quant
from amct_pytorch.quantize_op.base_quant_module import BaseQuantizeModule

LOG_TAG = 'GenericLinearQuant'

_INT_ACT_BITS = {'int4': 4, 'int8': 8}
_WEIGHT_TRANSFORM_ALGORITHMS = ('lwc', 'autoround')


class GenericLinearQuant(QuantResultSupportMixin, BaseQuantizeModule):
    """Read back one gradient Linear unit: final weight, scales and clip state.

    APIs: forward, fake_quant_forward, export_quant_params, load_quant_params.
    """

    # Union of deploy params; the required subset comes from the recipe.
    _quant_param_keys = (
        'weight',
        'scale',
        'scale_w',
        'offset_w',
        'scale_d',
        'offset_d',
        'scale_w1',
        'scale_w2',
        'clip_factor_min',
        'clip_factor_max',
        'maxval',
        'minval',
    )
    supports_quant_result = True

    def __init__(self, ori_module, layer_name, quant_config):
        super().__init__(ori_module, layer_name, quant_config)
        self.ori_module_type = type(ori_module).__name__
        self.ori_module = ori_module
        self.weight = ori_module.weight
        self.bias = ori_module.bias
        self.layer_name = layer_name
        self.quant_config = quant_config

        weights_cfg = quant_config.get('weights_cfg') or {}
        inputs_cfg = quant_config.get('inputs_cfg') or {}
        self.wts_type = weights_cfg.get('quant_type')
        self.wts_symmetric = weights_cfg.get('symmetric')
        self.weight_granularity = weights_cfg.get('strategy')
        self.group_size = weights_cfg.get('group_size', None)
        self.batch_num = quant_config.get('batch_num')
        self.algorithm = list(quant_config.get('algorithm') or {})
        algorithms = set(self.algorithm)
        self.has_let = 'let' in algorithms
        self.scale_weight_preapplied = bool(
            self.has_let
            and any(name in algorithms for name in _WEIGHT_TRANSFORM_ALGORITHMS)
        )

        self.weight_compress_only = True
        self.act_type = None
        self.act_symmetric = None
        self.act_granularity = None
        self.dynamic = None
        enable_quant = inputs_cfg.get('enable_quant')
        if enable_quant is None or enable_quant:
            self.weight_compress_only = False
            self.act_type = inputs_cfg.get('quant_type')
            self.act_symmetric = inputs_cfg.get('symmetric')
            self.act_granularity = inputs_cfg.get('strategy')
            self.dynamic = inputs_cfg.get('dynamic')
        # Clip state only exists when activation quantization is enabled.
        self.has_lac = 'lac' in algorithms and not self.weight_compress_only

        device = self.weight.device
        self.scale_w1 = None
        self.scale_w2 = None
        self._progressive = (
            self.act_type == FLOAT8_E4M3FN and self.wts_type == FLOAT4_E2M1
        )
        if self._progressive:
            self.scale_w1, self.scale_w2 = calculate_progressive_weights_scale_factor(
                self.weight.data, group_size=self.group_size
            )
        else:
            self.scale_w, self.offset_w = self._calculate_scale_offset(self.weight.data)
        if self.has_let:
            self.scale = torch.ones(
                (1, self.weight.shape[1]),
                dtype=self.weight.dtype,
                device=device,
            )
        if self.has_lac:
            lac_cfg = (quant_config.get('algorithm') or {}).get('lac') or {}
            self.lac_is_per_tensor = bool(lac_cfg.get('is_per_tensor', False))
            self.clip_factor_min = torch.full(
                (1,), 4.0, dtype=torch.float32, device=device
            )
            self.clip_factor_max = torch.full(
                (1,), 4.0, dtype=torch.float32, device=device
            )
            self.maxval = torch.zeros((1,), dtype=torch.float32, device=device)
            self.minval = torch.zeros((1,), dtype=torch.float32, device=device)
        else:
            self.lac_is_per_tensor = None
            self.clip_factor_min = None
            self.clip_factor_max = None
            self.maxval = None
            self.minval = None
        if not self.weight_compress_only and self.act_granularity == 'tensor':
            self.scale_d = torch.zeros((1,), dtype=torch.float32, device=device)
            if self.act_symmetric is False:
                self.offset_d = torch.zeros((1,), dtype=torch.int32, device=device)

        self.fake_quant_cache_ready = False
        self.cached_dq_w = None
        self.cached_bias = None
        self._loaded_quant_param_keys = None

    def _calculate_scale_offset(self, weight):
        weight_min, weight_max = get_weight_min_max_by_granularity(
            weight, self.quant_config
        )
        return calculate_scale_offset(
            weight_max, weight_min, self.wts_symmetric, self.wts_type
        )

    @property
    def required_quant_param_keys(self):
        """The keys this recipe's loader insists on, in a deterministic order."""
        algorithms = set(self.algorithm)
        keys = []
        if any(name in algorithms for name in _WEIGHT_TRANSFORM_ALGORITHMS):
            keys.append('weight')
        if self.has_let:
            keys.append('scale')
        if self._progressive:
            keys.extend(('scale_w1', 'scale_w2'))
        else:
            keys.append('scale_w')
            if self.wts_symmetric is False:
                keys.append('offset_w')
        if self.has_lac:
            keys.extend(('clip_factor_min', 'clip_factor_max', 'maxval', 'minval'))
        if not self.weight_compress_only:
            dynamic_token = self.act_granularity == 'token' and self.dynamic is True
            if not dynamic_token:
                keys.append('scale_d')
                if self.act_symmetric is False:
                    keys.append('offset_d')
        return tuple(dict.fromkeys(keys))

    def forward(self, inputs):
        if self._loaded_quant_param_keys is None:
            raise RuntimeError(
                "layer '{}' uses the {} algorithm(s), which trains with "
                'gradients and has no calibration stage, so calibrating it in '
                'memory cannot produce a unit. Train it through the command '
                'line or the layerwise pipeline and reload the quant result '
                '(convert(model, quant_result_dir=...)).'.format(
                    self.layer_name, '/'.join(self.algorithm) or '<none>'
                )
            )
        check_linear_input_dim(inputs)
        return self.fake_quant_forward(inputs)

    def _ensure_weight_cache(self):
        if self.fake_quant_cache_ready:
            return
        weight = self.weight.data
        if self.scale is not None and not self.scale_weight_preapplied:
            weight = apply_smooth_weight(self.scale, weight)
        if self.scale_w1 is not None:
            self.cached_dq_w = apply_progressive_quant_dequant(
                weight, self.scale_w1, self.scale_w2, self.group_size
            )
        else:
            self.cached_dq_w = quant_dequant_weight(
                weight,
                self.wts_type,
                self.scale_w,
                self.offset_w,
                self.group_size,
            )
        bias = self.bias
        if (
            bias is not None
            and self.scale_d is not None
            and self.scale_w is not None
            and self.act_type == INT8
            and self.act_granularity == 'tensor'
        ):
            deq_scale = (self.scale_d * self.scale_w).reshape(-1)
            bias_q = (bias.data / deq_scale).round().clamp(INT32_MIN, INT32_MAX)
            bias = (bias_q * deq_scale).to(bias.dtype)
        self.cached_bias = bias
        self.fake_quant_cache_ready = True

    @torch.no_grad()
    def fake_quant_forward(self, inputs):
        self._ensure_weight_cache()
        x = inputs
        if self.scale is not None:
            smooth_x = self.scale.to(device=x.device, dtype=x.dtype)
            x = x / smooth_x
        if self.lac_is_per_tensor is not None:
            x = apply_activation_clip(
                x,
                self.clip_factor_min,
                self.clip_factor_max,
                self.maxval,
                self.minval,
                is_per_tensor=self.lac_is_per_tensor,
            )
        if not self.weight_compress_only and self.act_granularity == 'token':
            # Mirror the deploy op's per-token dynamic quantization.
            bits = _INT_ACT_BITS.get(self.act_type)
            if bits is not None:
                dq_x = dynamic_per_token_quant(x, bits)
                return F.linear(dq_x, self.cached_dq_w, self.cached_bias)
            if self.dynamic is True or self.scale_d is None:
                raise RuntimeError(
                    "layer '{}' uses per-token activation quantization of type "
                    "'{}', which the reload path cannot fake-quantize.".format(
                        self.layer_name, self.act_type
                    )
                )
        if not self.weight_compress_only and self.scale_d is not None:
            dq_x = quant_dequant_tensor(x, self.act_type, self.scale_d, self.offset_d)
        else:
            dq_x = x
        return F.linear(dq_x, self.cached_dq_w, self.cached_bias)

    def _on_quant_params_loaded(self):
        self.require_loaded_quant_params(*self.required_quant_param_keys)
        self.fake_quant_cache_ready = False
        self.cached_dq_w = None
        self.cached_bias = None
        LOGGER.logd(
            "Reloaded quant params of layer '{}' ({})".format(
                self.layer_name, ', '.join(self.algorithm) or 'generic'
            ),
            LOG_TAG,
        )
