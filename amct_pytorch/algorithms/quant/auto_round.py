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

import math

import torch
import torch.nn as nn

from amct_pytorch.algorithms.quant.base import QuantAlgorithmBase
from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY
from amct_pytorch.classic.quantize_op.utils import calculate_int_channel_scale
from amct_pytorch.quantization.dtypes.hifp_impl import (
    _STE_PRIMS,
    _hifx_three_level_quantize,
)


def _int_weight_scale(weight, bits):
    """Per-output-channel scale AutoRound's integer grid rounds with."""
    return calculate_int_channel_scale(weight, bits)


def _int_pseudo_quantized_weight(weight, v, bits):
    """The dequantized weight AutoRound's learned offset produces."""
    qmax = 2 ** (bits - 1) - 1
    scale = _int_weight_scale(weight, bits)
    offset = v.to(device=weight.device, dtype=weight.dtype)
    quantized = torch.round(weight / scale + offset).clamp(-qmax, qmax)
    return (quantized * scale).to(weight.dtype)


def _quant_hifp(x, qdim, k=None, v=None):
    """HiAutoRound HiF4 fake-quant aligned with the repo's canonical HiF4 grid.

    Thin wrapper over hifp_impl._hifx_three_level_quantize with the
    straight-through primitive set: same three-level quant_hifx math as
    hifloat4_fake_quant/hif4_pack, but torch.log2/exp2 + STE floor/round so
    gradients reach the learnable `k` (per innermost 4-element group) and `v`
    (per element) compensation terms. Both are clamped (_K_MAX/_V_MAX inside
    _hifx_three_level_quantize) to stop unbounded drift under gradient descent
    once downstream clamps kill their gradient. Passing k=v=None reproduces the
    canonical grid up to the log2/exp2-vs-bit-exact primitive swap.
    """
    return _hifx_three_level_quantize(x, qdim, prims=_STE_PRIMS, k=k, v=v).to(x.dtype)


def _reshape_pad_tensor_by_group_size(
    tensor: torch.Tensor, group_size: int, pad_value: float = 0.0
):
    orig_shape = tensor.shape
    if tensor.ndim != 2:
        raise ValueError(
            f"AutoRound currently expects 2D weight tensors, got shape {orig_shape}"
        )

    if group_size in (0, -1) or tensor.shape[-1] <= group_size:
        return tensor.reshape(tensor.shape[0], -1), orig_shape, 0

    pad_len = (group_size - tensor.shape[-1] % group_size) % group_size
    if pad_len > 0:
        tensor = torch.nn.functional.pad(tensor, (0, pad_len), value=pad_value)
    return tensor.reshape(-1, group_size), orig_shape, pad_len


def _revert_tensor_by_pad(tensor: torch.Tensor, orig_shape, pad_len: int):
    if len(orig_shape) != 2:
        raise ValueError(
            f"AutoRound currently expects 2D weight tensors, got shape {orig_shape}"
        )
    if pad_len > 0:
        rows, cols = orig_shape
        tensor = tensor.reshape(rows, cols + pad_len)[..., :cols]
    else:
        tensor = tensor.reshape(orig_shape)
    return tensor


def _get_scale_shape(weight_shape, group_size: int):
    rows, cols = weight_shape
    if group_size == 0:
        return 1
    if group_size == -1 or cols <= group_size:
        return rows
    return rows * math.ceil(cols / group_size)


@ALGO_REGISTRY.register(
    name="autoround",
    description="Learnable rounding offsets inspired by Intel AutoRound",
    targets=("weight",),
    classic_algorithm="autoround",
    requires_activations=True,
    requires_training=True,
)
class AutoRound(QuantAlgorithmBase):
    HIFX4_GROUP_SIZE = 64

    def __init__(self, args, w_bits, context=None):
        super().__init__()
        self.args = args
        self.bits = w_bits
        # Set by the layerwise pipeline before it exports this algorithm's
        # deploy unit; ``None`` on the command-line path, which builds these
        # before any layer exists and reads the PTQ params instead.
        self.context = context
        self.group_size = self._get_group_size(args)
        self.q_scale_thresh = 1e-5

        weight_shape = tuple(args.w_size)
        self.rows, self.columns = weight_shape
        self.is_hif4 = args.quant_dtype == "hifp"
        if self.is_hif4 and w_bits != 4:
            raise ValueError(
                f"AutoRound: only HiFloat4 (w_bits=4) is currently supported for "
                f"quant_dtype='hifp', got w_bits={w_bits!r}"
            )
        if self.is_hif4 and self.columns % self.HIFX4_GROUP_SIZE != 0:
            raise ValueError(
                "AutoRound: HiFloat4 requires the weight's column count to be a "
                "multiple of {}, got {}.".format(self.HIFX4_GROUP_SIZE, self.columns)
            )

        if self.is_hif4:
            # HiAutoRound: per-element mantissa compensation v + per-4-column-group
            # exponent compensation k. No separate learnable clip range like
            # min_scale/max_scale below -- HiF4 self-scales; k/v themselves are
            # bounded to [-_K_MAX, _K_MAX] / [-_V_MAX, _V_MAX] inside
            # hifp_impl._hifx_three_level_quantize.
            self.value = nn.Parameter(
                torch.zeros(self.rows, self.columns), requires_grad=True
            )
            self.k = nn.Parameter(
                torch.zeros(self.rows, self.columns // 4), requires_grad=True
            )
            return

        dummy_weight = torch.zeros(weight_shape)
        grouped_weight, _, _ = _reshape_pad_tensor_by_group_size(
            dummy_weight, self.group_size
        )
        scale_shape = _get_scale_shape(weight_shape, self.group_size)

        # Core AutoRound idea: learn per-group rounding offsets.
        self.value = nn.Parameter(torch.zeros_like(grouped_weight), requires_grad=True)
        self.min_scale = nn.Parameter(
            torch.ones(scale_shape, dtype=torch.float32),
            requires_grad=True,
        )
        self.max_scale = nn.Parameter(
            torch.ones(scale_shape, dtype=torch.float32),
            requires_grad=True,
        )

    @staticmethod
    def _get_group_size(args):
        if args.quant_dtype == "int":
            group_size = -1
        elif args.quant_dtype == "mxfp":
            group_size = 32
        elif args.quant_dtype == "fp":
            # AutoRound only support 1x128 shape now
            group_size = 128
        elif args.quant_dtype == "hifp":
            group_size = 64
        else:
            raise ValueError(f"Not supported quant_dtype: {args.quant_dtype!r}")
        return group_size

    def prepare_deploy_weight(self, weight: torch.Tensor):
        grouped_weight, orig_shape, pad_len = _reshape_pad_tensor_by_group_size(
            weight, self.group_size
        )
        clip_min, clip_max = self._compute_clip_range(grouped_weight)

        clipped_weight = torch.clamp(grouped_weight, min=clip_min, max=clip_max)
        v = self.value.to(grouped_weight.device, grouped_weight.dtype)
        clipped_weight = _revert_tensor_by_pad(clipped_weight, orig_shape, pad_len)
        v = _revert_tensor_by_pad(v, orig_shape, pad_len)
        return clipped_weight, v

    def export_deploy(self, weight: torch.Tensor, quant_obj):
        if self.is_hif4:
            weight_q = _quant_hifp(weight, -1, self.k, self.value)
            return quant_obj.export_deploy(weight_q)
        clipped_weight, v = self.prepare_deploy_weight(weight)
        return quant_obj.export_deploy(clipped_weight, v=v)

    def export_deploy_for_weight(self, weight, quant_config):
        """Round an already-prepared weight (possibly LET-scaled / LWC-clipped)."""
        weights_cfg = quant_config['weights_cfg']
        if self.is_hif4:
            raise RuntimeError(
                "autoround with HiFloat4 of layer '{}' cannot be stored as a "
                'per-Linear unit: its exponent compensation is learned outside '
                'the integer grid a reload re-rounds on. Use an int weights '
                'recipe, or train it through the command line.'.format(
                    self._context_layer_name()
                )
            )
        if weights_cfg.get('symmetric') is False:
            raise RuntimeError(
                "autoround stores a symmetric weight scale of layer '{}', which "
                'the reload re-rounds on; an asymmetric weight recipe would '
                'need the learned offset itself, which no reload class can '
                'consume. Use a symmetric weights recipe.'.format(
                    self._context_layer_name()
                )
            )
        clipped_weight, v = self.prepare_deploy_weight(weight)
        pseudo_weight = _int_pseudo_quantized_weight(clipped_weight, v, self.bits).to(
            weight.dtype
        )
        # The scale the training grid rounded with, not the classic helper's:
        # the reload re-rounds the stored weight with this factor, so it has to
        # be the one whose divisions return the trained integers.
        scale_w = _int_weight_scale(clipped_weight, self.bits).to(torch.float32)
        return pseudo_weight, scale_w

    def export_deploy_params(self):
        """What a reload needs: the pseudo-quantized weight and its quant factors."""
        weight = self._current_weight()
        if weight is None:
            return None
        quant_config = self._quant_config()
        pseudo_weight, scale_w = self.export_deploy_for_weight(weight, quant_config)
        tensors = {'weight': pseudo_weight.detach().cpu(), 'scale_w': scale_w}
        return tensors, {}

    def _current_weight(self):
        """The weight being rounded when a layer is attached, else ``None``."""
        context = getattr(self, 'context', None)
        module = getattr(context, 'ori_module', None)
        return None if module is None else module.weight

    def _context_layer_name(self):
        context = getattr(self, 'context', None)
        return getattr(context, 'layer_name', None) or '<unknown>'

    def _quant_config(self):
        context = getattr(self, 'context', None)
        config = getattr(context, 'quant_config', None)
        if config is None:
            raise RuntimeError(
                'autoround cannot export deploy parameters without a per-layer '
                'recipe; the artifact records the dtype and granularity it was '
                'trained with.'
            )
        return config

    def quantize(self, weight: torch.Tensor, quant_obj):
        if self.is_hif4:
            return _quant_hifp(weight, -1, self.k, self.value)
        clipped_weight, v = self.prepare_deploy_weight(weight)
        return quant_obj(clipped_weight, v=v)

    def forward(self, weight: torch.Tensor):
        return weight

    def _reshape_scale(self, scale_param: torch.Tensor, grouped_weight: torch.Tensor):
        return scale_param.to(grouped_weight.device, grouped_weight.dtype).reshape(
            -1, 1
        )

    def _compute_clip_range(self, grouped_weight: torch.Tensor):
        min_scale = torch.clamp(
            self._reshape_scale(self.min_scale, grouped_weight), 0.0, 1.0
        )
        max_scale = torch.clamp(
            self._reshape_scale(self.max_scale, grouped_weight), 0.0, 1.0
        )

        group_min = torch.clamp(grouped_weight.amin(dim=-1, keepdim=True), max=0)
        group_max = torch.clamp(grouped_weight.amax(dim=-1, keepdim=True), min=0)
        tuned_min = -(group_min.abs() * min_scale)
        tuned_max = group_max * max_scale
        max_abs = torch.maximum(tuned_min.abs(), tuned_max.abs()).clamp(
            min=self.q_scale_thresh
        )
        clip_min = -max_abs
        clip_max = max_abs
        return clip_min, clip_max
