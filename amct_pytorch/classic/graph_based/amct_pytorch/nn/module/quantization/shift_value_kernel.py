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
"""Fixed point(fp16fixed) shift value calibration kernel plug-in point.

This module is the single plug-in point for the fp16fixed conv / deconv / matmul
reference implementations used by ``ShiftCalibrationModule`` to search the
per-layer ``fixed_shift_value``.

Algorithm contract (inlined below; the ONNX twin is the ``ShiftCalibration``
custom op of the amct-graph repo, ``amct_onnx/amct_onnx_op/src/shift_calibration_kernel.cpp``):

- block split: activation and second operand are split along the reduction
  axis into fp16 blocks of group size 16, zero padded to a multiple of 16;
- per-block fixed point pipeline: take the max exponent of the block
  (``input_max_exp`` for the activation, ``weight_max_exp`` for the second
  operand, INT8 weights do not join the exponent search), derive the runtime
  ``block_shift``:
    - fp16_fp16: ``clamp(fixed_shift_value - input_max_exp - weight_max_exp,
      -26, 36)``
    - fp16_int8: ``fixed_shift_value - input_max_exp``
  then fp16 -> int16 mantissa alignment, 16-element integer MAC and an
  arithmetic right shift by ``block_shift`` onto the global fixed point scale
  ``2 ** (58 - fixed_shift_value)`` (fp16_fp16) or
  ``2 ** (29 - fixed_shift_value)`` (fp16_int8);
- candidate search: fp16_fp16 over ``{34, ..., 43}``, fp16_int8 over
  ``{5, ..., 14}``; pick the candidate whose operator output has the
  minimum MSE against the FP32 reference. The bias is part of the
  search on both sides (candidate output and reference) in this PyTorch
  implementation -- a deliberate deviation from the ONNX kernel spec,
  consistent with the shipped F16xF16 classes.

Device policy: the search runs on the module device --
``compute_shift_value_sse`` moves the input to ``module.weight.device``
where the fp16fixed operator class is built (``from_module``). The fp16_int8
int8 rebuild goes through a numpy (CPU-only) chain and the rebuilt
operands move back with the operator class (``int8_weight`` /
``weight_scale`` are registered buffers), so both regimes stay
device-consistent end to end.

The fp16fixed implementations live in ``nn/module/fp16_fixed_point`` (F16xF16 / F16xS8
fixed point simulation classes). ``compute_shift_value_sse`` dispatches on
the module type in the fp16_fp16 regime and rebuilds the deployed int8
weight from the record factors in the fp16_int8 regime (the weight
calibration writes the fake-quant weight and the scale_w / offset_w /
wts_type entries into the record file before the shift calibration
modules are inserted, so re-quantizing the module weight with the very
same ``weight_quant_np`` as the deploy path recovers the deployed int8
weight bit-exactly for both arq_quantize and ada_quantize).

The fp16_int8 regime falls back to the regime default value (via
``NotImplementedError``) when the weight quant factors are missing or
malformed in the record file, the weight is not INT8, the weight
quantization is asymmetric (``offset_w != 0``: the F16xS8 MAC has no
offset path) or the module type has no fp16fixed implementation.
"""

import math

import numpy as np
import torch

from ....custom_op.arq.arq import weight_quant_np
from ....nn.module import fp16_fixed_point as fp16fixed_pkg
from ....utils.log import LOGGER
from ....utils.weight_quant_api import adjust_deconv_weight_shape
from ....utils.vars import FIXED_SHIFT_VALUE_FP16_FP16_CANDIDATES
from ....utils.vars import FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT
from ....utils.vars import FIXED_SHIFT_VALUE_FP16_INT8_CANDIDATES
from ....utils.vars import FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT

# fp16fixed operator classes (module level: the full import graph including
# these edges is acyclic, verified by Tarjan SCC over the package)
_FP16FIXED_OPERATORS = {
    'Linear': 'Fp16FixedLinear',
    'Conv2d': 'Fp16FixedConv2d',
    'ConvTranspose2d': 'Fp16FixedConvTranspose2d',
}

_FP16FIXED_S8_OPERATORS = {
    'Linear': 'Fp16FixedLinearS8',
    'Conv2d': 'Fp16FixedConv2dS8',
    'ConvTranspose2d': 'Fp16FixedConvTranspose2dS8',
}

# the F16xS8 path only models an INT8 weight
WEIGHT_INT8_NUM_BITS = 8


def compute_shift_value_sse(
    input_tensor,
    weight,
    quant_regime,
    module,
    weight_quant_info=None,
    candidates=None,
):
    """Compute per-candidate sum of squared error of one calibration batch.

    Args:
        input_tensor: torch.Tensor, the activation fed into ``module``.
            2D ``[m, k]`` for Linear, 4D NCHW for Conv2d / ConvTranspose2d.
        weight: torch.Tensor, the second operand of the operator. Kept for
            interface compatibility; the fp16fixed operator classes take the
            weight from the module itself.
        quant_regime: str, 'fp16_fp16' or 'fp16_int8'.
        module: the wrapped torch.nn.Module (Linear / Conv2d /
            ConvTranspose2d), providing stride / padding / dilation /
            groups attributes for the im2col style expansion.
        weight_quant_info: dict, the weight quant factors of the layer read
            from the record file (``{'scale_w', 'offset_w', 'wts_type'}``),
            only used by the fp16_int8 regime to rebuild the deployed
            int8 weight.
    Returns:
        torch.Tensor of shape ``[num_candidates]`` holding the SSE of every
        candidate ``fixed_shift_value`` on this batch, ordered as
        ``FIXED_SHIFT_VALUE_FP16_FP16_CANDIDATES`` (fp16_fp16) or
        ``FIXED_SHIFT_VALUE_FP16_INT8_CANDIDATES`` (fp16_int8).

    Raises:
        NotImplementedError: the quant regime or the module type has no
            fp16fixed implementation plugged in, or the fp16_int8 weight quant
            factors are missing / malformed / not INT8 / asymmetric.
    """
    # the fp16fixed operator is built on the module device (from_module keeps
    # it there); move the input to the same device so the whole search
    # closes on one device. CPU modules keep the previous behaviour
    # (the move is a no-op). The fp16_int8 int8 rebuild runs through a
    # numpy chain on CPU and the rebuilt operands move back with the
    # operator class (int8_weight / weight_scale are registered
    # buffers), so both regimes are device-consistent end to end.
    input_tensor = input_tensor.detach().to(module.weight.device)
    if quant_regime == 'fp16_int8':
        return _compute_int8_regime_sse(
            input_tensor, module, weight_quant_info, candidates
        )
    if quant_regime != 'fp16_fp16':
        raise NotImplementedError(
            "the fp16fixed implementation of the '{}' regime is not plugged "
            'in yet, fixed_shift_value falls back to the regime default '
            'value.'.format(quant_regime)
        )
    module_type = type(module).__name__
    class_name = _FP16FIXED_OPERATORS.get(module_type)
    if class_name is None:
        raise NotImplementedError(
            'no fp16fixed implementation for module type {}, fixed_shift_value '
            'falls back to the regime default value.'.format(module_type)
        )
    operator_cls = getattr(fp16fixed_pkg, class_name)
    fp16fixed_operator = operator_cls.from_module(module)
    return _compute_windowed_sse(fp16fixed_operator, input_tensor, candidates)


def _compute_int8_regime_sse(input_tensor, module, weight_quant_info, candidates=None):
    """fp16_int8 regime: rebuild the deployed int8 weight and search."""
    module_type = type(module).__name__
    class_name = _FP16FIXED_S8_OPERATORS.get(module_type)
    if class_name is None:
        raise NotImplementedError(
            'no fp16fixed implementation for module type {}, fixed_shift_value '
            'falls back to the regime default value.'.format(module_type)
        )
    if weight_quant_info is None:
        raise NotImplementedError(
            'no weight quant factors of layer type {} found in the record '
            'file, fixed_shift_value falls back to the regime default '
            'value.'.format(module_type)
        )
    int8_weight, weight_scale = _rebuild_int8_weight(module, weight_quant_info)
    operator_cls = getattr(fp16fixed_pkg, class_name)
    fp16fixed_operator = operator_cls.from_module(module, int8_weight, weight_scale)
    return _compute_windowed_sse(fp16fixed_operator, input_tensor, candidates)


def _compute_windowed_sse(fp16fixed_operator, input_tensor, candidates):
    """SSE of the requested candidate window.

    The operator's own candidate list stays the full regime window (its
    class attribute, shared with the search mixin); the shift
    calibration module clamps the window start with the bias int32
    budget (sv_min, aligned with the amct-graph PR #97) and passes the
    clamped list here. ``None`` keeps the full window.
    """
    if candidates is None:
        return fp16fixed_operator.compute_candidate_sse(input_tensor)
    full = fp16fixed_operator.compute_candidate_sse(input_tensor)
    lookup = {sv: idx for idx, sv in enumerate(fp16fixed_operator.candidates)}
    keep = [lookup[sv] for sv in candidates if sv in lookup]
    return full[keep]


def _rebuild_int8_weight(module, weight_quant_info, weight=None):
    """Rebuild the deployed int8 weight from the (fake-quant) module weight.

    Uses the very same ``weight_quant_np`` as the deploy path
    (``insert_weight_quant_pass`` quantizes the graph weights with it at
    save time). The module weight already carries the fake-quant weight
    of ``arq_quantize`` / ``ada_quantize`` (both are written back before
    the shift calibration modules are inserted), so the reconstruction
    is bit-exact with the deployed weight. The ConvTranspose weight is
    quantized in the transposed (graph) layout, mirroring the deploy
    path.

    ``weight`` overrides ``module.weight`` as the quantization source:
    the QAT CompModule path passes its compressed training weight so a
    structured-prune mask is honoured (the mask is already folded into
    that weight); the re-quantization of an already fake-quant weight
    is idempotent (``round(round(w / s) * s / s) == round(w / s)``),
    so the default module weight semantics stay bit-exact.

    Returns:
        (int8_weight, weight_scale): the int8 weight with the torch
        layout of ``module.weight`` and the per-output-channel weight
        scale.
    """
    if weight_quant_info.get('wts_type') != 'INT8':
        raise NotImplementedError(
            "the F16xS8 path needs an INT8 weight, got wts_type '{}', "
            'fixed_shift_value falls back to the regime default '
            'value.'.format(weight_quant_info.get('wts_type'))
        )
    offset_w = weight_quant_info.get('offset_w') or []
    scale_w = weight_quant_info.get('scale_w') or []
    if not scale_w or len(offset_w) != len(scale_w):
        raise NotImplementedError(
            'incomplete weight quant factors (scale_w / offset_w), '
            'fixed_shift_value falls back to the regime default value.'
        )
    if any(offset != 0 for offset in offset_w):
        raise NotImplementedError(
            'the F16xS8 MAC has no offset path, asymmetric weight '
            'quantization (offset_w != 0) falls back to the regime '
            'default value.'
        )
    # the deploy path quantizes the float32 weight; cast accordingly
    if weight is None:
        weight = module.weight
    module_type = type(module).__name__
    # NO CACHE: the weight / scale provenance makes a reliable cache
    # key impossible here --
    #   * the CompModule path passes a TEMPORARY tensor from
    #     ``wts_comp`` (a new arq output each forward): CPython reuses
    #     freed ids, and a fresh tensor's _version is 0 every time,
    #     so (id, _version) keying serves a stale cache silently;
    #   * the Parameter path is mutated via ``copy_tensor`` /
    #     ``param.data.copy_()`` which does NOT bump _version.
    # The rebuild is a correctness-critical step (the int8 weight feeds
    # both the STE simulation and the SSE search), so every call
    # re-quantizes from the live weight. If a caller can prove its
    # weight / factors are frozen, it must build its OWN cache with a
    # REAL invalidation hook (a ``train()`` override that clears the
    # entry AND a ``load_state_dict`` hook) -- ``copy_tensor`` /
    # ``.data.copy_()`` does not bump ``_version``, so keying on
    # tensor identity or version is never safe here.
    weight_np = weight.detach().cpu().to(torch.float32).numpy()
    if module_type == 'ConvTranspose2d':
        # the deploy path quantizes the transposed (graph) layout
        weight_np = adjust_deconv_weight_shape(module.groups, weight_np)
    int8_weight = weight_quant_np(weight_np, scale_w, offset_w, WEIGHT_INT8_NUM_BITS)
    if module_type == 'ConvTranspose2d':
        int8_weight = adjust_deconv_weight_shape(module.groups, int8_weight)
    # the rebuild itself is numpy (CPU-only); from_module moves the
    # rebuilt operands back to the module device (registered buffers)
    result = (
        torch.from_numpy(int8_weight),
        torch.tensor(scale_w, dtype=torch.float32),
    )
    return result


def compute_bias_sv_min(bias, scale_w, layer_name=None, quantization_strategy=None):
    """Lower sv bound from the deploy-side int32 bias representability.

    Aligned with the amct-graph ShiftCalibration kernel (PR #97):

    - the bias passes through the fp16 transit (RNE) before the division
      (the board MOV_L1_TO_BT semantics);
    - the exact int32 guard is |bias| * 2**(29 - sv) / scale_w <= 2**31 - 1,
      i.e. sv >= ceil(29 + log2(ratio / (2**31 - 1))); the bound runs in
      float64 while the deploy division runs in float32, so the exact
      power-of-two boundary is re-checked with the deploy expression and
      bumped one step when it does not hold;
    - the accumulator clamp margin is tiered (the board clamps
      acc + bias at +-2**(44 - sv), the ratio side is sv-independent):
      a ratio above 2**15 saturates the clamp at every sv and the layer
      is refused, the (2**14, 2**15] band only warns (the real margin
      depends on the layer MAC magnitude, board verified at one fp16
      LSB) -- the warn carries the layer name;
    - per-group [S, N] factors have no bias budget semantics: refuse.

    Returns None when unconstrained (no bias / trivially safe budget /
    a non-positive bound swallowed by the window start).
    """
    if bias is None or bias.numel() == 0:
        return None
    if scale_w is None or len(scale_w) == 0:
        return None
    # the per-group check must run on the ORIGINAL shape: a reshape(-1)
    # here would flatten [S, N] into a 1-D tensor and the check below
    # would never fire (the layer would silently skip the budget clamp)
    scale_raw = torch.as_tensor(scale_w, dtype=torch.float64)
    if quantization_strategy == 'PER_GROUP' or scale_raw.dim() == 2:
        raise ValueError(
            'weight_compress_only with per-group weight factors is not '
            'supported together with the shift value search: the bias '
            'int32 budget has no per-group semantics'
        )
    scale = scale_raw.reshape(-1)
    # the bias moves to the CPU: scale_w is a CPU tensor (read from the
    # record file), and the budget arithmetic below mixes the two -- a
    # CUDA bias would raise a device mismatch here (every other path of
    # this module already moves the tensors to the CPU explicitly)
    bias_np = bias.detach().to(device='cpu', dtype=torch.float32).reshape(-1)
    if bias_np.numel() != scale.numel():
        if scale.numel() == 1:
            scale = scale.repeat(bias_np.numel())
        else:
            # neither per-channel nor per-tensor: the flattened per-group
            # factors (scale.numel == S * N) land here -- refuse instead
            # of silently skipping the bias budget
            raise ValueError(
                'weight scale_w count ({}) matches neither the bias '
                'count ({}) nor a per-tensor single scale -- per-group '
                'factors have no bias budget semantics'.format(
                    scale.numel(), bias_np.numel()
                )
            )
    dead = scale <= 0
    with np.errstate(over='ignore'):
        bias16 = bias_np.to(torch.float16).to(torch.float64)
    # the dead-channel test reads the fp16-transit bias: a bias that
    # underflows to 0 in fp16 (|bias| < ~6e-8) is a dead channel too
    # (its deployed ratio is 0, harmless)
    if bool((dead & (bias16 != 0)).any()):
        # a non-positive weight scale on a channel whose bias is NOT
        # zero makes the budget ratio meaningless (inf): the record
        # writer never produces one, so it is a corrupted record --
        # refuse explicitly (wrapped with the layer name by the caller)
        # instead of a bare OverflowError from ceil(inf)
        raise ValueError('weight scale_w is non-positive on a biased channel')
    # a dead channel (scale_w == 0 with a zero bias) is legitimate:
    # its ratio is 0 / 0 -> EXCLUDE it from every budget computation
    # below (a sentinel scale would underflow to 0.0 in the fp32
    # re-check and poison the whole-vector max with 0/0 = nan)
    alive = ~dead
    if not bool(torch.isfinite(bias16).all()):
        raise ValueError(
            'bias is not representable in fp16 (|bias| > 65504 becomes inf '
            'in the deploy f16->s32 transit): weight-only quantization '
            'cannot represent it.'
        )
    if not bool(alive.any()):
        # an all-dead layer has no bias budget constraint at all -- an
        # empty ratio tensor would make ratio.max() raise a bare
        # RuntimeError the caller does not catch
        return None
    ratio = bias16[alive].abs() / scale[alive]
    ratio_max = float(ratio.max())
    if ratio_max <= 1.0:
        return None
    sv_min = int(math.ceil(29.0 + math.log2(ratio_max / (2.0**31 - 1.0))))
    if sv_min <= 0:
        return None
    # the budget above runs in float64 while the deploy division runs
    # in float32 (scale_w * 2**(sv-29)): a 1-ULP divergence at the exact
    # power-of-two boundary could let the budget pass while the
    # execution overflows one LSB -- re-check with the deploy expression
    # the whole re-check division runs in float32 (the deploy domain):
    # keeping only the divisor in fp32 while the float() on the
    # numerator lifts the division back to float64 precision defeats
    # the re-check -- near 2**31 the fp32 spacing is already 2**8.
    # The WHOLE vector is re-checked, not only the float64 argmax
    # channel: another channel with a slightly smaller float64 ratio
    # can still round ABOVE the bound under fp32 division
    # the SAME division the deploy side evaluates (no reciprocal +
    # multiply -- a different rounding path, 1-2 ulp off at 2**31)
    recheck = np.float32(bias16[alive].numpy()) / (
        np.float32(scale[alive].numpy()) * np.float32(2.0 ** (sv_min - 29))
    )
    recheck_max = float(np.abs(recheck).max())
    if recheck_max > 2.0**31 - 1.0:
        sv_min += 1
    # tiered clamp margin: hard refusal only when the bias ALONE
    # saturates the clamp for every sv; the (2**14, 2**15] band depends
    # on the layer MAC magnitude and is deployable (board verified at
    # one fp16 LSB), so it gets a layer-named warning and passes
    if ratio_max > 2.0**15:
        raise ValueError(
            'bias alone saturates the accumulator clamp: |bias|/scale_w = '
            '{:.4g} > 2**15 (the board clamps acc + bias at 2**(44 - sv)), '
            'weight-only quantization cannot represent it.'.format(ratio_max)
        )
    if ratio_max > 2.0**14:
        LOGGER.logw(
            "Layer {}: bias/scale_w = {:.4g} > 2**14: the bias leaves less "
            "than half of the accumulator clamp for the MAC; allowed, but "
            "verify the layer accuracy on the board.".format(layer_name, ratio_max),
            'ShiftCalibrationModule',
        )
    return sv_min


def _fp16_fp16_bias_sv_min(bias):
    """Lower sv bound of the fp16_fp16 (non-quantized) regime.

    The regime seeds the bias onto the int32 accumulator grid at
    round(bias * 2**(58 - sv)) (out = acc * 2**(sv - 58)), so the exact
    grid bound is bias * 2**(58 - sv) <= 2**31 - 1, i.e.
    sv >= 58 - log2((2**31 - 1) / max|bias|). The naive
    27 + log2(max|bias|) is one LOWER exactly when max|bias| is a power
    of two (2**31 vs 2**31 - 1 -- the same pit as the fp16_int8 bound
    in compute_bias_sv_min), so a float32 re-check bumps those one step.
    The window start (34) covers |bias| < 128; a bias beyond that needs
    a higher sv or the layer saturates on the board silently. The bound
    covers the bias ALONE filling the grid: the MAC headroom of this
    regime is NOT guarded here (the probe carries no bias term, so a
    data-driven margin cannot be pre-computed) -- the tie-break rule
    prefers larger sv precisely to buy headroom. Returns None when
    unconstrained.
    """
    if bias is None or bias.numel() == 0:
        return None
    bias_np = bias.detach().to(torch.float32).reshape(-1)
    with np.errstate(over='ignore'):
        bias16 = bias_np.to(torch.float16).to(torch.float64)
    if not bool(torch.isfinite(bias16).all()):
        raise ValueError(
            'bias is not representable in fp16 (|bias| > 65504 becomes inf '
            'in the deploy f16->s32 transit): the fp16_fp16 fixed point '
            'path cannot represent it.'
        )
    bias_max = float(bias16.abs().max())
    if bias_max * 2.0**24 <= 2.0**31 - 1.0:
        return None
    sv_min = int(math.ceil(27.0 + math.log2(bias_max)))
    # the exact-bound re-check (a power-of-two bias one step lower):
    # re-verify with the deploy grid expression, bump when it overflows
    recheck = bias_max * float(np.float32(2.0**58) / np.float32(2.0**sv_min))
    if recheck > 2.0**31 - 1.0:
        sv_min += 1
    return sv_min


def get_candidates(quant_regime):
    """Return the candidate list of the quant regime."""
    if quant_regime == 'fp16_int8':
        return list(FIXED_SHIFT_VALUE_FP16_INT8_CANDIDATES)
    return list(FIXED_SHIFT_VALUE_FP16_FP16_CANDIDATES)


def get_default_value(quant_regime):
    """Return the default fixed_shift_value of the quant regime."""
    if quant_regime == 'fp16_int8':
        return FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT
    return FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT
