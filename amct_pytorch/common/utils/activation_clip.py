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

__all__ = ['apply_activation_clip']


def apply_activation_clip(
    inputs,
    clip_factor_min,
    clip_factor_max,
    maxval=None,
    minval=None,
    is_per_tensor=False,
):
    """Clip ``inputs`` with LAC factors and preserve its dtype.

    ``is_per_tensor`` selects the static branch: the bounds are the calibrated
    ``minval`` / ``maxval`` scaled by ``sigmoid`` of the two factors. Otherwise
    every input row (flattened to ``(-1, last_dim)``) supplies its own local
    range, anchored at zero the way the algorithm defines it.
    """
    device = inputs.device
    dtype = inputs.dtype
    sigmoid = torch.sigmoid
    factor_min = clip_factor_min.to(device=device)
    factor_max = clip_factor_max.to(device=device)
    if is_per_tensor:
        if maxval is None or minval is None:
            raise RuntimeError(
                'per-tensor LAC clipping requires the calibrated maxval/minval buffers.'
            )
        cur_max = maxval.to(device=device, dtype=torch.float32) * sigmoid(
            factor_max.to(torch.float32)
        )
        cur_min = minval.to(device=device, dtype=torch.float32) * sigmoid(
            factor_min.to(torch.float32)
        )
        return torch.clamp(
            inputs,
            min=cur_min.to(device=device, dtype=dtype),
            max=cur_max.to(device=device, dtype=dtype),
        )
    orig_shape = inputs.shape
    flat = inputs.reshape(-1, inputs.shape[-1])
    cur_max = flat.amax(1, keepdim=True)
    cur_min = flat.amin(1, keepdim=True)
    zero = torch.zeros_like(cur_max)
    cur_max = torch.maximum(cur_max, zero)
    cur_min = torch.minimum(cur_min, zero)
    cur_max = cur_max * sigmoid(factor_max.to(torch.float32)).to(cur_max.dtype)
    cur_min = cur_min * sigmoid(factor_min.to(torch.float32)).to(cur_min.dtype)
    clipped = torch.clamp(flat, min=cur_min, max=cur_max)
    return clipped.reshape(orig_shape)
