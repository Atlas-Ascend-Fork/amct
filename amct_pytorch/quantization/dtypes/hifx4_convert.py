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
"""MXFP4 decode and HiF4 pack helpers for tensorwise deploy.

Public entry points:
  - ``decode_mxfp4_to_bf16``
  - ``pack_bf16_to_hif4`` (e6m2 via ``hif4_pack``; e6m0 via MXFP4 E8M0 scales)
"""

from __future__ import annotations

from typing import Dict

import torch

from amct_pytorch.quantization.dtypes.hifp_impl import (
    E6_OFFSET,
    E6M0_MBITS,
    E6M2_MBITS,
    HIF4_SCALE_FORMAT_E6M2,
    hif4_pack,
    hif4_unpack,
    scale_mbits_from_format,
)

E2M1_LUT_F32 = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)
HIFX4_BLOCK_SIZE = 64
HIFX4_GROUP_SHAPE = (8, 2, 4)


def tensor_to_raw_u8(t: torch.Tensor) -> torch.Tensor:
    """Preserve float8_e8m0 / int8 raw bytes as uint8."""
    return t.detach().cpu().contiguous().view(torch.uint8)


def unpack_fp4_nibbles(packed: torch.Tensor, low_first: bool = True) -> torch.Tensor:
    raw = tensor_to_raw_u8(packed)
    low, high = raw & 0x0F, (raw >> 4) & 0x0F
    nibbles = torch.stack([low, high] if low_first else [high, low], dim=-1)
    return nibbles.reshape(*raw.shape[:-1], raw.shape[-1] * 2)


def e8m0_code_to_pow2_scale(
    code_u8: torch.Tensor, e8_bias: int = 127, scale_mode: str = "direct"
) -> torch.Tensor:
    """E8M0 → pow2; OCP ``0xFF`` → NaN (not Inf)."""
    raw = code_u8.to(torch.uint8)
    nan_mask = raw == 0xFF
    safe = torch.where(nan_mask, torch.zeros_like(raw), raw)
    exp = safe.to(torch.int16) - int(e8_bias)
    if scale_mode == "inverse-code":
        exp = -exp
    elif scale_mode != "direct":
        raise ValueError(f"Unknown scale_mode: {scale_mode}")
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp.to(torch.int32))
    return torch.where(nan_mask, torch.full_like(scale, float("nan")), scale)


def decode_mxfp4_to_bf16(
    packed_weight: torch.Tensor,
    e8m0_scale: torch.Tensor,
    *,
    low_first: bool = True,
    e8_bias: int = 127,
    scale_mode: str = "direct",
    row_chunk: int = 0,
) -> torch.Tensor:
    """Decode packed MXFP4 (E2M1 + E8M0) weight to BF16."""
    if packed_weight.shape[-1] * 2 != e8m0_scale.shape[-1] * 32:
        raise ValueError(
            "Shape mismatch: packed_weight.last_dim * 2 must equal "
            "e8m0_scale.last_dim * 32. Got "
            f"packed last={packed_weight.shape[-1]}, scale last={e8m0_scale.shape[-1]}."
        )
    leading_shape = tuple(packed_weight.shape[:-1])
    if tuple(e8m0_scale.shape[:-1]) != leading_shape:
        raise ValueError(
            "Leading dims mismatch: packed weight shape[:-1] must equal scale "
            f"shape[:-1]. packed={tuple(packed_weight.shape)}, "
            f"scale={tuple(e8m0_scale.shape)}"
        )

    packed_last = packed_weight.shape[-1]
    k = packed_last * 2
    scale_last = e8m0_scale.shape[-1]
    packed_2d = packed_weight.detach().cpu().contiguous().reshape(-1, packed_last)
    scale_2d = e8m0_scale.detach().cpu().contiguous().reshape(-1, scale_last)
    num_rows = packed_2d.shape[0]
    chunk = num_rows if row_chunk is None or row_chunk <= 0 else row_chunk

    out_chunks = []
    lut = E2M1_LUT_F32
    for start in range(0, num_rows, chunk):
        end = min(start + chunk, num_rows)
        nibbles = unpack_fp4_nibbles(packed_2d[start:end], low_first=low_first)
        fp4_vals = lut[nibbles.long()].reshape(end - start, scale_last, 32)
        scales = e8m0_code_to_pow2_scale(
            tensor_to_raw_u8(scale_2d[start:end]),
            e8_bias=e8_bias,
            scale_mode=scale_mode,
        ).reshape(end - start, scale_last, 1)
        out_chunks.append(
            (fp4_vals * scales).reshape(end - start, k).to(torch.bfloat16)
        )
    return torch.cat(out_chunks, dim=0).reshape(*leading_shape, k)


def _round_to_bf16_f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def _round_to_int(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "nearest_even":
        return torch.round(x)
    if mode == "half_up":
        return torch.floor(x + 0.5)
    raise ValueError(f"Unsupported round mode: {mode}")


def _pack_nibbles(nibbles_u8: torch.Tensor, low_first: bool = True) -> torch.Tensor:
    if nibbles_u8.shape[-1] % 2 != 0:
        raise ValueError(
            f"Last dimension must be even to pack nibbles, got {nibbles_u8.shape[-1]}"
        )
    a = nibbles_u8.to(torch.uint8)[..., 0::2] & 0x0F
    b = nibbles_u8.to(torch.uint8)[..., 1::2] & 0x0F
    return (a | (b << 4) if low_first else (a << 4) | b).contiguous()


def _hifx4_components_from_scale(
    blocks: torch.Tensor,
    scale_factor: torch.Tensor,
    *,
    round_mode: str = "half_up",
    pack_low_first: bool = True,
) -> Dict[str, torch.Tensor]:
    """Quantize 64-value HiFX4 blocks with an externally supplied L1 scale."""
    x_unsigned = blocks.abs()
    safe_scale = torch.where(
        scale_factor > 0, scale_factor, torch.ones_like(scale_factor)
    )
    rec_sf = _round_to_bf16_f32(1.0 / safe_scale)

    max_lv3 = x_unsigned.amax(dim=-1, keepdim=True)
    max_lv2 = max_lv3.amax(dim=-2, keepdim=True)
    scale_lv2 = torch.exp2(torch.floor((max_lv2 * rec_sf).clamp(0, 4) / 4))
    scale_lv3 = torch.exp2(torch.floor((max_lv3 * rec_sf / scale_lv2).clamp(0, 2) / 2))

    y_scaled = _round_to_bf16_f32(x_unsigned * rec_sf / scale_lv2 / scale_lv3)
    qmag = _round_to_int(y_scaled * 4.0, round_mode).clamp(0, 7).to(torch.uint8)
    sign = (blocks < 0).to(torch.uint8)
    s1p2 = ((sign << 3) | qmag).to(torch.uint8)

    mant = qmag.to(torch.float32) / 4.0
    out = torch.where(sign != 0, -mant, mant) * scale_lv2 * scale_lv3 * safe_scale
    e2 = torch.log2(scale_lv2.squeeze(-1).squeeze(-1)).to(torch.uint8)
    e3 = (
        torch.log2(scale_lv3.squeeze(-1))
        .reshape(*blocks.shape[:-3], 16)
        .to(torch.uint8)
    )
    return {
        "recon_blocks": out,
        "e2": e2.contiguous(),
        "e3": e3.contiguous(),
        "s1p2_packed": _pack_nibbles(
            s1p2.reshape(*blocks.shape[:-3], 64), low_first=pack_low_first
        ),
    }


def compute_e6_exp_from_e8_pair(
    e8m0_scale: torch.Tensor,
    *,
    e8_bias: int = 127,
    e6_exp_offset: int = 0,
    scale_mode: str = "direct",
) -> tuple[torch.Tensor, torch.Tensor]:
    """E6M0 L1 exp = max(E8M0 pair); any ``0xFF`` → nan_group (exp forced 0)."""
    raw = tensor_to_raw_u8(e8m0_scale)
    if raw.shape[-1] % 2 != 0:
        raise ValueError(
            "Scale last dim must be even (2 MXFP4 scales → 1 HiFX4 group), "
            f"got {raw.shape[-1]}"
        )
    pair = raw.reshape(*raw.shape[:-1], raw.shape[-1] // 2, 2)
    nan_group = (pair == 0xFF).any(dim=-1)
    pair_safe = torch.where(pair == 0xFF, torch.zeros_like(pair), pair)
    pair_exp = pair_safe.to(torch.int16) - int(e8_bias)
    if scale_mode == "inverse-code":
        pair_exp = -pair_exp
    elif scale_mode != "direct":
        raise ValueError(f"Unknown scale_mode: {scale_mode}")
    e6_exp = pair_exp.max(dim=-1).values.to(torch.int16) + int(e6_exp_offset)
    e6_exp = torch.where(nan_group, torch.zeros_like(e6_exp), e6_exp)
    return e6_exp, nan_group


def bf16_to_hifx4_e6m0(
    x_bf16: torch.Tensor,
    e8m0_scale: torch.Tensor,
    *,
    e8_bias: int = 127,
    e6_bias: int = E6_OFFSET,
    e6_exp_offset: int = 0,
    scale_mode: str = "direct",
    round_mode: str = "half_up",
    pack_low_first: bool = True,
) -> Dict[str, torch.Tensor]:
    """BF16 → HiFX4 E6M0 using original MXFP4 E8M0 scales."""
    if x_bf16.shape[-1] % HIFX4_BLOCK_SIZE != 0:
        raise ValueError(
            f"x last dim must be multiple of {HIFX4_BLOCK_SIZE}, got {x_bf16.shape[-1]}"
        )
    if e8m0_scale.shape[-1] * 32 != x_bf16.shape[-1]:
        raise ValueError(
            f"scale last dim mismatch: e8m0_scale.shape[-1]*32="
            f"{e8m0_scale.shape[-1] * 32}, x last={x_bf16.shape[-1]}"
        )
    if tuple(x_bf16.shape[:-1]) != tuple(e8m0_scale.shape[:-1]):
        raise ValueError(
            f"prefix shape mismatch: x={x_bf16.shape[:-1]}, scale={e8m0_scale.shape[:-1]}"
        )

    x = x_bf16.to(torch.float32).reshape(
        *x_bf16.shape[:-1], x_bf16.shape[-1] // HIFX4_BLOCK_SIZE, *HIFX4_GROUP_SHAPE
    )
    e6_exp, nan_group = compute_e6_exp_from_e8_pair(
        e8m0_scale,
        e8_bias=e8_bias,
        e6_exp_offset=e6_exp_offset,
        scale_mode=scale_mode,
    )
    e6_exp = e6_exp.to(x.device)
    nan_group = nan_group.to(x.device)
    e6_code_i16 = e6_exp.to(torch.int16) + int(e6_bias)
    if ((e6_code_i16 < 0) | (e6_code_i16 > 63)).any():
        raise ValueError(
            f"E6M0 code overflow: min={e6_code_i16.min().item()}, "
            f"max={e6_code_i16.max().item()}, bias={e6_bias}"
        )
    e6_code = torch.clamp(e6_code_i16, 0, 63).to(torch.uint8)
    e6_code = torch.where(nan_group, torch.full_like(e6_code, 0xFF), e6_code)
    scale_factor = torch.ldexp(
        torch.ones_like(e6_exp, dtype=torch.float32), e6_exp.to(torch.int32)
    ).reshape(*e6_exp.shape, 1, 1, 1)

    hif = _hifx4_components_from_scale(
        x, scale_factor, round_mode=round_mode, pack_low_first=pack_low_first
    )
    recon = hif.pop("recon_blocks")
    recon = torch.where(
        nan_group.reshape(*nan_group.shape, 1, 1, 1),
        torch.full_like(recon, float("nan")),
        recon,
    )
    hif["recon_bf16"] = recon.reshape(*x_bf16.shape).to(torch.bfloat16)
    hif["e6_code"] = e6_code.contiguous()
    return hif


def _pack_hifx4_amct_layout(
    e6_byte: torch.Tensor,
    e2: torch.Tensor,
    e3: torch.Tensor,
    s1p2_packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble HiFX4 components into AMCT ``(scale, value)`` layout."""
    if e2.dtype != torch.uint8 or e3.dtype != torch.uint8:
        raise TypeError("e2/e3 must be uint8 exponents")
    if (e2 > 1).any() or (e3 > 1).any():
        raise ValueError("AMCT HiF4 layout expects e2/e3 in {0,1}")

    # Must match hif4_pack / hif4_unpack: bit i uses weight 2^(7-i).
    pw8 = (2 ** torch.arange(7, -1, -1, device=e2.device, dtype=torch.int32)).to(
        torch.int32
    )
    scale = torch.stack(
        [
            e6_byte.to(torch.uint8),
            (e2.to(torch.int32) * pw8).sum(dim=-1).to(torch.uint8),
            (e3[..., :8].to(torch.int32) * pw8).sum(dim=-1).to(torch.uint8),
            (e3[..., 8:].to(torch.int32) * pw8).sum(dim=-1).to(torch.uint8),
        ],
        dim=-1,
    )
    return scale.contiguous(), s1p2_packed.contiguous()


def pack_bf16_to_hif4(
    weight_bf16: torch.Tensor,
    *,
    hif4_scale_format: str = HIF4_SCALE_FORMAT_E6M2,
    e8m0_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack 2-D BF16 weight to AMCT HiF4 ``(value, scale, recon_bf16)``.

    - ``e6m2``: reuse in-tree ``hif4_pack`` / ``hif4_unpack``.
    - ``e6m0``: L1 from original MXFP4 E8M0 scales (``e8m0_scale`` required).
    """
    if weight_bf16.ndim != 2:
        raise ValueError(
            f"HiF4 pack requires 2-D weight, got shape {tuple(weight_bf16.shape)}"
        )
    scale_mbits = scale_mbits_from_format(hif4_scale_format)
    if scale_mbits == E6M2_MBITS:
        scale, value = hif4_pack(weight_bf16.float(), scale_mbits=E6M2_MBITS)
        recon = hif4_unpack(scale, value, scale_mbits=E6M2_MBITS).to(torch.bfloat16)
        return value, scale, recon.reshape_as(weight_bf16)

    if scale_mbits != E6M0_MBITS:
        raise ValueError(f"Unsupported hif4_scale_format={hif4_scale_format!r}")
    if e8m0_scale is None:
        raise ValueError(
            "HiF4 E6M0 packing requires the original MXFP4 E8M0 scale tensor; "
            "pure BF16→E6M0 without scales is not supported"
        )
    hif = bf16_to_hifx4_e6m0(weight_bf16, e8m0_scale)
    scale, value = _pack_hifx4_amct_layout(
        hif["e6_code"], hif["e2"], hif["e3"], hif["s1p2_packed"]
    )
    rows = weight_bf16.shape[0]
    return (
        value.reshape(rows, -1),
        scale.reshape(rows, -1, 4),
        hif["recon_bf16"].reshape_as(weight_bf16),
    )
