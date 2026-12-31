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
"""vllm-ascend adapter."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from amct_pytorch.quantization.dtypes.int_impl import scale_u64_to_fp32

INT = "int"
MXFP = "mxfp"

_DYNAMIC = "_DYNAMIC"


@dataclass(frozen=True)
class VLLMQuantTypeSpec:
    """Inputs that determine one vllm-ascend quant_type string."""

    quant_dtype: str
    w_bits: int | None
    a_bits: int
    algo_names: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(
            self,
            "algo_names",
            tuple(sorted({name for name in self.algo_names if name})),
        )


# vllm-ascend registry keys (0.30.0rc2 / v41) override the local naming rule.
VLLM_ASCEND_TYPE_MAPPING = {
    VLLMQuantTypeSpec(INT, 8, 8): "W8A8_DYNAMIC",
    VLLMQuantTypeSpec(INT, 8, 16): "W8A16",
    VLLMQuantTypeSpec(INT, 4, 16): "W4A16",
    VLLMQuantTypeSpec(INT, 4, 4): "W4A4_DYNAMIC",
    VLLMQuantTypeSpec(INT, 4, 4, ("FLATQUANT",)): "W4A4_FLATQUANT_DYNAMIC",
    VLLMQuantTypeSpec(MXFP, 4, 8): "W4A8_MXFP",
    VLLMQuantTypeSpec(MXFP, 8, 8): "W8A8_MXFP8",
    VLLMQuantTypeSpec(MXFP, 4, 4): "W4A4_MXFP4",
    VLLMQuantTypeSpec(MXFP, 4, 16): "W4A16_MXFP4",
    VLLMQuantTypeSpec(MXFP, 4, 4, ("FLATQUANT",)): "W4A4_MXFP4_FLATQUANT",
}


def _build_cache_quant_type(spec: VLLMQuantTypeSpec) -> str:
    token = (
        "INT" if spec.quant_dtype == INT else f"{spec.quant_dtype.upper()}{spec.a_bits}"
    )
    kind = "_".join(spec.algo_names) or "DYNAMIC"
    return f"CACHE_A{spec.a_bits}_{token}_{kind}"


def build_quant_type(spec: VLLMQuantTypeSpec) -> str:
    """Return the vllm-ascend quant_type for one quantization spec."""
    if spec.w_bits == 16:
        return "FLOAT"
    if spec.w_bits is None and spec.a_bits == 16:
        return "FLOAT"

    mapped = VLLM_ASCEND_TYPE_MAPPING.get(spec)
    if mapped is not None:
        return mapped

    if spec.w_bits is None:
        return _build_cache_quant_type(spec)

    algorithm_suffix = "".join(f"_{name}" for name in spec.algo_names)
    if spec.quant_dtype == INT:
        dynamic = _DYNAMIC if spec.a_bits < 16 else ""
        return f"W{spec.w_bits}A{spec.a_bits}{algorithm_suffix}{dynamic}"

    return (
        f"W{spec.w_bits}A{spec.a_bits}_"
        f"{spec.quant_dtype.upper()}{spec.w_bits}{algorithm_suffix}"
    )


def adapt_blockwise_payload(
    payload: dict[str, torch.Tensor],
    spec: VLLMQuantTypeSpec,
) -> dict[str, torch.Tensor]:
    """Adapt one raw exporter payload to the vllm-ascend checkpoint contract."""
    payload = {key: value for key, value in payload.items() if value is not None}
    if "qweight" in payload:
        payload["weight"] = payload.pop("qweight")
    if spec.quant_dtype == INT and spec.w_bits == 4 and "weight_scale" in payload:
        payload["weight_scale"] = scale_u64_to_fp32(payload["weight_scale"])
    if (
        spec.quant_dtype == INT
        and spec.w_bits is not None
        and spec.w_bits < 16
        and "weight_scale" in payload
    ):
        payload.setdefault("weight_offset", torch.zeros_like(payload["weight_scale"]))
    return payload
