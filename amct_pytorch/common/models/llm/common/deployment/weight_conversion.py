# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

"""Build and execute standalone jobs from checkpoint metadata and deploy selection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from ..weight_path_validation import collect_safetensors_files, resolve_safetensors_path
from .deploy_selection import ResolvedDeployPlan
from .schemes import QuantSpec
from .weight_conversion_graph import CONVERSION_EDGES, shortest_weight_path
from .weight_conversion_types import (
    BF16,
    FP32,
    HIFP8,
    INT4,
    INT8,
    MXFP4,
    MXFP8,
    SourceCheckpointPlan,
    TensorOutput,
    TensorRef,
    WeightConversionJob,
    WeightFormat,
    WeightPayload,
    WeightReadPlan,
)
from .weight_dequantization import ue8m0_codes

_TORCH_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "I8": torch.int8,
    "U64": torch.uint64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.float8_e8m0fnu,
}
_TARGET_MX = {4: MXFP4, 8: MXFP8}
_TARGET_INT = {4: INT4, 8: INT8}
_AUX_SUFFIX = {
    "block_scale": ".weight_scale",
    "channel_scale": ".weight_scale",
    "weight_offset": ".weight_offset",
    "weight_bias": ".weight_bias",
    "amax": ".weight_amax",
    "outer_scale_denominator": ".weight_outer_scale_denominator",
}


def _target_for_spec(spec):
    if spec.quant_dtype == "mxfp" and spec.weight_bits in _TARGET_MX:
        return _TARGET_MX[spec.weight_bits]
    if spec.quant_dtype == "int" and spec.weight_bits in _TARGET_INT:
        return _TARGET_INT[spec.weight_bits]
    if spec.quant_dtype == "hifp" and spec.weight_bits == 8:
        return HIFP8
    raise ValueError(
        f"Unsupported weight conversion target: {spec.quant_dtype}/W{spec.weight_bits}"
    )


def _output_contract(source, target):
    name = source.logical_name
    rows, cols = source.logical_shape
    if target in (BF16, FP32):
        return {"weight": TensorOutput(name, target.element_encoding, (rows, cols))}
    if target == INT8:
        prefix = name.removesuffix(".weight")
        return {
            "weight": TensorOutput(name, "I8", (rows, cols)),
            "channel_scale": TensorOutput(prefix + ".weight_scale", "BF16", (rows, 1)),
            "weight_offset": TensorOutput(prefix + ".weight_offset", "BF16", (rows, 1)),
        }
    if target == INT4:
        if rows % 2:
            raise ValueError(
                f"Target {target.kind} requires logical output rows divisible by 2: {rows}"
            )
        prefix = name.removesuffix(".weight")
        return {
            "weight": TensorOutput(name, "I8", (rows // 2, cols)),
            "channel_scale": TensorOutput(prefix + ".weight_scale", "U64", (rows, 1)),
            "weight_bias": TensorOutput(prefix + ".weight_bias", "F32", (rows,)),
        }
    if target == HIFP8:
        prefix = name.removesuffix(".weight")
        return {
            "weight": TensorOutput(name, "U8", (rows, cols)),
            "channel_scale": TensorOutput(prefix + ".weight_scale", "F32", (rows, 1)),
        }
    if target in (MXFP4, MXFP8):
        if cols % 32:
            raise ValueError(
                f"Target {target.kind} requires a logical input width divisible by 32: {cols}"
            )
        packed = target == MXFP4
        return {
            "weight": TensorOutput(
                name,
                "U8" if packed else "F8_E4M3",
                (rows, cols // 2 if packed else cols),
            ),
            "block_scale": TensorOutput(
                name.removesuffix(".weight") + ".weight_scale", "U8", (rows, cols // 32)
            ),
        }
    return {
        "weight": TensorOutput(name, source.weight.storage_dtype, source.weight.shape),
        **{
            role: TensorOutput(
                name.removesuffix(".weight") + _AUX_SUFFIX[role],
                ref.storage_dtype,
                ref.shape,
            )
            for role, ref in source.auxiliary.items()
        },
    }


def plan_weight_conversion(
    source: WeightReadPlan,
    target_format: WeightFormat,
    *,
    quant_spec: QuantSpec | None = None,
) -> WeightConversionJob:
    """Plan a single job and enforce the target layout before loading tensor data."""
    try:
        if quant_spec is not None and _target_for_spec(quant_spec) != target_format:
            raise ValueError("QuantSpec conflicts with target weight format")
        steps = shortest_weight_path(
            source.source_format, target_format, source.logical_shape
        )
        output = _output_contract(source, target_format)
    except ValueError as exc:
        raise ValueError(f"{source.logical_name}: {exc}") from exc
    return WeightConversionJob(source, target_format, quant_spec, steps, output)


def _can_passthrough_weight(
    name: str,
    read: WeightReadPlan,
    target: WeightFormat,
) -> bool:
    """判断未选中的逻辑权重是否为可直接原样透传的恒等权重。

    恒等权重指输出与源磁盘张量逐字节一致、无需执行 0 跳转换任务的权重，需同时满足：
    1. 格式恒等且非打包：源格式与目标格式一致（如 BF16/FP32），且物理存储 dtype 一致；
    2. 形状与范围恒等：无切片/解包（selection 为空），物理存储形状与 2-D 逻辑形状一致；
    3. 键名与依赖恒等：物理键、索引键与逻辑键一致（无改名），且不依赖辅助张量。
    """
    ref = read.weight
    return (
        read.source_format == target
        and target.packing == "plain"
        and ref.storage_dtype == target.element_encoding
        and not ref.selection
        and len(ref.storage_shape) == 2
        and ref.storage_shape == read.logical_shape
        and ref.key == name == read.logical_name
        and not read.auxiliary
    )


def attach_weight_conversion_jobs(
    plan: ResolvedDeployPlan,
    source: SourceCheckpointPlan,
    *,
    hifp8_groups=None,
    unselected_mxfp4_format=None,
    requantize_formats=(),
) -> ResolvedDeployPlan:
    """结合选层规划转换任务，并将未选中的恒等权重（BF16/FP32）路由至透传写出。"""
    if source.diagnostics:
        key, reason = next(iter(source.diagnostics.items()))
        raise ValueError(
            f"Cannot plan batch with {len(source.diagnostics)} source diagnostic(s). {key}: {reason}"
        )
    for name in plan.module_schemes:
        key = name + ".weight"
        if key not in source.weights:
            raise ValueError(f"{key}: No logical weight in source checkpoint plan")
    jobs = {}
    passthrough = dict(source.passthrough_tensors)
    for name, read in source.weights.items():
        scheme = plan.module_schemes.get(name.removesuffix(".weight"))
        spec = scheme.spec if scheme is not None else None
        if spec is None:
            target = FP32 if read.source_format == FP32 else BF16
            if read.source_format == MXFP4 and unselected_mxfp4_format is not None:
                target = unselected_mxfp4_format
            if _can_passthrough_weight(name, read, target):
                if name in passthrough:
                    raise ValueError(
                        f"{name}: Identity weight collides with existing passthrough tensor"
                    )
                passthrough[name] = read.weight
                continue
        else:
            try:
                target = _target_for_spec(spec)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        job = plan_weight_conversion(read, target, quant_spec=spec)
        if (
            spec is not None
            and target == read.source_format
            and target in requantize_formats
        ):
            # Some exporters recompute scaling even for identical source/target encodings.
            steps = shortest_weight_path(
                target, BF16, read.logical_shape
            ) + shortest_weight_path(BF16, target, read.logical_shape)
            job = replace(job, steps=steps)
        if target == HIFP8 and hifp8_groups is not None:
            groups = hifp8_groups(name.removesuffix(".weight"), read.logical_shape)
            if type(groups) is not int or groups <= 0 or read.logical_shape[0] % groups:
                raise ValueError(f"{name}: invalid HiFP8 groups {groups}")
            job = replace(job, hifp8_groups=groups)
        jobs[name] = job
    return replace(
        plan,
        weight_conversion_jobs=jobs,
        passthrough_tensors=passthrough,
    )


def _read_from_handle(handle, ref: TensorRef) -> torch.Tensor:
    view = handle.get_slice(ref.key)
    if (
        view.get_dtype() != ref.storage_dtype
        or tuple(view.get_shape()) != ref.storage_shape
    ):
        raise ValueError(f"Header no longer matches the plan for {ref.shard}:{ref.key}")
    if not ref.selection:
        return handle.get_tensor(ref.key)
    physical, strides = [], []
    for part in ref.selection:
        if isinstance(part, slice):
            if part.step is not None and part.step <= 0:
                raise ValueError(f"Expected a positive slice stride for {ref.key}")
            physical.append(slice(part.start, part.stop))
            strides.append(slice(None, None, part.step))
        else:
            physical.append(part)
    data = view[tuple(physical)]
    return data[tuple(strides)].contiguous()


def read_tensor_ref(
    model_dir: Path, ref: TensorRef, allowed=None, *, open_shards=None
) -> torch.Tensor:
    """Read the physical slice of one projection, verifying its planned header."""
    if open_shards is not None and ref.shard in open_shards:
        return _read_from_handle(open_shards[ref.shard], ref)
    if allowed is None:
        allowed = collect_safetensors_files(model_dir)
    path = resolve_safetensors_path(model_dir, ref.shard, allowed)
    with safe_open(path, framework="pt", device="cpu") as handle:
        return _read_from_handle(handle, ref)


def execute_weight_conversion(
    model_dir: Path,
    job: WeightConversionJob,
    *,
    allowed=None,
    open_shards=None,
) -> dict[str, torch.Tensor]:
    """Load and convert just the tensors consumed by this one logical weight."""
    read = job.source
    cached_shards = open_shards or ()
    if allowed is None and any(
        ref.shard not in cached_shards
        for ref in (read.weight, *read.auxiliary.values())
    ):
        allowed = collect_safetensors_files(model_dir)
    try:
        payload = WeightPayload(
            read_tensor_ref(model_dir, read.weight, allowed, open_shards=open_shards),
            {
                role: read_tensor_ref(model_dir, ref, allowed, open_shards=open_shards)
                for role, ref in read.auxiliary.items()
            },
        )
        current = read.source_format
        for edge_id in job.steps:
            edge = CONVERSION_EDGES[edge_id]
            if not edge.accepts(current, read.logical_shape):
                raise ValueError(f"Inapplicable conversion edge {edge_id}")
            if edge.target == HIFP8 and job.hifp8_groups > 1:
                # Pack corresponding rows together, then restore physical row order.
                groups = job.hifp8_groups
                rows, cols = read.logical_shape
                rank = rows // groups
                merged = (
                    payload.weight.reshape(groups, rank, cols)
                    .transpose(0, 1)
                    .flatten(1)
                )
                packed = edge.execute(
                    WeightPayload(merged), current, tuple(merged.shape)
                )
                codes = (
                    packed.weight.reshape(rank, groups, cols)
                    .transpose(0, 1)
                    .reshape(rows, cols)
                )
                payload = WeightPayload(
                    codes,
                    {
                        "channel_scale": packed.auxiliary["channel_scale"].repeat(
                            groups, 1
                        )
                    },
                )
            else:
                payload = edge.execute(payload, current, read.logical_shape)
            current = edge.target
        if current != job.target_format:
            raise ValueError(
                f"Path terminates at {current.kind}, expected {job.target_format.kind}"
            )
        tensors = {"weight": payload.weight, **payload.auxiliary}
        if current in (MXFP4, MXFP8):
            tensors["block_scale"] = ue8m0_codes(tensors["block_scale"])
            if current == MXFP4:
                tensors["weight"] = tensors["weight"].view(torch.uint8)
        result = {}
        for role, contract in job.output.items():
            tensor = tensors[role]
            if (
                tensor.dtype != _TORCH_DTYPES[contract.dtype]
                or tuple(tensor.shape) != contract.shape
            ):
                raise ValueError(
                    f"Output {contract.key} violates dtype/shape contract {contract}"
                )
            result[contract.key] = tensor.contiguous()
        return result
    except (KeyError, OSError, RuntimeError, SafetensorError, ValueError) as exc:
        raise ValueError(f"{read.logical_name}: {exc}") from exc
