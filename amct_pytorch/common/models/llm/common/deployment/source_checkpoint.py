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

"""Inspect indexed SafeTensors metadata without loading model weights."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol

from safetensors import safe_open

from ..weight_path_validation import collect_safetensors_files, resolve_safetensors_path
from .weight_conversion_types import (
    BF16,
    FP32,
    SCALE_SUFFIXES,
    LogicalProjection,
    SourceCheckpointPlan,
    TensorRef,
    WeightReadPlan,
    unconsumed_tensors,
)


class SourceLayoutAdapter(Protocol):
    def iter_projections(
        self, config: Mapping[str, object], tensors: Mapping[str, TensorRef]
    ) -> Iterable[LogicalProjection]: ...


_WEIGHT_DTYPES = {
    "E2M1": {"I8", "U8"},
    "F8_E4M3": {"F8_E4M3"},
    "BF16": {"BF16"},
    "F32": {"F32"},
}
_SCALE_DTYPES = {
    "UE8M0": {"F8_E8M0", "U8"},
    "float": {"BF16", "F32"},
    "F8_E4M3": {"F8_E4M3"},
}
_FLOAT_FORMATS = {"BF16": BF16, "F32": FP32}

# 阶段 1 透传看护常量：集中维护低精度 dtype、量化辅助/权重后缀与合法透传 dtype。
LOW_PRECISION_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "F8_E8M0", "I8", "U8"})

# 带明确量化限定词的无歧义辅助后缀（不含裸 ".scale"）：
# - 功能：规则 1 无条件拦截未消费的孤儿量化辅助张量（与 dtype 无关），防止废弃或配对失败
#   的辅助参数混入透传；
# - 覆盖范围：含 weight_/input_/quant_/deq_ 限定词的 scale、amax、offset、bias 与外层分母
#   后缀（排除宽泛 "_scale" 与裸 ".scale"，避免误拦 hc_scale、q_l2_clip.scale 等模型自有参数）。
EXPLICIT_QUANT_AUX_SUFFIXES = (
    *(suffix for suffix in SCALE_SUFFIXES if suffix != ".scale"),
    "_weight_scale",
    "_weight_scale_inv",
    "_weight_amax",
    ".weight_amax",
    "_weight_outer_scale_denominator",
    ".weight_outer_scale_denominator",
    ".weight_offset",
    ".weight_bias",
    ".input_scale",
    ".input_offset",
    ".quant_bias",
    ".deq_scale",
)

# 存在命名歧义的裸量化辅助后缀：
# - 功能：仅当同模块在全量 tensors 中存在配对权重键（stem + QUANT_WEIGHT_SUFFIXES）时，
#   才由规则 1 判定为孤儿量化辅助张量并提前报错；若无配对权重，则继续流转至规则 2（低精度
#   dtype 仍兜底拦截）和规则 3（高精度浮点自有参数如 q_l2_clip.scale 合法透传）；
# - 覆盖范围：裸 ".scale" 后缀。
PAIRED_QUANT_AUX_SUFFIXES = (".scale",)

QUANT_WEIGHT_SUFFIXES = (
    ".weight",
    ".weight_packed",
    ".qweight",
    ".w13_weight",
    ".w2_weight",
)
PASSTHROUGH_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
PASSTHROUGH_BUFFER_DTYPES = frozenset({"BOOL", "I16", "I32", "I64"})
ALLOWED_PASSTHROUGH_DTYPES = PASSTHROUGH_FLOAT_DTYPES | PASSTHROUGH_BUFFER_DTYPES


def _json_object(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _read_tensor_headers(root, weight_map, extra_shards, *, full_index):
    """扫描 SafeTensors 分片头，登记张量的物理存储信息并核对索引。

    扫描只读取物理键、存储 dtype 和完整存储形状。按完整索引扫描时，
    双向核对索引与分片头。按显式子集扫描时，只打开映射列出的分片，
    并且只登记其中列出的物理键。

    Args:
        root (str | Path): 模型目录。分片必须是目录直属的 SafeTensors 文件。
        weight_map (Mapping[str, str] | None): 从物理张量键到分片文件名的映射。
            文件名仅含 basename。传入 None 时，普通分片必须恰好有一个，
            该分片的全部物理键都会接受检查。
        extra_shards (Iterable[str]): 模型 layout 声明的补充分片文件名，
            例如 mtp.safetensors。默认扫描会纳入补充分片未登记在索引中的键。
        full_index (bool): 为 True 时，将 weight_map 视为完整索引并扫描全部分片。
            为 False 时，按显式子集或无索引的单普通分片模式扫描。

    Returns:
        tuple[dict[str, TensorRef], dict[str, str]]: (headers, diagnostics)。
            headers 将通过检查的物理键映射到 TensorRef，包含分片名、物理键、
            存储 dtype 和完整存储形状。无索引模式与补充分片可贡献未登记的键。
            diagnostics 将存在索引漏列、分片内缺键、分片归属冲突或重复的物理键
            映射到原因。带诊断的键会从 headers 中移除。
    """
    allowed = collect_safetensors_files(root)
    available = {path.name for path in allowed}
    extras = available.intersection(extra_shards)
    by_shard = defaultdict(set)
    if weight_map is None:
        main = available - extras
        if len(main) != 1:
            raise ValueError(
                "A sharded checkpoint requires model.safetensors.index.json"
            )
        by_shard[main.pop()] = None
    else:
        for key, shard in weight_map.items():
            if (
                not isinstance(key, str)
                or not key
                or not isinstance(shard, str)
                or Path(shard).name != shard
            ):
                raise ValueError(f"Invalid SafeTensors index entry {key!r}: {shard!r}")
            by_shard[shard].add(key)
    # 显式 weight_map（包括空映射）是分片和物理键的白名单。补充分片仅在默认扫描时自动纳入。
    if full_index or weight_map is None:
        for shard in available if full_index else extras:
            by_shard.setdefault(shard, None)
    headers, diagnostics = {}, {}
    # by_shard 记录每个分片要求检查的物理键。None 表示采用分片头中的全部键。
    for shard, keys in sorted(by_shard.items()):
        path = resolve_safetensors_path(root, shard, allowed)
        with safe_open(path, framework="pt", device="cpu") as handle:
            found = set(handle.keys())  # 该分片头声明的全部物理张量键。
            if keys is None:
                keys = found
            # 检查索引要求的物理键是否缺失于指定分片。
            for key in sorted(keys - found):
                diagnostics.setdefault(
                    key,
                    f"Index assigns {key} to {shard}, but the shard has no such tensor",
                )
            for key in sorted(found if full_index else keys & found):
                if full_index:
                    owner = weight_map.get(key)
                    if owner is None and shard not in extras:
                        diagnostics[key] = (
                            f"{shard}:{key} is missing from the checkpoint index"
                        )
                        continue
                    if owner is not None and owner != shard:
                        diagnostics[key] = (
                            f"Found {key} in {shard}, but the index assigns it to {owner}"
                        )
                        continue
                if key in headers:
                    diagnostics[key] = (
                        f"Tensor appears in both {headers[key].shard} and {shard}"
                    )
                    continue
                # get_slice() 返回 SafeTensors 的切片对象。这里仅查询存储元数据，
                # 例如打包 FP4 的 I8/U8 dtype 和打包后的形状。
                tensor = handle.get_slice(key)
                headers[key] = TensorRef(
                    shard, key, tensor.get_dtype(), tuple(tensor.get_shape())
                )
    # An ambiguous auxiliary reference must also invalidate its dependent projections.
    for key in diagnostics:
        headers.pop(key, None)
    return headers, diagnostics


def _read_plan(projection):
    if projection.problem:
        raise ValueError(projection.problem)
    weight = projection.weight
    fmt = projection.format_hint or _FLOAT_FORMATS.get(weight.storage_dtype)
    if fmt is None or weight.storage_dtype not in _WEIGHT_DTYPES.get(
        fmt.element_encoding, ()
    ):
        raise ValueError(
            f"Weight dtype {weight.storage_dtype} conflicts with format {fmt}"
        )
    if len(weight.shape) != 2 or min(weight.shape) <= 0:
        raise ValueError(f"Expected a nonempty 2-D weight, found {weight.shape}")
    rows, cols = weight.shape
    logical_shape = (rows, cols * (2 if fmt.packing == "low_nibble_first" else 1))
    if (
        projection.expected_shape is not None
        and logical_shape != projection.expected_shape
    ):
        raise ValueError(
            f"Weight shape {logical_shape} conflicts with {projection.expected_shape}"
        )
    auxiliary = {}
    if fmt.block_shape is not None:
        scale = projection.auxiliary.get("block_scale")
        if scale is None:
            raise ValueError("Missing block_scale tensor")
        grid = tuple(-(-n // b) for n, b in zip(logical_shape, fmt.block_shape))
        if (
            scale.storage_dtype not in _SCALE_DTYPES.get(fmt.scale_encoding, ())
            or scale.shape != grid
        ):
            raise ValueError(
                f"{scale.key}: expected {fmt.scale_encoding} scale grid {grid}, got {scale.storage_dtype} {scale.shape}"
            )
        auxiliary["block_scale"] = scale
    if fmt.scale_rule == "amax_over_denominator":
        for role in ("amax", "outer_scale_denominator"):
            ref = projection.auxiliary.get(role)
            if ref is None or ref.storage_dtype != "F32" or ref.shape not in ((), (1,)):
                raise ValueError(f"Expected an FP32 scalar for {role}")
            auxiliary[role] = ref
    return WeightReadPlan(
        projection.logical_name,
        logical_shape,
        projection.module_role,
        fmt,
        weight,
        auxiliary,
        (*projection.evidence, f"{weight.shard}:{weight.storage_dtype}"),
    )


def _is_unconsumed_quant_aux(key: str, all_tensors: Mapping[str, TensorRef]) -> bool:
    if key.endswith(EXPLICIT_QUANT_AUX_SUFFIXES):
        return True
    for suffix in PAIRED_QUANT_AUX_SUFFIXES:
        if key.endswith(suffix):
            stem = key[: -len(suffix)]
            if any(
                stem + weight_suffix in all_tensors
                for weight_suffix in QUANT_WEIGHT_SUFFIXES
            ):
                return True
    return False


def _guard_unconsumed_passthrough(
    unconsumed: Mapping[str, TensorRef],
    *,
    all_tensors: Mapping[str, TensorRef],
    exempt_keys: set[str],
    already_diagnosed_keys: set[str],
    diagnostics: dict[str, str],
) -> dict[str, TensorRef]:
    """核验未被投影消费的物理张量，过滤可安全透传的参数并提前阻断异常项。

    校验顺序与分工：
    - 规则 1（量化辅助后缀看护）：校验目标为未消费的孤儿量化辅助张量（无歧义辅助后缀
      直接拦截；裸 ".scale" 仅在同模块存在配对权重时拦截，不论其 dtype 是否为浮点），
      防止废弃或配对失败的辅助张量被透传；
    - 规则 2（低精度 dtype 通用兜底）：校验目标为所有未消费的低精度张量（不依赖
      后缀穷举），拦截已知权重后缀及未 cover 新后缀的低精度张量误入透传；
    - 规则 3（合法参数放行与未知 dtype 拦截）：过滤放行常规高精度浮点（含无配对权重的
      自有参数如 q_l2_clip.scale）及 BOOL/I16/I32/I64 buffer 进入透传集合，其余未知
      存储 dtype 提前报错。
    """
    passthrough: dict[str, TensorRef] = {}
    for key, ref in unconsumed.items():
        if key in already_diagnosed_keys:
            continue
        if key in exempt_keys:
            passthrough[key] = ref
            continue
        # 规则 1：拦截未消费的孤儿量化辅助后缀张量（与 dtype 无关）。
        if _is_unconsumed_quant_aux(key, all_tensors):
            diagnostics[key] = (
                f"Unconsumed quantization auxiliary tensor {key} "
                f"(dtype={ref.storage_dtype}, shape={ref.storage_shape})"
            )
            continue
        # 规则 2：按低精度 dtype 兜底拦截未消费张量（覆盖已知权重后缀与未 cover 新后缀）。
        if ref.storage_dtype in LOW_PRECISION_DTYPES:
            if key.endswith(QUANT_WEIGHT_SUFFIXES):
                diagnostics[key] = "Low-precision tensor has no logical projection"
            else:
                diagnostics[key] = (
                    f"Unconsumed low-precision tensor with uncovered suffix: "
                    f"{key} (dtype={ref.storage_dtype}, shape={ref.storage_shape})"
                )
            continue
        # 规则 3：仅放行常规高精度浮点及非低精度 buffer，拦截不支持的未知存储 dtype。
        if ref.storage_dtype in ALLOWED_PASSTHROUGH_DTYPES:
            passthrough[key] = ref
        else:
            diagnostics[key] = (
                f"Unsupported passthrough tensor dtype {ref.storage_dtype}: {key}"
            )
    return passthrough


def inspect_source_checkpoint(
    model_dir: Path,
    *,
    layout_adapter: SourceLayoutAdapter | None = None,
    weight_map: Mapping[str, str] | None = None,
) -> SourceCheckpointPlan:
    """Resolve logical weights and record blocking diagnostics.

    A disk index is checked against all shard headers. An explicit weight_map
    restricts the scan to its listed shards and physical keys, including any
    supplemental shard keys the caller wants to inspect. Only complete scans
    invoke an adapter's optional iter_full_projections hook, including when
    there is just one unindexed shard.
    """
    root = Path(model_dir).resolve()
    config = _json_object(root / "config.json")
    sidecar_path = root / "hf_quant_config.json"
    sidecar = _json_object(sidecar_path) if sidecar_path.is_file() else {}
    index_path = root / "model.safetensors.index.json"
    full_scan = weight_map is None
    full_index = full_scan and index_path.is_file()
    if full_index:
        weight_map = _json_object(index_path).get("weight_map")
    if (full_index or weight_map is not None) and not isinstance(weight_map, Mapping):
        raise ValueError("weight_map must be a mapping")
    if layout_adapter is None:
        raise ValueError(
            "layout_adapter is required; pass ConfigSourceLayout.from_json(source_config)"
        )
    layout = layout_adapter
    tensors, diagnostics = _read_tensor_headers(
        root,
        weight_map,
        getattr(layout, "supplemental_shards", ()),
        full_index=full_index,
    )
    non_linear = getattr(layout, "non_linear_weight_keys", None)
    exempt_keys = non_linear(tensors) if callable(non_linear) else set()
    failed_phys_keys = set()
    weights = {}
    # Explicit weight maps are subsets, even if they happen to contain all keys.
    project = layout.iter_projections
    if full_scan:
        project = getattr(layout, "iter_full_projections", project)
    for projection in project(config, tensors):
        key = projection.logical_name
        if key in weights or key in diagnostics:
            removed = weights.pop(key, None)
            if removed is not None:
                failed_phys_keys.add(removed.weight.key)
            diagnostics.setdefault(key, "Duplicate logical weight")
            failed_phys_keys.add(projection.weight.key)
            continue
        try:
            weights[key] = _read_plan(projection)
        except ValueError as exc:
            diagnostics[key] = (
                f"{projection.weight.shard}:{projection.weight.key}: {exc}"
            )
            failed_phys_keys.add(projection.weight.key)
    # 先基于全量未消费物理张量（已排除主权重及其辅助张量）执行三层透传看护；
    # 仅主索引中的物理键参与阶段 1 透传，补充分片（如 mtp.safetensors）由逻辑投影独立处理。
    unconsumed = unconsumed_tensors(tensors, weights.values())
    passthrough = _guard_unconsumed_passthrough(
        unconsumed,
        all_tensors=tensors,
        exempt_keys=exempt_keys,
        already_diagnosed_keys=failed_phys_keys,
        diagnostics=diagnostics,
    )
    if weight_map is not None:
        passthrough = {k: ref for k, ref in passthrough.items() if k in weight_map}
    elif supplemental := set(getattr(layout, "supplemental_shards", ())):
        passthrough = {
            k: ref for k, ref in passthrough.items() if ref.shard not in supplemental
        }
    metadata = json.dumps(
        [config, sidecar, weight_map], sort_keys=True, default=dict
    ).encode()
    return SourceCheckpointPlan(
        hashlib.sha256(metadata).hexdigest(), weights, diagnostics, passthrough
    )
