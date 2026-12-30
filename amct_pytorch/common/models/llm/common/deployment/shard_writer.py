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

"""Shard-level writer integrating per-weight conversion with bounded open_shards."""

from __future__ import annotations

import copy
import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm

from ..weight_path_validation import collect_safetensors_files, resolve_safetensors_path
from .weight_conversion import execute_weight_conversion
from .weight_conversion_types import (
    SourceCheckpointPlan,
    WeightConversionJob,
    WeightReadPlan,
    unconsumed_tensors,
)

MAX_OPEN_SHARDS = 16


@dataclass(frozen=True)
class ShardWriteResult:
    """Aggregated routing and statistics returned after writing converted shards."""

    weight_map: dict[str, str]
    quantized_modules: frozenset[str]
    tensor_bytes: int


def derive_passthrough_map(
    original_weight_map: Mapping[str, str],
    weight_reads: Iterable[WeightReadPlan],
) -> dict[str, str]:
    """Return physical checkpoint entries not consumed by any planned weight read."""
    return unconsumed_tensors(original_weight_map, weight_reads)


def build_logical_weight_map(
    original_weight_map: Mapping[str, str],
    source_plan: SourceCheckpointPlan,
) -> tuple[dict[str, str], dict[str, str]]:
    """Split physical checkpoint keys into logical selection keys and passthrough keys.

    This is the pre-selection partition. Use the resolved plan's passthrough_map
    for writing, since unselected identity weights (whole BF16/FP32 matrices)
    may also be copied directly.

    Consumed source auxiliary tensors (e.g. ``.weight_scale_inv``, ``.scale``,
    ``*_amax``) are excluded from both returned maps because they are read by
    ``execute_weight_conversion`` and must neither participate in JSON selection
    nor be copied verbatim into output shards.
    """
    passthrough_map = derive_passthrough_map(
        original_weight_map, source_plan.weights.values()
    )
    logical_weight_map = dict(passthrough_map)
    for logical_key, read in source_plan.weights.items():
        if logical_key in logical_weight_map:
            raise ValueError(
                f"Logical weight key {logical_key!r} collides with a passthrough tensor"
            )
        logical_weight_map[logical_key] = read.weight.shard
    return logical_weight_map, passthrough_map


def convert_and_write_shard(
    model_dir: Path,
    output_dir: Path,
    source_file: str,
    shard_jobs: Sequence[WeightConversionJob],
    passthrough_keys: Sequence[str],
    *,
    allowed=None,
    max_open_shards: int = MAX_OPEN_SHARDS,
) -> ShardWriteResult:
    """Convert all logical weights owned by one shard and copy its passthrough tensors.

    Keeps the owner shard handle pinned and caches up to ``max_open_shards - 1``
    cross-shard dependency handles in ``open_shards``. Any dependencies beyond
    that bound automatically fall back to on-demand opens inside
    ``execute_weight_conversion``.
    """
    if max_open_shards < 1:
        raise ValueError(f"max_open_shards must be >= 1, got {max_open_shards}")
    if not isinstance(source_file, str) or Path(source_file).name != source_file:
        raise ValueError(
            f"source_file must be a local shard filename, got {source_file!r}"
        )
    if not shard_jobs and not passthrough_keys:
        return ShardWriteResult({}, frozenset(), 0)

    root = Path(model_dir)
    if allowed is None:
        allowed = collect_safetensors_files(root)

    aux_shards = sorted(
        {
            ref.shard
            for job in shard_jobs
            for ref in (job.source.weight, *job.source.auxiliary.values())
            if ref.shard != source_file
        }
    )
    shards_to_open = [source_file, *aux_shards[: max_open_shards - 1]]

    output_tensors: dict[str, torch.Tensor] = {}
    quantized_modules: set[str] = set()

    def _put(key: str, tensor: torch.Tensor) -> None:
        if key in output_tensors:
            raise ValueError(
                f"Duplicate output tensor key {key!r} while writing shard {source_file}"
            )
        output_tensors[key] = tensor

    with ExitStack() as stack, torch.inference_mode():
        open_shards = {
            name: stack.enter_context(
                safe_open(
                    str(resolve_safetensors_path(root, name, allowed)),
                    framework="pt",
                    device="cpu",
                )
            )
            for name in shards_to_open
        }
        for job in sorted(shard_jobs, key=lambda item: item.source.logical_name):
            converted = execute_weight_conversion(
                root, job, allowed=allowed, open_shards=open_shards
            )
            for out_key, out_tensor in converted.items():
                _put(out_key, out_tensor)
            if job.quant_spec is not None:
                quantized_modules.add(job.source.logical_name.removesuffix(".weight"))
        owner_handle = open_shards[source_file]
        for phys_key in sorted(passthrough_keys):
            _put(phys_key, owner_handle.get_tensor(phys_key).contiguous())

    if not output_tensors:
        return ShardWriteResult({}, frozenset(), 0)

    destination = Path(output_dir) / source_file
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        save_file(output_tensors, str(temporary), metadata={"format": "pt"})
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    tensor_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in output_tensors.values()
    )
    return ShardWriteResult(
        dict.fromkeys(output_tensors, source_file),
        frozenset(quantized_modules),
        tensor_bytes,
    )


def write_converted_shards(
    model_dir: Path,
    output_dir: Path,
    jobs: Mapping[str, WeightConversionJob],
    passthrough_map: Mapping[str, str],
    *,
    allowed=None,
    max_open_shards: int = MAX_OPEN_SHARDS,
    show_progress: bool = True,
) -> ShardWriteResult:
    """Write every non-empty shard sequentially, keeping host memory bounded."""
    root = Path(model_dir)
    if allowed is None:
        allowed = collect_safetensors_files(root)

    jobs_by_shard: dict[str, list[WeightConversionJob]] = defaultdict(list)
    for job in jobs.values():
        jobs_by_shard[job.source.weight.shard].append(job)

    passthrough_by_shard: dict[str, list[str]] = defaultdict(list)
    for phys_key, shard in passthrough_map.items():
        passthrough_by_shard[shard].append(phys_key)

    shard_names = sorted(set(jobs_by_shard) | set(passthrough_by_shard))
    iterator = (
        tqdm(shard_names, desc="Tensor convert...") if show_progress else shard_names
    )

    updated_weight_map: dict[str, str] = {}
    quantized_modules: set[str] = set()
    total_bytes = 0

    for source_file in iterator:
        result = convert_and_write_shard(
            root,
            Path(output_dir),
            source_file,
            jobs_by_shard.get(source_file, ()),
            passthrough_by_shard.get(source_file, ()),
            allowed=allowed,
            max_open_shards=max_open_shards,
        )
        overlap = updated_weight_map.keys() & result.weight_map.keys()
        if overlap:
            raise ValueError(
                f"Output tensors appeared in multiple shards: {sorted(overlap)[:10]}"
            )
        updated_weight_map.update(result.weight_map)
        quantized_modules.update(result.quantized_modules)
        total_bytes += result.tensor_bytes

    return ShardWriteResult(
        updated_weight_map, frozenset(quantized_modules), total_bytes
    )


def strip_source_quantization_config(
    source_config_path: Path,
    output_config_path: Path,
) -> bool:
    """Remove source quantization_config and expert_dtype from output config.json.

    Returns True when output config.json was rewritten, or False when the source
    config had neither field (preserving BF16 source config byte-for-byte).
    """
    raw = json.loads(Path(source_config_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return False
    source_fields = ("quantization_config", "expert_dtype")
    has_root = any(field in raw for field in source_fields)
    text = raw.get("text_config")
    has_text = isinstance(text, dict) and any(field in text for field in source_fields)
    if not has_root and not has_text:
        return False

    cleaned = copy.deepcopy(raw)
    for field in source_fields:
        cleaned.pop(field, None)
    if isinstance(cleaned.get("text_config"), dict):
        for field in source_fields:
            cleaned["text_config"].pop(field, None)

    target = Path(output_config_path)
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return True
