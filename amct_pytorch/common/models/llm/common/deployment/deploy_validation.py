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

"""Validate Deployment artifacts using headers and one auxiliary tensor at a time."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    ResolvedDeployPlan,
)

from .schemes import (
    QUANT_SCHEMES,
    QuantScheme,
    QuantSpec,
    effective_schemes,
    get_quant_scheme,
)

_FLOAT_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}
_DTYPE_BYTES = {
    **_FLOAT_BYTES,
    "F8_E4M3": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
}


def _resolve_plan_module_schemes(plan) -> dict[str, QuantScheme] | None:
    module_schemes = getattr(plan, "module_schemes", None)
    if isinstance(module_schemes, Mapping) and module_schemes:
        return dict(module_schemes)
    specs = getattr(plan, "module_quant_specs", None)
    if isinstance(specs, Mapping) and specs:
        return {
            module: (
                spec
                if isinstance(spec, QuantScheme)
                else get_quant_scheme(
                    QuantSpec(spec.quant_dtype, spec.weight_bits, spec.activation_bits)
                )
            )
            for module, spec in specs.items()
        }
    return None


class _ShardArtifactObserver:
    """Read shard headers and check auxiliary tensors one shard at a time."""

    def __init__(self, root: Path, module_schemes: Mapping[str, QuantScheme]):
        self.root = Path(root)
        self.module_schemes = module_schemes
        self.dynamic = _dynamic_keys(module_schemes)
        self.shards: set[str] = set()
        self.headers: dict[str, tuple[str, list[int]]] = {}
        self.locations: dict[str, str] = {}
        self.total_bytes = 0
        self.error_counts: Counter[str] = Counter()
        self.errors: list[str] = []

    def _error(self, kind: str, message: str) -> None:
        self.error_counts[kind] += 1
        if len(self.errors) < 100:
            self.errors.append(message)

    def observe(self, filename: str) -> None:
        """Inspect one output shard header and verify dynamic auxiliary values."""
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Expected a local SafeTensors filename, got {filename!r}")
        self.shards.add(filename)
        path = self.root / filename
        if path.is_symlink():
            self._error("files", f"Symlink shard is not allowed: {path.name}")
            return
        try:
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                for name in shard.keys():  # noqa: SIM118
                    if name in self.headers:
                        self._error("duplicate", f"Duplicate tensor: {name}")
                    view = shard.get_slice(name)
                    dtype, shape = view.get_dtype(), view.get_shape()
                    self.headers[name] = (dtype, shape)
                    self.locations[name] = path.name
                    if dtype not in _DTYPE_BYTES:
                        self._error("dtype", f"Unsupported dtype {dtype}: {name}")
                    else:
                        self.total_bytes += math.prod(shape) * _DTYPE_BYTES[dtype]
                    if name in self.dynamic and name.endswith(
                        (".weight_scale", ".weight_offset")
                    ):
                        quant_dtype = self.module_schemes[
                            name.rsplit(".", 1)[0]
                        ].quant_dtype
                        if quant_dtype in {"int", "hifp"}:
                            tensor = shard.get_tensor(name)
                            if name.endswith(".weight_scale"):
                                valid = (
                                    torch.isfinite(tensor).all() and (tensor > 0).all()
                                )
                            else:
                                valid = (tensor == 0).all()
                            if not valid:
                                self._error(
                                    "values", f"Invalid auxiliary values: {name}"
                                )
                            del tensor
                        elif quant_dtype == "mxfp" and name.endswith(".weight_scale"):
                            tensor = shard.get_tensor(name)
                            if tensor.dtype != torch.uint8 or (tensor == 0xFF).any():
                                self._error(
                                    "values", f"Invalid MXFP UE8M0 scale values: {name}"
                                )
                            del tensor
        except (OSError, ValueError, SafetensorError) as exc:
            self._error("files", f"Cannot inspect {path.name}: {exc}")


def _dynamic_keys(module_schemes: Mapping[str, QuantScheme]) -> set[str]:
    return {
        module + suffix
        for module, scheme in module_schemes.items()
        for suffix in scheme.tensor_suffixes
    }


def validate_artifacts(output_dir: Path, plan: ResolvedDeployPlan) -> dict:
    """Return a passed/failed report; callers must reject a failed report."""
    root = Path(output_dir)
    counts = dict.fromkeys(
        (
            "missing",
            "extra",
            "duplicate",
            "mapping",
            "dtype",
            "shape",
            "values",
            "description",
            "metadata",
            "files",
        ),
        0,
    )
    errors = []

    def error(kind, message):
        counts[kind] += 1
        # Keep diagnostics bounded even for a corrupt full-model checkpoint.
        if len(errors) < 100:
            errors.append(message)

    report = {
        "status": "failed",
        "selected_modules": len(plan.selected_modules),
        "tensor_count": 0,
        "dynamic_tensor_count": 0,
        "float_tensor_count": 0,
        "total_tensor_bytes": 0,
        "error_counts": counts,
        "errors": errors,
        "contract": {},
        "artifacts": {
            "config": "config.json",
            "description": "quant_model_description.json",
            "index": "model.safetensors.index.json",
            "shards": [],
        },
    }
    try:
        module_schemes = _resolve_plan_module_schemes(plan)
        if not module_schemes:
            error("metadata", "Deployment artifact validation requires module_schemes")
            return report
        schemes = effective_schemes(module_schemes.values())
    except (AttributeError, TypeError, ValueError) as exc:
        error("metadata", str(exc))
        return report
    mixed = len(schemes) > 1
    if mixed:
        group_size = max(scheme.group_size for scheme in schemes)
        report["contract"] = {
            "quant_schemes": sorted(
                (scheme.quant_dtype, scheme.weight_bits, scheme.activation_bits)
                for scheme in schemes
            ),
            "group_size": group_size,
        }
        globals_ = {"group_size": group_size}
        quant_type = None
    else:
        scheme = schemes[0]
        globals_ = scheme.globals_dict()
        quant_type = scheme.model_quant_type
        report["contract"] = {
            "quant_dtype": scheme.quant_dtype,
            "weight_bits": scheme.weight_bits,
            "activation_bits": scheme.activation_bits,
            "model_quant_type": quant_type,
            "group_size": globals_["group_size"],
        }
    try:
        index = json.loads(
            (root / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        description = json.loads(
            (root / "quant_model_description.json").read_text(encoding="utf-8")
        )
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        weight_map = index["weight_map"]
        if not all(
            isinstance(data, dict) for data in (index, description, config, weight_map)
        ):
            raise ValueError("Expected JSON objects")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error("files", f"Cannot read artifact metadata: {exc}")
        return report

    for key, value in globals_.items():
        if (
            type(description.get(key)) is not type(value)
            or description.get(key) != value
        ):
            error("metadata", f"Invalid description field: {key}")
    if not mixed and schemes[0].quant_dtype == "int" and "optional" in description:
        error("metadata", "Rotation optional metadata must be absent")
    quantization_config = config.get("quantization_config")
    if quantization_config is not None:
        if not isinstance(quantization_config, dict):
            error("metadata", "config.json quantization_config must be an object")
        else:
            declared_type = quantization_config.get("model_quant_type")
            if not mixed and declared_type is not None and declared_type != quant_type:
                error(
                    "metadata",
                    "config.json model_quant_type conflicts with deployment plan: "
                    f"{declared_type!r} != {quant_type!r}",
                )
    if config.get("is_rot_used") not in (None, False):
        error("metadata", "config.json must not enable rotation")

    observed = _ShardArtifactObserver(root, module_schemes)
    for path in sorted(root.glob("*.safetensors")):
        observed.observe(path.name)
    dynamic = observed.dynamic
    headers, locations = observed.headers, observed.locations
    report["total_tensor_bytes"] = observed.total_bytes
    report["artifacts"]["shards"] = sorted(observed.shards)
    for kind, count in observed.error_counts.items():
        counts[kind] += count
    errors.extend(observed.errors[: 100 - len(errors)])
    actual_shards = set(report["artifacts"]["shards"])
    indexed_shards = set()
    for name, file_name in weight_map.items():
        if (
            not isinstance(file_name, str)
            or Path(file_name).name != file_name
            or not file_name.endswith(".safetensors")
        ):
            error(
                "files",
                f"Index entry {name} must reference a local shard filename: "
                f"{file_name!r}",
            )
            continue
        indexed_shards.add(file_name)
    for file_name in sorted(indexed_shards - actual_shards):
        error("files", f"Index references missing shard: {file_name}")
    for file_name in sorted(actual_shards - indexed_shards):
        error("files", f"Unreferenced shard in output directory: {file_name}")
    names = set(headers)
    if not names:
        error("missing", "No output tensors")
    unexpected_offsets = {
        module + ".weight_offset"
        for module, scheme in module_schemes.items()
        if ".weight_offset" not in scheme.tensor_suffixes
    } & names
    for name in sorted(unexpected_offsets):
        error("description", f"{quant_type} must not contain weight_offset: {name}")
    _DESCRIPTION_GLOBAL_FIELDS = frozenset(
        field for scheme in QUANT_SCHEMES.values() for field, _ in scheme.global_fields
    )
    description_globals = _DESCRIPTION_GLOBAL_FIELDS if mixed else frozenset()
    described = set(description) - (description_globals | set(globals_))
    for label, expected in (("index", set(weight_map)), ("description", described)):
        for name in sorted(expected - names):
            error("missing", f"{label} references missing tensor: {name}")
        for name in sorted(names - expected):
            error("extra", f"Tensor absent from {label}: {name}")
    for name in sorted(dynamic - names):
        error("missing", f"Missing quantized tensor: {name}")
    passthrough = getattr(plan, "passthrough_tensors", None) or {}
    for name in sorted(passthrough.keys() - names):
        error("missing", f"Missing passthrough tensor: {name}")
    for name in names:
        if weight_map.get(name) != locations[name]:
            error("mapping", f"Wrong shard mapping: {name}")
        scheme = module_schemes[name.rsplit(".", 1)[0]] if name in dynamic else None
        expected_type = scheme.model_quant_type if scheme else "FLOAT"
        if description.get(name) != expected_type:
            error("description", f"Wrong quantization type: {name}")
        dtype, shape = headers[name]
        if scheme is not None:
            expected_dtype = (
                scheme.weight_dtype if name.endswith(".weight") else scheme.scale_dtype
            )
            if dtype != expected_dtype:
                error("dtype", f"Wrong dynamic dtype: {name}")
        elif name in passthrough:
            # FLOAT 标识未量化。透传张量的实际类型和形状由源文件头决定。
            ref = passthrough[name]
            if dtype != ref.storage_dtype:
                error(
                    "dtype",
                    f"Wrong passthrough dtype for {name}: expected {ref.storage_dtype}, got {dtype}",
                )
            if tuple(shape) != ref.storage_shape:
                error(
                    "shape",
                    f"Wrong passthrough shape for {name}: expected {ref.storage_shape}, got {shape}",
                )
        elif dtype not in _FLOAT_BYTES:
            error("dtype", f"FLOAT tensor is not floating point: {name}")
        if name == "rot.weight" or name.endswith(
            (
                ".rot.weight",
                ".input_scale",
                ".input_offset",
                ".quant_bias",
                ".deq_scale",
            )
        ):
            error("description", f"Unexpected rotation/static parameter: {name}")
    for module, scheme in module_schemes.items():
        weight = headers.get(module + ".weight")
        if weight is None:
            continue
        shape = weight[1]
        if len(shape) != 2 or any(d <= 0 for d in shape):
            error("shape", f"Weight must be nonempty 2-D: {module}")
            continue
        # Stored MXFP4/HiF4 columns contain two logical weights per UINT8 element.
        input_size = shape[1] * (8 // scheme.weight_bits)
        for suffix in scheme.tensor_suffixes[1:]:
            auxiliary = headers.get(module + suffix)
            expected_shape = [shape[0], 1]
            if scheme.group_size:
                expected_shape = [shape[0], input_size // scheme.group_size]
            # AMCT HiF4 packs a 4-byte group scale: [out, groups, 4].
            if (
                scheme.quant_dtype == "hifp"
                and scheme.weight_bits == 4
                and suffix == ".scale"
            ):
                expected_shape = expected_shape + [4]
            if auxiliary is not None and list(auxiliary[1]) != expected_shape:
                error(
                    "shape",
                    f"Auxiliary must have shape {expected_shape}: {module + suffix}",
                )
        if scheme.group_size and input_size % scheme.group_size != 0:
            error(
                "shape",
                f"{scheme.model_quant_type} logical input size {input_size} "
                f"must be divisible by {scheme.group_size}: {module}",
            )
    try:
        text_config = (
            config.get("text_config")
            if isinstance(config.get("text_config"), dict)
            else config
        )
        main_layers = int(
            text_config.get("num_hidden_layers", config.get("num_hidden_layers", 0))
        )
        mtp_layers = int(
            text_config.get(
                "num_nextn_predict_layers", config.get("num_nextn_predict_layers", 0)
            )
        )
        mtp_prefixes = tuple(
            f"{prefix}{i}."
            for prefix in (
                "model.layers.",
                "model.language_model.layers.",
                "language_model.model.layers.",
            )
            for i in range(main_layers, main_layers + mtp_layers)
        )
        plan_mtp_modules = (
            plan.mtp.modules if getattr(plan, "mtp", None) is not None else frozenset()
        )
        for name in names:
            module_name = name.rsplit(".", 1)[0]
            is_mtp = (
                name.startswith(mtp_prefixes)
                or name.startswith(("mtp.", "model.mtp_layers."))
                or ".mtp." in name
                or ".mtp_layers." in name
                or module_name in plan_mtp_modules
            )
            if module_name in getattr(plan, "approved_mtp", ()) and name in dynamic:
                continue  # Already checked against the selected scheme above.
            if is_mtp and (name in dynamic or description.get(name) != "FLOAT"):
                error("description", f"MTP must remain FLOAT: {name}")
        if index.get("metadata", {}).get("total_size") != report["total_tensor_bytes"]:
            error("metadata", "Index total_size differs from actual tensor bytes")
    except (ValueError, TypeError, AttributeError) as exc:
        error("metadata", f"Invalid config/index metadata: {exc}")
    report.update(
        tensor_count=len(names),
        dynamic_tensor_count=len(names & dynamic),
        float_tensor_count=len(names - dynamic),
    )
    if not any(counts.values()):
        report["status"] = "passed"
    return report
