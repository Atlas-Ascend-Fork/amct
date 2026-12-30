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

"""Source rules for whole weights and stacked experts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path
from string import Formatter

from .source_checkpoint import _is_unconsumed_quant_aux
from .weight_conversion_types import (
    BF16,
    FP32,
    MXFP4,
    MXFP8,
    NVFP4,
    SCALE_SUFFIXES,
    WeightFormat,
    LogicalProjection,
)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _fields(obj, required, optional=()):
    if (
        not isinstance(obj, dict)
        or not required <= obj.keys()
        or obj.keys() - required - set(optional)
    ):
        raise ValueError(
            f"Expected fields {required}, optional {optional}, got {obj!r}"
        )


def _strings(values):
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(v, str) or not v.strip() for v in values)
    ):
        raise ValueError(f"Expected nonempty strings, got {values!r}")
    return tuple(values)


def _format(value):
    """Resolve one declared format. Storage dtype alone cannot identify the scale grid."""
    if isinstance(value, str) and value in {"bf16", "fp32", "mxfp4", "mxfp8", "nvfp4"}:
        return {
            "bf16": BF16,
            "fp32": FP32,
            "mxfp4": MXFP4,
            "mxfp8": MXFP8,
            "nvfp4": NVFP4,
        }[value]
    _fields(value, {"type", "block_shape", "scale_encoding"})
    block = value["block_shape"]
    if (
        value["type"] != "block_fp8"
        or value["scale_encoding"] not in ("UE8M0", "float")
        or not isinstance(block, list)
        or len(block) != 2
        or any(type(n) is not int or n < 1 for n in block)
    ):
        raise ValueError(f"Invalid Block FP8 format: {value!r}")
    return WeightFormat("block_fp8", "F8_E4M3", tuple(block), value["scale_encoding"])


def _template(name, allowed):
    for _, field, spec, conversion in Formatter().parse(name):
        if field is not None and (field not in allowed or spec or conversion):
            raise ValueError(f"Invalid name template: {name!r}")


def _auxiliary(fmt, aux, stacked):
    """Bind each auxiliary role to its only supported v1 selection.

    For stacked weights the grid follows expert and row slicing, amax follows
    the expert alone, and the outer denominator is shared across experts.
    """
    required = {"block_scale"} if fmt.block_shape else set()
    if fmt == NVFP4:
        required.update(("amax", "outer_scale_denominator"))
    _fields(aux, required)
    specs = []
    for role, spec in aux.items():
        if isinstance(spec, str):
            spec = {"key": spec}
        _fields(spec, {"key"}, ("select",))
        (key,) = _strings([spec["key"]])
        _template(key, {"key", "module", "parent"})
        select = spec.get("select", "all")
        expected = (
            {"block_scale": "same", "amax": "expert"}.get(role, "all")
            if stacked
            else "all"
        )
        if select != expected:
            raise ValueError(f"{role}: expected select={expected}, got {select!r}")
        specs.append((role, key, select))
    return tuple(specs)


@dataclass(frozen=True)
class _Rule:
    patterns: tuple[str, ...]
    role: str
    name: str
    stacked: bool
    parts: tuple[str, ...]
    shape: tuple[int, int] | None
    fmt: WeightFormat
    auxiliary: tuple[tuple[str, str, str], ...]
    interleaved: bool

    @classmethod
    def parse(cls, obj):
        _fields(obj, {"pattern", "role", "format"}, ("name", "layout", "shape", "aux"))
        fmt = _format(obj["format"])
        interleaved = False
        patterns = obj["pattern"]
        patterns = _strings([patterns] if isinstance(patterns, str) else patterns)
        role, name = _strings([obj["role"], obj.get("name", "{key}")])
        parts = ()
        stacked = "layout" in obj
        allowed = {"key", "module", "parent"}
        if stacked:
            if fmt not in (BF16, FP32, NVFP4, MXFP8):
                raise ValueError(f"Unsupported stacked format {fmt.kind}")
            layout = obj["layout"]
            _fields(layout, {"expert_axis"}, ("split",))
            if type(layout["expert_axis"]) is not int or layout["expert_axis"] != 0:
                raise ValueError(f"Expected expert_axis=0, got {layout!r}")
            allowed.add("expert")
            if "split" in layout:
                split = layout["split"]
                _fields(split, {"axis", "parts"}, ("mode",))
                parts = _strings(split["parts"])
                if (
                    type(split["axis"]) is not int
                    or split["axis"] != 1
                    or split.get("mode", "contiguous")
                    not in ("contiguous", "interleaved")
                    or len(set(parts)) != len(parts)
                    or len(parts) < 2
                ):
                    raise ValueError(f"Expected unique parts on axis 1, got {split!r}")
                interleaved = split.get("mode") == "interleaved"
                allowed.add("part")
        _template(name, allowed)
        shape = obj.get("shape")
        if "shape" in obj and (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)
        ):
            raise ValueError(f"Expected positive [rows, cols], got {shape!r}")
        return cls(
            patterns,
            role,
            name,
            stacked,
            parts,
            tuple(shape) if shape else None,
            fmt,
            _auxiliary(fmt, obj.get("aux", {}), stacked),
            interleaved,
        )

    def expand(self, ref, tensors, used_scales):
        key = ref.key
        dims = ref.storage_shape
        allowed = {
            "BF16": ("BF16",),
            "F32": ("F32",),
            "E2M1": ("I8", "U8"),
            "F8_E4M3": ("F8_E4M3",),
        }[self.fmt.element_encoding]
        if (
            ref.storage_dtype not in allowed
            or len(dims) != (3 if self.stacked else 2)
            or min(dims) <= 0
        ):
            raise ValueError(
                f"{key}: expected nonempty {allowed} rank {3 if self.stacked else 2}, got {ref.storage_dtype} {dims}"
            )
        parent, sep, _ = key.rpartition(".")
        template = self.name + "".join(k for _, k, _ in self.auxiliary)
        module = key.removesuffix(
            ".weight_packed" if key.endswith(".weight_packed") else ".weight"
        )
        if ("{parent}" in template and not sep) or (
            "{module}" in template and module == key
        ):
            raise ValueError(f"{key}: cannot resolve template {template}")
        values = dict(key=key, parent=parent, module=module)
        if self.fmt in (MXFP4, MXFP8, NVFP4):
            width = dims[-1] * (2 if self.fmt.packing == "low_nibble_first" else 1)
            if width % self.fmt.block_shape[1]:
                raise ValueError(
                    f"{key}: logical width must be divisible by {self.fmt.block_shape[1]}"
                )
        auxiliary = {}
        companions = {module + s for s in SCALE_SUFFIXES if module + s in tensors}
        for role, pattern, select in self.auxiliary:
            name = pattern.format(**values)
            if name not in tensors or name in used_scales or name == key:
                raise ValueError(f"{key}: missing or conflicting {role} {name}")
            tensor = tensors[name]
            shape = tensor.storage_shape
            if select == "same" and (len(shape) != 3 or shape[:2] != dims[:2]):
                raise ValueError(
                    f"{name}: expected expert and row axes {dims[:2]}, got {shape}"
                )
            if select == "expert" and shape != (dims[0],):
                raise ValueError(f"{name}: expected one scalar per expert, got {shape}")
            if self.stacked and select == "all" and shape != (1,):
                raise ValueError(f"{name}: expected shared scalar [1], got {shape}")
            auxiliary[role] = tensor
            used_scales.add(name)
            companions.discard(name)
        if companions:
            raise ValueError(f"{key}: unexpected scale companions {sorted(companions)}")
        if not self.stacked:
            yield LogicalProjection(
                self.name.format(**values),
                self.role,
                ref,
                self.fmt,
                auxiliary,
                evidence=("source_config.json",),
                expected_shape=self.shape,
            )
            return
        count = len(self.parts) or 1
        width, remainder = divmod(dims[1], count)
        if remainder:
            raise ValueError(
                f"{key}: {dims[1]} rows cannot split into {count} equal parts"
            )
        for expert in range(dims[0]):
            for j, part in enumerate(self.parts or ("",)):
                rows = (
                    slice(j * width, (j + 1) * width if j + 1 < count else None)
                    if self.parts
                    else slice(None)
                )
                if self.interleaved:
                    rows = slice(j, None, count)
                selection = (expert, rows, slice(None))
                weight = replace(ref, selection=selection)
                choices = {"same": selection, "expert": (expert,), "all": ()}
                refs = {
                    role: replace(auxiliary[role], selection=choices[select])
                    for role, _, select in self.auxiliary
                }
                yield LogicalProjection(
                    self.name.format(**values, expert=expert, part=part),
                    self.role,
                    weight,
                    self.fmt,
                    refs,
                    evidence=("source_config.json",),
                    expected_shape=self.shape,
                )


class ConfigSourceLayout:
    """Expand v1 physical keys into logical reads without loading tensor data.

    Ordinary weights are matrices. Stacked weights are [expert, row, column]
    in BF16, FP32, MXFP8 or NVFP4. Only equal contiguous or interleaved row
    groups are supported. Arbitrary axes and slice expressions are unsupported.
    """

    config_sha256: str | None = None

    def __init__(self, data):
        _fields(data, {"version", "weights"}, ("exclude", "supplemental_shards"))
        shards = data.get("supplemental_shards", [])
        self.supplemental_shards = _strings(shards) if shards != [] else ()
        if len(set(self.supplemental_shards)) != len(shards) or any(
            Path(name).name != name or "\\" in name or not name.endswith(".safetensors")
            for name in self.supplemental_shards
        ):
            raise ValueError(
                f"Expected unique local supplemental_shards, got {shards!r}"
            )
        exclude = data.get("exclude", [])
        self.exclude = frozenset(_strings(exclude) if exclude != [] else ())
        if len(self.exclude) != len(exclude) or any(
            any(c in key for c in "*?[") for key in self.exclude
        ):
            raise ValueError("exclude requires unique exact keys")
        if type(data["version"]) is not int or data["version"] != 1:
            raise ValueError(f"Expected version 1, got {data['version']!r}")
        if not isinstance(data["weights"], list) or not data["weights"]:
            raise ValueError("weights must be a nonempty array")
        self.rules = tuple(_Rule.parse(rule) for rule in data["weights"])

    @classmethod
    def from_json(cls, path):
        raw = Path(path).read_bytes()
        layout = cls(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
        layout.config_sha256 = hashlib.sha256(raw).hexdigest()
        return layout

    def non_linear_weight_keys(self, tensors):
        excluded = self.exclude.intersection(tensors)
        for key in excluded:
            ref = tensors[key]
            if _is_unconsumed_quant_aux(key, tensors) or ref.storage_dtype not in (
                "BF16",
                "F32",
                "F16",
            ):
                raise ValueError(f"Cannot exempt {key} with dtype {ref.storage_dtype}")
        return set(excluded)

    def match(self, tensors, *, full=False):
        """Assign one owner per key. Full scans require every pattern to hit.

        A glob can still match after a layer disappears. The deployment
        validator checks expected layer membership independently of these hits.
        """
        if full and (
            missing := set(self.supplemental_shards)
            - {t.shard for t in tensors.values()}
        ):
            raise ValueError(f"Missing supplemental shards: {sorted(missing)}")
        if full and self.exclude - tensors.keys():
            raise ValueError(
                f"Missing exclusions: {sorted(self.exclude - tensors.keys())}"
            )
        owners = {}
        counts = []
        for i, rule in enumerate(self.rules):
            hits = set()
            for pattern in rule.patterns:
                if any(c in pattern for c in "*?["):
                    keys = {
                        k
                        for k, t in tensors.items()
                        if fnmatchcase(k, pattern)
                        and (rule.stacked or len(t.storage_shape) == 2)
                    }
                else:
                    keys = {pattern} if pattern in tensors else set()
                if full and not keys:
                    raise ValueError(f"weights[{i}] matched no tensors: {pattern}")
                hits.update(keys)
            for key in sorted(hits):
                if key in self.exclude:
                    raise ValueError(f"{key}: excluded key also matched weights[{i}]")
                if key in owners:
                    raise ValueError(
                        f"{key}: matched weights[{owners[key]}] and weights[{i}]"
                    )
                owners[key] = i
            counts.append(len(hits))
        return owners, counts

    def iter_projections(self, config, tensors):
        return self._expand(tensors, full=False)

    def iter_full_projections(self, config, tensors):
        """Require every pattern, exclusion and supplemental shard on a full scan."""
        return self._expand(tensors, full=True)

    def _expand(self, tensors, *, full):
        owners, _ = self.match(tensors, full=full)
        seen = set()
        # Reserve physical keys once per rule expansion, before splitting
        # experts. Logical slices of one stack share its auxiliary tensors.
        used_scales = set(owners) | self.exclude
        for key, i in owners.items():
            for projection in self.rules[i].expand(tensors[key], tensors, used_scales):
                if projection.logical_name in seen:
                    raise ValueError(
                        f"Duplicate logical weight: {projection.logical_name}"
                    )
                seen.add(projection.logical_name)
                yield projection
