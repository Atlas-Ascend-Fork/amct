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

"""Deploy-only module selection; independent of model construction and PTQ."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field as dataclass_field, replace
from fnmatch import fnmatchcase
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from amct_pytorch.quantization.bit_policy import BitPolicy

from .schemes import (
    QuantScheme,
    QuantSpec,
    configured_schemes,
    effective_schemes,
    resolve_deploy_platform,
    validate_platform_quant_scheme,
    validate_quant_spec,
)


if TYPE_CHECKING:
    from .weight_conversion_types import (
        SourceCheckpointPlan,
        TensorRef,
        WeightConversionJob,
    )


@dataclass(frozen=True)
class QuantLayerRule:
    """Case-sensitive checkpoint module glob and its quantization scheme."""

    pattern: str
    quant_spec: QuantSpec


@dataclass(frozen=True)
class DeploySelection:
    """Checkpoint quantization and ignore rules without .weight suffixes."""

    quant_layers: tuple[str | QuantLayerRule, ...]
    ignore_layers: tuple[str, ...] = ()
    dequantize_to_bf16: bool = False

    @property
    def uses_structured_rules(self):
        """Return whether every quant layer carries an explicit QuantSpec.

        An empty ``quant_layers`` list is treated as a valid structured
        dequant-only selection (no modules to requantize).
        """
        if not self.quant_layers:
            return True
        return all(isinstance(rule, QuantLayerRule) for rule in self.quant_layers)


@dataclass(frozen=True)
class MtpSelectionReport:
    """Observed MTP selection; reporting never changes the selected set."""

    modules: frozenset[str]
    ignored: frozenset[str]
    selected: frozenset[str]

    @property
    def status(self):
        if not self.modules:
            return "not_present"
        if self.ignored == self.modules:
            return "fully_ignored"
        if self.ignored:
            return "partially_ignored"
        return "selected" if self.selected else "not_selected"


@dataclass(frozen=True)
class ResolvedDeployPlan:
    """Resolved checkpoint selection shared by conversion and export metadata.

    Module names are full checkpoint paths without the final parameter suffix
    (for example, ``model.layers.0.self_attn.o_proj``).

    Attributes:
        module_schemes: The sole module-level quantization mapping. After JSON
            matching and ``ignore_layers``, keys are selected full logical
            module names without wildcards or trailing ``.weight``. Values are
            shared registry ``QuantScheme`` instances (original spec:
            ``scheme.spec``). Model checks, conversion, description and artifact
            validation share this mapping. Unselected modules are absent even if
            they require dequantization. Pure BF16 / dequant-only export may
            have an empty mapping.
        ignored_modules: Existing parameter-bearing modules matched explicitly
            by JSON ``ignore_layers``, including matches outside
            ``quant_layers``. This is not the set of all modules left
            unquantized.
        unselected_weight_modules: All checkpoint modules with ``.weight`` (or
            legacy ``.weight_packed``) tensors minus ``selected_modules``.
            Legacy metadata combines this set with ``ignored_modules`` so
            unselected weights are not advertised as quantized.
        match_counts: Raw checkpoint module hit count for each unique JSON
            pattern, before ignore precedence. Zero-hit ignore rules remain
            here.
        mtp: Observed MTP modules and their ignored/selected subsets, used for
            validation and logging without changing selection.
        unmatched_ignore_patterns: JSON ignore patterns with zero checkpoint
            module matches; retained for warning logs and configuration
            auditing.
        weight_conversion_jobs: Logical weight key (``<module>.weight``) mapped
            to its planned ``WeightConversionJob`` after
            ``attach_weight_conversion_jobs()`` runs. Covers selected quantized
            weights, unselected low-precision weights requiring ``to_bf16``,
            and unselected sliced/renamed BF16 weights. Empty before job
            attachment or in legacy MXFP4/HiF4 compatibility runs.
        passthrough_tensors: Physical tensor key mapped to its source
            ``TensorRef`` for tensors copied verbatim into output shards (stage-1
            non-target tensors plus stage-2 unselected identity BF16/FP32
            weights). ``None`` means conversion jobs have not been attached yet;
            an empty mapping ``{}`` means job attachment completed and there are
            legitimately no passthrough tensors.
        approved_mtp: Subset of ``mtp.selected`` explicitly approved by the
            model adapter's ``supports_mtp_quantization()`` hook. Only approved
            MTP modules may relax the FLOAT-only MTP validation invariant.
    """

    module_schemes: Mapping[str, QuantScheme]
    ignored_modules: frozenset[str]
    unselected_weight_modules: frozenset[str]
    match_counts: dict[str, int]
    mtp: MtpSelectionReport
    unmatched_ignore_patterns: frozenset[str] = frozenset()
    weight_conversion_jobs: Mapping[str, WeightConversionJob] = dataclass_field(
        default_factory=dict
    )
    # None 表示尚未挂载转换任务（未初始化）；空字典 {} 表示已初始化且合法无透传张量。
    passthrough_tensors: Mapping[str, TensorRef] | None = None
    # Only explicit adapter approvals may relax the FLOAT-only MTP invariant.
    approved_mtp: frozenset[str] = frozenset()

    @property
    def module_quant_specs(self) -> dict[str, QuantSpec]:
        """Per-module QuantSpec compatibility view for HiF4/legacy callers."""
        return {name: scheme.spec for name, scheme in self.module_schemes.items()}

    @property
    def passthrough_map(self) -> dict[str, str]:
        """Final physical tensor-to-shard routing derived from passthrough_tensors."""
        if not self.passthrough_tensors:
            return {}
        return {name: ref.shard for name, ref in self.passthrough_tensors.items()}

    @property
    def selected_modules(self):
        """Return logical module names that have an explicit quantization plan."""
        return frozenset(self.module_schemes)

    @cached_property
    def selected_weight_keys(self):
        """Exact logical weight keys (``<module>.weight``) selected for quantization."""
        return frozenset(name + ".weight" for name in self.module_schemes)

    @property
    def module_bits(self):
        """Per-module ``(weight_bits, activation_bits)`` pairs for MTP logging."""
        return {
            name: (scheme.weight_bits, scheme.activation_bits)
            for name, scheme in self.module_schemes.items()
        }

    @property
    def quant_layers(self):
        """Per-module weight bitwidth view for legacy conversion helpers."""
        return {
            name: scheme.weight_bits for name, scheme in self.module_schemes.items()
        }


def _selection_uses_hifp4(selection) -> bool:
    if not isinstance(selection, DeploySelection):
        return False
    return any(
        isinstance(rule, QuantLayerRule)
        and rule.quant_spec.quant_dtype == "hifp"
        and rule.quant_spec.weight_bits == 4
        for rule in selection.quant_layers
    )


def is_legacy_mxfp4_hif4_deploy(args, selection=None) -> bool:
    """Return whether args opt into upstream MXFP4->BF16->HiF4 compat mode.

    Standard tensorwise deployment requires ``--source_config`` and routes
    through ``ConfigSourceLayout`` + Generic Conversion. Only legacy MXFP4/HiF4
    invocations without ``--source_config`` use the upstream compatibility path.
    """
    if getattr(args, "source_config", None) is not None:
        return False
    if (
        getattr(args, "allow_quantized_source", False)
        or getattr(args, "keep_mxfp_scales", False)
        or getattr(args, "hif4_scale_format", None) == "e6m0"
    ):
        return True
    sel = (
        selection if selection is not None else getattr(args, "deploy_selection", None)
    )
    if _selection_uses_hifp4(sel):
        return True
    selection_path = getattr(args, "quant_layers_config", None)
    if sel is None and selection_path and Path(selection_path).is_file():
        try:
            loaded = load_deploy_selection(selection_path)
        except ValueError:
            return False
        if _selection_uses_hifp4(loaded):
            return True
    return False


def _prepare_tensor_deploy_args(args):
    """Load the structured tensor JSON contract for migrated models."""
    selection_path = getattr(args, "quant_layers_config", None)
    if selection_path:
        args.deploy_selection = load_deploy_selection(selection_path)
    selection = getattr(args, "deploy_selection", None)
    if not isinstance(selection, DeploySelection):
        raise ValueError(  # noqa: TRY004
            "Configured tensor deployment requires --quant_layers_config"
        )
    if selection.dequantize_to_bf16:
        if getattr(args, "source_config", None) is not None:
            # CLI parsing may precede model registration. The workflow also
            # checks the concrete adapter before creating an output directory.
            from amct_pytorch.common.models import MODEL_REGISTRY

            model = getattr(args, "model_name", None)
            if model in MODEL_REGISTRY and not callable(
                getattr(MODEL_REGISTRY.get(model), "prepare_configured_bf16_plan", None)
            ):
                raise ValueError(
                    "--source_config does not support BF16 dequantization for this model"
                )
        for key in ("quant_target", "quant_dtype", "bit_config"):
            if getattr(args, key, None):
                raise ValueError(f"BF16 dequantization does not consume --{key}")
        return
    if not selection.uses_structured_rules:
        raise ValueError(
            "Configured tensor deployment JSON must use structured rules with "
            "pattern, quant_dtype, w_bits, and a_bits"
        )
    if not selection.quant_layers:
        if getattr(args, "source_config", None) is not None:
            raise ValueError(
                "--source_config tensor deployment requires nonempty quant_layers "
                "(for BF16 dequantization, use mode='dequantize' with "
                "output_dtype='bf16' on a supported model)"
            )
        if not getattr(args, "allow_quantized_source", False):
            raise ValueError(
                "Deployment requires a nonempty quantization scheme "
                "(or pass --allow_quantized_source for MXFP4→BF16 dequant-only)"
            )
    if getattr(args, "quant_target", None):
        logger.warning(
            "Tensor JSON selection replaces quant_target; quant_target is not used"
        )


_TENSOR_UNSUPPORTED_ARGS = (
    "algos",
    "attn_linear_param_dir",
    "attn_cache_param_dir",
    "moe_mlp_param_dir",
)


def validate_deploy_output_dir(
    model_path, output_dir, *, label: str = "Deployment"
) -> None:
    """Ensure deployment output does not overlap source and is new or empty."""
    source = Path(model_path).resolve()
    output = Path(output_dir).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError(f"{label} output and source directories must not overlap")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"{label} output directory must be new or empty")


def validate_deploy_cli_args(args):
    """Validate deploy-only CLI shape before loading a model or checkpoint."""
    selection_path = getattr(args, "quant_layers_config", None)
    source_path = getattr(args, "source_config", None)
    granularity = getattr(args, "granularity", None)
    if source_path is not None and granularity != "tensor":
        raise ValueError("--source_config requires --granularity tensor")
    if selection_path is not None and not Path(selection_path).is_file():
        raise ValueError(
            f"quant_layers_config must be an existing file: {selection_path}"
        )

    if granularity != "tensor":
        raise ValueError("Deployment requires --granularity tensor")
    if not selection_path:
        raise ValueError("Deployment requires --quant_layers_config")
    if not source_path:
        if not is_legacy_mxfp4_hif4_deploy(args):
            raise ValueError("Tensor deployment requires --source_config")
        return
    if not Path(source_path).is_file():
        raise ValueError(f"--source_config must be an existing file: {source_path}")


def _quant_pattern(rule):
    return rule.pattern if isinstance(rule, QuantLayerRule) else rule


def get_structured_quant_spec(selection, module_name):
    """Return the explicit JSON scheme matching one resolved module."""
    if not getattr(selection, "uses_structured_rules", False):
        raise ValueError("Tensor deployment requires structured quant_layers rules")
    matches = [
        rule.quant_spec
        for rule in selection.quant_layers
        if isinstance(rule, QuantLayerRule) and fnmatchcase(module_name, rule.pattern)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Structured JSON must match exactly one quant_layers rule for "
            f"{module_name}, got {len(matches)}"
        )
    return matches[0]


def _config_int(config, key: str) -> int:
    if config is None:
        return 0
    candidates = []
    if isinstance(config, Mapping):
        text = config.get("text_config")
        if isinstance(text, Mapping):
            candidates.append(text)
        candidates.append(config)
        for cfg in candidates:
            value = cfg.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return 0
    text = getattr(config, "text_config", None)
    if text is not None:
        candidates.append(text)
    candidates.append(config)
    for cfg in candidates:
        value = getattr(cfg, key, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def _mtp_report(
    names,
    ignored,
    selected,
    config,
    *,
    source_plan: SourceCheckpointPlan | None = None,
):
    start = _config_int(config, "num_hidden_layers")
    count = _config_int(config, "num_nextn_predict_layers")
    prefixes = tuple(
        f"{prefix}{i}."
        for prefix in (
            "model.layers.",
            "model.language_model.layers.",
            "language_model.model.layers.",
        )
        for i in range(start, start + count)
    )
    role_mtp = set()
    if source_plan is not None:
        for read in source_plan.weights.values():
            if read.module_role == "mtp" or read.module_role.startswith(
                ("mtp.", "dspark.")
            ):
                role_mtp.add(read.logical_name.removesuffix(".weight"))
    modules = frozenset(
        name
        for name in names
        if name.startswith(prefixes)
        or name.startswith(("mtp.", "model.mtp_layers."))
        or ".mtp." in name
        or ".mtp_layers." in name
        or name in role_mtp
    )
    return MtpSelectionReport(modules, modules & ignored, modules & selected)


def log_mtp_selection(
    report, *, phase="planned", quantized_modules=(), module_bits=None
):
    log = (
        logger.warning
        if report.modules and report.ignored != report.modules
        else logger.info
    )
    log(
        "MTP {}: status={}, modules={}, ignored={}, selected={}, quantized={}, "
        "selected_sample={}",
        phase,
        report.status,
        len(report.modules),
        len(report.ignored),
        len(report.selected),
        len(report.modules & set(quantized_modules)),
        [
            (name, (module_bits or {}).get(name))
            for name in sorted(report.selected)[:20]
        ],
    )


def _module_name_from_tensor_key(key: str) -> str:
    """Map a checkpoint tensor key to its logical module path.

    Handles dense ``*.weight`` and compressed-tensors ``*.weight_packed``.
    """
    for suffix in (
        ".weight_packed",
        ".weight_scale_inv",
        ".weight_scale",
        ".weight_shape",
        ".weight",
        ".scale",
        ".bias",
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key.rsplit(".", 1)[0]


def build_tensor_deploy_plan(
    weight_map,
    selection,
    policy=None,
    *,
    config=None,
    source_plan: SourceCheckpointPlan | None = None,
    quant_dtype="int",
):
    del policy, quant_dtype
    if not selection.uses_structured_rules:
        raise ValueError("Tensor deployment requires structured quant_layers rules")
    by_spec = {
        scheme.spec: scheme
        for scheme in configured_schemes(selection, allow_empty=True)
    }
    names = {_module_name_from_tensor_key(key) for key in weight_map}
    selected, counts = match_deploy_modules(names, selection)
    ignored = frozenset(
        name
        for name in names
        if any(fnmatchcase(name, p) for p in selection.ignore_layers)
    )
    weights = {
        key.removesuffix(".weight") for key in weight_map if key.endswith(".weight")
    } | {
        key.removesuffix(".weight_packed")
        for key in weight_map
        if key.endswith(".weight_packed")
    }
    mtp_report = _mtp_report(names, ignored, selected, config, source_plan=source_plan)
    log_mtp_selection(mtp_report)
    if missing := selected - weights:
        raise ValueError(
            f"Selected modules have no .weight / .weight_packed tensor: "
            f"{sorted(missing)}"
        )
    module_schemes = {}
    for name in sorted(selected):
        rule = next(
            rule for rule in selection.quant_layers if fnmatchcase(name, rule.pattern)
        )
        module_schemes[name] = by_spec[rule.quant_spec]
    return ResolvedDeployPlan(
        module_schemes=module_schemes,
        ignored_modules=ignored,
        unselected_weight_modules=frozenset(weights - selected),
        match_counts=counts,
        mtp=mtp_report,
        unmatched_ignore_patterns=frozenset(
            p for p in selection.ignore_layers if counts[p] == 0
        ),
    )


def validate_tensor_deploy_plan(plan, weight_map, adapter):
    """Validate Deployment capability without altering JSON selection."""
    required = ("get_deploy_candidates", "validate_deploy_selection")
    missing = [name for name in required if not callable(getattr(adapter, name, None))]
    if missing:
        raise ValueError(
            f"Deployment adapter {type(adapter).__name__} lacks required "
            f"capabilities: {missing}"
        )
    supports = getattr(adapter, "supports_mtp_quantization", None)
    if plan.mtp.selected and not (
        callable(supports) and all(supports(k) for k in plan.mtp.selected)
    ):
        raise ValueError(
            "Deployment MTP quantization is not supported: "
            f"{sorted(plan.mtp.selected)}; use ignore_layers"
        )
    capabilities = getattr(adapter, "get_deploy_capabilities", None)
    if callable(capabilities):
        platform = resolve_deploy_platform(
            getattr(adapter.args, "deploy_platform", None)
        )
        platform_capabilities = capabilities()
        if platform not in platform_capabilities:
            raise ValueError(
                f"{type(adapter).__name__} does not support Deployment platform {platform}"
            )
        unsupported = {
            scheme.quant_dtype
            for scheme in effective_schemes(plan.module_schemes.values())
            if scheme.quant_dtype not in set(platform_capabilities[platform])
        }
        if unsupported:
            raise ValueError(
                f"{type(adapter).__name__} on {platform} does not support "
                f"quant_dtype values: {sorted(unsupported)}"
            )
    candidates = adapter.get_deploy_candidates(
        {key.removesuffix(".weight") for key in weight_map if key.endswith(".weight")}
        | {
            key.removesuffix(".weight_packed")
            for key in weight_map
            if key.endswith(".weight_packed")
        }
    )
    selected_modules = plan.selected_modules
    if unsupported := selected_modules - candidates:
        raise ValueError(f"Unsupported Deployment modules: {sorted(unsupported)}")
    adapter.validate_deploy_selection(selected_modules)
    validate_specs = getattr(adapter, "validate_deploy_quant_specs", None)
    if callable(validate_specs):
        validate_specs(plan.module_schemes)
    return replace(plan, approved_mtp=plan.mtp.selected) if plan.mtp.selected else plan


def load_deploy_selection(path: Path) -> DeploySelection:
    """Read a selection JSON, rejecting typos and invalid rule types.

    Duplicate legacy string patterns are collapsed in first-occurrence order.
    Structured rules are preserved so matching can reject overlaps. Module-name
    matching and unmatched-pattern errors require the checkpoint inventory.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read quant_layers_config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004
            f"{path}: selection must be a JSON object"
        )
    if data.get("mode") == "dequantize":
        if data != {"mode": "dequantize", "output_dtype": "bf16"}:
            raise ValueError(
                f"{path}: dequantize requires only mode and output_dtype=bf16"
            )
        return DeploySelection((), dequantize_to_bf16=True)
    unknown = data.keys() - {"quant_layers", "ignore_layers"}
    if unknown:
        raise ValueError(f"{path}: unknown selection fields: {sorted(unknown)}")
    if "quant_layers" not in data:
        raise ValueError(f"{path}: quant_layers is required")

    quant_layers = data["quant_layers"]
    if not isinstance(quant_layers, list):
        raise ValueError(  # noqa: TRY004
            f"{path}: quant_layers must be a list"
        )
    if all(isinstance(value, dict) for value in quant_layers):
        quant_rules = tuple(
            _load_quant_layer_rule(value, path, index)
            for index, value in enumerate(quant_layers)
        )
    elif all(isinstance(value, str) for value in quant_layers):
        if any(not value.strip() for value in quant_layers):
            raise ValueError(
                f"{path}: quant_layers must be a list of non-empty strings"
            )
        quant_rules = tuple(dict.fromkeys(quant_layers))
    else:
        raise ValueError(f"{path}: quant_layers entries must all use the same schema")

    ignore_layers = data.get("ignore_layers", [])
    if not isinstance(ignore_layers, list) or any(
        not isinstance(value, str) or not value.strip() for value in ignore_layers
    ):
        raise ValueError(f"{path}: ignore_layers must be a list of non-empty strings")
    return DeploySelection(quant_rules, tuple(dict.fromkeys(ignore_layers)))


def _load_quant_layer_rule(data, path, index):
    fields = {"pattern", "quant_dtype", "w_bits", "a_bits"}
    location = f"{path}: quant_layers[{index}]"
    if unknown := data.keys() - fields:
        raise ValueError(f"{location}: unknown fields: {sorted(unknown)}")
    if missing := fields - data.keys():
        raise ValueError(f"{location}: missing fields: {sorted(missing)}")
    pattern = data["pattern"]
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError(f"{location}.pattern must be a non-empty string")
    if pattern.endswith(".weight"):
        raise ValueError(f"{location}.pattern must not include the .weight suffix")
    spec = QuantSpec(data["quant_dtype"], data["w_bits"], data["a_bits"])
    validate_quant_spec(spec, location)
    return QuantLayerRule(pattern, spec)


def match_deploy_modules(
    names: set[str], selection: DeploySelection
) -> tuple[set[str], dict[str, int]]:
    """Resolve full-name globs with ignore precedence and raw hit counts.

    Counts include ignored matches and are keyed by unique pattern. Ignore
    patterns may match non-quantizable modules (e.g. norm/head). Unmatched quant
    rules fail; unmatched ignore rules warn, with their zero counts retained.
    Candidate and fusion validation belongs to the format adapter.
    """
    counts = {}
    selected = set()
    ignored = set()
    quant_matches = {}
    for rules, matches in (
        (selection.quant_layers, selected),
        (selection.ignore_layers, ignored),
    ):
        for rule in rules:
            pattern = _quant_pattern(rule)
            found = {name for name in names if fnmatchcase(name, pattern)}
            counts[pattern] = len(found)
            matches.update(found)
            if isinstance(rule, QuantLayerRule):
                for name in found:
                    quant_matches.setdefault(name, []).append(pattern)
    quant_patterns = {_quant_pattern(rule) for rule in selection.quant_layers}
    unmatched = sorted({p for p in quant_patterns if counts[p] == 0})
    if unmatched:
        raise ValueError(f"quant_layers patterns matched no modules: {unmatched}")
    unmatched_ignore = sorted({p for p in selection.ignore_layers if counts[p] == 0})
    if unmatched_ignore:
        logger.warning(
            "ignore_layers patterns matched no modules: {}", unmatched_ignore
        )
    selected -= ignored
    overlaps = {
        name: patterns
        for name, patterns in quant_matches.items()
        if name in selected and len(patterns) > 1
    }
    if overlaps:
        raise ValueError(
            "Modules matched multiple quant_layers patterns: "
            f"{dict(sorted(overlaps.items()))}"
        )
    if not selected and selection.quant_layers:
        raise ValueError(
            "No modules selected after applying quant_layers and ignore_layers"
        )
    return selected, counts


def prepare_deploy_args(args) -> None:
    """Validate and materialize deploy arguments exactly once.

    CLI parsing and programmatic workflow construction share this entry point.
    It performs shape checks, loads the single JSON selection, validates the
    supported quantization contract, and checks the requested platform. Weight
    and model-structure checks happen later in the deploy workflow.
    """
    if getattr(args, "granularity", None) == "block":
        if getattr(args, "source_config", None) is not None:
            raise ValueError("--source_config requires --granularity tensor")
        if getattr(args, "bit_config", None):
            args.bit_policy = BitPolicy.from_yaml(args.bit_config)
        else:
            args.bit_policy = BitPolicy()
        args._deploy_args_prepared = True
        return

    validate_deploy_cli_args(args)
    if getattr(args, "granularity", None) == "tensor":
        _prepare_tensor_deploy_args(args)
    elif getattr(args, "bit_config", None):
        args.bit_policy = BitPolicy.from_yaml(args.bit_config)
    else:
        args.bit_policy = BitPolicy()

    if getattr(args, "granularity", None) == "tensor":
        selection = getattr(args, "deploy_selection", None)
        if not isinstance(selection, DeploySelection):
            raise ValueError("Tensor deployment requires --quant_layers_config")
        if not selection.dequantize_to_bf16:
            platform = resolve_deploy_platform(getattr(args, "deploy_platform", None))
            validate_platform_quant_scheme(selection, platform)
        for key in _TENSOR_UNSUPPORTED_ARGS:
            if getattr(args, key, None):
                raise ValueError(f"Tensor deployment does not consume --{key}")
    args._deploy_args_prepared = True
