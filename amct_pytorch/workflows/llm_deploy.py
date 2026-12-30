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

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import torch
from loguru import logger
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

from amct_pytorch.algorithms.quant import register_algorithms
from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm import register_llm_models
from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    adapt_payload,
    export_block_deploy,
    generate_quant_config,
    generate_tensor_quant_config,
    make_description_from_plan,
    quant_payload,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    QuantSpec,
    ResolvedDeployPlan,
    build_tensor_deploy_plan,
    is_legacy_mxfp4_hif4_deploy,
    log_mtp_selection,
    prepare_deploy_args,
    validate_deploy_output_dir,
    validate_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_validation import (
    validate_artifacts,
)
from amct_pytorch.common.models.llm.common.deployment.shard_writer import (
    build_logical_weight_map,
    derive_passthrough_map,
    strip_source_quantization_config,
    write_converted_shards,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
    inspect_source_checkpoint,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
    attach_weight_conversion_jobs,
)
from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
    resolve_safetensors_path,
    validate_weight_map,
)
from amct_pytorch.common.utils.run_logging import ensure_log_dir, setup_run_logging
from amct_pytorch.common.utils.seed_utils import seed_everything
from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY, register_dtype
from amct_pytorch.quantization.dtypes.hifx4_convert import (
    decode_mxfp4_to_bf16,
    pack_bf16_to_hif4,
    tensor_to_raw_u8,
)


class _ConfiguredPlan(NamedTuple):
    plan: ResolvedDeployPlan
    path: Path
    weight_map: dict[str, str]
    sha256: str


class LlmDeployWorkflow:
    """Export deploy-ready quantized artifacts."""

    def __init__(self, args):
        self.args = args
        self.granularity = args.granularity
        if self.granularity not in ("block", "tensor"):
            raise ValueError(
                f"deploy only supports granularity 'block' or 'tensor', "
                f"got '{self.granularity}'."
            )
        if self.granularity == "block":
            if getattr(args, "source_config", None) is not None:
                raise ValueError("--source_config requires --granularity tensor")
            if not args.quant_target:
                raise ValueError(
                    "deploy with --granularity block requires: --quant_target."
                )
            if not args.quant_dtype:
                raise ValueError(
                    "deploy with --granularity block requires: --quant_dtype."
                )
        self.pipeline = None
        self.model_name = args.model_name
        self.model_path = args.model
        self.safetensors_files = None
        self.quant_dtype = getattr(args, "quant_dtype", None) or ""
        self.output_dir = self.args.output_dir
        self.is_mx = self.quant_dtype.startswith("mx")
        self.is_int = self.quant_dtype.startswith("int")
        self.is_hif = self.quant_dtype.startswith("hif")
        self.seed = args.seed
        if self.granularity == "tensor" and getattr(args, "device", None) == "cpu":
            seed_everything(self.seed, cpu_only=True)
        else:
            seed_everything(self.seed)
        self.deploy_plan: ResolvedDeployPlan | None = None
        self._passthrough_map = None
        self.checkpoint_layout = None

    @staticmethod
    def _is_weight_file(path: Path) -> bool:
        return (
            path.name == "model.safetensors.index.json" or path.suffix == ".safetensors"
        )

    @staticmethod
    def _register_components():
        register_llm_models()
        register_dtype()
        register_algorithms()

    @staticmethod
    def _collect_replaced_original_weights(
        layer_tensors: dict[str, object],
        tensor_routes: dict[str, str],
        original_weight_map: dict[str, str],
    ):
        replaced = set()
        for weight_name in layer_tensors:
            base_weight_name = tensor_routes.get(weight_name, weight_name)
            if base_weight_name in original_weight_map:
                replaced.add(base_weight_name)
        return replaced

    def run(self):
        if not getattr(self.args, "_deploy_args_prepared", False):
            prepare_deploy_args(self.args)
        if self.granularity == "tensor":
            # Output safety is independent of the model adapter and must be
            # checked before setup can create the destination directory.
            self._validate_deploy_output()
        sink_id = self.setup()
        try:
            if self.granularity == "block":
                return self._run_blockwise()
            if self.granularity == "tensor":
                return self._run_tensorwise()
            raise ValueError(
                f"Unsupported granularity '{self.granularity}' for deploy."
            )
        finally:
            logger.remove(sink_id)

    def setup(self):
        if self.granularity != "tensor":
            os.makedirs(self.output_dir, exist_ok=True)
            ensure_log_dir(self.args)
        self._register_components()
        self.pipeline = self._build_pipeline()
        # Model adapters may normalize deploy arguments during construction
        # (for example, infer quant_dtype from the tensor selection JSON).
        # Refresh workflow state before tensor planning and conversion.
        self.quant_dtype = getattr(self.args, "quant_dtype", None) or ""
        self.is_mx = self.quant_dtype.startswith("mx")
        self.is_int = self.quant_dtype.startswith("int")
        self.is_hif = self.quant_dtype.startswith("hif")
        if self.granularity == "tensor":
            # Keep invalid sources from creating output artifacts, while still
            # validating them after adapter-specific argument normalization.
            self._validate_deploy_source()
            self._prepare_tensor_deploy_plan()
            os.makedirs(self.output_dir, exist_ok=True)
            ensure_log_dir(self.args)
        sink_id, _ = setup_run_logging(self.args, "deploy")
        return sink_id

    def _dequantize_to_bf16(self):
        selection = getattr(self.args, "deploy_selection", None)
        return getattr(selection, "dequantize_to_bf16", False) is True

    def _build_pipeline(self):
        model_cls = MODEL_REGISTRY.get(self.model_name)
        if self._dequantize_to_bf16():
            if not callable(getattr(model_cls, "validate_bf16_export", None)):
                raise ValueError(
                    f"{self.model_name} does not support tensorwise BF16 dequantization"
                )
        return model_cls(self.args)

    def get_safetensors_files(self):
        if getattr(self, "safetensors_files", None) is None:
            self.safetensors_files = collect_safetensors_files(self.model_path)
        return self.safetensors_files

    def _convert_tensor(self, weight_name: str, tensor: torch.Tensor) -> torch.Tensor:
        if self.quant_dtype == "bf16":
            return tensor.to(torch.bfloat16)
        raise NotImplementedError(
            f"tensor granularity does not support quant_dtype '{self.quant_dtype}' yet"
        )

    def _validate_deploy_output(self):
        validate_deploy_output_dir(self.model_path, self.output_dir)

    def _validate_deploy_source(self):
        source = Path(self.model_path)
        with open(source / "config.json", encoding="utf-8") as f:
            config = json.load(f)
        if (
            not isinstance(config, dict)
            or config.get("is_rot_used")
            or (source / "rot.safetensors").exists()
        ):
            raise ValueError(
                "Deployment source must be an unrotated, undeployed checkpoint"
            )
        if getattr(self.args, "allow_quantized_source", False):
            return
        markers = (
            "quant_model_description.json",
            "quant_model_weights.safetensors.index.json",
        )
        if any((source / name).exists() for name in markers):
            raise ValueError(
                "Deployment source must be an unrotated, undeployed checkpoint"
            )
        if self._source_config_path is None and config.get("quantization_config"):
            if self.model_name in MODEL_REGISTRY:
                source_validator = getattr(
                    MODEL_REGISTRY.get(self.model_name), "validate_deploy_source", None
                )
                if callable(source_validator) and source_validator(self.args):
                    return
            raise ValueError(
                "Deployment source must be an unquantized, unrotated BF16 checkpoint"
            )

    @staticmethod
    def _write_json_file(path: Path, data: dict):
        temporary = path.with_name(f".{path.name}.tmp")
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(temporary, path)

    @property
    def _source_config_path(self):
        value = getattr(getattr(self, "args", None), "source_config", None)
        return Path(value).resolve() if value is not None else None

    def _is_legacy_mxfp4_hif4_run(self) -> bool:
        """Route legacy MXFP4/HiF4 invocations without --source_config."""
        if (
            self._source_config_path is not None
            or getattr(self, "_configured_plan", None) is not None
        ):
            return False
        if is_legacy_mxfp4_hif4_deploy(self.args):
            return True
        plan = getattr(self, "deploy_plan", None)
        return plan is not None and not plan.weight_conversion_jobs

    def _copy_support_files(self):
        src_dir = Path(self.model_path)
        dst_dir = Path(self.output_dir)
        skip_sidecar = self.granularity == "tensor"
        rules = self._source_config_path

        def ignore_rules(directory, names):
            return [
                name for name in names if (Path(directory) / name).resolve() == rules
            ]

        for src_path in src_dir.iterdir():
            if rules is not None and src_path.resolve() == rules:
                continue
            if src_path.name.startswith("."):
                continue
            if self._is_weight_file(src_path):
                continue
            if (
                src_path.name.endswith(".safetensors.index.json")
                or src_path.name == "quant_model_description.json"
                or (skip_sidecar and src_path.name == "hf_quant_config.json")
            ):
                continue
            dst_path = dst_dir / src_path.name
            if dst_path.exists():
                continue
            if src_path.is_dir():
                shutil.copytree(
                    src_path, dst_path, ignore=ignore_rules if rules else None
                )
            else:
                shutil.copy2(src_path, dst_path)

    def _load_weight_index(self):
        # Align with HF/vLLM checkpoint loading: read index.json when present;
        # otherwise this is a single-shard model -- map every tensor to the lone
        # safetensors file and synthesize an equivalent index. Filenames reuse the
        # transformers ecosystem constants to avoid hardcoded drift.
        index_path = Path(self.model_path) / SAFE_WEIGHTS_INDEX_NAME
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            validate_weight_map(
                self.model_path,
                index.get("weight_map"),
                self.get_safetensors_files(),
            )
            return index
        single_path = Path(self.model_path) / SAFE_WEIGHTS_NAME
        if not single_path.exists():
            raise FileNotFoundError(
                f"Neither {SAFE_WEIGHTS_INDEX_NAME} nor {SAFE_WEIGHTS_NAME} "
                f"found in {self.model_path}"
            )
        with safe_open(str(single_path), framework="pt") as f:
            weight_map = {
                key: SAFE_WEIGHTS_NAME
                for key in f.keys()  # noqa: SIM118
            }
        validate_weight_map(self.model_path, weight_map, self.get_safetensors_files())
        # total_size is a placeholder; _refresh_weight_index() recomputes and
        # overwrites it from the actual output shard sizes.
        return {
            "metadata": {"total_size": single_path.stat().st_size},
            "weight_map": weight_map,
        }

    def _refresh_config(
        self, quant_ignore_layers, *, tensor_plan=None, linear_bits=None
    ):
        config_file = os.path.join(self.output_dir, 'config.json')
        with open(config_file, "r") as f:
            config = json.load(f)
        if self.quant_dtype is not None:
            cache_scheme_fn = getattr(self.pipeline, "cache_scheme", None)
            cache_scheme = cache_scheme_fn() if callable(cache_scheme_fn) else None
            if tensor_plan is not None:
                hif4_scale_format = None
                specs = tuple(tensor_plan.module_quant_specs.values())
                if (
                    specs
                    and specs[0].quant_dtype == "hifp"
                    and specs[0].weight_bits == 4
                ):
                    hif4_scale_format = getattr(self.args, "hif4_scale_format", "e6m2")
                quantization_config = generate_tensor_quant_config(
                    tensor_plan,
                    cache_scheme,
                    hif4_scale_format=hif4_scale_format,
                )
            else:
                bits_scheme_fn = getattr(self.pipeline, "bits_scheme", None)
                bits_scheme = bits_scheme_fn() if callable(bits_scheme_fn) else None
                hif4_scale_format = None
                if self.is_hif:
                    hif4_scale_format = getattr(self.args, "hif4_scale_format", "e6m2")
                quantization_config = generate_quant_config(
                    cache_scheme,
                    quant_ignore_layers,
                    is_mx=self.is_mx,
                    bits_scheme=bits_scheme,
                    linear_bits=linear_bits,
                    hif4_scale_format=hif4_scale_format,
                )
            config['quantization_config'] = quantization_config
        else:
            config.pop('quantization_config', None)

        new_config_file = os.path.join(self.output_dir, "config.json")
        with open(new_config_file, "w") as f:
            json.dump(config, f, indent=2)

    def _refresh_weight_index(
        self, original_index, updated_weight_map, total_size=None
    ):
        metadata = dict(original_index.get("metadata", {}))
        if total_size is None:
            total_size = sum(
                os.path.getsize(os.path.join(self.output_dir, file_name))
                for file_name in set(updated_weight_map.values())
            )
        metadata["total_size"] = total_size

        output_index = {
            "metadata": metadata,
            "weight_map": updated_weight_map,
        }
        index_path = os.path.join(self.output_dir, "model.safetensors.index.json")
        self._write_json_file(Path(index_path), output_index)
        return index_path

    def _run_blockwise(self):
        self._copy_support_files()
        quant_ignore_layers = []
        linear_bits = {}
        original_index = self._load_weight_index()
        original_weight_map = dict(original_index.get("weight_map", {}))
        updated_weight_map = {}
        replaced_original_weights = set()
        for layer_idx in tqdm(
            range(self.pipeline.num_layers), desc="Block Processing..."
        ):
            layer_tensors, tensor_routes = export_block_deploy(
                self.pipeline,
                layer_idx,
                quant_ignore_layers,
                linear_bits=linear_bits,
            )
            if not layer_tensors:
                continue
            updated_weight_map.update(self._write_block_file(layer_idx, layer_tensors))
            replaced_original_weights.update(
                self._collect_replaced_original_weights(
                    layer_tensors,
                    tensor_routes,
                    original_weight_map,
                )
            )

        updated_weight_map.update(
            self._write_remaining_original_weights(
                original_weight_map,
                replaced_original_weights,
            )
        )
        index_path = self._refresh_weight_index(original_index, updated_weight_map)
        self._refresh_config(quant_ignore_layers, linear_bits=linear_bits)
        logger.info("Exported deploy model to {}", self.output_dir)
        logger.info("Refreshed weight index at {}", index_path)
        return {
            "index_path": index_path,
            "num_output_files": len(set(updated_weight_map.values())),
        }

    def _resolve_source_layout_adapter(self):
        path = self._source_config_path
        if path is None:
            raise ValueError("Tensor deployment requires --source_config")
        try:
            return ConfigSourceLayout.from_json(path)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid --source_config {path}: {exc}") from exc

    def _inspect_source_for_generic_conversion(self, model_dir: Path):
        layout = self._resolve_source_layout_adapter()
        # Full scan for both indexed checkpoints and unindexed single-shard models.
        source_checkpoint = inspect_source_checkpoint(
            model_dir,
            layout_adapter=layout,
            weight_map=None,
        )
        if source_checkpoint.diagnostics:
            key, reason = next(iter(source_checkpoint.diagnostics.items()))
            raise ValueError(
                f"Cannot plan tensor deployment with {len(source_checkpoint.diagnostics)} "
                f"source diagnostic(s). {key}: {reason}"
            )
        self._source_config_digest = layout.config_sha256
        logger.info(
            "Source layout {} sha256={} source_id={} projections={} passthrough={}",
            type(layout).__name__,
            layout.config_sha256,
            source_checkpoint.source_id,
            len(source_checkpoint.weights),
            len(source_checkpoint.passthrough_tensors),
        )
        return source_checkpoint

    def _prepare_generic_conversion_inputs(
        self,
        model_dir: Path,
        source_weight_map: dict[str, str],
        deploy_plan: ResolvedDeployPlan,
    ):
        if not deploy_plan.weight_conversion_jobs and deploy_plan.module_schemes:
            source_checkpoint = self._inspect_source_for_generic_conversion(model_dir)
            # Preserve the same logical/physical collision check as initial planning.
            build_logical_weight_map(source_weight_map, source_checkpoint)
            deploy_plan = attach_weight_conversion_jobs(deploy_plan, source_checkpoint)
            self.deploy_plan = deploy_plan
            self._passthrough_map = deploy_plan.passthrough_map
        passthrough_weight_map = getattr(self, "_passthrough_map", None)
        if passthrough_weight_map is None:
            # 显式区分已初始化的透传集合（含合法空字典 {}，以及补充分片中的恒等权重）
            # 与未填充 passthrough_tensors (None) 的旧式预构建 plan。
            if deploy_plan.passthrough_tensors is not None:
                passthrough_weight_map = deploy_plan.passthrough_map
            else:
                passthrough_weight_map = derive_passthrough_map(
                    source_weight_map,
                    (job.source for job in deploy_plan.weight_conversion_jobs.values()),
                )
        return deploy_plan, passthrough_weight_map

    def _run_tensorwise(self):
        """Run tensorwise deployment via ConfigSourceLayout + Generic Conversion.

        Legacy MXFP4->BF16->HiF4 invocations without ``--source_config`` are
        dispatched at entry to ``_run_legacy_mxfp4_hif4_tensorwise()`` so the
        generic conversion main path stays isolated.
        """
        if self._is_legacy_mxfp4_hif4_run():
            return self._run_legacy_mxfp4_hif4_tensorwise()
        original_index = self._load_weight_index()
        if getattr(self, "deploy_plan", None) is None:
            self._prepare_tensor_deploy_plan(original_index)
        deploy_plan = self.deploy_plan
        rules = self._source_config_path
        binding = getattr(self, "_configured_plan", None)
        if rules is not None or binding is not None:
            if (
                rules is None
                or binding is None
                or deploy_plan is not binding.plan
                or rules != binding.path
                or original_index["weight_map"] != binding.weight_map
                or hashlib.sha256(rules.read_bytes()).hexdigest() != binding.sha256
            ):
                raise ValueError(
                    "--source_config changed, source index changed or plan was not validated, re-plan before export"
                )
        selected_modules = deploy_plan.selected_modules
        module_bits = deploy_plan.module_bits
        self._output_tensor_bytes = 0
        self._quantized_modules = set()
        log_mtp_selection(deploy_plan.mtp, module_bits=module_bits)
        self._copy_support_files()
        source_weight_map = dict(original_index.get("weight_map", {}))
        model_dir = Path(self.model_path)

        deploy_plan, passthrough_weight_map = self._prepare_generic_conversion_inputs(
            model_dir, source_weight_map, deploy_plan
        )
        write_result = write_converted_shards(
            model_dir,
            Path(self.output_dir),
            deploy_plan.weight_conversion_jobs,
            passthrough_weight_map,
            allowed=self.get_safetensors_files(),
        )
        output_weight_map = write_result.weight_map
        self._quantized_modules = set(write_result.quantized_modules)
        self._output_tensor_bytes = write_result.tensor_bytes
        if self._quantized_modules != selected_modules:
            raise ValueError(
                "Actual quantized modules differ from JSON deployment plan"
            )
        dequantize = self._dequantize_to_bf16()
        extra_results = {}
        if not dequantize:
            description = make_description_from_plan(
                set(output_weight_map), deploy_plan
            )
            description_path = Path(self.output_dir) / "quant_model_description.json"
            self._write_json_file(description_path, description)
            extra_results["description_path"] = str(description_path)
        index_path = self._refresh_weight_index(
            original_index, output_weight_map, total_size=self._output_tensor_bytes
        )
        strip_source_quantization_config(
            model_dir / "config.json",
            Path(self.output_dir) / "config.json",
        )
        if dequantize:
            validation_report = self.pipeline.validate_bf16_export(
                Path(self.output_dir),
                original_index,
                plan=deploy_plan,
            )
        else:
            validation_report = validate_artifacts(Path(self.output_dir), deploy_plan)
        validation_path = Path(self.output_dir) / "deployment_validation.json"
        self._write_json_file(validation_path, validation_report)
        if validation_report["status"] != "passed":
            raise ValueError(
                f"Deployment artifact validation failed; see {validation_path}"
            )
        extra_results["validation_path"] = str(validation_path)
        log_mtp_selection(
            deploy_plan.mtp,
            phase="exported",
            quantized_modules=self._quantized_modules,
            module_bits=module_bits,
        )
        logger.info("Exported tensor-converted model to {}", self.output_dir)
        logger.info("Refreshed weight index at {}", index_path)
        return {
            "index_path": index_path,
            "num_output_files": len(set(output_weight_map.values())),
            **extra_results,
        }

    def _prepare_tensor_deploy_plan(self, original_index=None):
        # A failed re-plan must not leave an earlier selection or route usable.
        self.deploy_plan = None
        self._passthrough_map = None
        self._configured_plan = None
        self._source_config_digest = None
        rules = self._source_config_path
        if rules is None:
            if is_legacy_mxfp4_hif4_deploy(self.args):
                return self._prepare_legacy_tensor_deploy_plan(original_index)
            raise ValueError("Tensor deployment requires --source_config")
        if self._dequantize_to_bf16() and not callable(
            getattr(self.pipeline, "prepare_configured_bf16_plan", None)
        ):
            raise ValueError(
                f"{self.model_name} does not support tensorwise BF16 dequantization"
            )
        if original_index is None:
            original_index = self._load_weight_index()
        source_weight_map = original_index["weight_map"]
        deploy_plan, passthrough_weight_map = (
            self._build_generic_conversion_deploy_plan(source_weight_map)
        )
        logger.info(
            "Tensor selection: {} modules, pattern counts: {}",
            len(deploy_plan.module_schemes),
            deploy_plan.match_counts,
        )
        self._passthrough_map = passthrough_weight_map
        self._configured_plan = _ConfiguredPlan(
            deploy_plan, rules, dict(source_weight_map), self._source_config_digest
        )
        self.deploy_plan = deploy_plan
        return deploy_plan

    def _build_generic_conversion_deploy_plan(self, source_weight_map):
        if any(
            not isinstance(name, str) or Path(name).name != name
            for name in source_weight_map.values()
        ):
            raise ValueError("Deployment shard names must be local filenames")
        if any(
            name == "rot.weight" or name.endswith(".rot.weight")
            for name in source_weight_map
        ):
            raise ValueError("Deployment source contains rotation weights")

        source_checkpoint = self._inspect_source_for_generic_conversion(
            Path(self.model_path)
        )
        selection_weight_map, _ = build_logical_weight_map(
            source_weight_map, source_checkpoint
        )
        if self._dequantize_to_bf16():
            empty = self.pipeline.prepare_configured_bf16_plan(selection_weight_map)
            deploy_plan = attach_weight_conversion_jobs(empty, source_checkpoint)
            return deploy_plan, deploy_plan.passthrough_map
        resolved_selection = build_tensor_deploy_plan(
            selection_weight_map,
            self.args.deploy_selection,
            config=getattr(self.pipeline, "config", None),
            source_plan=source_checkpoint,
        )
        logger.info(
            "Deployment selection: {} quantized modules planned, {} ignored modules, "
            "MTP modules={} (ignored={}, selected={}), pattern counts={}, "
            "selected sample (up to 20)={}",
            len(resolved_selection.module_schemes),
            len(resolved_selection.ignored_modules),
            len(resolved_selection.mtp.modules),
            len(resolved_selection.mtp.ignored),
            len(resolved_selection.mtp.selected),
            resolved_selection.match_counts,
            sorted(resolved_selection.module_schemes)[:20],
        )
        resolved_selection = validate_tensor_deploy_plan(
            resolved_selection, selection_weight_map, self.pipeline
        )
        deploy_plan = attach_weight_conversion_jobs(
            resolved_selection,
            source_checkpoint,
            unselected_mxfp4_format=getattr(
                self.pipeline, "unselected_mxfp4_format", None
            ),
            requantize_formats=getattr(self.pipeline, "requantize_formats", ()),
            hifp8_groups=getattr(self.pipeline, "hifp8_groups", None),
        )
        return deploy_plan, deploy_plan.passthrough_map

    # ---- Legacy MXFP4->BF16->HiF4 compatibility path ------------------------

    def _prepare_legacy_tensor_deploy_plan(self, original_index=None):
        if original_index is None:
            original_index = self._load_weight_index()
        weight_map = original_index["weight_map"]
        if any(
            not isinstance(name, str) or Path(name).name != name
            for name in weight_map.values()
        ):
            raise ValueError("Deployment shard names must be local filenames")
        if any(
            name == "rot.weight" or name.endswith(".rot.weight") for name in weight_map
        ):
            raise ValueError("Deployment source contains rotation weights")
        self.deploy_plan = build_tensor_deploy_plan(
            weight_map,
            self.args.deploy_selection,
            getattr(self.args, "bit_policy", None),
            config=getattr(self.pipeline, "config", None),
        )
        self.tensor_deploy_plan = validate_tensor_deploy_plan(
            self.deploy_plan, weight_map, self.pipeline
        )
        return self.deploy_plan

    def _run_legacy_mxfp4_hif4_tensorwise(self):
        original_index = self._load_weight_index()
        if getattr(self, "deploy_plan", None) is None:
            self._prepare_legacy_tensor_deploy_plan(original_index)
        plan = self.deploy_plan
        quant_layers = plan.quant_layers
        self._output_tensor_bytes = 0
        self._quantized_modules = set()
        log_mtp_selection(plan.mtp, module_bits=plan.module_bits)
        self._copy_support_files()
        original_weight_map = dict(original_index.get("weight_map", {}))
        weights_by_file = defaultdict(list)
        for weight_name, file_name in original_weight_map.items():
            weights_by_file[file_name].append(weight_name)

        updated_weight_map = {}
        model_dir = Path(self.model_path)
        loaded_files = {}
        self._discard_source_keys = set()
        self._payload_key_files = {}
        self._original_weight_map_for_discard = original_weight_map
        convert_shard = getattr(self.pipeline, "convert_tensorwise_shard", None)
        if not callable(convert_shard):
            convert_shard = self._convert_tensorwise_shard
            quant_layers = plan.module_quant_specs
        for source_file in tqdm(sorted(weights_by_file), desc="Tensor convert..."):
            updated_weight_map.update(
                convert_shard(
                    source_file,
                    model_dir,
                    original_weight_map,
                    quant_layers,
                    loaded_files,
                )
            )
        updated_weight_map = self._drop_discarded_source_keys(updated_weight_map)
        validate_result = getattr(self.pipeline, "validate_tensorwise_result", None)
        if callable(validate_result):
            self._quantized_modules = set(validate_result(plan))
        if self._quantized_modules != plan.selected_modules:
            raise ValueError(
                "Actual quantized modules differ from JSON deployment plan"
            )
        extra_results = {}
        describe = getattr(self.pipeline, "make_description", None)
        if not plan.selected_modules:
            description = {
                "version": "1.0.0",
                "model_quant_type": "FLOAT",
                "metadata": {"amct_chain": "dequant_to_bf16"},
                "group_size": 0,
            }
            description.update({name: "FLOAT" for name in sorted(updated_weight_map)})
        elif callable(describe):
            description = describe(set(updated_weight_map), plan.selected_modules)
        else:
            description = make_description_from_plan(set(updated_weight_map), plan)
        description_path = Path(self.output_dir) / "quant_model_description.json"
        self._write_json_file(description_path, description)
        extra_results["description_path"] = str(description_path)
        output_tensor_bytes = getattr(
            self.pipeline, "output_tensor_bytes", self._output_tensor_bytes
        )
        index_path = self._refresh_weight_index(
            original_index, updated_weight_map, total_size=output_tensor_bytes
        )
        refresh = getattr(self.pipeline, "refresh_config", None)
        if callable(refresh):
            refresh(sorted(plan.ignored_modules), tensor_plan=plan)
        elif not plan.selected_modules:
            self.quant_dtype = None
            self._refresh_config([])
        else:
            specs = tuple(plan.module_quant_specs.values())
            if specs and specs[0].quant_dtype == "hifp" and specs[0].weight_bits == 4:
                self._refresh_config(sorted(plan.ignored_modules), tensor_plan=plan)
        validation_path = Path(self.output_dir) / "deployment_validation.json"
        if plan.selected_modules:
            report = validate_artifacts(Path(self.output_dir), plan)
        else:
            report = {
                "status": "passed",
                "selected_modules": 0,
                "note": "dequant_only_skipped_scheme_validation",
            }
        self._write_json_file(validation_path, report)
        if report["status"] != "passed":
            raise ValueError(
                f"Deployment artifact validation failed; see {validation_path}"
            )
        extra_results["validation_path"] = str(validation_path)
        log_mtp_selection(
            plan.mtp,
            phase="exported",
            quantized_modules=self._quantized_modules,
            module_bits=plan.module_bits,
        )
        logger.info("Exported tensor-converted model to {}", self.output_dir)
        logger.info("Refreshed weight index at {}", index_path)
        return {
            "index_path": index_path,
            "num_output_files": len(set(updated_weight_map.values())),
            **extra_results,
        }

    def _lookup_scale_tensor(
        self, scale_name, original_weight_map, model_dir, loaded_files, local_tensors
    ):
        if scale_name in local_tensors:
            return local_tensors[scale_name]
        if scale_name not in original_weight_map:
            return None
        file_name = original_weight_map[scale_name]
        if file_name not in loaded_files:
            path = resolve_safetensors_path(
                model_dir, file_name, self.get_safetensors_files()
            )
            loaded_files[file_name] = load_file(str(path), device="cpu")
        return loaded_files[file_name].get(scale_name)

    @staticmethod
    def _looks_like_mxfp4_e8m0_scale(weight: torch.Tensor, scale: torch.Tensor) -> bool:
        """True when scale is 2-D E8M0 with last_dim * 32 == weight K."""
        if scale is None or weight.ndim != 2 or scale.ndim != 2:
            return False
        e8m0_dtypes = (torch.uint8, torch.int8)
        float8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if float8_e8m0 is not None:
            e8m0_dtypes = (*e8m0_dtypes, float8_e8m0)
        if scale.dtype not in e8m0_dtypes:
            return False
        if weight.shape[0] != scale.shape[0]:
            return False
        return scale.shape[-1] * 32 == weight.shape[-1]

    @classmethod
    def _maybe_decode_mxfp4_weight(cls, weight, scale):
        """Decode MXFP4 packed weight to BF16; return (bf16, e8m0_scale_or_none)."""
        if scale is None or weight.ndim != 2:
            return weight, None
        if weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            if cls._looks_like_mxfp4_e8m0_scale(weight, scale):
                return weight, scale
            return weight, None
        if weight.dtype not in (torch.int8, torch.uint8):
            return weight, None
        if scale.ndim != 2:
            return weight, None
        try:
            decoded = decode_mxfp4_to_bf16(weight, scale)
        except ValueError as exc:
            logger.warning(
                "MXFP4 decode failed (dtype={}, weight={}, scale={}): {}",
                weight.dtype,
                tuple(weight.shape),
                tuple(scale.shape),
                exc,
            )
            return weight, None
        return decoded, scale

    def _convert_tensorwise_shard(
        self, source_file, model_dir, original_weight_map, quant_layers, loaded_files
    ):
        source_path = resolve_safetensors_path(
            model_dir, source_file, self.get_safetensors_files()
        )
        current_state_dict = load_file(str(source_path), device="cpu")
        keep_mxfp_scales = bool(getattr(self.args, "keep_mxfp_scales", False))
        new_state_dict = {}
        consumed_keys = set()
        payload_keys = set()
        for weight_name, weight in current_state_dict.items():
            if weight_name.endswith((".weight_packed", ".weight_shape")):
                continue

            new_state_dict[weight_name] = weight
            if not weight_name.endswith(".weight"):
                continue

            module_name = weight_name.rsplit(".", 1)[0]
            out_weight = weight
            e8m0_scale = None
            scale_name = None
            if weight.ndim == 2:
                prefix = module_name
                for cand in (
                    prefix + ".scale",
                    prefix + ".weight_scale",
                    prefix + ".weight_scale_inv",
                    weight_name + "_scale",
                ):
                    scale = self._lookup_scale_tensor(
                        cand,
                        original_weight_map,
                        model_dir,
                        loaded_files,
                        current_state_dict,
                    )
                    if scale is None:
                        continue
                    decoded, attached = self._maybe_decode_mxfp4_weight(weight, scale)
                    if attached is None:
                        continue
                    out_weight = decoded
                    e8m0_scale = attached
                    scale_name = cand
                    break

            if module_name in quant_layers:
                quant_spec = quant_layers[module_name]
                if isinstance(quant_spec, QuantSpec) or self.quant_dtype in {
                    "int",
                    "mxfp",
                    "hifp",
                }:
                    state_dict = self._export_tensor_payload(
                        weight_name,
                        out_weight,
                        quant_spec,
                        e8m0_scale=e8m0_scale,
                    )
                    new_state_dict.update(state_dict)
                    payload_keys.update(state_dict)
                    if scale_name is not None:
                        consumed_keys.add(scale_name)
                    if hasattr(self, "_quantized_modules"):
                        self._quantized_modules.add(module_name)
            elif e8m0_scale is not None and out_weight is not weight:
                new_state_dict[weight_name] = out_weight
                if keep_mxfp_scales and scale_name is not None:
                    new_state_dict[scale_name] = tensor_to_raw_u8(e8m0_scale)
                    payload_keys.add(scale_name)
                    consumed_keys.add(scale_name)
                elif scale_name is not None:
                    consumed_keys.add(scale_name)

        for packed_name, packed in current_state_dict.items():
            if not packed_name.endswith(".weight_packed"):
                continue
            prefix = packed_name.removesuffix(".weight_packed")
            logical_weight_name = prefix + ".weight"
            shape_name = prefix + ".weight_shape"
            consumed_keys.add(packed_name)
            if shape_name in current_state_dict:
                consumed_keys.add(shape_name)
            if logical_weight_name in current_state_dict:
                continue
            scale_name = prefix + ".weight_scale"
            scale = self._lookup_scale_tensor(
                scale_name,
                original_weight_map,
                model_dir,
                loaded_files,
                current_state_dict,
            )
            if scale is None:
                raise KeyError(
                    f"{packed_name} missing companion {scale_name} for MXFP4 decode"
                )
            out_weight, e8m0_scale = self._maybe_decode_mxfp4_weight(
                tensor_to_raw_u8(packed), scale
            )
            if e8m0_scale is None:
                raise ValueError(f"Failed to decode MXFP4 packed weight {packed_name}")
            consumed_keys.add(scale_name)
            module_name = prefix
            if module_name in quant_layers:
                quant_spec = quant_layers[module_name]
                if isinstance(quant_spec, QuantSpec) or self.quant_dtype in {
                    "int",
                    "mxfp",
                    "hifp",
                }:
                    state_dict = self._export_tensor_payload(
                        logical_weight_name,
                        out_weight,
                        quant_spec,
                        e8m0_scale=e8m0_scale,
                    )
                    new_state_dict.update(state_dict)
                    payload_keys.update(state_dict)
                    if hasattr(self, "_quantized_modules"):
                        self._quantized_modules.add(module_name)
            else:
                new_state_dict[logical_weight_name] = out_weight
                if keep_mxfp_scales:
                    new_state_dict[scale_name] = tensor_to_raw_u8(e8m0_scale)
                    payload_keys.add(scale_name)

        for key in consumed_keys:
            if key not in payload_keys:
                new_state_dict.pop(key, None)

        discard = getattr(self, "_discard_source_keys", None)
        if discard is not None:
            discard.update(consumed_keys)
        payload_files = getattr(self, "_payload_key_files", None)
        if payload_files is not None:
            for key in payload_keys:
                payload_files[key] = source_file

        self._write_safetensor_file(source_file, new_state_dict)
        self._output_tensor_bytes = getattr(self, "_output_tensor_bytes", 0) + sum(
            tensor.numel() * tensor.element_size() for tensor in new_state_dict.values()
        )
        return {weight_name: source_file for weight_name in new_state_dict}

    def _drop_discarded_source_keys(self, updated_weight_map: dict) -> dict:
        """Remove consumed source keys that landed in another output shard."""
        discard = getattr(self, "_discard_source_keys", None) or set()
        if not discard:
            return updated_weight_map
        payload_files = getattr(self, "_payload_key_files", None) or {}
        orig_map = getattr(self, "_original_weight_map_for_discard", None) or {}
        by_file: dict[str, list[str]] = defaultdict(list)
        for key in discard:
            payload_file = payload_files.get(key)
            mapped = updated_weight_map.get(key)
            candidates = set()
            if mapped is not None and mapped != payload_file:
                candidates.add(mapped)
            elif payload_file is not None:
                orig = orig_map.get(key)
                if orig is not None and orig != payload_file:
                    candidates.add(orig)
            for file_name in candidates:
                by_file[file_name].append(key)
        for file_name, keys in by_file.items():
            path = Path(self.output_dir) / file_name
            if not path.exists():
                for key in keys:
                    if payload_files.get(key) is None:
                        updated_weight_map.pop(key, None)
                continue
            tensors = load_file(str(path), device="cpu")
            removed_bytes = 0
            for key in keys:
                tensor = tensors.pop(key, None)
                if payload_files.get(key) is None:
                    updated_weight_map.pop(key, None)
                if tensor is not None:
                    removed_bytes += tensor.numel() * tensor.element_size()
            if not removed_bytes:
                continue
            self._output_tensor_bytes = max(
                0, getattr(self, "_output_tensor_bytes", 0) - removed_bytes
            )
            if tensors:
                self._write_safetensor_file(file_name, tensors)
            elif path.exists():
                path.unlink()
        for key, payload_file in payload_files.items():
            if key in discard:
                updated_weight_map[key] = payload_file
        return updated_weight_map

    def _export_tensor_payload(
        self,
        weight_name: str,
        weight: torch.Tensor,
        bit: int | QuantSpec,
        *,
        e8m0_scale: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if (
            not weight_name.endswith(".weight")
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or weight.numel() == 0
        ):
            raise ValueError(f"Selected weight {weight_name} must be nonempty 2-D BF16")
        if not torch.isfinite(weight).all():
            raise ValueError(f"Selected weight {weight_name} must be finite")
        if isinstance(bit, QuantSpec):
            quant_dtype = bit.quant_dtype
            weight_bits = bit.weight_bits
            activation_bits = bit.activation_bits
        else:
            quant_dtype = self.quant_dtype
            weight_bits = bit
            activation_bits = 8
        if quant_dtype == "mxfp" and weight.shape[1] % 32 != 0:
            raise ValueError(
                f"MXFP weight {weight_name} input size must be divisible by 32"
            )
        if quant_dtype == "hifp" and weight_bits == 4:
            if weight.shape[1] % 64 != 0:
                raise ValueError(
                    f"HiF4 weight {weight_name} input size must be divisible by 64"
                )
            hif4_scale_format = getattr(self.args, "hif4_scale_format", "e6m2")
            value, scale, _recon = pack_bf16_to_hif4(
                weight,
                hif4_scale_format=hif4_scale_format,
                e8m0_scale=e8m0_scale,
            )
            prefix = weight_name.removesuffix(".weight")
            payload = {weight_name: value, prefix + ".scale": scale}
            return adapt_payload(
                weight_name,
                payload,
                quant_dtype=quant_dtype,
                weight_bits=weight_bits,
                activation_bits=activation_bits,
            )
        quant_cls = DTYPE_REGISTRY.get(quant_dtype)
        payload = quant_payload(
            quant_cls,
            weight_name,
            weight,
            weight_bits,
            block_size_col=getattr(self.args, "block_size_col", 128),
            scale_dtype=getattr(self.args, "scale_dtype", "fp32"),
            hif4_scale_format=getattr(self.args, "hif4_scale_format", "e6m2"),
        )
        payload = adapt_payload(
            weight_name,
            payload,
            quant_dtype=quant_dtype,
            weight_bits=weight_bits,
            activation_bits=activation_bits,
        )
        return payload

    def _write_block_file(self, layer_idx: int, layer_tensors: dict[str, object]):
        width = max(3, len(str(max(self.pipeline.num_layers - 1, 0))))
        file_name = f"layer_{layer_idx:0{width}d}.safetensors"
        self._write_safetensor_file(file_name, layer_tensors)
        return {weight_name: file_name for weight_name in layer_tensors}

    def _write_remaining_original_weights(
        self,
        original_weight_map: dict[str, str],
        replaced_original_weights: set[str],
    ):
        remaining_by_file = defaultdict(list)
        for weight_name, file_name in original_weight_map.items():
            if weight_name in replaced_original_weights:
                continue
            remaining_by_file[file_name].append(weight_name)

        max_shard_size = 8 * 1024**3
        rest_idx = 0
        current_tensors = {}
        current_size = 0
        updated_entries = {}

        def flush_current():
            nonlocal rest_idx, current_tensors, current_size
            if not current_tensors:
                return
            file_name = f"rest_{rest_idx:05d}.safetensors"
            self._write_safetensor_file(file_name, current_tensors)
            for weight_name in current_tensors:
                updated_entries[weight_name] = file_name
            rest_idx += 1
            current_tensors = {}
            current_size = 0

        model_dir = Path(self.model_path)
        for source_file in sorted(remaining_by_file):
            source_path = resolve_safetensors_path(
                model_dir, source_file, self.get_safetensors_files()
            )
            with safe_open(str(source_path), framework="pt", device="cpu") as f:
                for weight_name in remaining_by_file[source_file]:
                    tensor = f.get_tensor(weight_name)
                    tensor_size = tensor.numel() * tensor.element_size()
                    if current_tensors and current_size + tensor_size > max_shard_size:
                        flush_current()
                    current_tensors[weight_name] = tensor
                    current_size += tensor_size

        flush_current()
        return updated_entries

    def _write_safetensor_file(self, file_name: str, tensors: dict[str, object]):
        if not tensors:
            return
        output_path = Path(self.output_dir) / file_name
        tmp_path = output_path.parent / f".{output_path.name}.tmp"
        save_file(tensors, str(tmp_path))
        os.replace(tmp_path, output_path)
