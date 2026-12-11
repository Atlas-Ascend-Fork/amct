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
"""Tensorwise deployment of Inkling2 Mini mixed expert checkpoints."""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    adapt_payload,
    quant_payload,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    MtpSelectionReport,
    ResolvedDeployPlan,
    build_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    QuantSchemeKey,
    get_quant_scheme,
)
from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
    resolve_safetensors_path,
)
from amct_pytorch.common.utils.nvfp4_format import nvfp4_weight_dequant
from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY
from amct_pytorch.quantization.dtypes.fp_impl import weight_dequant


@torch.no_grad()
def _decode_expert_rows(weight, scale, source_format, *, amax=None, denominator=None):
    """Decode [rows, stored_cols] and its aligned block scales to a BF16 matrix.

    source_format is compute_dtype from the weight's hf_quant_config parameter group.
    For NVFP4, pass the current expert's amax and the projection-wide denominator.
    """
    if source_format == "mxfp8":
        return weight_dequant(weight, scale, block_size=32, is_mx=True).to(
            torch.bfloat16
        )

    outer_scale = amax / denominator.reshape(())
    # Match Inkling2LoopDequantizeExperts: apply the block scale to the decoded
    # values before multiplying by the per-expert factor and rounding to BF16.
    # A unit outer scale leaves the exact E2M1 x E4M3 product (representable
    # even in BF16). Apply the checkpoint's per-expert factor in FP32 last.
    values = nvfp4_weight_dequant(weight, scale, outer_scale.new_ones(()))
    return (values.float() * outer_scale).to(torch.bfloat16)


def _source_groups(source):
    recipe_path = source / "hf_quant_config.json"
    try:
        contents = recipe_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            exc.errno,
            "Missing Inkling2 quantization recipe. Set --model to the original Inkling2 Mini checkpoint directory",
            exc.filename,
        ) from exc
    recipe = json.loads(contents)
    return {
        name: group["compute_dtype"]
        for group in recipe["model"]["parameter_groups"]
        if group["compute_dtype"] in {"nvfp4", "mxfp8"}
        for name in group["tensors"]
    }


def _is_packed_expert_weight(name):
    return name.endswith((".experts.w13_weight", ".experts.w2_weight"))


def _decode_projection(name, fmt, tensors, text, device):
    weight = tensors(name)
    scale = tensors(name + "_scale")
    amax = denominator = None
    nvfp4 = fmt == "nvfp4"
    if nvfp4:
        amax = tensors(name + "_amax")[:].to(device)
        denominator = tensors(name + "_outer_scale_denominator")[:].to(device)
    if not _is_packed_expert_weight(name):
        yield (
            name,
            _decode_expert_rows(
                weight[:].to(device),
                scale[:].to(device),
                fmt,
                amax=amax,
                denominator=denominator,
            ),
        )
        return
    for i in range(text["n_routed_experts"]):
        matrix = _decode_expert_rows(
            weight[i].to(device),
            scale[i].to(device),
            fmt,
            amax=amax[i] if nvfp4 else None,
            denominator=denominator if nvfp4 else None,
        )
        keys = _expert_weight_names(name, i)
        if len(keys) == 1:
            yield keys[0], matrix
        else:
            # Native w13 interleaves gate and up rows.
            yield keys[0], matrix[::2].contiguous()
            yield keys[1], matrix[1::2].contiguous()


def _expert_weight_names(native, expert):
    prefix, projection = native.rsplit(".", 1)
    projections = (
        ("gate_proj", "up_proj") if projection == "w13_weight" else ("down_proj",)
    )
    return tuple(f"{prefix}.{expert}.{part}.weight" for part in projections)


@MODEL_REGISTRY.register(
    name="inkling2_mini",
    task="llm",
    family="inkling",
    description="Inkling2 Mini tensorwise deploy",
)
class Inkling2Mini:
    """Read checkpoint tensors directly, without instantiating the loop transformer."""

    def __init__(self, args):
        if getattr(args, "granularity", None) != "tensor" or not isinstance(
            getattr(args, "deploy_selection", None), DeploySelection
        ):
            raise ValueError("inkling2_mini supports only deploy --granularity tensor")
        self.args = args
        self.model_path = Path(args.model)
        self.config = json.loads(
            (self.model_path / "config.json").read_text(encoding="utf-8")
        )
        self.groups = _source_groups(self.model_path)

    @staticmethod
    def validate_deploy_source(args):
        # The per-tensor recipe identifies this adapter's mixed-precision source.
        return (Path(args.model) / "hf_quant_config.json").is_file()

    def prepare_tensor_deploy_plan(self, mapping):
        self.auxiliary = {name + "_scale" for name in self.groups}
        for name, fmt in self.groups.items():
            if fmt == "nvfp4":
                self.auxiliary.update(
                    (name + "_amax", name + "_outer_scale_denominator")
                )
        logical = {
            name: Path(filename).name
            for name, filename in mapping.items()
            if name not in self.groups and name not in self.auxiliary
        }
        for name in self.groups:
            if not _is_packed_expert_weight(name):
                logical[name] = Path(mapping[name]).name
                continue
            for expert in range(self.config["text_config"]["n_routed_experts"]):
                for key in _expert_weight_names(name, expert):
                    logical[key] = Path(mapping[name]).name
        selection = self.args.deploy_selection
        if selection.dequantize_to_bf16:
            self._bf16_mapping = logical
            empty = frozenset()
            plan = ResolvedDeployPlan(
                module_quant_specs={},
                selected_weight_keys=empty,
                ignored_modules=empty,
                unselected_weight_modules=frozenset(
                    k[:-7] for k in logical if k.endswith(".weight")
                ),
                match_counts={},
                mtp=MtpSelectionReport(empty, empty, empty),
            )
        else:
            plan = build_tensor_deploy_plan(logical, selection)
        if any(
            spec.quant_dtype not in {"int", "mxfp"}
            for spec in plan.module_quant_specs.values()
        ):
            raise ValueError("Inkling2 tensor deployment supports INT and MXFP targets")
        self._deploy_specs = plan.module_quant_specs
        self._processed_modules = set()
        self.output_tensor_bytes = 0
        self.safetensors_files = collect_safetensors_files(self.model_path)
        return plan

    def _iter_shard_weights(self, source_file, mapping):
        # Scales and weights may live in different shards. Keep referenced shard
        # handles only for this conversion and read one expert slice at a time.
        with ExitStack() as stack:
            opened = {}

            def open_shard(filename):
                if filename not in opened:
                    path = resolve_safetensors_path(
                        self.model_path, filename, self.safetensors_files
                    )
                    opened[filename] = stack.enter_context(
                        safe_open(str(path), framework="pt", device="cpu")
                    )
                return opened[filename]

            def get_slice(key):
                return open_shard(mapping[key]).get_slice(key)

            shard = open_shard(source_file)
            keys = {key for key, filename in mapping.items() if filename == source_file}
            for name in sorted(keys - self.auxiliary):
                if name in self.groups:
                    yield from _decode_projection(
                        name,
                        self.groups[name],
                        get_slice,
                        self.config["text_config"],
                        self.args.device,
                    )
                else:
                    yield name, shard.get_tensor(name)

    def _deploy_payload(self, name, tensor):
        module = name.removesuffix(".weight")
        if not name.endswith(".weight") or module not in self._deploy_specs:
            return {name: tensor.detach().cpu()}
        tensor = tensor.to(self.args.device)
        spec = self._deploy_specs[module]
        payload = quant_payload(
            DTYPE_REGISTRY.get(spec.quant_dtype),
            name,
            tensor,
            spec.weight_bits,
            block_size_col=self.args.block_size_col,
            scale_dtype=self.args.scale_dtype,
        )
        payload = {key: value.detach().cpu() for key, value in payload.items()}
        result = adapt_payload(
            name, payload, spec.quant_dtype, spec.weight_bits, spec.activation_bits
        )
        self._processed_modules.add(module)
        return result

    def convert_tensorwise_shard(
        self, source_file, model_dir, original_weight_map, quant_layers, loaded_files
    ):
        output = {}
        for name, tensor in self._iter_shard_weights(source_file, original_weight_map):
            output.update(self._deploy_payload(name, tensor))
        if not output:  # This shard held only source quantization metadata.
            return {}
        destination = Path(self.args.output_dir) / Path(source_file).name
        temporary = destination.with_name(f".{destination.name}.tmp")
        try:
            save_file(output, str(temporary), metadata={"format": "pt"})
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        self.output_tensor_bytes += sum(
            value.numel() * value.element_size() for value in output.values()
        )
        return dict.fromkeys(output, destination.name)

    def validate_tensorwise_result(self, plan):
        return self._processed_modules

    def make_description(self, output_tensor_names, selected_modules):
        schemes = {
            spec: get_quant_scheme(
                QuantSchemeKey(spec.quant_dtype, spec.weight_bits, spec.activation_bits)
            )
            for spec in set(self._deploy_specs.values())
        }
        if len(schemes) == 1:
            description = next(iter(schemes.values())).globals_dict()
        else:
            description = {"group_size": 32}

        description.update(dict.fromkeys(sorted(output_tensor_names), "FLOAT"))
        for module in selected_modules:
            scheme = schemes[self._deploy_specs[module]]
            for suffix in scheme.tensor_suffixes:
                name = module + suffix
                if name not in output_tensor_names:
                    raise ValueError(f"Inkling2 deployment output is missing {name}")
                description[name] = scheme.model_quant_type
        return description

    def validate_bf16_export(self, directory, source_index):
        """Compare output headers with the source layout, including untouched FP32 tensors."""
        index = json.loads(
            (directory / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        mapping = self._bf16_mapping
        source_map = source_index["weight_map"]
        shards = set(mapping.values())
        errors = []
        if index["weight_map"] != mapping:
            errors.append("Output index differs from the expanded source weight map")
        if {p.name for p in directory.glob("*.safetensors")} != shards:
            errors.append("Output shard names differ from source index")
        text = self.config["text_config"]
        hidden, intermediate = text["hidden_size"], text["intermediate_size"]
        total = 0
        for filename in sorted(shards):
            path = resolve_safetensors_path(
                self.model_path, filename, self.safetensors_files
            )
            with (
                safe_open(str(path), framework="pt") as source,
                safe_open(str(directory / filename), framework="pt") as output,
            ):
                keys = {k for k, f in mapping.items() if f == filename}
                if set(output.keys()) != keys:
                    errors.append(f"Tensor names differ for {filename}")
                    continue
                for name in keys:
                    if name in source_map:
                        header = source.get_slice(name)
                        shape = header.get_shape()
                        if name in self.groups:
                            dtype = "BF16"
                            if self.groups[name] == "nvfp4":
                                shape[-1] *= 2  # Two FP4 values per stored byte.
                        else:
                            dtype = header.get_dtype()
                    else:
                        dtype = "BF16"
                        shape = (
                            [hidden, intermediate]
                            if name.endswith(".down_proj.weight")
                            else [intermediate, hidden]
                        )
                    header = output.get_slice(name)
                    if header.get_dtype() != dtype or header.get_shape() != shape:
                        errors.append(f"Unexpected output dtype or shape for {name}")
                    total += math.prod(shape) * {"BF16": 2, "F32": 4}[dtype]
        if total != index["metadata"]["total_size"]:
            errors.append("Index total_size differs from floating-point tensor bytes")
        return {
            "status": "failed" if errors else "passed",
            "mode": "dequantize",
            "errors": errors,
            "tensor_count": len(mapping),
            "total_tensor_bytes": total,
            "shards": sorted(shards),
        }

    def refresh_config(self, ignored, *, tensor_plan):
        # Deployment metadata is in quant_model_description.json.
        config = {k: v for k, v in self.config.items() if k != "quantization_config"}
        path = Path(self.args.output_dir) / "config.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
        temporary.replace(path)
        (path.parent / "hf_quant_config.json").unlink(missing_ok=True)
