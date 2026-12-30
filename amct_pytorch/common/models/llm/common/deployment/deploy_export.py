# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
from __future__ import annotations

import json
from pathlib import Path

import torch
from loguru import logger
from safetensors.torch import load_file
from torch import nn

from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
    resolve_safetensors_path,
)
from amct_pytorch.quantization.dtypes.fp_impl import weight_dequant
from amct_pytorch.quantization.dtypes.hifp_impl import (
    E6M2_MBITS,
    HIF4_SCALE_FORMAT_E6M2,
    scale_mbits_from_format,
)
from amct_pytorch.quantization.modules.quant_linear import QuantLinear

from .schemes import QuantScheme, QuantSpec, effective_schemes, get_quant_scheme


def generate_quant_group(a_bits=8, w_bits=8, qtype="float", activation_use_clip=False):
    observer = "minmax" if qtype == "float" else "memoryless"
    act_strategy = "group" if qtype == "float" else "token"
    w_strategy = "group" if qtype == "float" else "channel"
    group_size = 32 if qtype == "float" else None
    quant_group = {
        "input_activations": {
            "actorder": None,
            "block_structure": None,
            "dynamic": True,
            "group_size": group_size,
            "num_bits": a_bits,
            "observer": observer,
            "observer_kwargs": {},
            "strategy": act_strategy,
            "symmetric": True,
            "type": qtype,
        },
        "activation_use_clip": activation_use_clip,
        "output_activations": None,
        "weights": {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": group_size,
            "num_bits": w_bits,
            "observer": observer,
            "observer_kwargs": {},
            "strategy": w_strategy,
            "symmetric": True,
            "type": qtype,
        },
    }
    if a_bits == 16:
        quant_group["input_activations"] = None
    if w_bits == 16:
        quant_group["weights"] = None
    return quant_group


def _default_bits_scheme():
    return [
        {"targets": ["Linear"], "w_bits": 8, "a_bits": 8},
        {"targets": ["MoEGMM"], "w_bits": 8, "a_bits": 8},
    ]


def generate_quant_config(
    cache_scheme,
    ignores,
    is_mx=False,
    bits_scheme=None,
    *,
    linear_bits=None,
    hif4_scale_format=None,
):
    """Generate a quantization configuration dictionary based on the parameters.

    When ``hif4_scale_format`` is set (``e6m2`` / ``e6m0``), it is written to
    ``quantization_config.hif4_scale_format`` so later unpack can tell E6M2
    apart from E6M0 HiF4 checkpoints.
    """
    if bits_scheme is None:
        bits_scheme = _default_bits_scheme()
    if linear_bits:
        # Exact exported Linear targets avoid overlapping class-wide groups.
        other_schemes = []
        for group in bits_scheme:
            targets = [target for target in group["targets"] if target != "Linear"]
            if targets:
                other_schemes.append({**group, "targets": targets})
        grouped = {}
        for name, bits in sorted(linear_bits.items()):
            if tuple(bits) != (16, 16):
                grouped.setdefault(tuple(bits), []).append(name)
        bits_scheme = other_schemes + [
            {"targets": targets, "w_bits": bits[0], "a_bits": bits[1]}
            for bits, targets in grouped.items()
        ]
    qtype = "float" if is_mx else "int"
    config_groups = {}
    for idx, group in enumerate(bits_scheme):
        entry = {"targets": group["targets"]}
        quant_group = generate_quant_group(
            a_bits=group["a_bits"], w_bits=group["w_bits"], qtype=qtype
        )
        # This helper's inactive legacy clip flag is not a QuantizationScheme
        # field. Keep it on the public helper, not in the standard config file.
        quant_group.pop("activation_use_clip")
        entry.update(quant_group)
        config_groups[f"group_{idx}"] = entry
    quant_config = {
        "config_groups": config_groups,
        "format": "float-quantized" if is_mx else "int-quantized",
        "global_compression_ratio": 1,
        "ignore": ignores,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    if cache_scheme is not None:
        quant_config.update(cache_scheme)
    if is_mx:
        quant_config["weight_block_size"] = [1, 32]
    if hif4_scale_format is not None:
        # Validate early so bad CLI values fail before writing a checkpoint.
        scale_mbits_from_format(hif4_scale_format)
        quant_config["hif4_scale_format"] = hif4_scale_format
    return quant_config


def read_hif4_scale_mbits(model_dir) -> int:
    """Read ``hif4_scale_format`` from ``config.json``; default E6M2 for old ckpts."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file():
        return E6M2_MBITS
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        return E6M2_MBITS
    quant_config = config.get("quantization_config") or {}
    if not isinstance(quant_config, dict):
        return E6M2_MBITS
    fmt = quant_config.get("hif4_scale_format", HIF4_SCALE_FORMAT_E6M2)
    return scale_mbits_from_format(fmt)


def _plan_module_schemes(plan) -> dict[str, QuantScheme]:
    schemes = getattr(plan, "module_schemes", None)
    if schemes is not None:
        return dict(schemes)
    specs = getattr(plan, "module_quant_specs", None)
    if specs is None:
        return {}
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


def generate_tensor_quant_config(plan, cache_scheme=None, hif4_scale_format=None):
    """Describe the actual tensor plan without model-specific selection methods.

    User ignore rules and all other unselected weight modules must be FLOAT
    under the legacy broad Linear/MoEGMM targets. Keep the user-only resolved
    ignore set on the plan for selection-equivalence auditing.
    """
    ignores = sorted(plan.ignored_modules | plan.unselected_weight_modules)
    schemes = effective_schemes(_plan_module_schemes(plan).values())
    if not schemes:
        raise ValueError(
            "Tensor quantization config requires a nonempty deployment plan"
        )
    if len(schemes) != 1:
        raise ValueError(
            "Tensor quantization config requires one quantization scheme per model"
        )
    scheme = schemes[0]
    if scheme.quant_dtype == "hifp" and scheme.weight_bits == 4:
        # Lean HiF4 config: do not reuse the INT8 compressed-tensors template
        # (format/quant_method/config_groups disagree with W4A4_HIFP4 weights).
        if hif4_scale_format is None:
            hif4_scale_format = "e6m2"
        scale_mbits_from_format(hif4_scale_format)
        quant_config = {
            "ignore": ignores,
            **scheme.globals_dict(),
            "hif4_scale_format": hif4_scale_format,
        }
        if cache_scheme is not None:
            quant_config.update(cache_scheme)
        return quant_config
    return generate_quant_config(
        cache_scheme,
        ignores,
        is_mx=scheme.quant_dtype == "mxfp",
        bits_scheme=_default_bits_scheme(),
        hif4_scale_format=None,
    )


def get_quant_ignore_linear_names(block, weight_prefix, *, linear_targets=None):
    """Return weight names of non-quantized Linear modules in a block.

    QuantLinear modules using the floating bypass are collected. Quantized
    QuantLinear modules are skipped. Raw nn.Linear modules are collected as
    ignore entries.
    """
    quant_linear_prefixes = tuple(
        f"{name}."
        for name, module in block.named_modules()
        if isinstance(module, QuantLinear)
    )

    names = []
    for name, module in block.named_modules():
        if isinstance(module, QuantLinear):
            if module.w_bits == 16 and module.a_bits == 16:
                names.append(
                    (linear_targets or {}).get(id(module), f"{weight_prefix}{name}")
                )
            continue
        if not isinstance(module, nn.Linear):
            continue
        if any(name.startswith(prefix) for prefix in quant_linear_prefixes):
            continue
        names.append(f"{weight_prefix}{name}")

    return names


def export_block_deploy(
    pipeline, layer_idx: int, quant_ignore_layers: list, *, linear_bits=None
):
    block = pipeline.build_quant_block(layer_idx).to(pipeline.args.device).eval()
    pipeline.load_selected_layer_ptq_params(layer_idx, block, strict=False)
    deploy_tensors = {}
    tensor_routes = {}
    weight_prefix = pipeline.get_layer_weight_prefix(layer_idx)
    bindings = list(pipeline.iter_deploy_bindings(layer_idx, block))
    linear_targets = {
        id(module): weight_key.removesuffix(".weight")
        for weight_key, module in bindings
        if isinstance(module, QuantLinear)
    }
    quant_ignore_layers.extend(
        get_quant_ignore_linear_names(
            block, weight_prefix, linear_targets=linear_targets
        )
    )
    for weight_key, module in bindings:
        if linear_bits is not None and isinstance(module, QuantLinear):
            linear_bits[linear_targets[id(module)]] = (module.w_bits, module.a_bits)
        payload = module.export_deploy()
        deploy_tensors[weight_key] = payload["qweight"]
        tensor_routes[weight_key] = weight_key
        for extra_name, extra_tensor in payload.items():
            if extra_name == "qweight" or extra_tensor is None:
                continue
            extra_key = weight_key.replace(".weight", f".{extra_name}")
            deploy_tensors[extra_key] = extra_tensor
            tensor_routes[extra_key] = weight_key
    return deploy_tensors, tensor_routes


def _load_scales(
    names, original_weight_map, model_dir, loaded_files, safetensors_files=None
):
    """Load scale tensors by name, loading their shards on demand."""
    scales = []
    for name in names:
        file_name = original_weight_map[name]
        if file_name not in loaded_files:
            if safetensors_files is None:
                safetensors_files = collect_safetensors_files(model_dir)
            file_path = resolve_safetensors_path(
                model_dir, file_name, safetensors_files
            )
            loaded_files[file_name] = load_file(str(file_path), device="cpu")
        scales.append(loaded_files[file_name][name])
    return scales


def convert_state_dict(
    weight,
    weight_name,
    scale_inv_name,
    original_weight_map,
    model_dir,
    loaded_files,
    block_size,
    safetensors_files=None,
):
    if weight.element_size() != 1:
        return weight
    try:
        # NVFP4
        if isinstance(scale_inv_name, tuple):
            from amct_pytorch.common.utils.nvfp4_format import nvfp4_weight_dequant

            scale, scale_2 = _load_scales(
                scale_inv_name,
                original_weight_map,
                model_dir,
                loaded_files,
                safetensors_files,
            )
            return nvfp4_weight_dequant(weight, scale, scale_2)
        scale_inv = _load_scales(
            (scale_inv_name,),
            original_weight_map,
            model_dir,
            loaded_files,
            safetensors_files,
        )[0]

        # HiF4 (L1 scale format from quantization_config.hif4_scale_format)
        if (
            weight.dtype == torch.uint8
            and scale_inv.dtype == torch.uint8
            and scale_inv.ndim == 3
            and scale_inv.shape[-1] == 4
        ):
            from amct_pytorch.quantization.dtypes.hifp_impl import hif4_unpack

            weight = hif4_unpack(
                scale_inv, weight, scale_mbits=read_hif4_scale_mbits(model_dir)
            )

        # Official MXFP4: packed E2M1 (int8/uint8) + 2-D E8M0 scale
        # (scale_last * 32 == packed_last * 2).
        elif (
            weight.dtype in (torch.int8, torch.uint8)
            and scale_inv.ndim == 2
            and scale_inv.dtype in (torch.uint8, torch.int8)
            and weight.ndim == 2
            and weight.shape[0] == scale_inv.shape[0]
            and scale_inv.shape[-1] * 32 == weight.shape[-1] * 2
        ):
            from amct_pytorch.quantization.dtypes.hifx4_convert import (
                decode_mxfp4_to_bf16,
            )

            weight = decode_mxfp4_to_bf16(weight, scale_inv)

        # Legacy packed MX path (int8 weight + floating / other block scale).
        elif weight.dtype == torch.int8:
            weight = weight_dequant(
                weight,
                scale_inv,
                block_size=block_size,
                is_mx=True,
                is_packed=True,
            )

        # MXFP8 (FP8 weight, E8M0 block scale). An integer scale marks MX; the last-dim
        # group size is derived from the scale and must tile the weight's last dim exactly.
        elif not torch.is_floating_point(scale_inv):
            n = weight.shape[-1]
            scale_cols = scale_inv.shape[-1] if scale_inv.dim() == weight.dim() else 0
            if scale_cols <= 0 or n % scale_cols != 0:
                raise ValueError(
                    f"MXFP8 weight '{weight_name}': E8M0 scale shape "
                    f"{tuple(scale_inv.shape)} does not tile weight last dim {n} "
                    f"(need a 2-D scale whose last dim divides {n}, e.g. OCP MX group "
                    f"size 32)."
                )
            weight = weight_dequant(
                weight, scale_inv, block_size=n // scale_cols, is_mx=True
            )

        # Standard FP8 dequantization with a floating-point block scale.
        else:
            weight = weight_dequant(weight, scale_inv, block_size=block_size)

    except KeyError:
        logger.warning(
            f"Warning: Missing scale_inv tensor for {weight_name}, skipping conversion"
        )

    return weight


def quant_payload(
    quant_cls,
    weight_name,
    weight,
    bit,
    block_size_col=128,
    scale_dtype="fp32",
    hif4_scale_format="e6m2",
):
    quant_obj = quant_cls(
        int(bit), False, block_size_col, scale_dtype, hif4_scale_format
    )
    payload = quant_obj.export_deploy(weight)
    tensors = {weight_name: payload["qweight"]}
    for extra_name, extra_tensor in payload.items():
        if extra_name == "qweight" or extra_tensor is None:
            continue
        extra_key = weight_name.replace(".weight", f".{extra_name}")
        tensors[extra_key] = extra_tensor
    return tensors


def adapt_payload(
    weight_name: str,
    payload: dict[str, torch.Tensor],
    quant_dtype: str = "int",
    weight_bits: int = 8,
    activation_bits: int = 8,
    *,
    scheme: QuantScheme | None = None,
) -> dict[str, torch.Tensor]:
    """Use the bound scheme when available, otherwise resolve standalone arguments."""
    if not weight_name.endswith(".weight"):
        raise ValueError(f"Deployment payload requires a .weight key: {weight_name}")
    prefix = weight_name.removesuffix(".weight")
    if scheme is None:  # Standalone callers supply the raw specification.
        scheme = get_quant_scheme(QuantSpec(quant_dtype, weight_bits, activation_bits))
    if scheme.quant_dtype == "hifp" and scheme.weight_bits == 4:
        scale_name = prefix + ".scale"
        if set(payload) != {weight_name, scale_name}:
            raise ValueError(
                f"Deployment HiF4 payload for {weight_name} must contain only "
                "weight and scale"
            )
        weight = payload[weight_name]
        scale = payload[scale_name]
        if (
            weight.dtype != torch.uint8
            or weight.ndim != 2
            or weight.numel() == 0
            or weight.shape[1] % (scheme.group_size // 2) != 0
        ):
            raise ValueError(
                f"Deployment {scheme.model_quant_type} payload {weight_name} requires a "
                f"nonempty 2-D UINT8 packed weight with last dim divisible by "
                f"{scheme.group_size // 2}; got {weight.dtype} shape {tuple(weight.shape)}"
            )
        groups = weight.shape[1] * 2 // scheme.group_size
        expected_scale = (weight.shape[0], groups, 4)
        if (
            scale.dtype != torch.uint8
            or scale.ndim != 3
            or scale.shape != expected_scale
        ):
            raise ValueError(
                f"Deployment {scheme.model_quant_type} payload {weight_name} requires "
                f"UINT8 scale shape {list(expected_scale)}; got {scale.dtype} "
                f"shape {tuple(scale.shape)}"
            )
        return dict(payload)
    if scheme.quant_dtype == "hifp":
        raise ValueError(
            "Shared payload adapter does not support hifp W8; "
            "use the adapter-specific HiFloat8 exporter"
        )
    scale_name = prefix + ".weight_scale"
    if set(payload) != {weight_name, scale_name}:
        raise ValueError(
            f"Deployment payload for {weight_name} must contain only weight and weight_scale"
        )
    weight = payload[weight_name]
    scale = payload[scale_name]
    if scheme.quant_dtype == "mxfp":
        weight_dtype = torch.uint8 if scheme.weight_bits == 4 else torch.float8_e4m3fn
        # MXFP4 stores two E2M1 values per byte along the input dimension.
        pack_factor = 8 // scheme.weight_bits
        if (
            weight.dtype != weight_dtype
            or weight.ndim != 2
            or weight.numel() == 0
            or weight.shape[1] * pack_factor % scheme.group_size != 0
        ):
            raise ValueError(
                f"Deployment {scheme.model_quant_type} payload {weight_name} requires a "
                f"nonempty 2-D {weight_dtype} weight with logical input size "
                f"divisible by {scheme.group_size}; got {weight.dtype} "
                f"shape {tuple(weight.shape)}"
            )
        input_size = weight.shape[1] * pack_factor
        expected_scale_shape = (weight.shape[0], input_size // scheme.group_size)
        if scale.dtype != torch.uint8 or scale.shape != expected_scale_shape:
            raise ValueError(
                f"Deployment {scheme.model_quant_type} payload {weight_name} requires a "
                f"UINT8 scale with shape {list(expected_scale_shape)}; "
                f"got {scale.dtype} shape {tuple(scale.shape)}"
            )
        return dict(payload)
    if weight.dtype != torch.int8 or weight.ndim != 2 or weight.numel() == 0:
        raise ValueError(
            f"Deployment payload {weight_name} requires a nonempty 2-D INT8 weight"
        )
    if not scale.is_floating_point() or scale.shape != (weight.shape[0], 1):
        raise ValueError(
            f"Deployment payload {weight_name} requires floating scale shape [out, 1]"
        )
    scale = scale.to(torch.bfloat16)
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(
            f"Deployment scale for {weight_name} must remain finite and positive in BF16"
        )
    result = dict(payload)
    result[scale_name] = scale
    result[prefix + ".weight_offset"] = torch.zeros_like(scale)
    return result


def make_description(
    output_tensor_names: set[str],
    selected_modules: frozenset[str],
    quant_dtype: str = "int",
    weight_bits: int = 8,
    activation_bits: int = 8,
    module_schemes=None,
    *,
    module_quant_specs=None,
) -> dict:
    """Describe standalone outputs, preserving the caller's global defaults."""
    default_scheme = get_quant_scheme(
        QuantSpec(quant_dtype, weight_bits, activation_bits)
    )
    if module_schemes is None:
        if module_quant_specs is not None:
            module_schemes = {
                module: (
                    spec
                    if isinstance(spec, QuantScheme)
                    else get_quant_scheme(
                        QuantSpec(
                            spec.quant_dtype, spec.weight_bits, spec.activation_bits
                        )
                    )
                )
                for module, spec in module_quant_specs.items()
            }
        else:
            module_schemes = dict.fromkeys(selected_modules, default_scheme)
    return _describe_modules(
        output_tensor_names, selected_modules, module_schemes, default_scheme
    )


def _describe_modules(
    output_tensor_names, selected_modules, module_schemes, default_scheme
):
    missing = set(selected_modules).difference(module_schemes)
    if missing:
        raise ValueError(
            "Deployment description is missing quantization specs for modules: "
            f"{sorted(missing)}"
        )

    schemes = effective_schemes(module_schemes[name] for name in selected_modules)
    if len(schemes) > 1:
        description = {"group_size": max(scheme.group_size for scheme in schemes)}
    else:
        description = default_scheme.globals_dict()
    description.update(dict.fromkeys(sorted(output_tensor_names), "FLOAT"))
    for module in selected_modules:
        scheme = module_schemes[module]
        unexpected_auxiliary = {module + ".weight_offset"} - {
            module + suffix for suffix in scheme.tensor_suffixes
        }
        unexpected_auxiliary &= output_tensor_names
        if unexpected_auxiliary:
            raise ValueError(
                f"{scheme.model_quant_type} output must not contain weight_offset: "
                f"{sorted(unexpected_auxiliary)}"
            )
        module_tensor_names = {module + suffix for suffix in scheme.tensor_suffixes}
        missing = module_tensor_names - output_tensor_names
        if missing:
            raise ValueError(
                f"Deployment output is missing quantized tensors: {sorted(missing)}"
            )
        for suffix in scheme.tensor_suffixes:
            description[module + suffix] = scheme.model_quant_type
    return description


def make_description_from_plan(output_tensor_names: set[str], plan) -> dict:
    """Generate deployment metadata from the resolved per-module quantization plan."""
    module_schemes = _plan_module_schemes(plan)
    if not module_schemes:
        raise ValueError("Deployment description requires a nonempty deployment plan")
    return _describe_modules(
        output_tensor_names,
        plan.selected_modules,
        module_schemes,
        next(iter(module_schemes.values())),
    )
