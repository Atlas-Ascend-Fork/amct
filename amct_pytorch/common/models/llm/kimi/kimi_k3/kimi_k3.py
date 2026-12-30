# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.

"""Kimi-K3 tensorwise deployment adapter.

Kimi-K3 ships routed experts in the native MXFP4 ``weight_packed`` format.
The adapter validates selection and QuantSpec constraints while delegating
source parsing and conversion to ConfigSourceLayout and Generic Conversion.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    configured_schemes,
)
from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
)

_LAYER_RE = re.compile(r"^language_model\.model\.layers\.(\d+)\.(.+)$")


@MODEL_REGISTRY.register(
    name="kimi_k3",
    task="llm",
    family="kimi",
    description="Kimi-K3 tensorwise deployment only",
)
class KimiK3:
    """Lightweight Kimi-K3 deployment-only registry entry."""

    def __init__(self, args):
        self.validate_deploy_args(args)
        self.args = args
        self.model_path = Path(args.model)
        self.output_dir = Path(args.output_dir)
        self.config = json.loads(
            (self.model_path / "config.json").read_text(encoding="utf-8")
        )
        self.safetensors_files = collect_safetensors_files(self.model_path)

    @staticmethod
    def validate_deploy_args(args):
        if getattr(args, "granularity", None) != "tensor":
            raise NotImplementedError("Kimi-K3 supports tensor deployment only")
        if getattr(args, "deploy_platform", None) != "ascend950":
            raise ValueError(
                "Kimi-K3 MXFP tensor deployment requires --deploy_platform ascend950"
            )
        if getattr(args, "quant_dtype", None) not in (None, "", "mxfp"):
            raise ValueError(
                "Kimi-K3 tensor deployment is controlled by quant_layers_config"
            )
        selection = getattr(args, "deploy_selection", None)
        if selection is not None and selection.uses_structured_rules:
            for scheme in configured_schemes(selection):
                if scheme.quant_dtype != "mxfp":
                    raise ValueError(
                        f"Kimi-K3 requires mxfp targets, got {scheme.quant_dtype!r}"
                    )
        args.quant_dtype = "mxfp"

    @staticmethod
    def get_deploy_capabilities():
        return {"ascend950": frozenset({"mxfp"})}

    @staticmethod
    def _is_expert(module: str) -> bool:
        return ".block_sparse_moe.experts." in module and module.endswith(
            (".w1", ".w2", ".w3")
        )

    @staticmethod
    def _is_supported_module(module: str) -> bool:
        match = _LAYER_RE.match(module)
        if match is None:
            return False
        suffix = match[2]
        if suffix in {
            "self_attn.q_a_proj",
            "self_attn.q_b_proj",
            "self_attn.kv_a_proj_with_mqa",
            "block_sparse_moe.routed_expert_up_proj",
            "block_sparse_moe.routed_expert_down_proj",
        }:
            return True
        if suffix == "self_attn.o_proj":
            return int(match[1]) in {3 + 4 * i for i in range(23)} | {92}
        return KimiK3._is_expert(module)

    def get_deploy_candidates(self, module_names: set[str]) -> set[str]:
        return {name for name in module_names if self._is_supported_module(name)}

    def validate_deploy_selection(self, selected: set[str]) -> None:
        unsupported = sorted(
            name for name in selected if not self._is_supported_module(name)
        )
        if unsupported:
            raise ValueError(
                f"Unsupported Kimi-K3 Deployment modules: {unsupported[:20]}"
            )
        experts = {name for name in selected if self._is_expert(name)}
        if experts:
            expected = {
                "language_model.model.layers."
                f"{layer}.block_sparse_moe.experts.{expert}.w{projection}"
                for layer in range(1, 93)
                for expert in range(self._num_experts())
                for projection in (1, 2, 3)
            }
            if experts != expected:
                raise ValueError(
                    "Kimi-K3 routed experts must select all native MXFP4 "
                    "w1/w2/w3 tensors"
                )

    def _num_experts(self):
        text_config = self.config.get("text_config", self.config)
        return int(text_config.get("num_experts", 0))

    def validate_deploy_quant_specs(self, schemes):
        if not any(self._is_expert(name) for name in schemes):
            raise ValueError(
                "All native Kimi-K3 routed expert tensors must be selected"
            )
        for name, scheme in schemes.items():
            bits = 4 if self._is_expert(name) else 8
            if (scheme.quant_dtype, scheme.weight_bits, scheme.activation_bits) != (
                "mxfp",
                bits,
                8,
            ):
                raise ValueError(f"Kimi-K3 {name} must use mxfp W{bits}A8")
