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
import re
from pathlib import Path

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    MtpSelectionReport,
    ResolvedDeployPlan,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_validation import (
    _DTYPE_BYTES,
    _ShardArtifactObserver,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    configured_schemes,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    MXFP8,
)
from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
)

_EXPERT_RE = re.compile(
    r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(?:gate_proj|up_proj|down_proj)$"
)


@MODEL_REGISTRY.register(
    name="inkling2_mini",
    task="llm",
    family="inkling",
    description="Inkling2 Mini tensorwise deploy",
)
class Inkling2Mini:
    """Lightweight deployment-only adapter for Inkling2 Mini."""

    # Downstream inference requires decoding and rescaling even the MXFP8 layers.
    requantize_formats = (MXFP8,)

    def __init__(self, args):
        if getattr(args, "granularity", None) != "tensor" or not isinstance(
            getattr(args, "deploy_selection", None), DeploySelection
        ):
            raise ValueError("inkling2_mini supports only deploy --granularity tensor")
        if not args.deploy_selection.dequantize_to_bf16:
            for scheme in configured_schemes(args.deploy_selection):
                if scheme.quant_dtype not in {"int", "mxfp"}:
                    raise ValueError(
                        "Inkling2 tensor deployment supports INT and MXFP targets, "
                        f"got {scheme.quant_dtype!r}"
                    )
        self.args = args
        self.model_path = Path(args.model)
        self.config = json.loads(
            (self.model_path / "config.json").read_text(encoding="utf-8")
        )

    def _is_expert(self, name: str) -> bool:
        match = _EXPERT_RE.fullmatch(name)
        if match is None:
            return False
        text = self.config.get("text_config", self.config)
        num_layers = text.get("num_hidden_layers", 0)
        num_experts = text.get("n_routed_experts", 0)
        if (
            isinstance(num_layers, int)
            and num_layers > 0
            and int(match[1]) >= num_layers
        ):
            return False
        if (
            isinstance(num_experts, int)
            and num_experts > 0
            and int(match[2]) >= num_experts
        ):
            return False
        return True

    def get_deploy_candidates(self, module_names):
        return {name for name in module_names if self._is_expert(name)}

    def validate_deploy_selection(self, selected):
        if not selected or any(not self._is_expert(name) for name in selected):
            raise ValueError("Expected Inkling expert projections")

    def prepare_configured_bf16_plan(self, mapping):
        self._bf16_mapping = dict(mapping)
        self.safetensors_files = collect_safetensors_files(self.model_path)
        empty = frozenset()
        self._bf16_plan = ResolvedDeployPlan(
            module_schemes={},
            ignored_modules=empty,
            unselected_weight_modules=frozenset(
                k[:-7] for k in mapping if k.endswith(".weight")
            ),
            match_counts={},
            mtp=MtpSelectionReport(empty, empty, empty),
        )
        return self._bf16_plan

    def validate_bf16_export(self, directory, source_index, *, plan=None):
        """Compare output headers with the expanded BF16 plan and untouched tensors."""
        del source_index
        directory = Path(directory)
        index = json.loads(
            (directory / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        mapping = self._bf16_mapping
        plan = plan or self._bf16_plan
        shards = set(mapping.values())
        observed = _ShardArtifactObserver(directory, plan.module_schemes)
        for path in sorted(directory.glob("*.safetensors")):
            observed.observe(path.name)
        errors = list(observed.errors)
        if index["weight_map"] != mapping or observed.locations != mapping:
            errors.append("Output index differs from the expanded source weight map")
        if observed.shards != shards or any(
            p.name not in shards for p in directory.glob("*.safetensors")
        ):
            errors.append("Output shard names differ from source index")
        expected = {}
        for job in plan.weight_conversion_jobs.values():
            for output in job.output.values():
                expected[output.key] = (output.dtype, list(output.shape))
        for name, ref in (plan.passthrough_tensors or {}).items():
            expected[name] = (ref.storage_dtype, list(ref.storage_shape))
        total = 0
        for name in sorted(mapping):
            spec = expected.get(name)
            if spec is None or observed.headers.get(name) != spec:
                errors.append(f"Unexpected output dtype or shape for {name}")
                continue
            dtype, shape = spec
            if dtype not in _DTYPE_BYTES:
                errors.append(f"Unsupported output dtype {dtype} for {name}")
                continue
            total += math.prod(shape) * _DTYPE_BYTES[dtype]
        if total != observed.total_bytes or total != index["metadata"]["total_size"]:
            errors.append("Index total_size differs from floating-point tensor bytes")
        return {
            "status": "failed" if errors else "passed",
            "mode": "dequantize",
            "errors": errors,
            "tensor_count": len(mapping),
            "total_tensor_bytes": total,
            "shards": sorted(shards),
        }
