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
"""Execute DeployNode lists into checkpoint tensors."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from amct_pytorch.common.models.llm.common.deploy_contracts import DeployNode

from ..vllm_adapter import adapt_blockwise_payload, build_quant_type


@dataclass(frozen=True)
class LayerDeployResult:
    tensors: dict[str, torch.Tensor]
    tensor_name_to_quant_type_map: dict[str, str]
    replaced_source_tensor_names: frozenset[str]


@dataclass
class TensorEntry:
    """One exported tensor and its deploy metadata."""

    tensor: torch.Tensor
    quant_type: str


def _export_weight_node(node: DeployNode) -> dict[str, TensorEntry]:
    """Export one weight node into full tensor names and metadata."""
    spec = node.quant_spec()
    quant_type = build_quant_type(spec)

    if quant_type == "FLOAT":
        weight = node.get_weight().detach().cpu().contiguous().clone()
        return {node.key: TensorEntry(weight, quant_type)}

    payload = adapt_blockwise_payload(node.export_deploy(), spec)
    if "weight" not in payload:
        raise RuntimeError(f"{node.key}: weight node did not write a weight")

    entries = {}
    for key, tensor in payload.items():
        tensor_name = (
            node.key if key == "weight" else f"{node.key.removesuffix('.weight')}.{key}"
        )
        entries[tensor_name] = TensorEntry(tensor, quant_type)
    return entries


def _export_cache_node(node: DeployNode) -> dict[str, TensorEntry]:
    """Export one cache node into full tensor names and metadata."""
    payload = node.export_deploy()
    if not payload:
        return {}
    cache_spec = node.quant_spec()
    quant_type = build_quant_type(cache_spec)
    entries = {}
    for param_name, tensor in payload.items():
        entries[f"{node.key}.{param_name}"] = TensorEntry(tensor, quant_type)
    return entries


def export_layer(nodes: list[DeployNode]) -> LayerDeployResult:
    """Export one layer's nodes into checkpoint tensors and description data."""
    layer_entries: dict[str, TensorEntry] = {}
    # Every weight node writes its weight and records its source checkpoint tensor as replaced.
    replaced_sources: set[str] = set()

    for node in nodes:
        if node.kind == "cache":
            layer_entries.update(_export_cache_node(node))
            continue

        replaced_sources.add(node.source_checkpoint_name or node.key)
        layer_entries.update(_export_weight_node(node))

    return LayerDeployResult(
        tensors={
            tensor_name: entry.tensor for tensor_name, entry in layer_entries.items()
        },
        tensor_name_to_quant_type_map={
            tensor_name: entry.quant_type
            for tensor_name, entry in layer_entries.items()
        },
        replaced_source_tensor_names=frozenset(replaced_sources),
    )
