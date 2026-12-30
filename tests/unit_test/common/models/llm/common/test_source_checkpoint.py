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

"""Cover missing, conflicting and multi-scope source checkpoint metadata."""

import json

import pytest
import torch
from safetensors.torch import save_file

from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
    inspect_source_checkpoint,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
    execute_weight_conversion,
    plan_weight_conversion,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    BF16,
    MXFP8,
)

from .test_weight_conversion_job import checkpoint


def _bf16_layout(*patterns, exclude=(), supplemental_shards=()):
    data = {
        "version": 1,
        "weights": [
            {"pattern": list(patterns), "role": "linear", "format": "bf16"},
        ],
    }
    if exclude:
        data["exclude"] = list(exclude)
    if supplemental_shards:
        data["supplemental_shards"] = list(supplemental_shards)
    return ConfigSourceLayout(data)


def test_inspect_requires_explicit_layout_adapter(tmp_path):
    checkpoint(
        tmp_path,
        {"model_type": "qwen3"},
        {"data.safetensors": {"x.weight": torch.ones(2, 32, dtype=torch.bfloat16)}},
    )
    with pytest.raises(ValueError, match="layout_adapter is required"):
        inspect_source_checkpoint(tmp_path)


def test_deepseek_nested_roles_and_mxfp8_engram_embedding(tmp_path):
    raw = torch.ones(1, 32).to(torch.float8_e4m3fn)
    scale = torch.full((1, 1), 127, dtype=torch.uint8)
    key = "layers.1.attn.wq_a"
    embedding = "layers.1.engram.embed"
    checkpoint(
        tmp_path,
        {"model_type": "deepseek_v41"},
        {
            "data.safetensors": {
                key + ".weight": raw,
                key + ".scale": scale,
                embedding + ".weight": raw.repeat(3, 2),
                embedding + ".scale": scale.repeat(3, 2),
            },
        },
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": key + ".weight",
                    "role": "attention.compressed",
                    "format": {
                        "type": "block_fp8",
                        "block_shape": [32, 32],
                        "scale_encoding": "UE8M0",
                    },
                    "aux": {"block_scale": "{module}.scale"},
                },
                {
                    "pattern": embedding + ".weight",
                    "role": "engram.embedding",
                    "format": "mxfp8",
                    "aux": {"block_scale": "{module}.scale"},
                },
            ],
        }
    )
    plan = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    assert set(plan.weights) == {key + ".weight", embedding + ".weight"}
    read = plan.weights[embedding + ".weight"]
    assert read.source_format == MXFP8
    assert read.module_role == "engram.embedding"
    assert read.auxiliary["block_scale"].shape == (3, 2)
    assert plan.weights[key + ".weight"].source_format.block_shape == (32, 32)
    assert plan.weights[key + ".weight"].module_role == "attention.compressed"


@pytest.mark.parametrize(
    "width, scale, message",
    [
        (64, None, "missing or conflicting block_scale"),
        (64, torch.ones(1, 2, dtype=torch.uint8), "scale grid"),
        (64, torch.ones(3, 2), "scale grid|UE8M0"),
        (63, torch.ones(3, 2, dtype=torch.uint8), "divisible by 32"),
    ],
)
def test_engram_invalid_format(tmp_path, width, scale, message):
    name = "layers.1.engram.embed"
    tensors = {name + ".weight": torch.ones(3, width).to(torch.float8_e4m3fn)}
    if scale is not None:
        tensors[name + ".scale"] = scale
    checkpoint(tmp_path, {"model_type": "deepseek_v41"}, {"data.safetensors": tensors})
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": name + ".weight",
                    "role": "engram.embedding",
                    "format": "mxfp8",
                    "aux": {"block_scale": "{module}.scale"},
                }
            ],
        }
    )
    if scale is None or width == 63:
        with pytest.raises(ValueError, match=message):
            inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    else:
        plan = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
        assert name + ".weight" in plan.diagnostics


def test_exclude_token_embeddings_and_keep_projections(tmp_path):
    projections = {
        "head.weight",
        "mtp.0.head.weight",
        "mtp.2.markov_head.head.weight",
        "vision.patch_embed.proj.weight",
    }
    excludes = {
        "embed.weight",
        "mtp.0.embed.weight",
        "mtp.2.markov_head.embed.weight",
    }
    checkpoint(
        tmp_path,
        {"model_type": "deepseek_v41"},
        {
            "data.safetensors": {
                key: torch.ones(8, 32, dtype=torch.bfloat16)
                for key in projections | excludes
            }
        },
    )
    layout = _bf16_layout(*sorted(projections), exclude=sorted(excludes))
    plan = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    assert set(plan.weights) == projections
    assert set(plan.passthrough_tensors) == excludes


def test_inkling_mxfp8_uses_stored_one_row_scale_grid(tmp_path):
    stem = "model.llm.layers.20.mlp.experts"
    key = stem + ".w2_weight"
    checkpoint(
        tmp_path,
        {"model_type": "inkling2_loop"},
        {
            "data.safetensors": {
                key: torch.full((2, 2, 32), 1.5).to(torch.float8_e4m3fn),
                key + "_scale": torch.tensor(
                    [[[127], [127]], [[126], [128]]], dtype=torch.uint8
                ),
            }
        },
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": key,
                    "role": "routed_experts",
                    "format": "mxfp8",
                    "layout": {"expert_axis": 0},
                    "name": "{parent}.{expert}.down_proj.weight",
                    "aux": {"block_scale": {"key": "{key}_scale", "select": "same"}},
                }
            ],
        }
    )
    plan = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    name = stem + ".1.down_proj.weight"
    read = plan.weights[name]
    assert read.source_format == MXFP8
    result = execute_weight_conversion(tmp_path, plan_weight_conversion(read, BF16))[
        name
    ]
    expected = torch.tensor([[0.75], [3.0]], dtype=torch.bfloat16).repeat(1, 32)
    assert torch.equal(result, expected)


def test_source_rejects_index_outside_model_directory(tmp_path):
    checkpoint(
        tmp_path,
        {"model_type": "glm_moe_dsa"},
        {"data.safetensors": {"x.weight": torch.ones(1, 32, dtype=torch.bfloat16)}},
    )
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x.weight": "../data.safetensors"}}))
    with pytest.raises(ValueError, match="Invalid SafeTensors index entry"):
        inspect_source_checkpoint(tmp_path, layout_adapter=_bf16_layout("*.weight"))


def test_full_index_reports_unlisted_weights_but_allows_explicit_subset(tmp_path):
    weight = torch.ones((2, 32), dtype=torch.bfloat16)
    index = checkpoint(
        tmp_path,
        {"model_type": "glm_moe_dsa"},
        {
            "part1.safetensors": {
                "good.weight": weight,
                "missing.weight": weight.clone(),
            },
            "part2.safetensors": {"orphan.weight": weight.clone()},
        },
    )
    subset = {"good.weight": index["good.weight"]}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": subset})
    )
    layout = _bf16_layout("*.weight")

    full = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert set(full.weights) == {"good.weight"}
    assert set(full.diagnostics) == {"missing.weight", "orphan.weight"}
    for key in full.diagnostics:
        assert index[key] in full.diagnostics[key]
        assert "missing from the checkpoint index" in full.diagnostics[key]

    sample = inspect_source_checkpoint(
        tmp_path, layout_adapter=layout, weight_map=subset
    )
    assert sample.weights == full.weights
    assert not sample.diagnostics


@pytest.mark.parametrize("owner,duplicate", [("a", "b"), ("b", "a")])
def test_duplicated_scale_blocks_dependent_weight_in_either_shard_order(
    tmp_path, owner, duplicate
):
    key = "model.layers.0.self_attn.q_a_proj"
    scale_key = key + ".weight_scale_inv"
    scale = torch.tensor([[1.0]])
    checkpoint(
        tmp_path,
        {"model_type": "glm_moe_dsa"},
        {
            owner + ".safetensors": {
                key + ".weight": torch.ones((2, 32)).to(torch.float8_e4m3fn),
                scale_key: scale,
            },
            duplicate + ".safetensors": {scale_key: scale},
        },
    )
    index = {key + ".weight": owner + ".safetensors", scale_key: owner + ".safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": key + ".weight",
                    "role": "mla",
                    "format": {
                        "type": "block_fp8",
                        "block_shape": [32, 32],
                        "scale_encoding": "float",
                    },
                    "aux": {"block_scale": "{module}.weight_scale_inv"},
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="block_scale"):
        inspect_source_checkpoint(tmp_path, layout_adapter=layout)


@pytest.mark.parametrize(
    "weight_map,expected",
    [({"main.weight": "model.safetensors"}, {"main.weight"}), ({}, set())],
)
def test_explicit_subset_does_not_open_unlisted_supplemental_shard(
    tmp_path, weight_map, expected
):
    checkpoint(
        tmp_path,
        {"model_type": "inkling2_loop"},
        {"model.safetensors": {"main.weight": torch.ones(2, 32, dtype=torch.bfloat16)}},
    )
    (tmp_path / "mtp.safetensors").write_bytes(b"not a safetensors header")
    layout = _bf16_layout("*.weight", supplemental_shards=("mtp.safetensors",))

    source = inspect_source_checkpoint(
        tmp_path, layout_adapter=layout, weight_map=weight_map
    )
    assert not source.diagnostics
    assert set(source.weights) == expected


@pytest.mark.parametrize("with_index", [True, False])
def test_inspects_the_standalone_supplemental_shard(tmp_path, with_index):
    checkpoint(
        tmp_path,
        {"model_type": "inkling2_loop"},
        {
            "model.safetensors": {
                "model.llm.layers.0.self_attn.q_proj.weight": torch.ones(
                    2, 32, dtype=torch.bfloat16
                )
            },
        },
    )
    raw_name = "layers.0.self_attn.q_proj.weight"
    matrix = torch.full((2, 32), 3.25, dtype=torch.bfloat16)
    save_file({raw_name: matrix}, tmp_path / "mtp.safetensors")
    if not with_index:
        (tmp_path / "model.safetensors.index.json").unlink()
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "supplemental_shards": ["mtp.safetensors"],
            "weights": [
                {
                    "pattern": "model.llm.*.weight",
                    "role": "attention",
                    "format": "bf16",
                },
                {
                    "pattern": "layers.*.weight",
                    "role": "mtp",
                    "format": "bf16",
                    "name": "mtp.{key}",
                },
            ],
        }
    )

    plan = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    assert set(plan.weights) == {
        "model.llm.layers.0.self_attn.q_proj.weight",
        "mtp." + raw_name,
    }
    read = plan.weights["mtp." + raw_name]
    assert read.module_role == "mtp"
    assert read.weight.shard == "mtp.safetensors"
    job = plan_weight_conversion(read, BF16)
    assert not job.steps
    assert torch.equal(
        execute_weight_conversion(tmp_path, job)[read.logical_name], matrix
    )


def test_stage1_passthrough_guard_blocks_orphan_aux_and_uncovered_low_precision(
    tmp_path,
):
    checkpoint(
        tmp_path,
        {"model_type": "qwen3"},
        {
            "model.safetensors": {
                "proj.weight": torch.ones((4, 32), dtype=torch.bfloat16),
                "orphan.weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
                "orphan.w13_weight_amax": torch.ones((1,), dtype=torch.float32),
                "proj.scale": torch.ones((1, 1), dtype=torch.bfloat16),
                "layers.0.custom.fp4_data": torch.zeros((4, 16), dtype=torch.uint8),
                "layers.0.custom.fp8_blob": torch.zeros(
                    (4, 16), dtype=torch.float8_e5m2
                ),
                "orphan.bare.scale": torch.full((4, 1), 127, dtype=torch.uint8),
                "layers.0.unclaimed.qweight": torch.zeros((4, 16), dtype=torch.int8),
                "norm.weight": torch.ones((32,), dtype=torch.float32),
                "hc_pre.hc_scale": torch.ones((2,), dtype=torch.float32),
                "model.llm.layers.0.attn.q_l2_clip.scale": torch.ones(
                    (24, 128), dtype=torch.bfloat16
                ),
                "lookup.offsets": torch.arange(4, dtype=torch.int64),
                "flags": torch.tensor([True, False]),
            }
        },
    )

    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        LogicalProjection,
    )

    class _OnlyProjLayout:
        def iter_projections(self, config, tensors):
            del config
            yield LogicalProjection(
                "proj.weight",
                "linear",
                tensors["proj.weight"],
                format_hint=BF16,
                evidence=("test",),
            )

    plan = inspect_source_checkpoint(tmp_path, layout_adapter=_OnlyProjLayout())
    assert set(plan.weights) == {"proj.weight"}
    assert (
        "Unconsumed quantization auxiliary tensor"
        in (plan.diagnostics["orphan.weight_scale_inv"])
    )
    assert (
        "Unconsumed quantization auxiliary tensor"
        in (plan.diagnostics["orphan.w13_weight_amax"])
    )
    assert "Unconsumed quantization auxiliary tensor" in plan.diagnostics["proj.scale"]
    assert "uncovered suffix" in plan.diagnostics["layers.0.custom.fp4_data"]
    assert "uncovered suffix" in plan.diagnostics["layers.0.custom.fp8_blob"]
    assert "uncovered suffix" in plan.diagnostics["orphan.bare.scale"]
    assert (
        plan.diagnostics["layers.0.unclaimed.qweight"]
        == "Low-precision tensor has no logical projection"
    )
    assert set(plan.passthrough_tensors) == {
        "norm.weight",
        "hc_pre.hc_scale",
        "model.llm.layers.0.attn.q_l2_clip.scale",
        "lookup.offsets",
        "flags",
    }


def test_unindexed_single_shard_excludes_supplemental_passthrough(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))
    save_file(
        {
            "proj.weight": torch.ones(2, 32, dtype=torch.bfloat16),
            "norm.weight": torch.ones(32, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    save_file(
        {"mtp.weight": torch.ones(4, dtype=torch.bfloat16)},
        str(tmp_path / "mtp.safetensors"),
    )
    layout = _bf16_layout("proj.weight", supplemental_shards=("mtp.safetensors",))
    plan = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    assert set(plan.weights) == {"proj.weight"}
    assert set(plan.passthrough_tensors) == {"norm.weight"}
