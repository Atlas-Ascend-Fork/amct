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

"""L1 static checks and L2 synthetic contracts for the source-layout-adapter skill."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    build_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.shard_writer import (
    build_logical_weight_map,
    write_converted_shards,
)
from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
    inspect_source_checkpoint,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
    attach_weight_conversion_jobs,
    plan_weight_conversion,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    BF16,
    HIFP8,
    MXFP4,
    LogicalProjection,
)

REPO_ROOT = Path(__file__).resolve().parents[6]
CHECK_SKILL_SCRIPT = (
    REPO_ROOT
    / ".agents/skills/quant-tools/source-layout-adapter/scripts/check_skill.py"
)
STANDARD_BF16_CONFIG = (
    REPO_ROOT / "amct_pytorch/configs/deploy/common/source_standard_bf16.json"
)
PACKED_MOE_CONFIG = (
    REPO_ROOT
    / "amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json"
)


def _write_checkpoint(
    root: Path,
    config: dict,
    shards: dict[str, dict[str, torch.Tensor]],
) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(root / shard_name))
        weight_map.update(dict.fromkeys(tensors, shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return weight_map


class _EmptyLayout:
    def iter_projections(self, config, tensors):
        del config, tensors
        return ()


class _SyntheticWeightPackedLayout:
    """Minimal synthetic layout for compressed-tensors .weight_packed + .weight_scale."""

    def iter_projections(self, config, tensors):
        del config
        for key, ref in tensors.items():
            if key.endswith(".weight_packed"):
                stem = key.removesuffix(".weight_packed")
                scale = tensors.get(stem + ".weight_scale")
                yield LogicalProjection(
                    stem + ".weight",
                    "routed_experts",
                    ref,
                    format_hint=MXFP4,
                    auxiliary={"block_scale": scale},
                    evidence=("synthetic_weight_packed",),
                )
            elif (
                key.endswith(".weight")
                and ref.storage_dtype == "BF16"
                and len(ref.storage_shape) == 2
                and min(ref.storage_shape) > 0
            ):
                yield LogicalProjection(
                    key,
                    "attention",
                    ref,
                    format_hint=BF16,
                    evidence=("synthetic_bf16",),
                )


# ---------------------------------------------------------------------------
# L1: Skill static path/symbol/anchor/registration/routing contract checks
# ---------------------------------------------------------------------------
@pytest.mark.cpu
def test_l1_skill_static_contract_and_selftest():
    spec = importlib.util.spec_from_file_location(
        "source_layout_adapter_check_skill", CHECK_SKILL_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main(["--verbose"]) == 0
    assert module.main(["--self-test"]) == 0


# ---------------------------------------------------------------------------
# L2-A: Synthetic ConfigSourceLayout packed gated-expert reuse & 0-hop slice
# ---------------------------------------------------------------------------
@pytest.mark.cpu
def test_l2_standard_packed_expert_zero_code_reuse_and_zero_hop_slice(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    dst.mkdir()

    prefix = "model.layers.0.mlp.experts"
    gate_up = (torch.arange(2 * 4 * 32, dtype=torch.bfloat16) / 64.0).reshape(2, 4, 32)
    down = (torch.arange(2 * 32 * 2, dtype=torch.bfloat16) / 64.0).reshape(2, 32, 2)
    q_proj = (torch.arange(4 * 32, dtype=torch.bfloat16) / 64.0).reshape(4, 32)
    k_proj = (torch.arange(4 * 32, dtype=torch.bfloat16) / 32.0).reshape(4, 32)
    norm = torch.ones(32, dtype=torch.bfloat16)
    bias = torch.zeros(4, dtype=torch.bfloat16)
    conv = torch.ones(4, 1, 4, dtype=torch.bfloat16)
    router = torch.ones(2, 32, dtype=torch.float32)
    int_buf = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    own_scale = torch.tensor([0.5], dtype=torch.float32)

    index = _write_checkpoint(
        src,
        {
            "model_type": "synthetic_packed_moe",
            "num_experts": 2,
            "moe_intermediate_size": 2,
        },
        {
            "model-00001.safetensors": {
                "model.layers.0.self_attn.q_proj.weight": q_proj,
                "model.layers.0.self_attn.k_proj.weight": k_proj,
                "model.layers.0.input_layernorm.weight": norm,
                "model.layers.0.self_attn.q_proj.bias": bias,
                "model.layers.0.linear_attn.conv1d.weight": conv,
                "model.layers.0.mlp.gate.weight": router,
                "model.layers.0.linear_attn.step_buf": int_buf,
                "model.layers.0.q_l2_clip.scale": own_scale,
            },
            "model-00002.safetensors": {
                f"{prefix}.gate_up_proj": gate_up,
                f"{prefix}.down_proj": down,
            },
        },
    )

    rules = json.loads(PACKED_MOE_CONFIG.read_text(encoding="utf-8"))
    rules["weights"] = [
        {
            "pattern": "model.layers.0.self_attn.*.weight",
            "role": "attention",
            "format": "bf16",
        },
        *(w for w in rules["weights"] if w["pattern"] != "*.weight"),
    ]
    source = inspect_source_checkpoint(src, layout_adapter=ConfigSourceLayout(rules))
    assert not source.diagnostics
    expected_logical = {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        *(
            f"{prefix}.{e}.{p}.weight"
            for e in range(2)
            for p in ("gate_proj", "up_proj", "down_proj")
        ),
    }
    assert set(source.weights) == expected_logical

    selection_map, passthrough_map = build_logical_weight_map(index, source)
    assert f"{prefix}.gate_up_proj" not in passthrough_map
    assert f"{prefix}.down_proj" not in passthrough_map
    assert set(passthrough_map) == {
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.linear_attn.step_buf",
        "model.layers.0.q_l2_clip.scale",
    }
    assert set(source.passthrough_tensors) == set(passthrough_map)

    selection = DeploySelection(
        quant_layers=(
            QuantLayerRule("model.layers.0.self_attn.q_proj", QuantSpec("mxfp", 8, 8)),
            QuantLayerRule(f"{prefix}.0.gate_proj", QuantSpec("int", 8, 8)),
        )
    )
    plan = build_tensor_deploy_plan(selection_map, selection)
    plan = attach_weight_conversion_jobs(plan, source)

    # Stage-2 passthrough eliminates 0-hop jobs for unselected identity 2-D BF16 weights.
    assert "model.layers.0.self_attn.k_proj.weight" not in plan.weight_conversion_jobs
    assert "model.layers.0.self_attn.k_proj.weight" in plan.passthrough_tensors

    # Unselected packed experts still receive 0-hop slice/rename jobs rather than passthrough.
    for unselected in (
        f"{prefix}.0.up_proj.weight",
        f"{prefix}.0.down_proj.weight",
        f"{prefix}.1.gate_proj.weight",
        f"{prefix}.1.up_proj.weight",
        f"{prefix}.1.down_proj.weight",
    ):
        job = plan.weight_conversion_jobs[unselected]
        assert job.steps == ()
        assert job.target_format == BF16
        assert job.quant_spec is None

    final_passthrough = {k: ref.shard for k, ref in plan.passthrough_tensors.items()}
    result = write_converted_shards(
        src, dst, plan.weight_conversion_jobs, final_passthrough, show_progress=False
    )
    assert result.quantized_modules == frozenset(
        {"model.layers.0.self_attn.q_proj", f"{prefix}.0.gate_proj"}
    )

    shard1 = load_file(str(dst / "model-00001.safetensors"))
    shard2 = load_file(str(dst / "model-00002.safetensors"))
    assert f"{prefix}.gate_up_proj" not in shard2
    assert f"{prefix}.down_proj" not in shard2
    assert f"{prefix}.0.gate_proj.weight_scale" in shard2
    assert f"{prefix}.0.gate_proj.weight_offset" in shard2
    assert "model.layers.0.self_attn.q_proj.weight_scale" in shard1
    assert torch.equal(shard1["model.layers.0.self_attn.k_proj.weight"], k_proj)
    assert torch.equal(shard1["model.layers.0.linear_attn.step_buf"], int_buf)
    assert torch.equal(shard1["model.layers.0.q_l2_clip.scale"], own_scale)
    assert torch.equal(shard1["model.layers.0.linear_attn.conv1d.weight"], conv)
    assert torch.equal(shard2[f"{prefix}.0.up_proj.weight"], gate_up[0, 2:, :])
    assert torch.equal(shard2[f"{prefix}.1.gate_proj.weight"], gate_up[1, :2, :])
    assert torch.equal(shard2[f"{prefix}.1.down_proj.weight"], down[1])


@pytest.mark.cpu
def test_l2_stage1_passthrough_guard_blocks_orphan_quant_aux(tmp_path):
    orphan_scale = "model.layers.0.self_attn.orphan.weight_scale"
    _write_checkpoint(
        tmp_path,
        {"model_type": "synthetic_packed_moe"},
        {
            "model.safetensors": {
                "model.layers.0.self_attn.q_proj.weight": torch.ones(
                    4, 32, dtype=torch.bfloat16
                ),
                orphan_scale: torch.ones(4, 1, dtype=torch.float32),
            }
        },
    )
    source = inspect_source_checkpoint(
        tmp_path, layout_adapter=ConfigSourceLayout.from_json(STANDARD_BF16_CONFIG)
    )
    assert orphan_scale in source.diagnostics
    assert (
        "Unconsumed quantization auxiliary tensor" in source.diagnostics[orphan_scale]
    )


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("tensors", "pattern"),
    [
        (
            {
                "model.layers.0.mlp.experts.gate_up_proj": torch.zeros(
                    2, 4, 8, dtype=torch.bfloat16
                )
            },
            "matched no tensors",
        ),
        (
            {
                "model.layers.0.mlp.experts.gate_up_proj": torch.zeros(
                    2, 3, 8, dtype=torch.bfloat16
                ),
                "model.layers.0.mlp.experts.down_proj": torch.zeros(
                    2, 8, 2, dtype=torch.bfloat16
                ),
                "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                    4, 8, dtype=torch.bfloat16
                ),
            },
            "cannot split into 2 equal parts",
        ),
    ],
)
def test_l2_standard_packed_expert_rejects_malformed_layouts(
    tmp_path, tensors, pattern
):
    _write_checkpoint(tmp_path, {"num_experts": 2}, {"model.safetensors": tensors})
    with pytest.raises(ValueError, match=pattern):
        inspect_source_checkpoint(
            tmp_path, layout_adapter=ConfigSourceLayout.from_json(PACKED_MOE_CONFIG)
        )


# ---------------------------------------------------------------------------
# L2-B: Synthetic .weight_packed + .weight_scale MXFP4 adaptation & conversion
# ---------------------------------------------------------------------------
@pytest.mark.cpu
def test_l2_weight_packed_unclaimed_triggers_low_precision_diagnostic(tmp_path):
    packed_key = (
        "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed"
    )
    scale_key = (
        "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale"
    )
    _write_checkpoint(
        tmp_path,
        {"model_type": "synthetic_weight_packed"},
        {
            "model.safetensors": {
                packed_key: torch.zeros(4, 16, dtype=torch.uint8),
                scale_key: torch.full((4, 1), 127, dtype=torch.uint8),
            }
        },
    )
    source = inspect_source_checkpoint(tmp_path, layout_adapter=_EmptyLayout())
    assert (
        source.diagnostics[packed_key]
        == "Low-precision tensor has no logical projection"
    )
    assert "Unconsumed quantization auxiliary tensor" in source.diagnostics[scale_key]
    assert set(source.diagnostics) == {packed_key, scale_key}


@pytest.mark.cpu
def test_l2_weight_packed_mxfp4_independent_mapping_conversion_and_hifp8_contract(
    tmp_path,
):
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        execute_weight_conversion,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        BF16,
        MXFP4,
        MXFP8,
    )

    src, dst = tmp_path / "src", tmp_path / "dst"
    dst.mkdir()

    e0_stem = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    e1_stem = "language_model.model.layers.1.block_sparse_moe.experts.1.w1"
    attn_key = "language_model.model.layers.1.self_attn.q_a_proj.weight"
    norm_key = "language_model.model.layers.1.input_layernorm.weight"

    # Distinct nibble pairs including 0x8 (-0.0) in low and high nibbles.
    row_bytes = torch.tensor(
        [
            0x80,
            0x08,
            0x21,
            0x43,
            0x65,
            0x76,
            0x98,
            0xBA,
            0xDC,
            0xFE,
            0x19,
            0x2A,
            0x3B,
            0x4C,
            0x5D,
            0x6E,
        ],
        dtype=torch.int64,
    )
    e0_packed = torch.stack(
        [((row_bytes + idx) % 256).to(torch.uint8) for idx in range(4)]
    )
    e0_scale = torch.tensor([[125], [126], [127], [128]], dtype=torch.uint8)
    e1_packed = torch.stack(
        [((row_bytes + idx + 17) % 256).to(torch.uint8) for idx in range(4)]
    )
    e1_scale = torch.tensor([[126], [127], [128], [129]], dtype=torch.uint8)
    attn_bf16 = (torch.arange(4 * 32, dtype=torch.bfloat16) / 32.0).reshape(4, 32)
    norm_bf16 = torch.ones(32, dtype=torch.bfloat16)

    index = _write_checkpoint(
        src,
        {"model_type": "synthetic_weight_packed"},
        {
            "shard-00001.safetensors": {
                e0_stem + ".weight_packed": e0_packed,
                e1_stem + ".weight_packed": e1_packed,
                attn_key: attn_bf16,
                norm_key: norm_bf16,
            },
            "shard-00002.safetensors": {
                e0_stem + ".weight_scale": e0_scale,
                e1_stem + ".weight_scale": e1_scale,
            },
        },
    )

    source = inspect_source_checkpoint(
        src, layout_adapter=_SyntheticWeightPackedLayout()
    )
    assert not source.diagnostics
    assert set(source.weights) == {e0_stem + ".weight", e1_stem + ".weight", attn_key}
    e0_read = source.weights[e0_stem + ".weight"]
    assert e0_read.logical_shape == (4, 32)
    assert e0_read.weight.key == e0_stem + ".weight_packed"
    assert e0_read.auxiliary["block_scale"].key == e0_stem + ".weight_scale"
    assert e0_read.auxiliary["block_scale"].shard == "shard-00002.safetensors"

    for target, expected_steps in (
        (MXFP4, ()),
        (MXFP8, ("mxfp4_to_mxfp8",)),
        (BF16, ("to_bf16",)),
    ):
        job = plan_weight_conversion(e0_read, target)
        assert job.steps == expected_steps
        converted = execute_weight_conversion(src, job)
        if target is MXFP4:
            assert torch.equal(converted[e0_stem + ".weight"], e0_packed)
            assert torch.equal(converted[e0_stem + ".weight_scale"], e0_scale)
        elif target is MXFP8:
            assert converted[e0_stem + ".weight"].dtype == torch.float8_e4m3fn
            assert torch.equal(converted[e0_stem + ".weight_scale"], e0_scale)
        else:
            assert converted[e0_stem + ".weight"].dtype == torch.bfloat16
            assert converted[e0_stem + ".weight"].shape == (4, 32)

    # HiFP8 planning contract (CPU-verifiable without NPU hif8_pack execution).
    hifp8_from_bf16 = plan_weight_conversion(source.weights[attn_key], HIFP8)
    assert hifp8_from_bf16.steps == ("bf16_to_hifp8",)
    assert hifp8_from_bf16.output["weight"].dtype == "U8"
    assert hifp8_from_bf16.output["weight"].shape == (4, 32)
    assert hifp8_from_bf16.output["channel_scale"].dtype == "F32"
    assert hifp8_from_bf16.output["channel_scale"].shape == (4, 1)

    hifp8_from_mxfp4 = plan_weight_conversion(
        source.weights[e0_stem + ".weight"], HIFP8
    )
    assert hifp8_from_mxfp4.steps == ("to_bf16", "bf16_to_hifp8")
    assert hifp8_from_mxfp4.output["weight"].dtype == "U8"
    assert hifp8_from_mxfp4.output["channel_scale"].dtype == "F32"

    # End-to-end shard_writer: e0 kept as MXFP4 (0-hop), e1 unselected (to_bf16),
    # shard-00002 pure scale shard produces no empty output shard.
    selection_map, passthrough_map = build_logical_weight_map(index, source)
    assert passthrough_map == {norm_key: "shard-00001.safetensors"}
    assert e0_stem + ".weight_packed" not in selection_map
    assert e0_stem + ".weight_scale" not in selection_map

    selection = DeploySelection(
        quant_layers=(
            QuantLayerRule(e0_stem, QuantSpec("mxfp", 4, 8)),
            QuantLayerRule(attn_key.removesuffix(".weight"), QuantSpec("mxfp", 8, 8)),
        )
    )
    plan = build_tensor_deploy_plan(selection_map, selection)
    plan = attach_weight_conversion_jobs(plan, source)
    assert plan.weight_conversion_jobs[e0_stem + ".weight"].steps == ()
    assert plan.weight_conversion_jobs[e1_stem + ".weight"].steps == ("to_bf16",)

    write_result = write_converted_shards(
        src, dst, plan.weight_conversion_jobs, passthrough_map, show_progress=False
    )
    assert not (dst / "shard-00002.safetensors").exists()
    assert write_result.quantized_modules == frozenset(
        {e0_stem, attn_key.removesuffix(".weight")}
    )

    written = load_file(str(dst / "shard-00001.safetensors"))
    assert e0_stem + ".weight_packed" not in written
    assert e1_stem + ".weight_packed" not in written
    assert torch.equal(written[e0_stem + ".weight"], e0_packed)
    assert torch.equal(written[e0_stem + ".weight_scale"], e0_scale)
    assert written[e1_stem + ".weight"].dtype == torch.bfloat16
    assert written[e1_stem + ".weight"].shape == (4, 32)
    assert torch.equal(written[norm_key], norm_bf16)


@pytest.mark.cpu
def test_l2_weight_packed_missing_scale_produces_blocking_diagnostic(tmp_path):
    stem = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    _write_checkpoint(
        tmp_path,
        {"model_type": "synthetic_weight_packed"},
        {
            "model.safetensors": {
                stem + ".weight_packed": torch.zeros(4, 16, dtype=torch.uint8)
            }
        },
    )
    source = inspect_source_checkpoint(
        tmp_path, layout_adapter=_SyntheticWeightPackedLayout()
    )
    assert stem + ".weight" in source.diagnostics
    assert "Missing block_scale" in source.diagnostics[stem + ".weight"]


# ---------------------------------------------------------------------------
# L2-C: Unregistered brand-new model (no Model-Adapter) blind onboarding check
# ---------------------------------------------------------------------------
@pytest.mark.cpu
def test_l2_unregistered_new_model_nested_vl_moe_onboarding_and_transposed_rejection(
    tmp_path,
):
    src, dst = tmp_path / "src", tmp_path / "dst"
    dst.mkdir()

    prefix = "model.language_model.layers.0.mlp.experts"
    gate_up = (torch.arange(2 * 4 * 32, dtype=torch.bfloat16) / 128.0).reshape(2, 4, 32)
    down = (torch.arange(2 * 32 * 2, dtype=torch.bfloat16) / 128.0).reshape(2, 32, 2)
    vision_conv = torch.ones(4, 3, 2, 2, dtype=torch.bfloat16)
    norm = torch.ones(32, dtype=torch.bfloat16)
    config = {
        "model_type": "new_moe_vl",
        "text_config": {
            "model_type": "new_moe_text",
            "num_experts": 2,
            "moe_intermediate_size": 2,
        },
    }
    index = _write_checkpoint(
        src,
        config,
        {
            "model.safetensors": {
                f"{prefix}.gate_up_proj": gate_up,
                f"{prefix}.down_proj": down,
                "vision.patch_embed.conv.weight": vision_conv,
                "model.language_model.norm.weight": norm,
            }
        },
    )

    # Without explicit layout_adapter, inspect_source_checkpoint must fail explicitly.
    with pytest.raises(ValueError, match="layout_adapter is required"):
        inspect_source_checkpoint(src)

    # Phase A offline validation works without MODEL_REGISTRY via ConfigSourceLayout.
    packed_only_rules = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": "*.mlp.experts.gate_up_proj",
                    "role": "routed_experts",
                    "format": "bf16",
                    "layout": {
                        "expert_axis": 0,
                        "split": {"axis": 1, "parts": ["gate", "up"]},
                    },
                    "name": "{parent}.{expert}.{part}_proj.weight",
                },
                {
                    "pattern": "*.mlp.experts.down_proj",
                    "role": "routed_experts",
                    "format": "bf16",
                    "layout": {"expert_axis": 0},
                    "name": "{parent}.{expert}.down_proj.weight",
                },
            ],
        }
    )
    source = inspect_source_checkpoint(src, layout_adapter=packed_only_rules)
    assert not source.diagnostics
    assert len(source.weights) == 6

    selection_map, passthrough_map = build_logical_weight_map(index, source)
    assert set(passthrough_map) == {
        "vision.patch_embed.conv.weight",
        "model.language_model.norm.weight",
    }
    selection = DeploySelection(
        quant_layers=(QuantLayerRule(f"{prefix}.0.gate_proj", QuantSpec("int", 8, 8)),)
    )
    plan = build_tensor_deploy_plan(selection_map, selection)
    plan = attach_weight_conversion_jobs(plan, source)
    write_converted_shards(
        src, dst, plan.weight_conversion_jobs, passthrough_map, show_progress=False
    )
    written = load_file(str(dst / "model.safetensors"))
    assert torch.equal(written["vision.patch_embed.conv.weight"], vision_conv)
    assert torch.equal(written[f"{prefix}.1.up_proj.weight"], gate_up[1, 2:, :])

    # Transposed packed expert axes [E, H, 2*I] must be rejected when shape is declared.
    bad_dir = tmp_path / "bad_transposed"
    _write_checkpoint(
        bad_dir,
        config,
        {
            "model.safetensors": {
                f"{prefix}.gate_up_proj": torch.zeros(2, 32, 4, dtype=torch.bfloat16),
                f"{prefix}.down_proj": down,
            }
        },
    )
    shaped_rules = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": "*.mlp.experts.gate_up_proj",
                    "role": "routed_experts",
                    "format": "bf16",
                    "shape": [2, 32],
                    "layout": {
                        "expert_axis": 0,
                        "split": {"axis": 1, "parts": ["gate", "up"]},
                    },
                    "name": "{parent}.{expert}.{part}_proj.weight",
                },
                {
                    "pattern": "*.mlp.experts.down_proj",
                    "role": "routed_experts",
                    "format": "bf16",
                    "layout": {"expert_axis": 0},
                    "name": "{parent}.{expert}.down_proj.weight",
                },
            ],
        }
    )
    bad_source = inspect_source_checkpoint(bad_dir, layout_adapter=shaped_rules)
    assert any("shape" in msg for msg in bad_source.diagnostics.values())
