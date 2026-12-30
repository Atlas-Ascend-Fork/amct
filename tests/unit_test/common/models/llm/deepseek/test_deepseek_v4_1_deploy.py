# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    load_deploy_selection,
    prepare_deploy_args,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import get_quant_scheme
from amct_pytorch.common.models.llm.deepseek.deepseek_v4_1.deepseekv4_1 import (
    DeepseekV41,
)
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

SHARD = "model.safetensors"
MODULE = "model.layers.0.mlp.down_proj"
MODULE_B = "model.layers.1.mlp.down_proj"
REPO_ROOT = Path(__file__).resolve().parents[6]
STANDARD_BF16_SOURCE_CONFIG = (
    REPO_ROOT / "amct_pytorch/configs/deploy/common/source_standard_bf16.json"
)


def _args(**overrides):
    values = {
        "model_name": "deepseek_v4_1",
        "model": "/fake/model",
        "output_dir": "/fake/output",
        "deploy_platform": "A3",
        "quant_dtype": "int",
        "granularity": "tensor",
        "bit_config": None,
        "quant_layers_config": None,
        "source_config": str(STANDARD_BF16_SOURCE_CONFIG),
        "deploy_selection": DeploySelection(
            (QuantLayerRule(MODULE, QuantSpec("int", 8, 8)),)
        ),
        "algos": [],
        "attn_linear_param_dir": None,
        "attn_cache_param_dir": None,
        "moe_mlp_param_dir": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"granularity": "block"}, "tensor deployment only"),
        (
            {
                "deploy_platform": "A3",
                "quant_dtype": "mxfp",
                "deploy_selection": DeploySelection(
                    (QuantLayerRule(MODULE, QuantSpec("mxfp", 8, 8)),)
                ),
            },
            "does not support quant_dtype",
        ),
        (
            {"deploy_selection": DeploySelection((MODULE,))},
            "requires structured quant_layers rules",
        ),
        (
            {
                "deploy_platform": "ascend950",
                "quant_dtype": "fp",
                "bit_config": "bits.yaml",
            },
            "temporarily unsupported",
        ),
        ({"deploy_selection": None}, "quant_layers_config"),
    ],
)
def test_validate_deploy_args_rejects_incompatible_options(overrides, message):
    with pytest.raises((ValueError, NotImplementedError), match=message):
        DeepseekV41.validate_deploy_args(_args(**overrides))


def test_validate_deploy_args_requires_model_name():
    with pytest.raises(ValueError, match="--model_name is required"):
        DeepseekV41.validate_deploy_args(_args(model_name=""))


def test_init_loads_config_and_checkpoint_inventory(tmp_path):
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "output"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "deepseek_v4_1"}')
    save_file({f"{MODULE}.weight": torch.ones(2, 2)}, str(model_dir / SHARD))

    model = DeepseekV41(_args(model=str(model_dir), output_dir=str(output_dir)))

    assert model.config == {"model_type": "deepseek_v4_1"}
    assert model.safetensors_files == frozenset({(model_dir / SHARD).resolve()})


@pytest.mark.parametrize("output_kind", ["overlap", "nonempty"])
def test_init_rejects_unsafe_output_directories(tmp_path, output_kind):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    save_file({"x": torch.ones(1)}, str(model_dir / SHARD))
    if output_kind == "overlap":
        output_dir = model_dir / "output"
        message = "must not overlap"
    else:
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "existing.txt").write_text("data")
        message = "new or empty"

    with pytest.raises(ValueError, match=message):
        DeepseekV41(_args(model=str(model_dir), output_dir=str(output_dir)))


@pytest.mark.parametrize("platform", ["A3", "ascend950"])
@pytest.mark.parametrize("cli_dtype", ["", "int"])
def test_cli_int_json_reaches_model_validation(
    tmp_path, monkeypatch, platform, cli_dtype
):
    from amct_pytorch.cli.llm.args import parser_gen

    config = tmp_path / "selection.json"
    config.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": MODULE,
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    argv = [
        "deploy",
        "--model_name",
        "deepseek_v4_1",
        "--granularity",
        "tensor",
        "--deploy_platform",
        platform,
        "--source_config",
        str(STANDARD_BF16_SOURCE_CONFIG),
        "--quant_layers_config",
        str(config),
    ]
    if cli_dtype:
        argv += ["--quant_dtype", cli_dtype]
    monkeypatch.setattr(sys, "argv", argv)
    args = parser_gen(command="deploy")
    assert args.quant_dtype == ("int" if cli_dtype else "")
    assert args.deploy_selection.uses_structured_rules


@pytest.mark.parametrize("platform", ["A3", "ascend950"])
def test_model_validator_rejects_unsupported_fp_dtype(platform):
    with pytest.raises(
        NotImplementedError, match="quant_dtype 'fp' is temporarily unsupported"
    ):
        DeepseekV41.validate_deploy_args(
            _args(deploy_platform=platform, quant_dtype="fp")
        )


@pytest.mark.parametrize("cli_dtype", ["", "mxfp"])
def test_json_mxfp_accepted_on_ascend950(tmp_path, cli_dtype):
    config = tmp_path / "selection.json"
    config.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": MODULE,
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    args = _args(
        deploy_platform="ascend950",
        quant_dtype=cli_dtype,
        quant_layers_config=str(config),
    )
    prepare_deploy_args(args)
    DeepseekV41.validate_deploy_args(args)
    assert args.quant_dtype == "mxfp"


def test_json_mxfp_rejects_conflicting_cli_dtype_and_a3_platform(tmp_path):
    config = tmp_path / "selection.json"
    config.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": MODULE,
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    conflict_args = _args(
        deploy_platform="ascend950",
        quant_dtype="int",
        quant_layers_config=str(config),
    )
    prepare_deploy_args(conflict_args)
    with pytest.raises(ValueError, match="does not match"):
        DeepseekV41.validate_deploy_args(conflict_args)

    a3_args = _args(
        deploy_platform="A3",
        quant_dtype="",
        quant_layers_config=str(config),
    )
    with pytest.raises(ValueError, match="does not support quant_dtype"):
        prepare_deploy_args(a3_args)


def _mini_v41_config():
    return {
        "model_type": "deepseek_v41",
        "expert_dtype": "fp4",
        "text_config": {
            "hidden_size": 64,
            "q_lora_rank": 32,
            "moe_intermediate_size": 64,
            "n_routed_experts": 2,
            "compress_ratios": [0, 4],
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
            "weight_block_size": [32, 32],
        },
    }


def _fp8_ue8m0_pair(shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    dense = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    weight = dense.to(torch.float8_e4m3fn)
    grid = (-(-shape[0] // 32), -(-shape[1] // 32))
    scale = torch.full(grid, 127 + (seed % 3), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    return weight, scale


def _mxfp4_ue8m0_pair(shape, seed=0):
    rows, cols = shape
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 256, (rows, cols // 2), generator=gen, dtype=torch.uint8)
    weight = raw.view(torch.int8)
    scale = torch.full((rows, cols // 32), 126 + (seed % 3), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    return weight, scale


def _write_mini_v41_source_config(path: Path, *, mxfp8_embed: bool = False) -> Path:
    fp8 = {
        "type": "block_fp8",
        "block_shape": [32, 32],
        "scale_encoding": "UE8M0",
    }
    weights = [
        {
            "pattern": [
                "layers.*.attn.wq_a.weight",
                "layers.*.attn.wkv.weight",
                "layers.*.attn.wq_b.weight",
                "layers.*.attn.wo_a.weight",
                "layers.*.attn.wo_b.weight",
                "layers.*.attn.indexer.wq_b.weight",
                "layers.*.engram.wkv.weight",
                "layers.*.ffn.shared_experts.w*.weight",
                "mtp.*.attn.wq_a.weight",
                "mtp.*.main_proj.weight",
            ],
            "role": "mla",
            "format": fp8,
            "aux": {"block_scale": "{module}.scale"},
        },
        {
            "pattern": [
                "layers.*.ffn.experts.*.w*.weight",
                "mtp.*.ffn.experts.*.w*.weight",
            ],
            "role": "routed_experts",
            "format": "mxfp4",
            "aux": {"block_scale": "{module}.scale"},
        },
        {
            "pattern": [
                "layers.*.attn.compressor.wkv.weight",
                "layers.*.ffn.gate.weight",
                "head.weight",
            ],
            "role": "linear",
            "format": "bf16",
        },
    ]
    exclude = ["embed.weight", "mtp.0.embed.weight"]
    if mxfp8_embed:
        weights.append(
            {
                "pattern": "layers.*.engram.embed.weight",
                "role": "engram",
                "format": "mxfp8",
                "aux": {"block_scale": "{module}.scale"},
            }
        )
    else:
        exclude.append("layers.0.engram.embed.weight")
    path.write_text(
        json.dumps({"version": 1, "exclude": exclude, "weights": weights}, indent=2),
        encoding="utf-8",
    )
    return path


def _build_mini_v41_checkpoint(
    root: Path,
    *,
    drop_scale_for: str | None = None,
    scale_only_shard: bool = True,
    mxfp8_embed: bool = False,
):
    root.mkdir(parents=True, exist_ok=True)
    config = _mini_v41_config()
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    specs = [
        ("layers.0.attn.wq_a", (32, 64), "fp8"),
        ("layers.0.attn.wkv", (64, 64), "fp8"),
        ("layers.0.attn.wq_b", (64, 32), "fp8"),
        ("layers.0.attn.wo_a", (64, 64), "fp8"),
        ("layers.0.attn.wo_b", (64, 64), "fp8"),
        ("layers.0.attn.indexer.wq_b", (32, 32), "fp8"),
        ("layers.0.attn.compressor.wkv", (32, 64), "bf16"),
        ("layers.0.engram.wkv", (32, 64), "fp8"),
        ("layers.0.ffn.gate", (2, 64), "bf16"),
        ("layers.0.ffn.shared_experts.w1", (64, 64), "fp8"),
        ("layers.0.ffn.shared_experts.w2", (64, 64), "fp8"),
        ("layers.0.ffn.shared_experts.w3", (64, 64), "fp8"),
        ("layers.0.ffn.experts.0.w1", (64, 64), "mxfp4"),
        ("layers.0.ffn.experts.0.w2", (64, 64), "mxfp4"),
        ("layers.0.ffn.experts.0.w3", (64, 64), "mxfp4"),
        ("layers.0.ffn.experts.1.w1", (64, 64), "mxfp4"),
        ("layers.0.ffn.experts.1.w2", (64, 64), "mxfp4"),
        ("layers.0.ffn.experts.1.w3", (64, 64), "mxfp4"),
        ("mtp.0.attn.wq_a", (32, 64), "fp8"),
        ("mtp.0.main_proj", (64, 64), "fp8"),
        ("mtp.0.ffn.experts.0.w1", (64, 64), "mxfp4"),
        ("head", (32, 64), "bf16"),
    ]

    shard_0 = {
        "embed.weight": torch.full((32, 64), 0.5, dtype=torch.bfloat16),
        "layers.0.engram.embed.weight": torch.full(
            (16, 64), 0.25, dtype=torch.bfloat16
        ),
        "layers.0.attn_norm.weight": torch.ones((64,), dtype=torch.float32),
    }
    shard_1 = {
        "mtp.0.embed.weight": torch.full((32, 64), 0.25, dtype=torch.bfloat16),
        "mtp.0.attn_norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    }
    scale_shard = {}
    if mxfp8_embed:
        values = torch.arange(65 * 256).reshape(65, 256) % 17 - 8
        shard_0["layers.0.engram.embed.weight"] = values.float().to(torch.float8_e4m3fn)
        codes = (torch.arange(65 * 8).reshape(65, 8) % 7 + 124).byte()
        scale_shard["layers.0.engram.embed.scale"] = codes.view(torch.float8_e8m0fnu)
    if not scale_only_shard:
        scale_shard["layers.0.ffn_norm.weight"] = torch.ones(
            (64,), dtype=torch.bfloat16
        )

    for idx, (module, shape, kind) in enumerate(specs):
        target = (
            shard_1 if module.startswith("mtp.") or ".experts." in module else shard_0
        )
        if kind == "fp8":
            weight, scale = _fp8_ue8m0_pair(shape, seed=idx + 1)
            target[module + ".weight"] = weight
            if drop_scale_for != module:
                scale_shard[module + ".scale"] = scale
        elif kind == "mxfp4":
            weight, scale = _mxfp4_ue8m0_pair(shape, seed=idx + 1)
            target[module + ".weight"] = weight
            if drop_scale_for != module:
                scale_shard[module + ".scale"] = scale
        else:
            gen = torch.Generator().manual_seed(idx + 50)
            target[module + ".weight"] = (
                torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5
            ).to(torch.bfloat16)

    shards = {
        "model-00001-of-00003.safetensors": shard_0,
        "model-00002-of-00003.safetensors": shard_1,
        "model-00003-of-00003.safetensors": scale_shard,
    }
    weight_map = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(root / shard_name))
        weight_map.update(dict.fromkeys(tensors, shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0, "tag": "mini-v41"},
                "weight_map": weight_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    src_cfg = _write_mini_v41_source_config(
        root.parent / f"{root.name}_source_config.json", mxfp8_embed=mxfp8_embed
    )
    return shards, config, src_cfg


def _v41_workflow_args(
    model_dir: Path,
    output_dir: Path,
    rules_path: Path,
    source_config: Path,
    **overrides,
):
    values = {
        "model": str(model_dir),
        "model_name": "deepseek_v4_1",
        "output_dir": str(output_dir),
        "granularity": "tensor",
        "deploy_platform": "ascend950",
        "quant_layers_config": str(rules_path),
        "source_config": str(source_config),
        "quant_dtype": None,
        "quant_target": None,
        "bit_config": None,
        "device": "cpu",
        "seed": 42,
        "algos": [],
        "attn_linear_param_dir": "",
        "attn_cache_param_dir": "",
        "moe_mlp_param_dir": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.cpu
def test_deepseek4_1_attn_w8a8_moe_w4a4_mxfp_config_contract():
    cfg_path = (
        REPO_ROOT
        / "amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_attn_w8a8_moe_w4a4_mxfp.json"
    )
    selection = load_deploy_selection(cfg_path)
    by_pattern = {rule.pattern: rule.quant_spec for rule in selection.quant_layers}
    for pattern in (
        "layers.*.attn.wkv",
        "layers.*.attn.wq_a",
        "layers.*.attn.wq_b",
        "layers.*.attn.indexer.wq_b",
        "layers.*.ffn.shared_experts.w1",
        "layers.*.ffn.shared_experts.w2",
        "layers.*.ffn.shared_experts.w3",
    ):
        assert by_pattern[pattern] == QuantSpec("mxfp", 8, 8)
    for pattern in (
        "layers.*.ffn.experts.*.w1",
        "layers.*.ffn.experts.*.w2",
        "layers.*.ffn.experts.*.w3",
    ):
        assert by_pattern[pattern] == QuantSpec("mxfp", 4, 4)
    assert "layers.*.attn.wo_a" not in by_pattern
    assert "layers.*.attn.wo_b" not in by_pattern
    assert selection.ignore_layers == ("mtp.*",)


@pytest.mark.cpu
def test_v41_candidates_fusion_and_quant_spec_validation():
    adapter = DeepseekV41.__new__(DeepseekV41)
    adapter.config = _mini_v41_config()

    names = {
        "layers.0.attn.wq_a",
        "layers.0.attn.wkv",
        "layers.0.attn.wq_b",
        "layers.0.attn.wo_a",
        "layers.0.attn.wo_b",
        "layers.0.attn.indexer.wq_b",
        "layers.0.ffn.shared_experts.w1",
        "layers.0.ffn.shared_experts.w3",
        "layers.0.ffn.experts.0.w1",
        "layers.0.ffn.gate",
        "layers.0.engram.embed",
        "mtp.0.attn.wq_a",
        "vision.proj",
    }
    assert adapter.get_deploy_candidates(names) == {
        "layers.0.attn.wq_a",
        "layers.0.attn.wkv",
        "layers.0.attn.wq_b",
        "layers.0.attn.indexer.wq_b",
        "layers.0.ffn.shared_experts.w1",
        "layers.0.ffn.shared_experts.w3",
        "layers.0.ffn.experts.0.w1",
    }

    with pytest.raises(ValueError, match="Unsupported DeepSeek V4.1"):
        adapter.validate_deploy_selection({"layers.0.attn.wo_a"})
    with pytest.raises(ValueError, match="Fused modules must share quantization"):
        adapter.validate_deploy_selection({"layers.0.attn.wq_a"})
    with pytest.raises(ValueError, match="Fused modules must share quantization"):
        adapter.validate_deploy_selection({"layers.0.ffn.shared_experts.w1"})
    with pytest.raises(ValueError, match="all routed experts"):
        adapter.validate_deploy_selection(
            {
                "layers.0.ffn.experts.0.w1",
                "layers.0.ffn.experts.0.w2",
                "layers.0.ffn.experts.0.w3",
            }
        )

    mxfp8 = get_quant_scheme(QuantSpec("mxfp", 8, 8))
    mxfp44 = get_quant_scheme(QuantSpec("mxfp", 4, 4))
    mxfp48 = get_quant_scheme(QuantSpec("mxfp", 4, 8))
    with pytest.raises(
        ValueError, match="Fused modules must share identical QuantSpec"
    ):
        adapter.validate_deploy_quant_specs(
            {"layers.0.attn.wq_a": mxfp8, "layers.0.attn.wkv": mxfp44}
        )
    with pytest.raises(
        ValueError, match="Fused modules must share identical QuantSpec"
    ):
        adapter.validate_deploy_quant_specs(
            {
                "layers.0.ffn.shared_experts.w1": mxfp8,
                "layers.0.ffn.shared_experts.w3": mxfp44,
            }
        )
    with pytest.raises(ValueError, match="w1/w3"):
        adapter.validate_deploy_quant_specs(
            {
                "layers.0.ffn.experts.0.w1": mxfp44,
                "layers.0.ffn.experts.0.w3": mxfp48,
                "layers.0.ffn.experts.0.w2": mxfp44,
                "layers.0.ffn.experts.1.w1": mxfp44,
                "layers.0.ffn.experts.1.w3": mxfp44,
                "layers.0.ffn.experts.1.w2": mxfp44,
            }
        )
    with pytest.raises(ValueError, match="w2"):
        adapter.validate_deploy_quant_specs(
            {
                "layers.0.ffn.experts.0.w1": mxfp44,
                "layers.0.ffn.experts.0.w3": mxfp44,
                "layers.0.ffn.experts.0.w2": mxfp44,
                "layers.0.ffn.experts.1.w1": mxfp44,
                "layers.0.ffn.experts.1.w3": mxfp44,
                "layers.0.ffn.experts.1.w2": mxfp48,
            }
        )


@pytest.mark.cpu
def test_v41_workflow_attn_w8a8_moe_w4a4_mxfp_uses_fast_and_zero_hop_paths(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "out_mixed_mxfp"
    _, _, src_cfg = _build_mini_v41_checkpoint(src)
    rules_path = (
        REPO_ROOT
        / "amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_attn_w8a8_moe_w4a4_mxfp.json"
    )

    workflow = LlmDeployWorkflow(_v41_workflow_args(src, dst, rules_path, src_cfg))
    result = workflow.run()

    assert result["num_output_files"] == 2
    assert not (dst / "model-00003-of-00003.safetensors").exists()

    jobs = workflow.deploy_plan.weight_conversion_jobs
    assert jobs["layers.0.attn.wq_a.weight"].steps == ("block_fp8_to_mxfp8",)
    assert jobs["layers.0.ffn.shared_experts.w1.weight"].steps == (
        "block_fp8_to_mxfp8",
    )
    assert jobs["layers.0.ffn.experts.0.w1.weight"].steps == ()
    assert jobs["mtp.0.attn.wq_a.weight"].steps == ("to_bf16",)
    assert jobs["mtp.0.ffn.experts.0.w1.weight"].steps == ("to_bf16",)

    desc = json.loads(Path(result["description_path"]).read_text(encoding="utf-8"))
    assert "model_quant_type" not in desc
    assert desc["group_size"] == 32
    assert desc["layers.0.attn.wq_a.weight"] == "W8A8_MXFP8"
    assert desc["layers.0.ffn.shared_experts.w1.weight"] == "W8A8_MXFP8"
    assert desc["layers.0.ffn.experts.0.w1.weight"] == "W4A4_MXFP4"
    assert desc["layers.0.ffn.experts.0.w1.weight_scale"] == "W4A4_MXFP4"
    assert desc["mtp.0.attn.wq_a.weight"] == "FLOAT"
    assert desc["mtp.0.ffn.experts.0.w1.weight"] == "FLOAT"

    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in out_cfg
    assert "expert_dtype" not in out_cfg

    with (
        safe_open(str(src / "model-00002-of-00003.safetensors"), framework="pt") as s_w,
        safe_open(str(src / "model-00003-of-00003.safetensors"), framework="pt") as s_s,
        safe_open(str(dst / "model-00002-of-00003.safetensors"), framework="pt") as d_w,
    ):
        assert torch.equal(
            d_w.get_tensor("layers.0.ffn.experts.0.w1.weight"),
            s_w.get_tensor("layers.0.ffn.experts.0.w1.weight").view(torch.uint8),
        )
        assert torch.equal(
            d_w.get_tensor("layers.0.ffn.experts.0.w1.weight_scale"),
            s_s.get_tensor("layers.0.ffn.experts.0.w1.scale").view(torch.uint8),
        )

    report = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed", report


@pytest.mark.cpu
def test_v41_workflow_w8a8_mxfp8_uses_both_fast_direct_edges(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "out_w8a8_mxfp8"
    _, _, src_cfg = _build_mini_v41_checkpoint(src)
    rules_path = tmp_path / "v41_w8a8_mxfp8.json"
    rules_path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "layers.*.attn.wkv",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                    {
                        "pattern": "layers.*.attn.wq_a",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                    {
                        "pattern": "layers.*.ffn.experts.*.*",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                ],
                "ignore_layers": ["mtp.*"],
            }
        ),
        encoding="utf-8",
    )

    workflow = LlmDeployWorkflow(_v41_workflow_args(src, dst, rules_path, src_cfg))
    result = workflow.run()
    jobs = workflow.deploy_plan.weight_conversion_jobs
    assert jobs["layers.0.attn.wq_a.weight"].steps == ("block_fp8_to_mxfp8",)
    assert jobs["layers.0.ffn.experts.0.w1.weight"].steps == ("mxfp4_to_mxfp8",)

    desc = json.loads(Path(result["description_path"]).read_text(encoding="utf-8"))
    assert desc["model_quant_type"] == "W8A8_MXFP8"
    report = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed", report


@pytest.mark.cpu
@pytest.mark.parametrize("mxfp8_embed", [False, True])
def test_v41_workflow_w8a8_int_exports_engram_and_passes_validation(
    tmp_path, monkeypatch, mxfp8_embed
):
    from amct_pytorch.common.models.llm.common.deployment import weight_dequantization

    src = tmp_path / "src"
    dst = tmp_path / "out_int"
    _, _, src_cfg = _build_mini_v41_checkpoint(
        src, scale_only_shard=False, mxfp8_embed=mxfp8_embed
    )
    if mxfp8_embed:
        monkeypatch.setattr(weight_dequantization, "_MAX_CHUNK_ELEMENTS", 32 * 256)
    rules_path = (
        REPO_ROOT
        / "amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_w8a8_int.json"
    )

    wf = LlmDeployWorkflow(_v41_workflow_args(src, dst, rules_path, src_cfg))
    result = wf.run()

    name = "layers.0.engram.embed"
    plan = wf.deploy_plan
    key = name + ".weight"
    assert name + ".scale" not in plan.passthrough_map
    assert plan.weight_conversion_jobs["layers.0.engram.wkv.weight"].steps == (
        "to_bf16",
    )
    if mxfp8_embed:
        job = plan.weight_conversion_jobs[key]
        assert job.quant_spec is None and job.steps == ("to_bf16",)
        assert job.source.auxiliary["block_scale"].key == name + ".scale"
        assert key not in plan.passthrough_map
    else:
        assert key not in plan.weight_conversion_jobs
        assert plan.passthrough_map[key] == "model-00001-of-00003.safetensors"
    desc = json.loads((dst / "quant_model_description.json").read_text())
    assert desc[name + ".weight"] == "FLOAT"
    assert name + ".scale" not in desc
    output = load_file(dst / "model-00001-of-00003.safetensors")
    assert output[name + ".weight"].dtype == torch.bfloat16
    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in out_cfg
    assert "expert_dtype" not in out_cfg
    report = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed", report


@pytest.mark.cpu
def test_v41_workflow_blocks_wo_a_mtp_and_missing_scale_before_output(tmp_path):
    src = tmp_path / "src"
    _, _, src_cfg = _build_mini_v41_checkpoint(src)

    wo_rules = tmp_path / "wo.json"
    wo_rules.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "layers.*.attn.wo_a",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ],
                "ignore_layers": ["mtp.*"],
            }
        ),
        encoding="utf-8",
    )
    out_wo = tmp_path / "out_wo"
    with pytest.raises(ValueError, match="Unsupported Deployment modules"):
        LlmDeployWorkflow(_v41_workflow_args(src, out_wo, wo_rules, src_cfg)).run()
    assert not out_wo.exists()

    mtp_rules = tmp_path / "mtp.json"
    mtp_rules.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "mtp.0.attn.wq_a",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_mtp = tmp_path / "out_mtp"
    with pytest.raises(ValueError, match="MTP quantization is not supported"):
        LlmDeployWorkflow(_v41_workflow_args(src, out_mtp, mtp_rules, src_cfg)).run()
    assert not out_mtp.exists()

    src_bad = tmp_path / "src_bad"
    _, _, src_cfg_bad = _build_mini_v41_checkpoint(
        src_bad, drop_scale_for="layers.0.engram.wkv"
    )
    rules_path = (
        REPO_ROOT
        / "amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_attn_w8a8_moe_w4a4_mxfp.json"
    )
    out_bad = tmp_path / "out_bad"
    with pytest.raises(ValueError, match="block_scale|source diagnostic"):
        LlmDeployWorkflow(
            _v41_workflow_args(src_bad, out_bad, rules_path, src_cfg_bad)
        ).run()
    assert not out_bad.exists()


@pytest.mark.parametrize("second_dtype", ["mxfp", "hifp"])
def test_v41_mixed_declarations_reject_hifp_mixing(second_dtype):
    selection = DeploySelection(
        (
            QuantLayerRule(MODULE, QuantSpec("int", 8, 8)),
            QuantLayerRule(MODULE_B, QuantSpec(second_dtype, 8, 8)),
        ),
        ignore_layers=(MODULE_B,),
    )
    args = _args(
        deploy_platform="ascend950", quant_dtype="", deploy_selection=selection
    )
    if second_dtype == "hifp":
        with pytest.raises(ValueError, match="cannot mix hifp"):
            DeepseekV41.validate_deploy_args(args)
    else:
        DeepseekV41.validate_deploy_args(args)
        assert args.quant_dtype == ""
