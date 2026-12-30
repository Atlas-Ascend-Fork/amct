# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm import register_llm_models
from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    adapt_payload,
    make_description_from_plan,
    quant_payload,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    load_deploy_selection,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_validation import (
    validate_artifacts,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import get_quant_scheme
from amct_pytorch.common.models.llm.glm.glm5_3.glm5_3 import GLM5_3
from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY, register_dtype
from amct_pytorch.quantization.dtypes.fp_impl import weight_dequant
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

LAYER = "model.language_model.layers.{}"
DENSE = LAYER.format(0) + ".mlp.gate_proj"
DENSE_UP = LAYER.format(0) + ".mlp.up_proj"
DENSE_DOWN = LAYER.format(0) + ".mlp.down_proj"
FULL_QA = LAYER.format(3) + ".self_attn.q_a_proj"
FULL_KVA = LAYER.format(3) + ".self_attn.kv_a_proj_with_mqa"
FULL_QB = LAYER.format(3) + ".self_attn.q_b_proj"
FULL_O = LAYER.format(3) + ".self_attn.o_proj"
EXPERT = LAYER.format(4) + ".mlp.experts.0.gate_proj"
SHARED = LAYER.format(4) + ".mlp.shared_experts.gate_proj"
MTP = LAYER.format(45) + ".mlp.experts.0.gate_proj"
REPO_ROOT = Path(__file__).resolve().parents[5]


def _config(*, quantized=True):
    config = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "text_config": {
            "model_type": "glm5_next_text",
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
            "first_k_dense_replace": 3,
            "n_routed_experts": 288,
            "n_shared_experts": 1,
            "layer_types": ["linear_attention"] * 45,
            "linear_attn_config": {
                "full_attn_layers": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]
            },
        },
    }
    config["text_config"]["layer_types"][3] = "deepseek_sparse_attention"
    if quantized:
        config["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        }
    return config


def _mini_config(*, quantized=True):
    config = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "text_config": {
            "model_type": "glm5_next_text",
            "num_hidden_layers": 2,
            "num_nextn_predict_layers": 1,
            "first_k_dense_replace": 1,
            "hidden_size": 128,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "n_routed_experts": 2,
            "n_shared_experts": 1,
            "num_attention_heads": 2,
            "q_lora_rank": 64,
            "kv_lora_rank": 64,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 0,
            "v_head_dim": 64,
            "index_n_heads": 2,
            "index_head_dim": 32,
            "layer_types": ["linear_attention", "deepseek_sparse_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "linear_attn_config": {
                "full_attn_layers": [1],
                "num_heads": 4,
                "head_dim": 16,
            },
        },
    }
    if quantized:
        config["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "model.embed_tokens",
                "lm_head",
            ],
        }
    return config


def _fp8_f32_pair(shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    dense = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    weight = dense.to(torch.float8_e4m3fn)
    grid = (-(-shape[0] // 128), -(-shape[1] // 128))
    scale = torch.linspace(
        0.5, 1.5, steps=grid[0] * grid[1], dtype=torch.float32
    ).reshape(grid)
    return weight, scale


def _build_mini_glm5_next_checkpoint(
    root: Path,
    *,
    multi_shard: bool = True,
    quantized: bool = True,
    drop_scale_for: str | None = None,
):
    """Build a complete mini GLM-5.3-Flash checkpoint matching Glm5NextLayout."""
    root.mkdir(parents=True, exist_ok=True)
    config = _mini_config(quantized=quantized)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # (module_name, shape, is_fp8)
    linear_specs = [
        # Layer 0: linear attention + dense MLP
        (LAYER.format(0) + ".self_attn.q_proj", (64, 128), False),
        (LAYER.format(0) + ".mlp.gate_proj", (128, 128), quantized),
        (LAYER.format(0) + ".mlp.up_proj", (128, 128), quantized),
        (LAYER.format(0) + ".mlp.down_proj", (128, 128), quantized),
        # Layer 1: full sparse attention + MoE
        (LAYER.format(1) + ".self_attn.q_a_proj", (64, 128), quantized),
        (LAYER.format(1) + ".self_attn.kv_a_proj_with_mqa", (64, 128), quantized),
        (LAYER.format(1) + ".self_attn.q_b_proj", (128, 64), quantized),
        (LAYER.format(1) + ".self_attn.o_proj", (128, 128), quantized),
        (LAYER.format(1) + ".self_attn.indexer.wq_b", (64, 64), False),
        (LAYER.format(1) + ".mlp.gate", (2, 128), False),
        (LAYER.format(1) + ".mlp.shared_experts.gate_proj", (64, 128), quantized),
        (LAYER.format(1) + ".mlp.shared_experts.up_proj", (64, 128), quantized),
        (LAYER.format(1) + ".mlp.shared_experts.down_proj", (128, 64), quantized),
        (LAYER.format(1) + ".mlp.experts.0.gate_proj", (64, 128), quantized),
        (LAYER.format(1) + ".mlp.experts.0.up_proj", (64, 128), quantized),
        (LAYER.format(1) + ".mlp.experts.0.down_proj", (128, 64), quantized),
        (LAYER.format(1) + ".mlp.experts.1.gate_proj", (64, 128), quantized),
        (LAYER.format(1) + ".mlp.experts.1.up_proj", (64, 128), quantized),
        (LAYER.format(1) + ".mlp.experts.1.down_proj", (128, 64), quantized),
        # Layer 2: MTP (must remain FLOAT)
        (LAYER.format(2) + ".eh_proj", (128, 256), False),
        (LAYER.format(2) + ".mlp.experts.0.gate_proj", (64, 128), quantized),
        # Output head (excluded from quantization)
        ("lm_head", (32, 128), False),
    ]

    shard_0 = {
        "model.language_model.embed_tokens.weight": torch.full(
            (32, 128), 0.25, dtype=torch.bfloat16
        ),
        "model.language_model.norm.weight": torch.ones((128,), dtype=torch.bfloat16),
        LAYER.format(0) + ".input_layernorm.weight": torch.ones(
            (128,), dtype=torch.float32
        ),
    }
    shard_1 = {
        LAYER.format(1) + ".mlp.gate.e_score_correction_bias": torch.tensor(
            [0.1, -0.2], dtype=torch.float32
        ),
    }
    scale_shard = {}

    for idx, (module, shape, is_fp8) in enumerate(linear_specs):
        target_shard = (
            shard_0
            if (not multi_shard or ".layers.0." in module or module == "lm_head")
            else shard_1
        )
        if is_fp8:
            weight, scale = _fp8_f32_pair(shape, seed=idx + 1)
            target_shard[module + ".weight"] = weight
            if drop_scale_for != module:
                if multi_shard:
                    scale_shard[module + ".weight_scale_inv"] = scale
                else:
                    target_shard[module + ".weight_scale_inv"] = scale
        else:
            gen = torch.Generator().manual_seed(idx + 100)
            target_shard[module + ".weight"] = (
                torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5
            ).to(torch.bfloat16)

    fp8_weights = [module + ".weight" for module, _, is_fp8 in linear_specs if is_fp8]
    bf16_weights = [
        module + ".weight" for module, _, is_fp8 in linear_specs if not is_fp8
    ]
    source_rules = {
        "version": 1,
        "exclude": ["model.language_model.embed_tokens.weight"],
        "weights": [
            {
                "pattern": fp8_weights,
                "role": "mla",
                "format": {
                    "type": "block_fp8",
                    "block_shape": [128, 128],
                    "scale_encoding": "float",
                },
                "aux": {"block_scale": "{module}.weight_scale_inv"},
            },
            {
                "pattern": bf16_weights,
                "role": "linear",
                "format": "bf16",
            },
        ],
    }
    (root / "source_config.json").write_text(
        json.dumps(source_rules, indent=2), encoding="utf-8"
    )

    if not multi_shard:
        save_file(shard_0, str(root / "model.safetensors"))
        return {"model.safetensors": shard_0}, config

    shards = {
        "model-00001-of-00003.safetensors": shard_0,
        "model-00002-of-00003.safetensors": shard_1,
        "model-00003-of-00003.safetensors": scale_shard,
    }
    weight_map = {}
    for shard_name, tensors in shards.items():
        if tensors:
            save_file(tensors, str(root / shard_name))
            weight_map.update(dict.fromkeys(tensors, shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0, "tag": "mini-glm5-next"},
                "weight_map": weight_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return shards, config


def _workflow_args(model_dir: Path, output_dir: Path, rules_path: Path, **overrides):
    values = {
        "model": str(model_dir),
        "model_name": "glm5_3",
        "output_dir": str(output_dir),
        "granularity": "tensor",
        "deploy_platform": "ascend950",
        "source_config": str(model_dir / "source_config.json"),
        "quant_layers_config": str(rules_path),
        "quant_dtype": None,
        "quant_target": None,
        "bit_config": None,
        "device": "cpu",
        "seed": 42,
        "algos": [],
        "attn_linear_param_dir": "",
        "attn_cache_param_dir": "",
        "moe_mlp_param_dir": "",
        "log_dir": str(output_dir / "logs"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _args(model, output, selection, **overrides):
    values = {
        "model": str(model),
        "output_dir": str(output),
        "granularity": "tensor",
        "deploy_platform": "ascend950",
        "quant_dtype": None,
        "device": "cpu",
        "algos": [],
        "attn_linear_param_dir": "",
        "attn_cache_param_dir": "",
        "moe_mlp_param_dir": "",
        "deploy_selection": selection,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_model(tmp_path, tensors, *, quantized=True):
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "output"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(_config(quantized=quantized)), encoding="utf-8"
    )
    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir, output_dir


def _export_legacy_baseline(
    source_dir: Path,
    baseline_dir: Path,
    shards: dict[str, dict[str, torch.Tensor]],
    config: dict,
    plan,
):
    """Reference exporter reproducing pre-Phase 2a GLM5_3 conversion semantics."""
    baseline_dir.mkdir(parents=True, exist_ok=True)
    register_dtype()
    all_tensors = {}
    for part in shards.values():
        all_tensors.update(part)

    updated_weight_map = {}
    total_bytes = 0
    for shard_name, part in sorted(shards.items()):
        output = {}
        for name, tensor in part.items():
            if name.endswith(".weight_scale_inv"):
                continue
            module = name.removesuffix(".weight") if name.endswith(".weight") else None
            weight = tensor
            if module is not None and tensor.dtype == torch.float8_e4m3fn:
                scale = all_tensors[module + ".weight_scale_inv"]
                weight = weight_dequant(tensor, scale, block_size=128).to(
                    torch.bfloat16
                )
            if module in plan.module_schemes:
                spec = plan.module_schemes[module].spec
                payload = quant_payload(
                    DTYPE_REGISTRY.get(spec.quant_dtype), name, weight, spec.weight_bits
                )
                output.update(
                    adapt_payload(
                        name,
                        payload,
                        spec.quant_dtype,
                        spec.weight_bits,
                        spec.activation_bits,
                    )
                )
            else:
                output[name] = weight
        if not output:
            continue
        save_file(output, str(baseline_dir / shard_name), metadata={"format": "pt"})
        updated_weight_map.update(dict.fromkeys(output, shard_name))
        total_bytes += sum(v.numel() * v.element_size() for v in output.values())

    cleaned_cfg = copy.deepcopy(config)
    cleaned_cfg.pop("quantization_config", None)
    if isinstance(cleaned_cfg.get("text_config"), dict):
        cleaned_cfg["text_config"].pop("quantization_config", None)
    (baseline_dir / "config.json").write_text(
        json.dumps(cleaned_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    index_src = json.loads(
        (source_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    metadata = dict(index_src.get("metadata", {}))
    metadata["total_size"] = total_bytes
    (baseline_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": metadata, "weight_map": updated_weight_map},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    description = make_description_from_plan(set(updated_weight_map), plan)
    (baseline_dir / "quant_model_description.json").write_text(
        json.dumps(description, indent=2, sort_keys=True), encoding="utf-8"
    )
    report = validate_artifacts(baseline_dir, plan)
    assert report["status"] == "passed", report
    (baseline_dir / "deployment_validation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )


def test_glm53_is_registered_without_transformers_glm5_next():
    register_llm_models()
    assert MODEL_REGISTRY.get("glm5_3") is GLM5_3


def test_glm53_candidates_follow_dense_moe_attention_and_exclude_mtp():
    adapter = GLM5_3.__new__(GLM5_3)
    adapter.config = _config()
    names = {
        DENSE,
        LAYER.format(0) + ".self_attn.q_proj",
        FULL_QA,
        FULL_QB,
        FULL_KVA,
        FULL_O,
        EXPERT,
        SHARED,
        MTP,
        LAYER.format(3) + ".self_attn.indexer.wq_b",
    }
    assert adapter.get_deploy_candidates(names) == {
        DENSE,
        FULL_QA,
        FULL_QB,
        FULL_KVA,
        FULL_O,
        EXPERT,
        SHARED,
    }


@pytest.mark.parametrize(
    "config_name, quant_dtype",
    [
        ("glm5_3_w8a8_int.json", "int"),
        ("glm5_3_w8a8_mxfp8.json", "mxfp"),
    ],
)
def test_glm53_deploy_configs_match_attention_and_mtp_rules(config_name, quant_dtype):
    selection = load_deploy_selection(
        REPO_ROOT / "amct_pytorch/configs/deploy/glm/glm5_3" / config_name
    )
    expected_full_attn_layers = _config()["text_config"]["linear_attn_config"][
        "full_attn_layers"
    ]
    o_proj_layers = sorted(
        int(rule.pattern.split(".layers.")[1].split(".")[0])
        for rule in selection.quant_layers
        if rule.pattern.endswith("self_attn.o_proj")
    )
    assert o_proj_layers == expected_full_attn_layers
    assert all(
        rule.quant_spec == QuantSpec(quant_dtype, 8, 8)
        for rule in selection.quant_layers
    )
    assert LAYER.format(45) + ".*" in selection.ignore_layers


def test_glm53_mixed_mxfp_config_preserves_w8a8_selection():
    config_dir = REPO_ROOT / "amct_pytorch/configs/deploy/glm/glm5_3"
    baseline = load_deploy_selection(config_dir / "glm5_3_w8a8_mxfp8.json")
    mixed = load_deploy_selection(config_dir / "glm5_3_attn_w4a8_mlp_w4a4_mxfp.json")

    assert mixed.ignore_layers == baseline.ignore_layers
    for rule, original in zip(mixed.quant_layers, baseline.quant_layers, strict=True):
        assert rule.pattern == original.pattern
        assert rule.quant_spec == QuantSpec(
            "mxfp", 4, 4 if ".mlp." in rule.pattern else 8
        )


def test_glm53_rejects_hifp_deployment(tmp_path):
    assert GLM5_3.get_deploy_capabilities() == {
        "A3": frozenset({"int"}),
        "ascend950": frozenset({"int", "mxfp"}),
    }
    args = _args(
        tmp_path / "model",
        tmp_path / "output",
        DeploySelection((QuantLayerRule(DENSE, QuantSpec("hifp", 8, 8)),)),
    )
    with pytest.raises(NotImplementedError, match="does not support hifp"):
        GLM5_3.validate_deploy_args(args)


def test_glm53_accepts_mixed_int_mxfp_deployment(tmp_path):
    selection = DeploySelection(
        (
            QuantLayerRule(DENSE, QuantSpec("int", 8, 8)),
            QuantLayerRule(DENSE_UP, QuantSpec("mxfp", 8, 8)),
        )
    )
    GLM5_3.validate_deploy_args(
        _args(tmp_path / "model", tmp_path / "output", selection)
    )


def test_glm53_rejects_mixed_int_hifp_deployment(tmp_path):
    selection = DeploySelection(
        (
            QuantLayerRule(DENSE, QuantSpec("int", 8, 8)),
            QuantLayerRule(DENSE_UP, QuantSpec("hifp", 8, 8)),
        )
    )
    with pytest.raises(NotImplementedError, match="does not support hifp"):
        GLM5_3.validate_deploy_args(
            _args(tmp_path / "model", tmp_path / "output", selection)
        )


def test_glm53_selection_requires_fused_attention_and_complete_experts(tmp_path):
    selection = DeploySelection((QuantLayerRule(FULL_QA, QuantSpec("int", 8, 8)),))
    model = GLM5_3(_args(*_write_model(tmp_path, {"x": torch.ones(1)}), selection))
    with pytest.raises(ValueError, match="Fused modules"):
        model.validate_deploy_selection({FULL_QA})

    with pytest.raises(ValueError, match="all experts"):
        model.validate_deploy_selection({EXPERT})

    partial_expert = {
        LAYER.format(4) + f".mlp.experts.{expert}.{projection}"
        for expert in (0,)
        for projection in ("gate_proj", "up_proj", "down_proj")
    }
    with pytest.raises(ValueError, match="all experts"):
        model.validate_deploy_selection(partial_expert)


def test_glm53_rejects_mismatched_quant_specs_within_fused_groups():
    adapter = GLM5_3.__new__(GLM5_3)
    adapter.config = _mini_config()
    mxfp8 = get_quant_scheme(QuantSpec("mxfp", 8, 8))
    mxfp4 = get_quant_scheme(QuantSpec("mxfp", 4, 8))
    mxfp44 = get_quant_scheme(QuantSpec("mxfp", 4, 4))

    with pytest.raises(
        ValueError, match="Fused modules must share identical QuantSpec"
    ):
        adapter.validate_deploy_quant_specs(
            {
                LAYER.format(1) + ".self_attn.q_a_proj": mxfp8,
                LAYER.format(1) + ".self_attn.kv_a_proj_with_mqa": mxfp4,
            }
        )

    with pytest.raises(
        ValueError, match="Fused modules must share identical QuantSpec"
    ):
        adapter.validate_deploy_quant_specs({DENSE: mxfp8, DENSE_UP: mxfp4})

    with pytest.raises(ValueError, match="gate_proj/up_proj"):
        adapter.validate_deploy_quant_specs(
            {
                LAYER.format(1) + ".mlp.experts.0.gate_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.0.up_proj": mxfp4,
                LAYER.format(1) + ".mlp.experts.0.down_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.1.gate_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.1.up_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.1.down_proj": mxfp44,
            }
        )

    with pytest.raises(ValueError, match="down_proj"):
        adapter.validate_deploy_quant_specs(
            {
                LAYER.format(1) + ".mlp.experts.0.gate_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.0.up_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.0.down_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.1.gate_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.1.up_proj": mxfp44,
                LAYER.format(1) + ".mlp.experts.1.down_proj": mxfp4,
            }
        )


def _glm53_rules(mlp_spec, attn_spec):
    mlp_patterns = (
        "model.language_model.layers.*.mlp.gate_proj",
        "model.language_model.layers.*.mlp.up_proj",
        "model.language_model.layers.*.mlp.down_proj",
        "model.language_model.layers.*.mlp.shared_experts.*",
        "model.language_model.layers.*.mlp.experts.*.*",
    )
    attn_patterns = (
        "model.language_model.layers.1.self_attn.q_a_proj",
        "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa",
        "model.language_model.layers.1.self_attn.q_b_proj",
        "model.language_model.layers.1.self_attn.o_proj",
    )
    return {
        "quant_layers": [{"pattern": p, **mlp_spec} for p in mlp_patterns]
        + [{"pattern": p, **attn_spec} for p in attn_patterns],
        "ignore_layers": [
            "model.language_model.embed_tokens",
            "model.language_model.norm",
            "lm_head",
            "model.language_model.layers.2.*",
        ],
    }


@pytest.mark.cpu
@pytest.mark.parametrize(
    "case_name, rules_payload, allow_mixed",
    [
        (
            "w8a8_int",
            _glm53_rules(
                {"quant_dtype": "int", "w_bits": 8, "a_bits": 8},
                {"quant_dtype": "int", "w_bits": 8, "a_bits": 8},
            ),
            False,
        ),
        (
            "w8a8_mxfp8",
            _glm53_rules(
                {"quant_dtype": "mxfp", "w_bits": 8, "a_bits": 8},
                {"quant_dtype": "mxfp", "w_bits": 8, "a_bits": 8},
            ),
            False,
        ),
        (
            "mixed_w4a8_w4a4_mxfp",
            _glm53_rules(
                {"quant_dtype": "mxfp", "w_bits": 4, "a_bits": 4},
                {"quant_dtype": "mxfp", "w_bits": 4, "a_bits": 8},
            ),
            True,
        ),
    ],
)
def test_glm53_workflow_matches_legacy_baseline_bit_for_bit(
    tmp_path, case_name, rules_payload, allow_mixed
):
    """End-to-end A/B comparison: Phase 2a workflow output equals legacy baseline bit-for-bit."""
    source_dir = tmp_path / "src"
    output_dir = tmp_path / f"out_{case_name}"
    baseline_dir = tmp_path / f"baseline_{case_name}"
    rules_path = tmp_path / f"{case_name}.json"
    rules_path.write_text(json.dumps(rules_payload), encoding="utf-8")

    shards, config = _build_mini_glm5_next_checkpoint(source_dir, multi_shard=True)
    workflow = LlmDeployWorkflow(_workflow_args(source_dir, output_dir, rules_path))
    result = workflow.run()

    # Pure scale shard (shard 3) must not be emitted.
    assert result["num_output_files"] == 2
    assert not (output_dir / "model-00003-of-00003.safetensors").exists()
    assert workflow.deploy_plan.mtp.status == "fully_ignored"
    assert not workflow.deploy_plan.unmatched_ignore_patterns

    # Confirm real GLM-5.3-Flash F32 Block FP8 cannot take UE8M0 fast path.
    if case_name == "w8a8_mxfp8":
        assert workflow.deploy_plan.weight_conversion_jobs[DENSE + ".weight"].steps == (
            "to_bf16",
            "bf16_to_mxfp8",
        )

    # Confirm mixed-scheme description keeps only group_size among top-level globals.
    desc = json.loads(Path(result["description_path"]).read_text(encoding="utf-8"))
    if allow_mixed:
        assert "model_quant_type" not in desc
        assert desc["group_size"] == 32

    # Unselected MTP FP8 weight must be dequantized to BF16 and marked FLOAT.
    mtp_key = LAYER.format(2) + ".mlp.experts.0.gate_proj.weight"
    assert desc[mtp_key] == "FLOAT"
    with safe_open(
        str(output_dir / "model-00002-of-00003.safetensors"), framework="pt"
    ) as f:
        assert f.get_slice(mtp_key).get_dtype() == "BF16"

    _export_legacy_baseline(
        source_dir, baseline_dir, shards, config, workflow.deploy_plan
    )
    base_index = json.loads(
        (baseline_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    cand_index = json.loads(
        (output_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert cand_index["weight_map"] == base_index["weight_map"]
    assert cand_index["metadata"]["total_size"] == base_index["metadata"]["total_size"]
    base_desc = json.loads(
        (baseline_dir / "quant_model_description.json").read_text(encoding="utf-8")
    )
    if allow_mixed:
        assert {k: v for k, v in desc.items() if k != "group_size"} == {
            k: v
            for k, v in base_desc.items()
            if k not in {"version", "model_quant_type", "group_size"}
        }
    else:
        assert desc == base_desc
    for shard_name in sorted(set(base_index["weight_map"].values())):
        base_tensors = load_file(str(baseline_dir / shard_name))
        cand_tensors = load_file(str(output_dir / shard_name))
        assert set(cand_tensors) == set(base_tensors)
        for key, expected in base_tensors.items():
            actual = cand_tensors[key]
            assert actual.dtype == expected.dtype and actual.shape == expected.shape
            if expected.is_floating_point():
                assert torch.equal(actual, expected), key
            else:
                assert torch.equal(actual, expected), key


@pytest.mark.cpu
def test_glm53_workflow_single_shard_and_mixed_int_mxfp(tmp_path):
    source_dir = tmp_path / "src"
    output_dir = tmp_path / "out"
    rules_path = tmp_path / "rules.json"
    _build_mini_glm5_next_checkpoint(source_dir, multi_shard=False)
    rules_path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {"pattern": DENSE, "quant_dtype": "int", "w_bits": 8, "a_bits": 8},
                    {
                        "pattern": DENSE_UP,
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                    {
                        "pattern": DENSE_DOWN,
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                ],
                "ignore_layers": ["model.language_model.layers.2.*"],
            }
        ),
        encoding="utf-8",
    )

    workflow = LlmDeployWorkflow(_workflow_args(source_dir, output_dir, rules_path))
    result = workflow.run()
    assert result["num_output_files"] == 1
    desc = json.loads(Path(result["description_path"]).read_text(encoding="utf-8"))
    assert "model_quant_type" not in desc
    assert desc["group_size"] == 32
    assert desc[DENSE + ".weight"] == "W8A8_DYNAMIC"
    assert desc[DENSE_DOWN + ".weight"] == "W8A8_MXFP8"
    report = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed", report


@pytest.mark.cpu
def test_glm53_workflow_blocks_mtp_selection_and_source_diagnostics_before_output(
    tmp_path,
):
    # 1. Selecting an MTP module must fail during setup before creating output_dir.
    src_ok = tmp_path / "src_ok"
    out_mtp = tmp_path / "out_mtp"
    _build_mini_glm5_next_checkpoint(src_ok, multi_shard=True)
    mtp_rules = tmp_path / "mtp_rules.json"
    mtp_rules.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": LAYER.format(2) + ".mlp.experts.0.gate_proj",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="MTP quantization is not supported"):
        LlmDeployWorkflow(_workflow_args(src_ok, out_mtp, mtp_rules)).run()
    assert not out_mtp.exists()

    # 2. Missing scale on an unselected FP8 weight must fail before creating output_dir.
    src_bad = tmp_path / "src_bad"
    out_bad = tmp_path / "out_bad"
    _build_mini_glm5_next_checkpoint(
        src_bad, multi_shard=True, drop_scale_for=DENSE_DOWN
    )
    valid_rules = tmp_path / "valid_rules.json"
    valid_rules.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {"pattern": DENSE, "quant_dtype": "mxfp", "w_bits": 8, "a_bits": 8},
                    {
                        "pattern": DENSE_UP,
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                ],
                "ignore_layers": ["model.language_model.layers.2.*"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="missing or conflicting block_scale|source diagnostic"
    ):
        LlmDeployWorkflow(_workflow_args(src_bad, out_bad, valid_rules)).run()
    assert not out_bad.exists()
