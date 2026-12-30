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

"""Configured tensor deployment tests for GLM-5.3, Inkling2 Mini, and Kimi-K3."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.cli.llm.args import parser_gen
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow
from tests.unit_test.workflows.test_source_config_deploy import INDEX, ROOT
from .test_weight_conversion_job import checkpoint

pytestmark = pytest.mark.cpu

CONFIG = ROOT / "amct_pytorch/configs/deploy"
GLM_BLOCK = {"type": "block_fp8", "block_shape": [128, 128], "scale_encoding": "float"}
INKLING_RULES = CONFIG / "inkling/inkling2_mini/source_config.json"
KIMI_RULES = CONFIG / "kimi/kimi_k3/source_config.json"
KIMI_TARGET = CONFIG / "kimi/kimi_k3/kimi_k3_w4a8_mxfp.json"
KIMI_BASE = "language_model.model.layers."
KIMI_Q = KIMI_BASE + "0.self_attn.q_a_proj"
KIMI_EXPERT = KIMI_BASE + "1.block_sparse_moe.experts.0.w1"


def _run_deploy(monkeypatch, model_dir, model_name, rules, target, out):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deploy",
            "--model",
            str(model_dir),
            "--model_name",
            model_name,
            "--device",
            "cpu",
            "--deploy_platform",
            "ascend950",
            "--granularity",
            "tensor",
            "--source_config",
            str(rules),
            "--quant_layers_config",
            str(target),
            "--output_dir",
            str(out),
        ],
    )
    wf = LlmDeployWorkflow(parser_gen("deploy"))
    return wf, wf.run()


# ---- GLM-5.3-Flash --------------------------------------------------------


def _glm5_sample(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    cfg = {
        "model_type": "glm5_next",
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
        "text_config": {
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "n_routed_experts": 2,
            "n_shared_experts": 1,
            "num_nextn_predict_layers": 1,
            "layer_types": ["linear_attention", "deepseek_sparse_attention"],
            "mlp_layer_types": ["dense", "sparse"],
        },
    }
    main = {
        "model.language_model.embed_tokens.weight": torch.ones(
            (8, 128), dtype=torch.bfloat16
        ),
        "model.language_model.norm.weight": torch.ones((128,), dtype=torch.bfloat16),
        "lm_head.weight": torch.ones((8, 128), dtype=torch.bfloat16),
    }
    scales = {}
    fp8_keys = [
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.1.self_attn.q_a_proj",
        "model.language_model.layers.1.self_attn.q_b_proj",
        "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa",
        "model.language_model.layers.1.self_attn.o_proj",
        "model.language_model.layers.1.mlp.shared_experts.gate_proj",
        "model.language_model.layers.1.mlp.shared_experts.up_proj",
        "model.language_model.layers.1.mlp.shared_experts.down_proj",
        "model.language_model.layers.1.mlp.experts.0.gate_proj",
        "model.language_model.layers.1.mlp.experts.0.up_proj",
        "model.language_model.layers.1.mlp.experts.0.down_proj",
        "model.language_model.layers.1.mlp.experts.1.gate_proj",
        "model.language_model.layers.1.mlp.experts.1.up_proj",
        "model.language_model.layers.1.mlp.experts.1.down_proj",
        "model.language_model.layers.2.mlp.experts.0.gate_proj",
    ]
    for name in fp8_keys:
        main[name + ".weight"] = torch.ones((128, 128), dtype=torch.float8_e4m3fn)
        scales[name + ".weight_scale_inv"] = torch.ones((1, 1), dtype=torch.float32)
    bf16_keys = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.1.self_attn.kv_b_proj",
        "model.language_model.layers.1.mlp.gate",
    ]
    for name in bf16_keys:
        main[name + ".weight"] = torch.ones((128, 128), dtype=torch.bfloat16)
    checkpoint(root, cfg, {"main.safetensors": main, "scale.safetensors": scales})
    rules = {
        "version": 1,
        "exclude": ["model.language_model.embed_tokens.weight"],
        "weights": [
            {
                "pattern": [k + ".weight" for k in fp8_keys],
                "role": "mla",
                "format": GLM_BLOCK,
                "aux": {"block_scale": "{module}.weight_scale_inv"},
            },
            {
                "pattern": [k + ".weight" for k in bf16_keys] + ["lm_head.weight"],
                "role": "linear",
                "format": "bf16",
            },
        ],
    }
    rules_path = tmp_path / "source_config.json"
    rules_path.write_text(json.dumps(rules))
    return root, rules_path


@pytest.mark.parametrize(
    "target", ["w8a8_int", "w8a8_mxfp8", "attn_w4a8_mlp_w4a4_mxfp"]
)
def test_glm5_flash_configured_deploy(tmp_path, monkeypatch, target):
    model, rules = _glm5_sample(tmp_path)
    cfg = json.loads((CONFIG / f"glm/glm5_3/glm5_3_{target}.json").read_text())
    cfg["quant_layers"] = [
        item
        for item in cfg["quant_layers"]
        if not item["pattern"].endswith(".o_proj") or ".3." in item["pattern"]
    ]
    target_path = tmp_path / "target.json"
    target_path.write_text(
        json.dumps(cfg)
        .replace(".layers.3.", ".layers.1.")
        .replace(".layers.45.", ".layers.2.")
    )
    out = tmp_path / "out"
    wf, result = _run_deploy(monkeypatch, model, "glm5_3", rules, target_path, out)
    val = json.loads(Path(result["validation_path"]).read_text())
    assert val["status"] == "passed"
    assert not (out / "scale.safetensors").exists()
    assert wf.deploy_plan.mtp.status == "fully_ignored"
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization_config" not in out_cfg
    desc = json.loads((out / "quant_model_description.json").read_text())
    assert (
        desc["model.language_model.layers.2.mlp.experts.0.gate_proj.weight"] == "FLOAT"
    )


# ---- Inkling2 Mini --------------------------------------------------------


@pytest.fixture
def inkling_snapshot(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    cfg = dict(
        model_type="inkling2_loop",
        text_config=dict(
            num_hidden_layers=24,
            n_routed_experts=2,
            hidden_size=32,
            intermediate_size=32,
        ),
        quantization_config={"quant_method": "modelopt"},
    )
    main = {
        "model.llm.layers.0.controllers.k.down_weight": torch.ones(
            32, 32, dtype=torch.bfloat16
        )
    }
    scales = {}
    groups = [
        dict(
            tensors=list(main),
            weight_transform="cast",
            compute_dtype="bfloat16",
            output_dtype="bfloat16",
        )
    ]
    for j in range(24):
        nv = j < 20
        fmt = "nvfp4" if nv else "mxfp8"
        keys = []
        for part, rows in (("w13", 64), ("w2", 32)):
            key = f"model.llm.layers.{j}.mlp.experts.{part}_weight"
            keys.append(key)
            if nv:
                main[key] = torch.full((2, rows, 16), 0xB2, dtype=torch.uint8)
                scales[key + "_amax"] = torch.tensor([2.0, 5.0])
                scales[key + "_outer_scale_denominator"] = torch.tensor([3.0])
                scales[key + "_scale"] = (
                    (torch.arange(rows) % 4 + 1)
                    .view(1, rows, 1)
                    .expand(2, rows, 2)
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                )
            else:
                main[key] = torch.ones(2, rows, 32, dtype=torch.float8_e4m3fn)
                scales[key + "_scale"] = torch.full(
                    (2, rows, 1), 128, dtype=torch.uint8
                )
        groups.append(
            dict(
                tensors=keys,
                weight_transform=fmt + "_nearest",
                compute_dtype=fmt,
                weight_block_shape=[1, 16] if nv else [32, 32],
                weight_scale_format="amax_denominator" if nv else "ue8m0",
                output_dtype="uint8" if nv else "float8_e4m3fn",
            )
        )
    recipe = dict(model=dict(parameter_groups=groups))
    checkpoint(root, cfg, {"main.safetensors": main, "aux.safetensors": scales}, recipe)
    save_file({"layers.0.x.weight": torch.ones(2, 2)}, root / "mtp.safetensors")
    return root, cfg, recipe


@pytest.mark.parametrize("target", ["bf16", "mxfp4_mxfp8"])
def test_inkling_configured_deploy(inkling_snapshot, tmp_path, monkeypatch, target):
    model, _, _ = inkling_snapshot
    out = tmp_path / "out"
    _, result = _run_deploy(
        monkeypatch,
        model,
        "inkling2_mini",
        INKLING_RULES,
        CONFIG / f"inkling/inkling2_mini/inkling2_mini_{target}.json",
        out,
    )
    val = json.loads(Path(result["validation_path"]).read_text())
    assert val["status"] == "passed"
    assert not (out / "aux.safetensors").exists()
    assert val["tensor_count"] == (145 if target == "bf16" else 289)
    mapping = json.loads((out / INDEX).read_text())["weight_map"]
    assert "model.llm.layers.0.controllers.k.down_weight" in mapping
    assert not any(k.startswith("layers.") for k in mapping)
    assert not (out / "hf_quant_config.json").exists()
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization_config" not in out_cfg
    desc = out / "quant_model_description.json"
    if target == "bf16":
        assert not desc.exists()
    else:
        data = json.loads(desc.read_text())
        assert data["group_size"] == 32
        assert data["model.llm.layers.0.mlp.experts.1.gate_proj.weight"] == "W4A8_MXFP"
        assert data["model.llm.layers.23.mlp.experts.0.up_proj.weight"] == "W8A8_MXFP8"


# ---- Kimi-K3 --------------------------------------------------------------


@pytest.fixture
def kimi_sample(tmp_path):
    qcfg = {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "format": "mxfp4-pack-quantized",
        "config_groups": {
            "group_0": {
                "format": "mxfp4-pack-quantized",
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 32,
                    "scale_dtype": "torch.uint8",
                    "symmetric": True,
                    "dynamic": False,
                },
            }
        },
        "ignore": ["language_model.model.embed_tokens"],
    }
    cfg = {
        "model_type": "kimi_k3",
        "quantization_config": qcfg,
        "text_config": {
            "num_hidden_layers": 93,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "num_experts": 1,
            "routed_expert_hidden_size": 64,
            "moe_intermediate_size": 32,
            "quantization_config": qcfg,
        },
    }
    main = {
        "language_model.model.embed_tokens.weight": torch.ones(
            (8, 64), dtype=torch.bfloat16
        ),
        "language_model.model.output_attn_res_proj.weight": torch.ones(
            (4, 64), dtype=torch.bfloat16
        ),
        "language_model.lm_head.weight": torch.ones((8, 64), dtype=torch.bfloat16),
        "vision_tower.encoder.blocks.0.wo.weight": torch.ones(
            (4, 64), dtype=torch.bfloat16
        ),
        "mm_projector.proj.0.weight": torch.ones((4, 64), dtype=torch.bfloat16),
        "language_model.model.norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    }
    for rule in json.loads(KIMI_TARGET.read_text())["quant_layers"]:
        if rule["w_bits"] == 8:
            key = rule["pattern"].replace("*", "1") + ".weight"
            main[key] = torch.linspace(-3, 4, 256, dtype=torch.bfloat16).reshape(4, 64)
    main[KIMI_Q + ".weight"] = main[KIMI_BASE + "1.self_attn.q_a_proj.weight"].clone()
    for layer in range(1, 93):
        for part in (1, 2, 3):
            stem = f"{KIMI_BASE}{layer}.block_sparse_moe.experts.0.w{part}"
            rows = 64 if part == 2 else 32
            main[stem + ".weight_packed"] = (
                (torch.arange(1024) + layer + part).byte().reshape(rows, -1)
            )
            main[stem + ".weight_scale"] = (
                ((torch.arange(64) + layer + part) % 255).byte().reshape(rows, -1)
            )
    root = tmp_path / "checkpoint"
    root.mkdir()
    return root, cfg, main


def _deploy_kimi(model, out, monkeypatch, rules=KIMI_RULES, target=KIMI_TARGET):
    wf, result = _run_deploy(monkeypatch, model, "kimi_k3", rules, target, out)
    assert json.loads(Path(result["validation_path"]).read_text())["status"] == "passed"
    jobs = wf.deploy_plan.weight_conversion_jobs
    assert len(jobs) == 306
    assert all(bool(job.steps) == (".experts." not in key) for key, job in jobs.items())
    index = json.loads((out / INDEX).read_text())
    tensors = {}
    for shard in set(index["weight_map"].values()):
        data = load_file(out / shard)
        assert set(data) == {k for k, v in index["weight_map"].items() if v == shard}
        tensors.update(data)
    return index, tensors


def test_kimi_split_payloads(kimi_sample, tmp_path, monkeypatch):
    model, cfg, main = kimi_sample
    scales = {
        k: v
        for k, v in main.items()
        if k.endswith(("w1.weight_scale", "w3.weight_scale"))
    }
    checkpoint(
        model,
        cfg,
        {
            "main.safetensors": {k: v for k, v in main.items() if k not in scales},
            "aux.safetensors": scales,
        },
    )
    out = tmp_path / "generic"
    new, right = _deploy_kimi(model, out, monkeypatch)
    assert set(new["weight_map"].values()) == {"main.safetensors"}
    assert not (out / "aux.safetensors").exists()
    for key, value in main.items():
        if key.endswith((".weight_packed", ".weight_scale")):
            assert torch.equal(value, right[key.removesuffix("_packed")])
    assert not any(k.endswith(".weight_packed") for k in right)
    assert right[KIMI_Q + ".weight"].dtype == torch.float8_e4m3fn
    assert right[KIMI_Q + ".weight_scale"].shape == (4, 2)
    config = json.loads((out / "config.json").read_text())
    assert (
        "quantization_config" not in config
        and "quantization_config" not in config["text_config"]
    )
    desc = json.loads((out / "quant_model_description.json").read_text())
    assert desc["group_size"] == 32
    assert desc[KIMI_EXPERT + ".weight"] == "W4A8_MXFP"
    assert desc[KIMI_Q + ".weight"] == "W8A8_MXFP8"
    for key in (
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
        "vision_tower.encoder.blocks.0.wo.weight",
    ):
        assert desc[key] == "FLOAT" and torch.equal(right[key], main[key])


@pytest.mark.parametrize(
    "fault,error",
    [
        ("expert_bits", "W4A8"),
        ("linear_bits", "W8A8"),
        ("skip", "must be selected"),
    ],
)
def test_kimi_bad_config(kimi_sample, tmp_path, monkeypatch, fault, error):
    model, cfg, main = kimi_sample
    target = json.loads(KIMI_TARGET.read_text())
    if fault == "skip":
        target["quant_layers"] = target["quant_layers"][:-3]
    elif fault == "expert_bits":
        target["quant_layers"][-1]["w_bits"] = 8
    else:
        target["quant_layers"][0]["w_bits"] = 4
    checkpoint(model, cfg, {"main.safetensors": main})
    dst = tmp_path / "quant.json"
    dst.write_text(json.dumps(target))
    with pytest.raises(ValueError, match=error):
        _deploy_kimi(model, tmp_path / "out", monkeypatch, KIMI_RULES, dst)
    assert not (tmp_path / "out").exists()


def test_kimi_reserved_scale_code(kimi_sample, tmp_path, monkeypatch):
    model, cfg, main = kimi_sample
    main[KIMI_EXPERT + ".weight_scale"][0, 0] = 255
    checkpoint(model, cfg, {"main.safetensors": main})
    with pytest.raises(ValueError, match="0xff"):
        _deploy_kimi(model, tmp_path / "out", monkeypatch)
