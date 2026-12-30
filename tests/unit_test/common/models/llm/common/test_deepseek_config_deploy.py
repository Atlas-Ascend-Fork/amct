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

"""Configured DeepSeek V4 / V4.1 tensor deployment via Generic Conversion."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from amct_pytorch.cli.llm.args import parser_gen
from amct_pytorch.common.models.llm.common.deployment import (
    weight_dequantization as deq,
)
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
from amct_pytorch.workflows import llm_deploy as deploy
from tests.unit_test.workflows.test_source_config_deploy import ROOT
from .test_weight_conversion_job import checkpoint
from ..deepseek.test_deepseek_v4_1_hif8 import fake_hifloat8_cast  # noqa: F401

pytestmark = pytest.mark.cpu

CONFIG = ROOT / "amct_pytorch/configs/deploy"
V4_RULES = CONFIG / "deepseek/deepseekv4/source_config.json"
V4_INT = CONFIG / "deepseek/deepseekv4/deepseekv4_w8a8_int.json"
V4_HI = CONFIG / "deepseek/deepseekv4/deepseekv4_w8a8_hifp.json"
V41_HI = CONFIG / "deepseek/deepseek4_1/deepseek4_1_w8a8_hifp.json"

BLOCK = {"type": "block_fp8", "block_shape": [32, 32], "scale_encoding": "UE8M0"}
ATTN = "layers.0.attn.wq_a"
ENGRAM = "layers.0.engram.embed"


def _scaled(pattern, role, fmt):
    return {
        "pattern": pattern,
        "role": role,
        "format": fmt,
        "aux": {"block_scale": "{module}.scale"},
    }


def _v41_model(tmp_path, storage="F8_E8M0", change=None):
    root = tmp_path / "model"
    root.mkdir()
    quant = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "scale_fmt": "ue8m0",
        "weight_block_size": [32, 32],
    }
    cfg = {
        "model_type": "deepseek_v41",
        "expert_dtype": "fp4",
        "quantization_config": quant,
        "text_config": {
            "num_hidden_layers": 1,
            "num_nextn_predict_layers": 1,
            "n_routed_experts": 1,
            "dspark_n_routed_experts": 1,
            "compress_ratios": [0],
            "index_source_layer_ids": [0],
            "engram_layer_ids": [0],
            "engram_head_dim": 64,
            "engram_num_embeddings": [35],
            "expert_dtype": "fp4",
            "quantization_config": quant,
        },
    }
    main = {
        "embed.weight": torch.ones(8, 64, dtype=torch.bfloat16),
        "norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "layers.0.ffn.gate.weight": torch.ones(1, 64, dtype=torch.bfloat16),
        ATTN + ".weight": torch.ones(33, 64, dtype=torch.float8_e4m3fn),
        ENGRAM + ".weight": torch.ones(35, 64, dtype=torch.float8_e4m3fn),
    }
    scales = {
        ATTN + ".scale": torch.tensor([[126, 127], [128, 129]], dtype=torch.uint8),
        ENGRAM + ".scale": torch.arange(70).reshape(35, 2).remainder(6).add(124).byte(),
    }
    rules = {
        "version": 1,
        "exclude": ["embed.weight"],
        "weights": [
            {"pattern": "layers.0.ffn.gate.weight", "role": "router", "format": "bf16"},
            _scaled(ATTN + ".weight", "attention.sliding", BLOCK),
            _scaled(ENGRAM + ".weight", "engram.embedding", "mxfp8"),
        ],
    }
    for prefix, role in (
        ("layers.0.", "routed_experts"),
        ("mtp.0.", "dspark.routed_experts"),
    ):
        for i in range(1, 4):
            name = f"{prefix}ffn.experts.0.w{i}"
            main[name + ".weight"] = torch.full((64, 32), 33, dtype=torch.int8)
            scales[name + ".scale"] = torch.full((64, 2), 127, dtype=torch.uint8)
            rules["weights"].append(_scaled(name + ".weight", role, "mxfp4"))
    for k, role in [
        ("attn.wo_a", "attention.sliding"),
        ("attn.wo_b", "attention.sliding"),
        ("attn.wkv", "attention.sliding"),
        ("attn.wq_b", "attention.sliding"),
        ("attn.indexer.wq_b", "indexer"),
        ("engram.wkv", "engram"),
    ] + [("ffn.shared_experts.w" + str(i), "shared_experts") for i in range(1, 4)]:
        name = "layers.0." + k
        rules["weights"].append(_scaled(name + ".weight", role, BLOCK))
        main[name + ".weight"] = torch.ones(64, 64, dtype=torch.float8_e4m3fn)
        scales[name + ".scale"] = torch.tensor(
            [[126, 127], [128, 129]], dtype=torch.uint8
        )
    for rule in list(rules["weights"]):
        key = rule["pattern"]
        if not key.startswith("layers.0.") or rule["role"] not in (
            "attention.sliding",
            "shared_experts",
            "router",
        ):
            continue
        name = key.replace("layers.", "mtp.")
        rules["weights"].append(dict(rule, pattern=name, role="dspark." + rule["role"]))
        main[name] = main[key].clone()
        if "aux" in rule:
            scales[name.replace(".weight", ".scale")] = scales[
                key.replace(".weight", ".scale")
            ].clone()
    rules["weights"].append(
        _scaled("mtp.0.main_proj.weight", "dspark.main_proj", BLOCK)
    )
    main["mtp.0.main_proj.weight"] = main["layers.0.attn.wkv.weight"].clone()
    scales["mtp.0.main_proj.scale"] = scales["layers.0.attn.wkv.scale"].clone()
    for key, role in (
        ("head.weight", "other"),
        ("layers.0.attn.indexer.weights_proj.weight", "indexer"),
        ("mtp.0.confidence_head.proj.weight", "dspark.other"),
        ("mtp.0.markov_head.head.weight", "dspark.other"),
    ):
        main[key] = torch.ones(64, 64, dtype=torch.bfloat16)
        rules["weights"].append(dict(pattern=key, role=role, format="bf16"))
    if change:
        change(cfg, rules, main, scales)
    if storage == "F8_E8M0":
        scales = {k: v.view(torch.float8_e8m0fnu) for k, v in scales.items()}
    checkpoint(root, cfg, {"data.safetensors": main, "scale.safetensors": scales})
    path = tmp_path / "source_config.json"
    path.write_text(json.dumps(rules))
    return root, path


def _v4_model(root):
    root.mkdir()
    cfg = dict(
        model_type="deepseek_v4",
        expert_dtype="fp4",
        num_hidden_layers=1,
        num_nextn_predict_layers=1,
        n_routed_experts=1,
        hidden_size=128,
        moe_intermediate_size=128,
        compress_ratios=[4, 0, 0, 0],
        quantization_config=dict(
            quant_method="fp8",
            fmt="e4m3",
            scale_fmt="ue8m0",
            weight_block_size=[128, 128],
        ),
    )
    data = {"layers.0.ffn.gate.tid2eid": torch.arange(6)}
    aux = {}

    def put(name, kind="block"):
        if kind == "bf16":
            value = torch.ones(2, 128, dtype=torch.bfloat16)
        else:
            packed = kind == "packed"
            value = (
                torch.full((128, 64), 33, dtype=torch.int8)
                if packed
                else torch.ones(128, 128, dtype=torch.float8_e4m3fn)
            )
            aux[name + ".scale"] = torch.full(
                (128, 4) if packed else (1, 1), 128, dtype=torch.uint8
            ).view(torch.float8_e8m0fnu)
        data[name + ".weight"] = value

    for key in (
        "head",
        "embed",
        "mtp.2.confidence_head.proj",
        "mtp.2.markov_head.markov_w1",
        "mtp.2.markov_head.markov_w2",
        "layers.0.attn.indexer.weights_proj",
    ):
        put(key, "bf16")
    for stem in ("", "indexer."):
        for k in ("wkv", "wgate"):
            put("layers.0.attn." + stem + "compressor." + k, "bf16")
    put("layers.0.attn.indexer.wq_b")
    put("mtp.0.main_proj")
    for prefix in ("layers.0.", "mtp.0.", "mtp.1.", "mtp.2."):
        put(prefix + "ffn.gate", "bf16")
        for part in ("wkv", "wq_a", "wq_b", "wo_a", "wo_b"):
            put(prefix + "attn." + part)
        for part in ("w1", "w2", "w3"):
            put(prefix + "ffn.shared_experts." + part)
            put(prefix + "ffn.experts.0." + part, "packed")
    aux["head.weight"] = data.pop("head.weight")
    checkpoint(root, cfg, {"a.safetensors": data, "b.safetensors": aux})
    return cfg


def _grouped(cfg, rules, main, scales):
    del scales
    cfg["text_config"].update(o_groups=2, o_lora_rank=32, q_lora_rank=64)
    for value in main.values():
        if value.dtype == torch.int8:
            value.fill_(33)
    for rule in rules["weights"]:
        if rule["pattern"].endswith("attn.wq_a.weight"):
            rule["shape"] = [64, 64]
            main[rule["pattern"]] = torch.ones(64, 64, dtype=torch.float8_e4m3fn)


def _run_cli_deploy(
    monkeypatch,
    *,
    model_dir,
    model_name,
    source_config,
    quant_layers_config,
    output_dir,
    trust_remote_code=False,
):
    argv = [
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
        str(source_config),
        "--quant_layers_config",
        str(quant_layers_config),
        "--output_dir",
        str(output_dir),
    ]
    if trust_remote_code:
        argv.append("--trust_remote_code")
    monkeypatch.setattr(sys, "argv", argv)
    wf = deploy.LlmDeployWorkflow(parser_gen("deploy"))
    return wf, wf.run()


@pytest.mark.parametrize("target", ["w8a8_int", "attn_w8a8_moe_w4a4_mxfp"])
@pytest.mark.parametrize("storage", ["U8", "F8_E8M0"])
def test_v41_configured_deploy(tmp_path, monkeypatch, target, storage):
    model, rules = _v41_model(tmp_path, storage)
    out = tmp_path / "out"
    _, result = _run_cli_deploy(
        monkeypatch,
        model_dir=model,
        model_name="deepseek_v4_1",
        source_config=rules,
        quant_layers_config=CONFIG / f"deepseek/deepseek4_1/deepseek4_1_{target}.json",
        output_dir=out,
    )
    val = json.loads(Path(result["validation_path"]).read_text())
    assert val["status"] == "passed"
    assert not (out / "scale.safetensors").exists()
    desc = json.loads((out / "quant_model_description.json").read_text())
    assert desc[ENGRAM + ".weight"] == "FLOAT"
    assert ENGRAM + ".scale" not in desc
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization_config" not in out_cfg and "expert_dtype" not in out_cfg
    assert (
        "quantization_config" not in out_cfg["text_config"]
        and "expert_dtype" not in out_cfg["text_config"]
    )


@pytest.mark.parametrize("key", [ATTN, ENGRAM])
def test_reserved_scale_code(tmp_path, key):
    def corrupt(c, r, w, s):
        del c, r, w
        s[key + ".scale"][-1, -1] = 255

    root, path = _v41_model(tmp_path, change=corrupt)
    read = inspect_source_checkpoint(
        root, layout_adapter=ConfigSourceLayout.from_json(path)
    ).weights[key + ".weight"]
    job = plan_weight_conversion(read, BF16 if key == ENGRAM else MXFP8)
    with pytest.raises(ValueError, match="0xff"):
        execute_weight_conversion(root, job)


def test_chunked_engram_and_block_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(deq, "_MAX_CHUNK_ELEMENTS", 64 * 3)
    root, path = _v41_model(tmp_path)
    reads = inspect_source_checkpoint(
        root, layout_adapter=ConfigSourceLayout.from_json(path)
    ).weights
    table = plan_weight_conversion(reads[ENGRAM + ".weight"], BF16)
    values = execute_weight_conversion(root, table)[ENGRAM + ".weight"]
    expected = torch.exp2(
        torch.arange(70).reshape(35, 2).remainder(6).float() - 3
    ).repeat_interleave(32, 1)
    assert torch.equal(values, expected.bfloat16())
    direct = plan_weight_conversion(reads[ATTN + ".weight"], MXFP8)
    assert direct.steps == ("block_fp8_to_mxfp8",)
    codes = execute_weight_conversion(root, direct)[ATTN + ".weight_scale"]
    assert codes.tolist() == [[126, 127]] * 32 + [[128, 129]]


def test_v4_int8_generic_deploy(tmp_path, monkeypatch):
    model = tmp_path / "model"
    _v4_model(model)
    out = tmp_path / "out"
    _, result = _run_cli_deploy(
        monkeypatch,
        model_dir=model,
        model_name="deepseek_v4",
        source_config=V4_RULES,
        quant_layers_config=V4_INT,
        output_dir=out,
        trust_remote_code=True,
    )
    val = json.loads(Path(result["validation_path"]).read_text())
    assert val["status"] == "passed"
    assert val["selected_modules"] == 37
    desc = json.loads((out / "quant_model_description.json").read_text())
    assert desc["mtp.0.main_proj.weight"] == "FLOAT"
    assert desc["mtp.2.attn.wkv.weight"] == "W8A8_DYNAMIC"
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization_config" not in out_cfg and "expert_dtype" not in out_cfg


def test_v41_hifp8_generic_deploy(tmp_path, monkeypatch, fake_hifloat8_cast):  # noqa: F811
    model, rules = _v41_model(tmp_path, change=_grouped)
    out = tmp_path / "out"
    wf, result = _run_cli_deploy(
        monkeypatch,
        model_dir=model,
        model_name="deepseek_v4_1",
        source_config=rules,
        quant_layers_config=V41_HI,
        output_dir=out,
    )
    assert json.loads(Path(result["validation_path"]).read_text())["status"] == "passed"
    assert not (out / "scale.safetensors").exists()
    new = load_file(out / "data.safetensors")
    assert new["mtp.0.ffn.experts.0.w1.weight"].dtype == torch.float32
    assert new["layers.0.engram.embed.weight"].dtype == torch.bfloat16
    assert new["mtp.0.attn.wkv.weight"].dtype == torch.bfloat16
    for stem in ("layers.0.", "mtp.0."):
        scale = new[stem + "attn.wo_a.weight_scale"]
        assert scale.dtype == torch.float32 and torch.equal(scale[:32], scale[32:])
        assert new[stem + "attn.wo_a.weight"].dtype == torch.uint8
    assert not wf.pipeline.supports_mtp_quantization("mtp.0.attn.wkv")
    with pytest.raises(ValueError, match="o_groups"):
        wf.pipeline.hifp8_groups("layers.0.attn.wo_a", (32, 64))


def test_v4_hifp8_generic_deploy(tmp_path, monkeypatch, fake_hifloat8_cast):  # noqa: F811
    root = tmp_path / "v4"
    cfg = _v4_model(root)
    cfg.update(o_groups=2, o_lora_rank=64)
    (root / "config.json").write_text(json.dumps(cfg))
    out = tmp_path / "out"
    wf, result = _run_cli_deploy(
        monkeypatch,
        model_dir=root,
        model_name="deepseek_v4",
        source_config=V4_RULES,
        quant_layers_config=V4_HI,
        output_dir=out,
        trust_remote_code=True,
    )
    assert json.loads(Path(result["validation_path"]).read_text())["status"] == "passed"
    assert not wf.pipeline.supports_mtp_quantization("mtp.0.main_proj")
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization_config" not in out_cfg and "expert_dtype" not in out_cfg
    tensors = load_file(out / "a.safetensors")
    scale = tensors["mtp.2.attn.wo_a.weight_scale"]
    assert scale.dtype == torch.float32 and torch.equal(scale[:64], scale[64:])
