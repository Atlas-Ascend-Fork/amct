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

"""End-to-end --source_config tensor deployment tests across Dense and MoE layouts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.cli.llm.args import parser_gen
from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
    inspect_source_checkpoint,
)
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

pytestmark = pytest.mark.cpu

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "amct_pytorch/configs/deploy"
MATRIX_RULES = DEPLOY / "common/source_standard_bf16.json"
PACKED_RULES = DEPLOY / "common/source_standard_bf16_packed_moe.json"
QWEN_TARGETS = DEPLOY / "qwen"
PREFIX = "model.language_model.layers.0.mlp.experts"
MTP = "mtp.layers.0.mlp.experts"
INDEX = "model.safetensors.index.json"


# ---- Qwen3.6 MoE + --source_config workflow invariants --------------------


def _qwen36_target(dtype):
    return QWEN_TARGETS / f"qwen3_6_moe/qwen3_6_moe_w8a8_{dtype}.json"


@pytest.fixture
def qwen36_model(tmp_path, monkeypatch):
    from amct_pytorch.common.models.llm.common import base
    from amct_pytorch.common.models.llm.qwen.qwen3_6.qwen3_6_moe import Qwen3_6Moe

    src = tmp_path / "source"
    src.mkdir()
    text = dict(
        num_experts=2,
        num_hidden_layers=2,
        hidden_size=64,
        moe_intermediate_size=32,
        mtp_num_hidden_layers=1,
        layer_types=["full_attention", "linear_attention"],
    )
    (src / "config.json").write_text(json.dumps({"text_config": text}))
    monkeypatch.setattr(
        base.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(
            text_config=SimpleNamespace(to_dict=lambda: text)
        ),
    )
    monkeypatch.setattr(base.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(Qwen3_6Moe, "empty_weights_model", lambda self: None)
    (tmp_path / "target.json").write_bytes(_qwen36_target("int").read_bytes())
    (src / "rules").mkdir()
    (src / "rules/source.json").write_bytes(PACKED_RULES.read_bytes())
    (src / "rules/keep.txt").write_text("support")
    return src


def _write_qwen36(src, *, indexed=True, mtp=True, hidden=64):
    gen = torch.Generator().manual_seed(31)

    def tensor(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=gen)

    first = {
        "lm_head.weight": tensor(8, 64),
        "model.language_model.layers.0.self_attn.o_proj.weight": tensor(64, 64),
        "norm.weight": tensor(64),
    }
    second = {}
    for module in ("q_proj", "k_proj", "v_proj"):
        first[f"model.language_model.layers.0.self_attn.{module}.weight"] = tensor(
            64, 64
        )
    for module in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
        first[f"model.language_model.layers.1.linear_attn.{module}.weight"] = tensor(
            64, 64
        )
    groups = [PREFIX, PREFIX.replace("layers.0", "layers.1")]
    if mtp:
        groups.append(MTP)
    for prefix in groups:
        first[prefix + ".gate_up_proj"] = tensor(2, 64, hidden)
        second[prefix + ".down_proj"] = tensor(2, hidden, 32)
    if not indexed:
        save_file(first | second, src / "model.safetensors")
        return
    mapping = {}
    for name, data in [("a.safetensors", first), ("b.safetensors", second)]:
        save_file(data, src / name)
        mapping.update(dict.fromkeys(data, name))
    (src / INDEX).write_text(json.dumps({"weight_map": mapping}))


def _qwen36_args(src, monkeypatch, *, configured=True, granularity="tensor"):
    argv = [
        "deploy",
        "--model",
        str(src),
        "--model_name",
        "qwen3_6_moe",
        "--device",
        "cpu",
        "--deploy_platform",
        "ascend950",
        "--granularity",
        granularity,
        "--quant_layers_config",
        str(src.parent / "target.json"),
        "--output_dir",
        str(src.parent / ("configured" if configured else "default")),
    ]
    if configured:
        argv += ["--source_config", str(src / "rules/source.json")]
    monkeypatch.setattr(sys, "argv", argv)
    return parser_gen("deploy")


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("dtype", ["int", "mxfp8"])
def test_qwen_configured_export(qwen36_model, monkeypatch, indexed, dtype):
    (qwen36_model.parent / "target.json").write_bytes(
        _qwen36_target(dtype).read_bytes()
    )
    _write_qwen36(qwen36_model, indexed=indexed)
    wf = LlmDeployWorkflow(_qwen36_args(qwen36_model, monkeypatch, configured=True))
    result = wf.run()
    assert json.loads(Path(result["validation_path"]).read_text())["status"] == "passed"
    assert isinstance(wf._resolve_source_layout_adapter(), ConfigSourceLayout)
    assert len(wf.deploy_plan.selected_modules) == 20
    assert wf.deploy_plan.mtp.status == "fully_ignored"
    out = qwen36_model.parent / "configured"
    assert not (out / "rules/source.json").exists()
    assert (out / "rules/keep.txt").read_text() == "support"
    desc = json.loads((out / "quant_model_description.json").read_text())
    expected_quant = "W8A8_DYNAMIC" if dtype == "int" else "W8A8_MXFP8"
    assert desc[f"{PREFIX}.0.gate_proj.weight"] == expected_quant
    assert desc[f"{MTP}.0.gate_proj.weight"] == "FLOAT"
    assert desc["norm.weight"] == "FLOAT"
    index = json.loads((out / INDEX).read_text())
    for shard in set(index["weight_map"].values()):
        loaded = load_file(out / shard)
        assert loaded


@pytest.mark.parametrize(
    "problem,message",
    [
        ("pattern", "matched no tensors"),
        ("exclude", "Missing exclusions"),
        ("rename", "Unsupported Deployment modules|matched no modules"),
        ("half", "matched no tensors|routed experts|must be selected"),
    ],
)
def test_bad_config_fails_before_output(qwen36_model, monkeypatch, problem, message):
    _write_qwen36(qwen36_model, indexed=False)
    rules = json.loads(PACKED_RULES.read_text())
    ordinary, gate, _ = rules["weights"]
    if problem == "pattern":
        ordinary["pattern"] = ["*.weight", "absent.weight"]
    elif problem == "exclude":
        rules["exclude"] = ["absent.weight"]
    elif problem == "rename":
        gate["name"] = "{parent}.{part}.{expert}.weight"
    elif problem == "half":
        path = qwen36_model / "model.safetensors"
        tensors = {
            k: v for k, v in load_file(path).items() if not k.endswith("down_proj")
        }
        save_file(tensors, path)
    (qwen36_model / "rules/source.json").write_text(json.dumps(rules))
    wf = LlmDeployWorkflow(_qwen36_args(qwen36_model, monkeypatch))
    with pytest.raises(ValueError, match=message):
        wf.run()
    assert wf.deploy_plan is None
    assert not Path(wf.output_dir).exists()


def test_subset_and_full_scan(qwen36_model):
    _write_qwen36(qwen36_model)
    rules = json.loads(PACKED_RULES.read_text())
    rules["supplemental_shards"] = ["missing.safetensors"]
    layout = ConfigSourceLayout(rules)
    plan = inspect_source_checkpoint(
        qwen36_model,
        layout_adapter=layout,
        weight_map={"lm_head.weight": "a.safetensors"},
    )
    assert set(plan.weights) == {"lm_head.weight"}
    with pytest.raises(ValueError, match="Missing supplemental"):
        inspect_source_checkpoint(qwen36_model, layout_adapter=layout)


def test_invalid_cli_combinations(qwen36_model, monkeypatch):
    with pytest.raises(ValueError, match="source_config"):
        _qwen36_args(qwen36_model, monkeypatch, configured=False)
    with pytest.raises(ValueError, match="source_config"):
        _qwen36_args(qwen36_model, monkeypatch, granularity="block")
    (qwen36_model.parent / "target.json").write_text(
        json.dumps({"mode": "dequantize", "output_dtype": "bf16"})
    )
    with pytest.raises(ValueError, match="source_config"):
        _qwen36_args(qwen36_model, monkeypatch)
    (qwen36_model / "rules/source.json").unlink()
    with pytest.raises(ValueError, match="source_config"):
        _qwen36_args(qwen36_model, monkeypatch)


def test_config_change_blocks_export_and_failed_replan_clears_state(
    qwen36_model, monkeypatch
):
    _write_qwen36(qwen36_model)
    wf = LlmDeployWorkflow(_qwen36_args(qwen36_model, monkeypatch))
    wf.pipeline = wf._build_pipeline()
    wf._prepare_tensor_deploy_plan()
    assert wf.deploy_plan.weight_conversion_jobs
    (qwen36_model / "rules/source.json").write_text("{")
    with pytest.raises(ValueError, match="source_config changed"):
        wf._run_tensorwise()
    with pytest.raises(ValueError, match="source_config"):
        wf._prepare_tensor_deploy_plan()
    assert wf.deploy_plan is None
    assert wf._passthrough_map is None
    assert not Path(wf.output_dir).exists()


def test_changed_index_blocks_cached_plan(qwen36_model, monkeypatch):
    _write_qwen36(qwen36_model)
    wf = LlmDeployWorkflow(_qwen36_args(qwen36_model, monkeypatch))
    wf.pipeline = wf._build_pipeline()
    wf._prepare_tensor_deploy_plan()
    index = json.loads((qwen36_model / INDEX).read_text())
    index["weight_map"]["lm_head.weight"] = "b.safetensors"
    (qwen36_model / INDEX).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="source index changed"):
        wf._run_tensorwise()
    assert not Path(wf.output_dir).exists()


# ---- Shared BF16 Dense layout (Qwen3 / Qwen3.5 / Qwen3.6) ----------------


def _write_tokenizer(model_dir):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>"
    ).save_pretrained(model_dir)


def _write_two_shard_checkpoint(model_dir, config, tensors):
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(config))
    _write_tokenizer(model_dir)
    index = {}
    for i in range(2):
        shard = f"part-{i}.safetensors"
        data = {k: tensors[k] for k in sorted(tensors)[i::2]}
        save_file(data, model_dir / shard)
        index.update(dict.fromkeys(data, shard))
    (model_dir / INDEX).write_text(json.dumps({"weight_map": index}))


def _dense_checkpoint(model, name):
    model.mkdir()
    simple = name == "qwen3"
    text = dict(
        model_type="qwen3" if simple else "qwen3_5_text",
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=64,
    )
    if not simple:
        text.update(
            layer_types=["full_attention", "linear_attention"],
            mtp_num_hidden_layers=1,
        )
    config = text if simple else dict(model_type="qwen3_5", text_config=text)
    (model / "config.json").write_text(json.dumps(config))
    _write_tokenizer(model)

    prefix = "model" if simple else "model.language_model"
    full = ["self_attn." + p + "_proj" for p in ("q", "k", "v", "o")]
    linear = [
        "linear_attn." + p
        for p in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
    ]
    mlp = ["mlp." + p + "_proj" for p in ("gate", "up", "down")]
    matrices = {prefix + ".embed_tokens.weight", "lm_head.weight"}
    other = {prefix + ".norm.weight": torch.ones(64, dtype=torch.bfloat16)}
    for layer in range(2):
        parts = mlp + (full if simple or layer == 0 else linear)
        matrices.update(f"{prefix}.layers.{layer}.{part}.weight" for part in parts)
    if not simple:
        matrices.update(
            ("model.visual.blocks.0.attn.qkv.weight", "mtp.layers.0.mlp.up_proj.weight")
        )
        other[prefix + ".layers.1.linear_attn.norm.weight"] = torch.ones(64)
        other["model.visual.patch_embed.proj.weight"] = torch.ones(
            4, 3, 2, 2, 2, dtype=torch.bfloat16
        )
        other[prefix + ".layers.1.linear_attn.conv1d.weight"] = torch.ones(
            64, 1, 4, dtype=torch.bfloat16
        )
    generator = torch.Generator().manual_seed(24)
    tensors = {}
    for key in sorted(matrices):
        shape = (64, 64)
        if simple and key.endswith(("k_proj.weight", "v_proj.weight")):
            shape = (32, 64)
        elif simple and key.endswith(("gate_proj.weight", "up_proj.weight")):
            shape = (128, 64)
        elif simple and key.endswith("down_proj.weight"):
            shape = (64, 128)
        tensors[key] = torch.randn(*shape, dtype=torch.bfloat16, generator=generator)
    tensors.update(other)
    if simple:
        save_file(tensors, model / "model.safetensors")
    else:
        index = {}
        for j in range(2):
            shard = f"part-{j}.safetensors"
            group = {k: tensors[k] for k in sorted(tensors)[j::2]}
            save_file(group, model / shard)
            index.update(dict.fromkeys(group, shard))
        (model / INDEX).write_text(json.dumps({"weight_map": index}))
    return matrices, set(other)


@pytest.mark.parametrize("name", ["qwen3", "qwen3_5", "qwen3_6"])
@pytest.mark.parametrize("dtype", ["int", "mxfp8"])
def test_dense_deploy_end_to_end(tmp_path, monkeypatch, name, dtype):
    model, out = tmp_path / "model", tmp_path / "out"
    matrices, passthrough = _dense_checkpoint(model, name)
    plan = inspect_source_checkpoint(
        model, layout_adapter=ConfigSourceLayout.from_json(MATRIX_RULES)
    )
    assert not plan.diagnostics
    assert set(plan.weights) == matrices
    assert set(plan.passthrough_tensors) == passthrough
    for key, read in plan.weights.items():
        assert read.logical_name == read.weight.key == key
        assert read.module_role == "linear" and read.source_format.kind == "bf16"
        assert not read.weight.selection and not read.auxiliary

    stem = "qwen3_4b" if name == "qwen3" else name
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deploy",
            "--model",
            str(model),
            "--model_name",
            name,
            "--device",
            "cpu",
            "--deploy_platform",
            "ascend950",
            "--granularity",
            "tensor",
            "--source_config",
            str(MATRIX_RULES),
            "--quant_layers_config",
            str(QWEN_TARGETS / name / f"{stem}_w8a8_{dtype}.json"),
            "--output_dir",
            str(out),
        ],
    )
    wf = LlmDeployWorkflow(parser_gen("deploy"))
    result = wf.run()
    validation = json.loads(Path(result["validation_path"]).read_text())
    assert validation["status"] == "passed"
    assert validation["selected_modules"] == (6 if name == "qwen3" else 15)
    assert len(validation["artifacts"]["shards"]) == (1 if name == "qwen3" else 2)
    description = json.loads((out / "quant_model_description.json").read_text())
    expected = (
        {k for k in matrices if k.startswith("model.layers.") and ".mlp." in k}
        if name == "qwen3"
        else {k for k in matrices if k.startswith("model.language_model.layers.")}
    )
    assert {k for k in matrices if description[k] != "FLOAT"} == expected


def test_dense_rejects_non_bf16_matrix(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    save_file(
        {"model.layers.0.mlp.up_proj.weight": torch.ones(32, 32)},
        tmp_path / "model.safetensors",
    )
    with pytest.raises(ValueError, match="expected nonempty.*BF16"):
        inspect_source_checkpoint(
            tmp_path, layout_adapter=ConfigSourceLayout.from_json(MATRIX_RULES)
        )


# ---- Standard unpacked & packed BF16 MoE (HY-V3, GLM-5.2, HY-V4) ----------


def _run_moe_deploy(tmp_path, monkeypatch, name, target, rules):
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deploy",
            "--model",
            str(tmp_path / "model"),
            "--model_name",
            name,
            "--device",
            "cpu",
            "--deploy_platform",
            "ascend950",
            "--granularity",
            "tensor",
            "--source_config",
            str(rules),
            "--quant_layers_config",
            str(DEPLOY / target),
            "--output_dir",
            str(out),
        ],
    )
    wf = LlmDeployWorkflow(parser_gen("deploy"))
    result = wf.run()
    val = json.loads(Path(result["validation_path"]).read_text())
    assert val["status"] == "passed"
    assert len(val["artifacts"]["shards"]) == 2
    return val, json.loads((out / "quant_model_description.json").read_text())


def _unpacked_moe(name):
    hy = name == "hy_v3"
    cfg = dict(
        model_type="hy_v3" if hy else "glm_moe_dsa",
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
        num_experts_per_tok=2,
        num_nextn_predict_layers=1,
    )
    if hy:
        cfg.update(
            num_experts=2,
            num_shared_experts=1,
            mlp_layer_types=["dense", "sparse"],
            head_dim=16,
        )
    else:
        cfg.update(
            n_routed_experts=2,
            n_shared_experts=1,
            first_k_dense_replace=1,
            indexer_types=["full", "shared"],
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            index_head_dim=32,
            index_n_heads=2,
        )
    selected = set()
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        attention = (
            ["q_proj", "k_proj", "v_proj", "o_proj"]
            if hy
            else ["q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj"]
        )
        if not hy and layer == 0:
            attention.extend(["indexer.wq_b", "indexer.wk"])
        selected.update(prefix + "self_attn." + p + ".weight" for p in attention)
        groups = (
            ["mlp"]
            if layer == 0
            else [
                "mlp.shared_mlp" if hy else "mlp.shared_experts",
                "mlp.experts.0",
                "mlp.experts.1",
            ]
        )
        for group in groups:
            selected.update(
                prefix + group + "." + p + ".weight"
                for p in ("gate_proj", "up_proj", "down_proj")
            )
    keep = {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.1.mlp.gate.weight",
        f"model.layers.{80 if hy else 78}.mlp.experts.0.up_proj.weight",
    }
    if not hy:
        keep.update(
            [
                "model.layers.0.self_attn.kv_b_proj.weight",
                "model.layers.0.self_attn.indexer.weights_proj.weight",
            ]
        )
    gen = torch.Generator().manual_seed(24)
    tensors = {
        k: torch.randn(64, 64, dtype=torch.bfloat16, generator=gen)
        for k in sorted(selected | keep)
    }
    tensors["model.norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
    tensors["model.layers.1.mlp.expert_bias"] = torch.ones(2)
    return cfg, tensors, selected


@pytest.mark.parametrize(
    "name,dtype",
    [("hy_v3", "int"), ("hy_v3", "mxfp"), ("glm5_2", "int"), ("glm5_2", "mxfp8")],
)
def test_matrix_moe(tmp_path, monkeypatch, name, dtype):
    cfg, tensors, selected = _unpacked_moe(name)
    model = tmp_path / "model"
    _write_two_shard_checkpoint(model, cfg, tensors)
    plan = inspect_source_checkpoint(
        model, layout_adapter=ConfigSourceLayout.from_json(MATRIX_RULES)
    )
    assert not plan.diagnostics
    assert set(plan.weights) == {k for k, v in tensors.items() if v.ndim == 2}
    assert all(
        r.weight.key == k and not r.weight.selection and not r.auxiliary
        for k, r in plan.weights.items()
    )
    if name == "glm5_2" and dtype == "int":
        selected = {
            k
            for k in selected
            if not k.endswith(
                ("q_a_proj.weight", "kv_a_proj_with_mqa.weight", "indexer.wk.weight")
            )
        }
    family = "hy" if name == "hy_v3" else "glm"
    val, desc = _run_moe_deploy(
        tmp_path,
        monkeypatch,
        name,
        f"{family}/{name}/{name}_w8a8_{dtype}.json",
        MATRIX_RULES,
    )
    assert val["selected_modules"] == len(selected)
    assert {k for k in tensors if desc[k] != "FLOAT"} == selected
    assert {desc[k] for k in selected} == {
        "W8A8_DYNAMIC" if dtype == "int" else "W8A8_MXFP8"
    }


def test_hy3_reject_packed_rules(tmp_path):
    cfg, tensors, _ = _unpacked_moe("hy_v3")
    _write_two_shard_checkpoint(tmp_path / "model", cfg, tensors)
    with pytest.raises(ValueError, match="matched no tensors.*gate_up_proj"):
        inspect_source_checkpoint(
            tmp_path / "model",
            layout_adapter=ConfigSourceLayout.from_json(PACKED_RULES),
        )


def test_hy4_packed_experts(tmp_path, monkeypatch):
    config = dict(
        model_type="hy_v4",
        num_hidden_layers=2,
        mlp_layer_types=["dense", "sparse"],
        n_routed_experts=2,
        n_shared_experts=1,
        hidden_size=64,
        moe_intermediate_size=32,
        num_nextn_predict_layers=1,
    )
    tensors = {
        "model.layers.0.mlp.gate_proj.weight": torch.ones(64, 64, dtype=torch.bfloat16),
        "model.layers.1.mlp.shared_experts.up_proj.weight": torch.ones(
            32, 64, dtype=torch.bfloat16
        ),
        "model.layers.1.hc_attn_layer.hc_pre.hc_fn": torch.ones(2, 64),
    }
    for prefix in ("model.layers.1", "model.mtp_layers.0"):
        tensors[prefix + ".mlp.experts.gate_up_proj"] = torch.ones(
            2, 64, 64, dtype=torch.bfloat16
        )
        tensors[prefix + ".mlp.experts.down_proj"] = torch.ones(
            2, 64, 32, dtype=torch.bfloat16
        )
    _write_two_shard_checkpoint(tmp_path / "model", config, tensors)
    val, desc = _run_moe_deploy(
        tmp_path, monkeypatch, "hy_v4", "hy/hy_v4/hy_v4_w8a8_int.json", PACKED_RULES
    )
    assert val["selected_modules"] == 6
    for e in range(2):
        for proj in ("gate", "up", "down"):
            suffix = f".mlp.experts.{e}.{proj}_proj.weight"
            assert desc["model.layers.1" + suffix] == "W8A8_DYNAMIC"
            assert desc["model.mtp_layers.0" + suffix] == "FLOAT"
    assert desc["model.layers.1.mlp.shared_experts.up_proj.weight"] == "FLOAT"
    assert desc["model.layers.1.hc_attn_layer.hc_pre.hc_fn"] == "FLOAT"
