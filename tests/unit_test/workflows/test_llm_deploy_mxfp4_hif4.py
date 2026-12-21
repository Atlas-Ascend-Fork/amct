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
"""Coverage for MXFP4 decode / HiF4 pack branches in LlmDeployWorkflow."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    build_tensor_deploy_plan,
)
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

CONFIG_JSON = "config.json"
MODEL_SAFETENSORS = "model.safetensors"
SHARD_B = "b.safetensors"


def _wf(model_path, output_dir, quant_dtype="int", **arg_extra):
    workflow = LlmDeployWorkflow.__new__(LlmDeployWorkflow)
    args = SimpleNamespace(
        granularity="tensor",
        model_name="qwen3",
        model=str(model_path),
        quant_dtype=quant_dtype,
        output_dir=str(output_dir),
        allow_quantized_source=False,
        keep_mxfp_scales=False,
        hif4_scale_format="e6m2",
        block_size_col=128,
        scale_dtype="fp32",
        **arg_extra,
    )
    workflow.args = args
    workflow.granularity = "tensor"
    workflow.model_name = args.model_name
    workflow.model_path = args.model
    workflow.quant_dtype = quant_dtype
    workflow.output_dir = args.output_dir
    workflow.is_mx = quant_dtype.startswith("mx")
    workflow.is_int = quant_dtype.startswith("int")
    workflow.is_hif = quant_dtype.startswith("hif")
    workflow.pipeline = SimpleNamespace(
        get_scale_name=lambda key: ("_scale_inv", "missing_scale_inv")
    )
    workflow._output_tensor_bytes = 0
    return workflow


def test_allow_quantized_source_skips_unquantized_check(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / CONFIG_JSON).write_text(
        '{"quantization_config": {"quant_method": "fp8"}}', encoding="utf-8"
    )
    wf = _wf(src, tmp_path / "out")
    wf.args.allow_quantized_source = True
    wf._validate_deploy_source()  # must not raise


def test_allow_quantized_source_still_rejects_rotated_source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / CONFIG_JSON).write_text('{"is_rot_used": true}', encoding="utf-8")
    wf = _wf(src, tmp_path / "out")
    wf.args.allow_quantized_source = True
    with pytest.raises(ValueError, match="unrotated"):
        wf._validate_deploy_source()


def test_refresh_config_writes_hif4_scale_for_tensor_plan(tmp_path):
    register_dtype()
    out = tmp_path / "out"
    out.mkdir()
    (out / CONFIG_JSON).write_text("{}", encoding="utf-8")
    wf = _wf(tmp_path, out, quant_dtype="hifp")
    wf.pipeline = SimpleNamespace(cache_scheme=lambda: None)
    plan = build_tensor_deploy_plan(
        {"m.weight": MODEL_SAFETENSORS},
        DeploySelection((QuantLayerRule("m", QuantSpec("hifp", 4, 4)),), ()),
    )
    wf.args.hif4_scale_format = "e6m0"
    wf._refresh_config([], tensor_plan=plan)
    cfg = json.loads((out / CONFIG_JSON).read_text(encoding="utf-8"))
    assert cfg["quantization_config"]["hif4_scale_format"] == "e6m0"
    assert cfg["quantization_config"]["model_quant_type"] == "W4A4_HIFP4"
    assert cfg["quantization_config"].get("format") != "int-quantized"
    assert cfg["quantization_config"].get("quant_method") != "compressed-tensors"


def test_refresh_config_writes_hif4_scale_for_blockwise_hif(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / CONFIG_JSON).write_text("{}", encoding="utf-8")
    wf = _wf(tmp_path, out, quant_dtype="hifp")
    wf.is_hif = True
    wf.pipeline = SimpleNamespace(cache_scheme=lambda: None, bits_scheme=lambda: None)
    wf.args.hif4_scale_format = "e6m2"
    wf._refresh_config([])
    cfg = json.loads((out / CONFIG_JSON).read_text(encoding="utf-8"))
    assert cfg["quantization_config"]["hif4_scale_format"] == "e6m2"


def test_hifp_w4a4_all_linear_json_avoids_linear_attn_non_proj():
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        load_deploy_selection,
        match_deploy_modules,
    )

    selection = load_deploy_selection(
        "amct_pytorch/configs/deploy/common/hifp_w4a4_all_linear.json"
    )
    names = {
        "model.language_model.layers.1.linear_attn.in_proj_qkv",
        "model.language_model.layers.1.linear_attn.out_proj",
        "model.language_model.layers.1.linear_attn.conv1d",
        "model.language_model.layers.1.linear_attn.norm",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.self_attn.q_proj",
    }
    selected, _ = match_deploy_modules(names, selection)
    assert "model.language_model.layers.1.linear_attn.in_proj_qkv" in selected
    assert "model.language_model.layers.1.linear_attn.out_proj" in selected
    assert "model.language_model.layers.1.linear_attn.conv1d" not in selected
    assert "model.language_model.layers.1.linear_attn.norm" not in selected
    assert "model.language_model.layers.0.mlp.gate_proj" in selected


def test_looks_like_and_maybe_decode_mxfp4_branches():
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    bf16 = torch.randn(rows, k, dtype=torch.bfloat16)

    assert LlmDeployWorkflow._looks_like_mxfp4_e8m0_scale(bf16, e8)
    float8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if float8_e8m0 is not None:
        e8_f8 = e8.view(float8_e8m0)
        assert LlmDeployWorkflow._looks_like_mxfp4_e8m0_scale(bf16, e8_f8)
    assert not LlmDeployWorkflow._looks_like_mxfp4_e8m0_scale(bf16, None)
    assert not LlmDeployWorkflow._looks_like_mxfp4_e8m0_scale(
        bf16, torch.ones(rows, 2, dtype=torch.float32)
    )
    assert not LlmDeployWorkflow._looks_like_mxfp4_e8m0_scale(
        bf16, torch.full((rows + 1, k // 32), 127, dtype=torch.uint8)
    )

    out, attached = LlmDeployWorkflow._maybe_decode_mxfp4_weight(packed, e8)
    assert out.dtype == torch.bfloat16 and attached is e8

    same, attached = LlmDeployWorkflow._maybe_decode_mxfp4_weight(bf16, e8)
    assert same is bf16 and attached is e8

    same, attached = LlmDeployWorkflow._maybe_decode_mxfp4_weight(
        bf16, torch.ones(rows, 2, dtype=torch.float32)
    )
    assert attached is None

    same, attached = LlmDeployWorkflow._maybe_decode_mxfp4_weight(packed, None)
    assert attached is None

    bad_scale = torch.full((rows, 3), 127, dtype=torch.uint8)
    same, attached = LlmDeployWorkflow._maybe_decode_mxfp4_weight(packed, bad_scale)
    assert attached is None and same is packed

    other = torch.zeros(rows, k, dtype=torch.float64)
    same, attached = LlmDeployWorkflow._maybe_decode_mxfp4_weight(other, e8)
    assert attached is None


def test_lookup_scale_tensor_loads_remote_shard(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    scale = torch.full((2, 2), 127, dtype=torch.uint8)
    save_file({"m.weight_scale": scale}, str(src / SHARD_B))
    wf = _wf(src, tmp_path / "out")
    loaded = {}
    got = wf._lookup_scale_tensor(
        "m.weight_scale",
        {"m.weight_scale": SHARD_B},
        src,
        loaded,
        {},
    )
    assert torch.equal(got, scale)
    assert SHARD_B in loaded
    assert wf._lookup_scale_tensor("missing", {}, src, loaded, {}) is None
    assert wf._lookup_scale_tensor("local", {}, src, loaded, {"local": scale}) is scale


def test_convert_shard_decodes_mxfp4_dense_and_keeps_scales(tmp_path):
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    save_file(
        {"layer.weight": packed, "layer.weight_scale": e8},
        str(src / MODEL_SAFETENSORS),
    )
    wf = _wf(src, dst)
    wf.args.keep_mxfp_scales = True
    weight_map = {
        "layer.weight": MODEL_SAFETENSORS,
        "layer.weight_scale": MODEL_SAFETENSORS,
    }
    exported = wf._convert_tensorwise_shard(MODEL_SAFETENSORS, src, weight_map, {}, {})
    result = load_file(str(dst / MODEL_SAFETENSORS))
    assert set(exported) == set(result)
    assert result["layer.weight"].dtype == torch.bfloat16
    assert torch.equal(result["layer.weight_scale"], e8)


def test_convert_shard_decodes_mxfp4_without_keeping_scales(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    save_file(
        {"layer.weight": packed, "layer.weight_scale": e8},
        str(src / MODEL_SAFETENSORS),
    )
    wf = _wf(src, dst)
    wf.args.keep_mxfp_scales = False
    result_keys = set(
        wf._convert_tensorwise_shard(
            MODEL_SAFETENSORS,
            src,
            {
                "layer.weight": MODEL_SAFETENSORS,
                "layer.weight_scale": MODEL_SAFETENSORS,
            },
            {},
            {},
        )
    )
    result = load_file(str(dst / MODEL_SAFETENSORS))
    assert result_keys == set(result)
    assert "layer.weight_scale" not in result
    assert result["layer.weight"].dtype == torch.bfloat16


def test_convert_shard_weight_packed_to_bf16_and_hif4(tmp_path):
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    save_file(
        {
            "layer.weight_packed": packed,
            "layer.weight_scale": e8,
            "layer.weight_shape": torch.tensor([rows, k], dtype=torch.int64),
        },
        str(src / MODEL_SAFETENSORS),
    )
    weight_map = {
        "layer.weight_packed": MODEL_SAFETENSORS,
        "layer.weight_scale": MODEL_SAFETENSORS,
        "layer.weight_shape": MODEL_SAFETENSORS,
    }

    # Dequant-only + keep scales.
    wf = _wf(src, dst)
    wf.args.keep_mxfp_scales = True
    wf._convert_tensorwise_shard(MODEL_SAFETENSORS, src, weight_map, {}, {})
    dequant = load_file(str(dst / MODEL_SAFETENSORS))
    assert dequant["layer.weight"].dtype == torch.bfloat16
    assert "layer.weight_packed" not in dequant
    assert torch.equal(dequant["layer.weight_scale"], e8)

    # Direct pack to HiF4-E6M0.
    dst2 = tmp_path / "dst2"
    dst2.mkdir()
    wf2 = _wf(src, dst2, quant_dtype="hifp")
    wf2.args.hif4_scale_format = "e6m0"
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        QuantSpec as QS,
    )

    wf2._convert_tensorwise_shard(
        MODEL_SAFETENSORS, src, weight_map, {"layer": QS("hifp", 4, 4)}, {}
    )
    hif = load_file(str(dst2 / MODEL_SAFETENSORS))
    assert hif["layer.weight"].dtype == torch.uint8
    assert hif["layer.scale"].shape[-1] == 4
    assert "layer.weight_scale" not in hif


def test_convert_shard_hif4_keeps_payload_when_source_scale_name_collides(tmp_path):
    """Source DeepSeek-style .scale must not be deleted after HiF4 payload write."""
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    save_file(
        {"layer.weight": packed, "layer.scale": e8},
        str(src / MODEL_SAFETENSORS),
    )
    wf = _wf(src, dst, quant_dtype="hifp")
    wf.args.hif4_scale_format = "e6m0"
    wf._discard_source_keys = set()
    wf._convert_tensorwise_shard(
        MODEL_SAFETENSORS,
        src,
        {
            "layer.weight": MODEL_SAFETENSORS,
            "layer.scale": MODEL_SAFETENSORS,
        },
        {"layer": QuantSpec("hifp", 4, 4)},
        {},
    )
    result = load_file(str(dst / MODEL_SAFETENSORS))
    assert set(result) == {"layer.weight", "layer.scale"}
    assert result["layer.weight"].dtype == torch.uint8
    assert result["layer.scale"].shape == (rows, 1, 4)
    # Same-name source is registered for cross-shard cleanup, but the payload
    # shard must keep the newly written HiF4 .scale.
    assert "layer.scale" in wf._discard_source_keys
    wf._payload_key_files = {
        "layer.weight": MODEL_SAFETENSORS,
        "layer.scale": MODEL_SAFETENSORS,
    }
    kept = wf._drop_discarded_source_keys(
        {"layer.weight": MODEL_SAFETENSORS, "layer.scale": MODEL_SAFETENSORS}
    )
    assert kept["layer.scale"] == MODEL_SAFETENSORS
    assert set(load_file(str(dst / MODEL_SAFETENSORS))) == {
        "layer.weight",
        "layer.scale",
    }


def test_run_tensorwise_drops_cross_shard_mxfp_scales(tmp_path, monkeypatch):
    """weight_packed in shard A + weight_scale in shard B must drop B's E8M0."""
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text('{"model_type": "x"}', encoding="utf-8")
    (dst / CONFIG_JSON).write_text('{"model_type": "x"}', encoding="utf-8")
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    save_file(
        {
            "layer.weight_packed": packed,
            "layer.weight_shape": torch.tensor([rows, k], dtype=torch.int64),
        },
        str(src / MODEL_SAFETENSORS),
    )
    save_file({"layer.weight_scale": e8}, str(src / SHARD_B))
    index = {
        "weight_map": {
            "layer.weight_packed": MODEL_SAFETENSORS,
            "layer.weight_shape": MODEL_SAFETENSORS,
            "layer.weight_scale": SHARD_B,
        }
    }
    wf = _wf(src, dst)
    wf.args.allow_quantized_source = True
    wf.args.keep_mxfp_scales = False
    wf.deploy_plan = build_tensor_deploy_plan(
        index["weight_map"], DeploySelection((), ())
    )
    monkeypatch.setattr(wf, "_load_weight_index", lambda: index)
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm", lambda it, desc="": it
    )
    wf._run_tensorwise()
    out_a = load_file(str(dst / MODEL_SAFETENSORS))
    assert out_a["layer.weight"].dtype == torch.bfloat16
    assert "layer.weight_scale" not in out_a
    assert not (dst / SHARD_B).exists() or "layer.weight_scale" not in load_file(
        str(dst / SHARD_B)
    )
    # Empty shard B may still exist with no tensors or be rewritten empty —
    # key must be absent from the refreshed index either way.
    index_out = json.loads(
        (dst / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert "layer.weight_scale" not in index_out["weight_map"]
    assert "layer.weight" in index_out["weight_map"]


@pytest.mark.parametrize(
    "layout,quant_dtype,bits,keep_scales,scale_first",
    [
        ("packed", "int", (8, 8), False, False),
        ("packed", "mxfp", (4, 8), False, False),
        ("packed", "mxfp", (4, 4), False, False),
        ("dense", "int", (8, 8), False, False),
        ("dense", None, None, True, False),
        ("dense", None, None, False, False),
        # Source scale shard sorted before payload shard: weight_map ends on
        # the payload file, so cleanup must still find the leftover via orig_map.
        ("packed", "int", (8, 8), False, True),
    ],
)
def test_run_tensorwise_drops_cross_shard_same_name_weight_scale(
    tmp_path, monkeypatch, layout, quant_dtype, bits, keep_scales, scale_first
):
    """Source .weight_scale in another shard must not survive when payload reuses the name."""
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text('{"model_type": "x"}', encoding="utf-8")
    (dst / CONFIG_JSON).write_text('{"model_type": "x"}', encoding="utf-8")
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    weight_shard = SHARD_B if scale_first else MODEL_SAFETENSORS
    scale_shard = MODEL_SAFETENSORS if scale_first else SHARD_B
    if layout == "packed":
        save_file(
            {
                "layer.weight_packed": packed,
                "layer.weight_shape": torch.tensor([rows, k], dtype=torch.int64),
            },
            str(src / weight_shard),
        )
        weight_map = {
            "layer.weight_packed": weight_shard,
            "layer.weight_shape": weight_shard,
            "layer.weight_scale": scale_shard,
        }
    else:
        save_file({"layer.weight": packed}, str(src / weight_shard))
        weight_map = {
            "layer.weight": weight_shard,
            "layer.weight_scale": scale_shard,
        }
    save_file({"layer.weight_scale": e8}, str(src / scale_shard))
    index = {"weight_map": weight_map}
    wf = _wf(src, dst, quant_dtype=quant_dtype or "int")
    wf.args.allow_quantized_source = True
    wf.args.keep_mxfp_scales = keep_scales
    if quant_dtype is None:
        selection = DeploySelection((), ())
    else:
        selection = DeploySelection(
            (QuantLayerRule("layer", QuantSpec(quant_dtype, bits[0], bits[1])),),
            (),
        )
    wf.deploy_plan = build_tensor_deploy_plan(weight_map, selection)
    monkeypatch.setattr(wf, "_load_weight_index", lambda: index)
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm", lambda it, desc="": it
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.validate_artifacts",
        lambda output_dir, plan: {"status": "passed"},
    )
    wf._run_tensorwise()
    index_out = json.loads(
        (dst / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    scale_files = [
        name
        for name, file_name in index_out["weight_map"].items()
        if name == "layer.weight_scale"
    ]
    if keep_scales:
        assert scale_files == ["layer.weight_scale"]
        assert index_out["weight_map"]["layer.weight_scale"] == weight_shard
        out_w = load_file(str(dst / weight_shard))
        assert "layer.weight_scale" in out_w
        if (dst / scale_shard).exists() and scale_shard != weight_shard:
            assert "layer.weight_scale" not in load_file(str(dst / scale_shard))
    else:
        if quant_dtype in ("int", "mxfp"):
            assert scale_files == ["layer.weight_scale"]
            assert index_out["weight_map"]["layer.weight_scale"] == weight_shard
            out_w = load_file(str(dst / weight_shard))
            assert "layer.weight_scale" in out_w
            if (dst / scale_shard).exists() and scale_shard != weight_shard:
                assert "layer.weight_scale" not in load_file(str(dst / scale_shard))
        else:
            assert "layer.weight_scale" not in index_out["weight_map"]


def test_convert_shard_weight_packed_missing_scale_raises(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    packed = torch.randint(0, 256, (2, 32), dtype=torch.uint8)
    save_file({"layer.weight_packed": packed}, str(src / MODEL_SAFETENSORS))
    wf = _wf(src, dst)
    with pytest.raises(KeyError, match="weight_scale"):
        wf._convert_tensorwise_shard(
            MODEL_SAFETENSORS,
            src,
            {"layer.weight_packed": MODEL_SAFETENSORS},
            {},
            {},
        )


def test_convert_shard_skips_packed_when_dense_weight_exists(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    dense = torch.ones(2, 64, dtype=torch.bfloat16)
    packed = torch.randint(0, 256, (2, 32), dtype=torch.uint8)
    e8 = torch.full((2, 2), 127, dtype=torch.uint8)
    save_file(
        {
            "layer.weight": dense,
            "layer.weight_packed": packed,
            "layer.weight_scale": e8,
            "layer.weight_shape": torch.tensor([2, 64]),
        },
        str(src / MODEL_SAFETENSORS),
    )
    wf = _wf(src, dst)
    wf._convert_tensorwise_shard(
        MODEL_SAFETENSORS,
        src,
        {
            "layer.weight": MODEL_SAFETENSORS,
            "layer.weight_packed": MODEL_SAFETENSORS,
            "layer.weight_scale": MODEL_SAFETENSORS,
            "layer.weight_shape": MODEL_SAFETENSORS,
        },
        {},
        {},
    )
    result = load_file(str(dst / MODEL_SAFETENSORS))
    assert torch.equal(result["layer.weight"], dense)
    assert "layer.weight_packed" not in result


def test_export_tensor_payload_hif4_e6m2_and_e6m0(tmp_path):
    register_dtype()
    wf = _wf(tmp_path, tmp_path, quant_dtype="hifp")
    w = torch.randn(2, 64, dtype=torch.bfloat16)
    wf.args.hif4_scale_format = "e6m2"
    payload = wf._export_tensor_payload("layer.weight", w, QuantSpec("hifp", 4, 4))
    assert payload["layer.weight"].dtype == torch.uint8
    assert payload["layer.scale"].shape == (2, 1, 4)

    e8 = torch.full((2, 2), 127, dtype=torch.uint8)
    wf.args.hif4_scale_format = "e6m0"
    payload0 = wf._export_tensor_payload(
        "layer.weight", w, QuantSpec("hifp", 4, 4), e8m0_scale=e8
    )
    assert payload0["layer.scale"].shape == (2, 1, 4)

    with pytest.raises(ValueError, match="divisible by 64"):
        wf._export_tensor_payload(
            "layer.weight",
            torch.randn(2, 32, dtype=torch.bfloat16),
            QuantSpec("hifp", 4, 4),
        )


def test_run_tensorwise_writes_hif4_scale_without_adapter_refresh(
    tmp_path, monkeypatch
):
    """Qwen-like adapters lack refresh_config; HiF4 must still record e6m0/e6m2."""
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    # Copied source config has no AMCT quantization_config (materialized BF16).
    (src / CONFIG_JSON).write_text('{"model_type": "qwen"}', encoding="utf-8")
    (dst / CONFIG_JSON).write_text('{"model_type": "qwen"}', encoding="utf-8")
    rows, k = 2, 64
    bf16 = torch.randn(rows, k, dtype=torch.bfloat16)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    save_file(
        {"layer.weight": bf16, "layer.weight_scale": e8},
        str(src / MODEL_SAFETENSORS),
    )
    index = {
        "weight_map": {
            "layer.weight": MODEL_SAFETENSORS,
            "layer.weight_scale": MODEL_SAFETENSORS,
        }
    }
    wf = _wf(src, dst, quant_dtype="hifp")
    wf.args.hif4_scale_format = "e6m0"
    # No pipeline.refresh_config — the bug path for Qwen tensorwise HiF4.
    wf.pipeline = SimpleNamespace(
        get_scale_name=lambda key: ("_scale_inv", "missing_scale_inv"),
        cache_scheme=lambda: None,
    )
    wf.deploy_plan = build_tensor_deploy_plan(
        index["weight_map"],
        DeploySelection((QuantLayerRule("layer", QuantSpec("hifp", 4, 4)),), ()),
    )
    monkeypatch.setattr(wf, "_load_weight_index", lambda: index)
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm", lambda it, desc="": it
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.validate_artifacts",
        lambda output_dir, plan: {"status": "passed"},
    )
    wf._run_tensorwise()
    cfg = json.loads((dst / CONFIG_JSON).read_text(encoding="utf-8"))
    assert "quantization_config" in cfg
    assert cfg["quantization_config"]["hif4_scale_format"] == "e6m0"


def test_run_tensorwise_dequant_only_strips_quant_config(tmp_path, monkeypatch):
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text(
        '{"model_type": "x", "quantization_config": {"quant_method": "fp8"}}',
        encoding="utf-8",
    )
    (dst / CONFIG_JSON).write_text(
        (src / CONFIG_JSON).read_text(encoding="utf-8"), encoding="utf-8"
    )
    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    save_file(
        {"layer.weight": packed, "layer.weight_scale": e8},
        str(src / MODEL_SAFETENSORS),
    )
    index = {
        "weight_map": {
            "layer.weight": MODEL_SAFETENSORS,
            "layer.weight_scale": MODEL_SAFETENSORS,
        }
    }
    wf = _wf(src, dst)
    wf.args.allow_quantized_source = True
    wf.args.keep_mxfp_scales = True
    wf.deploy_plan = build_tensor_deploy_plan(
        index["weight_map"], DeploySelection((), ())
    )
    monkeypatch.setattr(wf, "_load_weight_index", lambda: index)
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm", lambda it, desc="": it
    )
    result = wf._run_tensorwise()
    cfg = json.loads((dst / CONFIG_JSON).read_text(encoding="utf-8"))
    assert "quantization_config" not in cfg
    description = json.loads(
        Path(result["description_path"]).read_text(encoding="utf-8")
    )
    assert description["model_quant_type"] == "FLOAT"
    assert description["metadata"]["amct_chain"] == "dequant_to_bf16"
    validation = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert validation["note"] == "dequant_only_skipped_scheme_validation"
    out = load_file(str(dst / MODEL_SAFETENSORS))
    assert out["layer.weight"].dtype == torch.bfloat16
    assert "layer.weight_scale" in out


def test_run_tensorwise_validation_failure_raises(tmp_path, monkeypatch):
    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text("{}", encoding="utf-8")
    (dst / CONFIG_JSON).write_text("{}", encoding="utf-8")
    name = "layer"
    save_file(
        {name + ".weight": torch.ones(2, 3, dtype=torch.bfloat16)},
        str(src / MODEL_SAFETENSORS),
    )
    index = {"weight_map": {name + ".weight": MODEL_SAFETENSORS}}
    wf = _wf(src, dst, quant_dtype="int")
    wf.deploy_plan = build_tensor_deploy_plan(
        index["weight_map"],
        DeploySelection((QuantLayerRule(name, QuantSpec("int", 8, 8)),), ()),
    )
    monkeypatch.setattr(wf, "_load_weight_index", lambda: index)
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm", lambda it, desc="": it
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.validate_artifacts",
        lambda output_dir, plan: {"status": "failed", "errors": ["boom"]},
    )
    with pytest.raises(ValueError, match="Deployment artifact validation failed"):
        wf._run_tensorwise()
