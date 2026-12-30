#!/usr/bin/env python3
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
"""Check mixed-source Inkling tensorwise quantization and BF16 dequantization."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.cli.llm.deploy import main
from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    adapt_payload,
    make_description_from_plan,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import get_quant_scheme
from amct_pytorch.common.models.llm.common.deployment.weight_dequantization import (
    ue8m0_codes,
)
from amct_pytorch.quantization.dtypes.int import QuantDequantInt
from amct_pytorch.quantization.dtypes.mxfp import QuantDequantMx


def _write_mini_inkling_source_config(path):
    nvfp4_stacked_aux = {
        "block_scale": {"key": "{key}_scale", "select": "same"},
        "amax": {"key": "{key}_amax", "select": "expert"},
        "outer_scale_denominator": {
            "key": "{key}_outer_scale_denominator",
            "select": "all",
        },
    }
    nvfp4_plain_aux = {
        "block_scale": "{key}_scale",
        "amax": "{key}_amax",
        "outer_scale_denominator": "{key}_outer_scale_denominator",
    }
    mxfp8_stacked_aux = {"block_scale": {"key": "{key}_scale", "select": "same"}}
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "supplemental_shards": ["mtp.safetensors"],
                "weights": [
                    {
                        "pattern": "model.llm.layers.0.mlp.experts.w13_weight",
                        "role": "routed_experts",
                        "format": "nvfp4",
                        "layout": {
                            "expert_axis": 0,
                            "split": {
                                "axis": 1,
                                "parts": ["gate", "up"],
                                "mode": "interleaved",
                            },
                        },
                        "name": "{parent}.{expert}.{part}_proj.weight",
                        "aux": nvfp4_stacked_aux,
                    },
                    {
                        "pattern": "model.llm.layers.0.mlp.experts.w2_weight",
                        "role": "routed_experts",
                        "format": "nvfp4",
                        "layout": {"expert_axis": 0},
                        "name": "{parent}.{expert}.down_proj.weight",
                        "aux": nvfp4_stacked_aux,
                    },
                    {
                        "pattern": "model.llm.layers.0.self_attn.q_proj.weight",
                        "role": "attention",
                        "format": "nvfp4",
                        "aux": nvfp4_plain_aux,
                    },
                    {
                        "pattern": "model.llm.layers.1.mlp.experts.w13_weight",
                        "role": "routed_experts",
                        "format": "mxfp8",
                        "layout": {
                            "expert_axis": 0,
                            "split": {
                                "axis": 1,
                                "parts": ["gate", "up"],
                                "mode": "interleaved",
                            },
                        },
                        "name": "{parent}.{expert}.{part}_proj.weight",
                        "aux": mxfp8_stacked_aux,
                    },
                    {
                        "pattern": "model.llm.layers.1.mlp.experts.w2_weight",
                        "role": "routed_experts",
                        "format": "mxfp8",
                        "layout": {"expert_axis": 0},
                        "name": "{parent}.{expert}.down_proj.weight",
                        "aux": mxfp8_stacked_aux,
                    },
                    {
                        "pattern": "model.llm.layers.1.self_attn.q_proj.weight",
                        "role": "attention",
                        "format": "mxfp8",
                        "aux": {"block_scale": "{key}_scale"},
                    },
                ],
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("device", "missing_scale", "bf16"),
    [
        pytest.param("cpu", False, False, marks=pytest.mark.cpu),
        pytest.param("cpu", False, True, marks=pytest.mark.cpu),
        pytest.param("cpu", True, False, marks=pytest.mark.cpu),
        pytest.param("npu:0", False, False, marks=pytest.mark.npu),
    ],
)
def test_mixed_checkpoint_export(tmp_path, monkeypatch, device, missing_scale, bf16):
    if device.startswith("npu") and not (
        hasattr(torch, "npu") and torch.npu.is_available() is True
    ):
        pytest.skip("Requires an Ascend NPU")
    source = tmp_path / "src"
    output = tmp_path / "out"
    source.mkdir()
    output.mkdir()
    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "num_hidden_layers": 2,
            "n_routed_experts": 2,
            "hidden_size": 32,
            "intermediate_size": 32,
        },
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }
    (source / "config.json").write_text(json.dumps(config))
    weights = {"router.bias": torch.tensor([1.25], dtype=torch.float32)}
    expected = dict(weights)
    scales = {}
    for layer, fmt in enumerate(("nvfp4", "mxfp8")):
        for proj, rows in (("w13", 64), ("w2", 32)):
            name = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
            if fmt == "nvfp4":
                weights[name] = torch.full((2, rows, 16), 0xB2, dtype=torch.uint8)
                scales[name + "_amax"] = torch.tensor([2.0, 4.0])
                scales[name + "_outer_scale_denominator"] = torch.tensor([2.0])
                row_scales = (
                    torch.arange(rows).remainder(4).add(1).float().view(1, rows, 1)
                )
                scales[name + "_scale"] = (
                    row_scales.expand(2, rows, 2).to(torch.float8_e4m3fn).contiguous()
                )
                values = torch.tensor([1.0, -1.5] * 16) * row_scales
                expected[name] = (
                    values * torch.tensor([1.0, 2.0]).view(2, 1, 1)
                ).bfloat16()
            else:
                weights[name] = torch.ones(2, rows, 32).to(torch.float8_e4m3fn)
                scales[name + "_scale"] = torch.full(
                    (2, rows, 1), 128, dtype=torch.uint8
                )
                expected[name] = torch.full((2, rows, 32), 2.0, dtype=torch.bfloat16)
        dense = f"model.llm.layers.{layer}.self_attn.q_proj.weight"
        packed = f"model.llm.layers.{layer}.mlp.experts.w2_weight"
        weights[dense] = weights[packed][1].clone()
        scales[dense + "_scale"] = scales[packed + "_scale"][1].clone()
        if fmt == "nvfp4":
            scales[dense + "_amax"] = scales[packed + "_amax"][1:2].clone()
            scales[dense + "_outer_scale_denominator"] = scales[
                packed + "_outer_scale_denominator"
            ].clone()
        expected[dense] = expected[packed][1].clone()
    (source / "hf_quant_config.json").write_text(
        json.dumps({"quant_method": "inkling2"})
    )
    if missing_scale:
        missing_key = next(key for key in scales if key.endswith("_scale"))
        del scales[missing_key]
    source_tensors = {**weights, **scales}
    source_shard = "model-00001-of-00001.safetensors"
    source_parts = {source_shard: source_tensors}
    if bf16:
        source_parts = {
            "model-00001-of-00003.safetensors": {
                k: v for k, v in weights.items() if ".layers.1." not in k
            },
            "model-00002-of-00003.safetensors": {
                k: v for k, v in weights.items() if ".layers.1." in k
            },
            "model-00003-of-00003.safetensors": scales,
        }
        source_parts["model-00002-of-00003.safetensors"]["embed.weight"] = torch.ones(
            2, dtype=torch.bfloat16
        )
        expected["embed.weight"] = torch.ones(2, dtype=torch.bfloat16)
    mapping = {}
    for filename, part in source_parts.items():
        save_file(part, str(source / filename))
        mapping.update(dict.fromkeys(part, filename))
    index_name = "model.safetensors.index.json"
    (source / index_name).write_text(
        json.dumps({"weight_map": mapping, "metadata": {"tag": "test"}})
    )
    save_file({"mtp": torch.ones(1)}, str(source / "mtp.safetensors"))
    src_cfg = _write_mini_inkling_source_config(tmp_path / "source_config.json")
    rules = tmp_path / "rules.json"
    target_dtype, bits = ("mxfp", 4) if device == "npu:0" else ("int", 8)
    rules.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "*.experts.0.gate_proj",
                        "quant_dtype": target_dtype,
                        "w_bits": bits,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    if bf16:
        rules.write_text(json.dumps({"mode": "dequantize", "output_dtype": "bf16"}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deploy",
            "--granularity",
            "tensor",
            "--model_name",
            "inkling2_mini",
            "--source_config",
            str(src_cfg),
            "--quant_layers_config",
            str(rules),
            "--model",
            str(source),
            "--device",
            device,
            "--deploy_platform",
            "ascend950",
            "--output_dir",
            str(output),
        ],
    )
    if missing_scale:
        with pytest.raises(ValueError, match=missing_key):
            main()
        return
    main()
    index = json.loads((output / index_name).read_text())
    actual = {}
    for shard in set(index["weight_map"].values()):
        tensors = load_file(str(output / shard))
        assert set(tensors) == {
            key for key, filename in index["weight_map"].items() if filename == shard
        }
        actual.update(tensors)
    assert index["metadata"] == {
        "tag": "test",
        "total_size": sum(t.nbytes for t in actual.values()),
    }
    assert set(index["weight_map"].values()) == {mapping[k] for k in expected}
    assert not (output / "hf_quant_config.json").exists()
    assert (source / "hf_quant_config.json").is_file()
    assert (output / "quant_model_description.json").is_file() == (not bf16)
    for original, weight in expected.items():
        if original.endswith(".self_attn.q_proj.weight"):
            torch.testing.assert_close(actual[original], weight, atol=0, rtol=0)
            continue
        if original in {"router.bias", "embed.weight"}:
            torch.testing.assert_close(actual[original], weight)
            continue
        prefix, projection = original.rsplit(".", 1)
        for expert, matrix in enumerate(weight):
            projections = (
                {"down_proj": matrix}
                if projection == "w2_weight"
                else {"gate_proj": matrix[::2], "up_proj": matrix[1::2]}
            )
            for part, expected_matrix in projections.items():
                key = f"{prefix}.{expert}.{part}.weight"
                if not bf16 and expert == 0 and part == "gate_proj":
                    module_prefix = f"{prefix}.{expert}.{part}"
                    if bits == 4:
                        ref = QuantDequantMx(bits=4).export_deploy(expected_matrix)
                        expected_q = {
                            key: ref["qweight"].view(torch.uint8),
                            module_prefix + ".weight_scale": ue8m0_codes(
                                ref["weight_scale"]
                            ),
                        }
                    else:
                        ref = QuantDequantInt(bits=8).export_deploy(expected_matrix)
                        expected_q = adapt_payload(
                            key,
                            {
                                key: ref["qweight"],
                                module_prefix + ".weight_scale": ref["weight_scale"],
                            },
                            quant_dtype="int",
                            weight_bits=8,
                            activation_bits=8,
                        )
                    for q_key, q_tensor in expected_q.items():
                        assert actual[q_key].dtype == q_tensor.dtype
                        torch.testing.assert_close(
                            actual[q_key], q_tensor, atol=0, rtol=0
                        )
                else:
                    torch.testing.assert_close(
                        actual[key], expected_matrix, atol=0, rtol=0
                    )
    assert (
        json.loads((output / "deployment_validation.json").read_text())["status"]
        == "passed"
    )
    assert not (output / "mtp.safetensors").exists()
    assert "quantization_config" not in json.loads((output / "config.json").read_text())


@pytest.mark.cpu
@pytest.mark.parametrize("reverse_order", [False, True])
def test_inkling_mixed_description(reverse_order):
    schemes = [
        ("four", get_quant_scheme(QuantSpec("mxfp", 4, 8))),
        ("eight", get_quant_scheme(QuantSpec("mxfp", 8, 8))),
    ]
    module_schemes = dict(reversed(schemes) if reverse_order else schemes)
    plan = SimpleNamespace(
        module_schemes=module_schemes,
        selected_modules=frozenset(module_schemes),
    )
    expected = {
        "four.weight": "W4A8_MXFP",
        "four.weight_scale": "W4A8_MXFP",
        "eight.weight": "W8A8_MXFP8",
        "eight.weight_scale": "W8A8_MXFP8",
        "model.norm.weight": "FLOAT",
    }
    names = set(expected)
    assert make_description_from_plan(names, plan) == {
        "group_size": 32,
        **expected,
    }
    with pytest.raises(ValueError, match=r"four\.weight_scale"):
        make_description_from_plan(names - {"four.weight_scale"}, plan)


@pytest.mark.cpu
def test_only_tensor_deploy_accepts_inkling():
    from amct_pytorch.common.models.llm.inkling.inkling2_mini import Inkling2Mini

    with pytest.raises(ValueError, match="only deploy --granularity tensor"):
        Inkling2Mini(SimpleNamespace(granularity="block"))


@pytest.mark.cpu
def test_bf16_requires_adapter_support(tmp_path, monkeypatch):
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({"mode": "dequantize", "output_dtype": "bf16"}))
    src_cfg = tmp_path / "source_config.json"
    src_cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "weights": [
                    {"pattern": "*.weight", "role": "linear", "format": "bf16"}
                ],
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deploy",
            "--granularity",
            "tensor",
            "--model_name",
            "qwen3",
            "--device",
            "cpu",
            "--source_config",
            str(src_cfg),
            "--quant_layers_config",
            str(rules),
            "--model",
            str(tmp_path / "source"),
            "--output_dir",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="does not support.*BF16"):
        main()
    assert not (tmp_path / "out").exists()


def test_inkling_rejects_ignored_hifp_before_loading_source(tmp_path):
    from amct_pytorch.common.models.llm.inkling.inkling2_mini import Inkling2Mini

    selection = DeploySelection(
        (
            QuantLayerRule("a", QuantSpec("int", 8, 8)),
            QuantLayerRule("b", QuantSpec("hifp", 8, 8)),
        ),
        ignore_layers=("b",),
    )
    with pytest.raises(ValueError, match="Inkling2.*INT and MXFP.*hifp"):
        Inkling2Mini(
            SimpleNamespace(
                granularity="tensor", model=tmp_path, deploy_selection=selection
            )
        )
