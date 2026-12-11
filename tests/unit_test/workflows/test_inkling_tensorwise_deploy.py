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
"""Check mixed-source tensorwise quantization and reload the output shards."""

import json
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.cli.llm.deploy import main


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
    groups = []
    weights = {"router.bias": torch.tensor([1.25], dtype=torch.float32)}
    expected = dict(weights)
    scales = {}
    for layer, fmt in enumerate(("nvfp4", "mxfp8")):
        names = []
        for proj, rows in (("w13", 64), ("w2", 32)):
            name = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
            names.append(name)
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
        # Use one matrix with the same encoding as w2, but with no expert axis.
        dense = f"model.llm.layers.{layer}.self_attn.q_proj.weight"
        packed = f"model.llm.layers.{layer}.mlp.experts.w2_weight"
        names.append(dense)
        weights[dense] = weights[packed][1].clone()
        scales[dense + "_scale"] = scales[packed + "_scale"][1].clone()
        if fmt == "nvfp4":
            scales[dense + "_amax"] = scales[packed + "_amax"][1:2].clone()
            scales[dense + "_outer_scale_denominator"] = scales[
                packed + "_outer_scale_denominator"
            ].clone()
        expected[dense] = expected[packed][1].clone()
        groups.append({"compute_dtype": fmt, "tensors": names})
    recipe = {"quant_method": "inkling2", "model": {"parameter_groups": groups}}
    (source / "hf_quant_config.json").write_text(json.dumps(recipe))
    if missing_scale:
        missing_key = next(key for key in scales if key.endswith("_scale"))
        del scales[missing_key]
    source_tensors = {**weights, **scales}
    source_shard = "model-00001-of-00001.safetensors"
    source_parts = {source_shard: source_tensors}
    if bf16:
        # Keep scales in a separate shard to exercise index-based lookups.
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
    rules = tmp_path / "rules.json"
    target_dtype, bits = ("mxfp", 4) if device == "npu:0" else ("int", 8)
    rules.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": pattern,
                        "quant_dtype": target_dtype,
                        "w_bits": bits,
                        "a_bits": 8,
                    }
                    for pattern in ("*.experts.0.gate_proj", "*.self_attn.q_proj")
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
    from amct_pytorch.common.models.llm.inkling.inkling2_mini import (
        inkling2_mini as adapter,
    )

    decode = adapter._decode_expert_rows
    decoded_formats = set()

    def observe_decode(weight, scale, fmt, **kwargs):
        assert str(weight.device) == str(scale.device) == device
        assert all(
            str(value.device) == device
            for value in kwargs.values()
            if value is not None
        )
        decoded_formats.add(fmt)
        return decode(weight, scale, fmt, **kwargs)

    monkeypatch.setattr(adapter, "_decode_expert_rows", observe_decode)
    payload_inputs = {}
    export_payload = adapter.quant_payload

    def observe_payload(quant_cls, name, weight, bit, **kwargs):
        assert str(weight.device) == device
        payload_inputs[name] = weight.detach().cpu().clone()
        return export_payload(quant_cls, name, weight, bit, **kwargs)

    monkeypatch.setattr(adapter, "quant_payload", observe_payload)
    if missing_scale:
        with pytest.raises(KeyError) as exc_info:
            main()
        assert exc_info.value.args == (missing_key,)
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
    assert decoded_formats == {"nvfp4", "mxfp8"}
    assert len(payload_inputs) == (0 if bf16 else 4)
    for original, weight in expected.items():
        if original.endswith(".self_attn.q_proj.weight"):
            if bf16:
                torch.testing.assert_close(actual[original], weight, atol=0, rtol=0)
            else:
                torch.testing.assert_close(
                    payload_inputs[original], weight, atol=0, rtol=0
                )
                assert actual[original].dtype == (
                    torch.uint8 if bits == 4 else torch.int8
                )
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
                    torch.testing.assert_close(
                        payload_inputs[key], expected_matrix, atol=0, rtol=0
                    )
                    assert actual[key].dtype == (
                        torch.uint8 if bits == 4 else torch.int8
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
    from types import SimpleNamespace

    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        QuantSpec,
    )
    from amct_pytorch.common.models.llm.inkling.inkling2_mini import Inkling2Mini

    specs = [("four", QuantSpec("mxfp", 4, 8)), ("eight", QuantSpec("mxfp", 8, 8))]
    adapter = SimpleNamespace(
        _deploy_specs=dict(reversed(specs) if reverse_order else specs)
    )
    selected = frozenset(adapter._deploy_specs)
    expected = {
        "four.weight": "W4A8_MXFP",
        "four.weight_scale": "W4A8_MXFP",
        "eight.weight": "W8A8_MXFP8",
        "eight.weight_scale": "W8A8_MXFP8",
        "model.norm.weight": "FLOAT",
    }
    names = set(expected)
    assert Inkling2Mini.make_description(adapter, names, selected) == {
        "group_size": 32,
        **expected,
    }
    with pytest.raises(ValueError, match=r"four\.weight_scale"):
        Inkling2Mini.make_description(adapter, names - {"four.weight_scale"}, selected)


@pytest.mark.cpu
def test_missing_recipe_identifies_source_directory(tmp_path):
    from amct_pytorch.common.models.llm.inkling.inkling2_mini.inkling2_mini import (
        _source_groups,
    )

    with pytest.raises(
        FileNotFoundError,
        match="Set --model to the original Inkling2 Mini checkpoint directory",
    ) as err:
        _source_groups(tmp_path)
    assert err.value.filename == str(tmp_path / "hf_quant_config.json")


@pytest.mark.cpu
def test_only_tensor_deploy_accepts_inkling():
    from types import SimpleNamespace

    from amct_pytorch.common.models.llm.inkling.inkling2_mini import Inkling2Mini

    with pytest.raises(ValueError, match="only deploy --granularity tensor"):
        Inkling2Mini(SimpleNamespace(granularity="block"))


@pytest.mark.cpu
def test_bf16_requires_adapter_support(tmp_path, monkeypatch):
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({"mode": "dequantize", "output_dtype": "bf16"}))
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
            "--quant_layers_config",
            str(rules),
            "--model",
            str(tmp_path / "source"),
            "--output_dir",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="qwen3 does not support tensorwise BF16"):
        main()
    assert not (tmp_path / "out").exists()
