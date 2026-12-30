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

"""Unit tests for the shard-level writer built on Phase 1 weight conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from amct_pytorch.common.models.llm.common.deployment import shard_writer
from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    build_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.shard_writer import (
    build_logical_weight_map,
    convert_and_write_shard,
    derive_passthrough_map,
    strip_source_quantization_config,
    write_converted_shards,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
    inspect_source_checkpoint,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
    attach_weight_conversion_jobs,
)


def _write_glm_moe_checkpoint(
    root: Path, shards: dict[str, dict[str, torch.Tensor]], *, scale_fmt=None
):
    quant = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [32, 32],
    }
    if scale_fmt is not None:
        quant["scale_fmt"] = scale_fmt
    config = {"model_type": "glm_moe_dsa", "quantization_config": quant}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weight_map = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(root / shard_name))
        weight_map.update(dict.fromkeys(tensors, shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return weight_map


def _glm_source_layout(
    *, scale_encoding="float", exclude=("model.embed_tokens.weight",)
):
    data = {
        "version": 1,
        "weights": [
            {
                "pattern": "model.layers.*.mlp.*_proj.weight",
                "role": "dense_ffn",
                "format": {
                    "type": "block_fp8",
                    "block_shape": [32, 32],
                    "scale_encoding": scale_encoding,
                },
                "aux": {"block_scale": "{module}.weight_scale_inv"},
            }
        ],
    }
    if exclude:
        data["exclude"] = list(exclude)
    return ConfigSourceLayout(data)


@pytest.mark.cpu
def test_build_logical_weight_map_excludes_consumed_scales_and_keeps_passthrough(
    tmp_path,
):
    w_a = "model.layers.0.mlp.gate_proj.weight"
    s_a = "model.layers.0.mlp.gate_proj.weight_scale_inv"
    embed = "model.embed_tokens.weight"
    norm = "model.norm.weight"
    weight_map = _write_glm_moe_checkpoint(
        tmp_path,
        {
            "shard-1.safetensors": {
                w_a: torch.ones((32, 32), dtype=torch.float8_e4m3fn),
                embed: torch.ones((4, 32), dtype=torch.bfloat16),
                norm: torch.ones((32,), dtype=torch.bfloat16),
            },
            "scales.safetensors": {
                s_a: torch.ones((1, 1), dtype=torch.float32),
            },
        },
    )
    source_plan = inspect_source_checkpoint(
        tmp_path, layout_adapter=_glm_source_layout(scale_encoding="float")
    )
    logical_map, passthrough_map = build_logical_weight_map(weight_map, source_plan)

    assert passthrough_map == {
        embed: "shard-1.safetensors",
        norm: "shard-1.safetensors",
    }
    assert logical_map == {
        embed: "shard-1.safetensors",
        norm: "shard-1.safetensors",
        w_a: "shard-1.safetensors",
    }
    assert s_a not in logical_map
    assert s_a not in passthrough_map
    assert set(source_plan.passthrough_tensors) == set(passthrough_map)
    assert (
        derive_passthrough_map(weight_map, source_plan.weights.values())
        == passthrough_map
    )

    plan = build_tensor_deploy_plan(
        logical_map,
        DeploySelection(
            (QuantLayerRule("model.layers.0.mlp.gate_proj", QuantSpec("int", 8, 8)),)
        ),
    )
    plan = attach_weight_conversion_jobs(plan, source_plan)
    assert (
        derive_passthrough_map(
            weight_map,
            (job.source for job in plan.weight_conversion_jobs.values()),
        )
        == passthrough_map
    )


@pytest.mark.cpu
def test_write_converted_shards_reuses_open_shards_and_skips_scale_only_shard(
    tmp_path, monkeypatch
):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    mod_a = "model.layers.0.mlp.gate_proj"
    mod_b = "model.layers.0.mlp.up_proj"
    mod_c = "model.layers.0.mlp.down_proj"
    norm = "model.norm.weight"
    embed = "model.embed_tokens.weight"

    weight_map = _write_glm_moe_checkpoint(
        src,
        {
            "weights.safetensors": {
                mod_a + ".weight": torch.full((32, 32), 1.5, dtype=torch.float8_e4m3fn),
                mod_b + ".weight": torch.full((32, 32), 2.0, dtype=torch.float8_e4m3fn),
                mod_c + ".weight": torch.full((32, 32), 0.5, dtype=torch.float8_e4m3fn),
                norm: torch.arange(32, dtype=torch.float32),
                embed: torch.ones((4, 32), dtype=torch.bfloat16),
            },
            "scales-only.safetensors": {
                mod_a + ".weight_scale_inv": torch.full((1, 1), 128, dtype=torch.uint8),
                mod_b + ".weight_scale_inv": torch.full((1, 1), 127, dtype=torch.uint8),
                mod_c + ".weight_scale_inv": torch.full((1, 1), 126, dtype=torch.uint8),
            },
        },
        scale_fmt="ue8m0",
    )

    source_plan = inspect_source_checkpoint(
        src, layout_adapter=_glm_source_layout(scale_encoding="UE8M0")
    )
    logical_map, _ = build_logical_weight_map(weight_map, source_plan)
    selection = DeploySelection(
        (
            QuantLayerRule(mod_a, QuantSpec("mxfp", 8, 8)),
            QuantLayerRule(mod_b, QuantSpec("int", 8, 8)),
        )
    )
    plan = build_tensor_deploy_plan(logical_map, selection)
    plan = attach_weight_conversion_jobs(plan, source_plan)
    # mod_a hits the lossless UE8M0 Block FP8 -> MXFP8 fast direct edge.
    assert plan.weight_conversion_jobs[mod_a + ".weight"].steps == (
        "block_fp8_to_mxfp8",
    )
    assert plan.weight_conversion_jobs[mod_b + ".weight"].steps == (
        "to_bf16",
        "bf16_to_int8",
    )
    assert plan.weight_conversion_jobs[mod_c + ".weight"].steps == ("to_bf16",)

    opens = []
    real_safe_open = shard_writer.safe_open

    def counting_safe_open(path, *args, **kwargs):
        opens.append(Path(path).name)
        return real_safe_open(path, *args, **kwargs)

    monkeypatch.setattr(shard_writer, "safe_open", counting_safe_open)

    result = write_converted_shards(
        src, dst, plan.weight_conversion_jobs, plan.passthrough_map, show_progress=False
    )

    # Each referenced shard is opened once for the entire shard write.
    assert opens == ["weights.safetensors", "scales-only.safetensors"]
    # Pure scale shard has no output tensors and must not be written.
    assert {p.name for p in dst.glob("*.safetensors")} == {"weights.safetensors"}
    assert result.quantized_modules == frozenset({mod_a, mod_b})

    written = load_file(str(dst / "weights.safetensors"))
    assert set(written) == {
        mod_a + ".weight",
        mod_a + ".weight_scale",
        mod_b + ".weight",
        mod_b + ".weight_scale",
        mod_b + ".weight_offset",
        mod_c + ".weight",
        norm,
        embed,
    }
    assert result.weight_map == dict.fromkeys(written, "weights.safetensors")
    assert result.tensor_bytes == sum(t.nbytes for t in written.values())
    assert written[mod_a + ".weight"].dtype == torch.float8_e4m3fn
    assert written[mod_a + ".weight_scale"].dtype == torch.uint8
    assert torch.equal(
        written[mod_a + ".weight_scale"], torch.full((32, 1), 128, dtype=torch.uint8)
    )
    assert written[mod_b + ".weight"].dtype == torch.int8
    assert written[mod_c + ".weight"].dtype == torch.bfloat16
    assert torch.equal(written[norm], torch.arange(32, dtype=torch.float32))
    assert torch.equal(written[embed], torch.ones((4, 32), dtype=torch.bfloat16))
    with safe_open(str(dst / "weights.safetensors"), framework="pt") as handle:
        assert handle.metadata() == {"format": "pt"}


@pytest.mark.cpu
def test_convert_and_write_shard_respects_max_open_shards_bound(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    mod_a = "model.layers.0.mlp.gate_proj"
    mod_b = "model.layers.0.mlp.up_proj"
    weight_map = _write_glm_moe_checkpoint(
        src,
        {
            "weights.safetensors": {
                mod_a + ".weight": torch.ones((32, 32), dtype=torch.float8_e4m3fn),
                mod_b + ".weight": torch.ones((32, 32), dtype=torch.float8_e4m3fn),
            },
            "scale-a.safetensors": {
                mod_a + ".weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
            },
            "scale-b.safetensors": {
                mod_b + ".weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
            },
        },
    )
    source_plan = inspect_source_checkpoint(
        src, layout_adapter=_glm_source_layout(scale_encoding="float", exclude=())
    )
    logical_map, _ = build_logical_weight_map(weight_map, source_plan)
    selection = DeploySelection((QuantLayerRule(mod_a, QuantSpec("int", 8, 8)),))
    plan = attach_weight_conversion_jobs(
        build_tensor_deploy_plan(logical_map, selection), source_plan
    )

    # max_open_shards=1 keeps only weights.safetensors open; both cross-shard
    # scale files fall back to on-demand opens cleanly.
    result = write_converted_shards(
        src,
        dst,
        plan.weight_conversion_jobs,
        plan.passthrough_map,
        max_open_shards=1,
        show_progress=False,
    )
    assert set(result.weight_map) == {
        mod_a + ".weight",
        mod_a + ".weight_scale",
        mod_a + ".weight_offset",
        mod_b + ".weight",
    }


@pytest.mark.cpu
def test_convert_and_write_shard_cleans_tmp_on_save_failure(tmp_path, monkeypatch):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    save_file({"norm.weight": torch.ones(4)}, str(src / "model.safetensors"))

    def fail_save(tensors, path, **kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(shard_writer, "save_file", fail_save)
    with pytest.raises(OSError, match="disk full"):
        convert_and_write_shard(src, dst, "model.safetensors", (), ["norm.weight"])
    assert list(dst.iterdir()) == []


@pytest.mark.cpu
def test_convert_and_write_shard_rejects_invalid_arguments(tmp_path):
    with pytest.raises(ValueError, match="max_open_shards"):
        convert_and_write_shard(
            tmp_path, tmp_path, "model.safetensors", (), [], max_open_shards=0
        )
    with pytest.raises(ValueError, match="local shard filename"):
        convert_and_write_shard(tmp_path, tmp_path, "../evil.safetensors", (), ["x"])


@pytest.mark.cpu
def test_strip_source_quantization_config_preserves_bf16_and_cleans_quantized(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    # BF16 source with no quantization_config stays untouched byte-for-byte.
    bf16_raw = '{\n  "model_type": "qwen3",\n  "custom": [1, 2]\n}\n'
    (src / "config.json").write_text(bf16_raw, encoding="utf-8")
    (dst / "config.json").write_text(bf16_raw, encoding="utf-8")
    assert (
        strip_source_quantization_config(src / "config.json", dst / "config.json")
        is False
    )
    assert (dst / "config.json").read_text(encoding="utf-8") == bf16_raw

    # Native quantized source strips quantization_config and expert_dtype at both levels.
    quant_cfg = {
        "model_type": "glm5_next",
        "quantization_config": {"quant_method": "fp8"},
        "expert_dtype": "fp4",
        "text_config": {
            "num_hidden_layers": 2,
            "quantization_config": {"quant_method": "fp8"},
            "expert_dtype": "fp4",
        },
    }
    (src / "config.json").write_text(json.dumps(quant_cfg), encoding="utf-8")
    assert (
        strip_source_quantization_config(src / "config.json", dst / "config.json")
        is True
    )
    written = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert written == {
        "model_type": "glm5_next",
        "text_config": {"num_hidden_layers": 2},
    }
    assert json.loads((src / "config.json").read_text(encoding="utf-8")) == quant_cfg
