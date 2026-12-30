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

"""Unit tests for v1 ConfigSourceLayout rules, formats, slicing and error handling."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from amct_pytorch.common.models.llm.common.deployment import source_checkpoint
from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)

pytestmark = pytest.mark.cpu
ROOT = Path(__file__).resolve().parents[6]
QWEN_RULES = (
    ROOT / "amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json"
)
PREFIX = "model.language_model.layers.0.mlp.experts"


def _model(root, *, missing=False):
    root.mkdir()
    text = dict(
        num_hidden_layers=1, num_experts=2, moe_intermediate_size=3, hidden_size=4
    )
    (root / "config.json").write_text(json.dumps({"text_config": text}))
    weight_map = {}
    for i, prefix in enumerate([PREFIX, "mtp.layers.0.mlp.experts"]):
        data = {
            prefix + ".gate_up_proj": torch.zeros(2, 6, 4),
            prefix + ".down_proj": torch.zeros(2, 4, 3),
        }
        if i == 0:
            data.update(
                {
                    "lm_head.weight": torch.zeros(8, 4),
                    "norm.weight": torch.ones(4),
                    "proj.weight": torch.ones(4, 4),
                }
            )
        elif missing:
            continue
        name = f"shard{i}.safetensors"
        save_file({k: v.bfloat16() for k, v in data.items()}, str(root / name))
        weight_map.update(dict.fromkeys(data, name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    return root


@pytest.fixture
def rules():
    return json.loads(QWEN_RULES.read_text())


def test_header_only_contiguous_stacked_expansion(tmp_path, monkeypatch):
    root = _model(tmp_path / "model")
    original = source_checkpoint.safe_open

    class HeaderOnly:
        def __init__(self, *args, **kwargs):
            self.handle = original(*args, **kwargs)

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def keys(self):
            return self.handle.keys()

        def get_slice(self, key):
            view = self.handle.get_slice(key)

            class Metadata:
                get_dtype = staticmethod(view.get_dtype)
                get_shape = staticmethod(view.get_shape)

            return Metadata()

    monkeypatch.setattr(source_checkpoint, "safe_open", HeaderOnly)
    layout = ConfigSourceLayout.from_json(QWEN_RULES)
    plan = source_checkpoint.inspect_source_checkpoint(root, layout_adapter=layout)
    assert not plan.diagnostics
    assert len(plan.weights) == 14
    assert set(plan.passthrough_tensors) == {"norm.weight"}
    up1 = plan.weights[PREFIX + ".1.up_proj.weight"]
    assert up1.logical_shape == (3, 4)
    assert up1.weight.selection == (1, slice(3, None), slice(None))
    assert up1.evidence == ("source_config.json", "shard0.safetensors:BF16")


def test_interleaved_nvfp4_and_cross_shard_aux(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    w13 = "model.llm.layers.0.mlp.experts.w13_weight"
    save_file(
        {w13: torch.zeros((2, 8, 16), dtype=torch.uint8)}, tmp_path / "w.safetensors"
    )
    save_file(
        {
            w13 + "_scale": torch.zeros((2, 8, 2), dtype=torch.float8_e4m3fn),
            w13 + "_amax": torch.ones((2,), dtype=torch.float32),
            w13 + "_outer_scale_denominator": torch.ones((1,), dtype=torch.float32),
        },
        tmp_path / "aux.safetensors",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    w13: "w.safetensors",
                    w13 + "_scale": "aux.safetensors",
                    w13 + "_amax": "aux.safetensors",
                    w13 + "_outer_scale_denominator": "aux.safetensors",
                }
            }
        )
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": w13,
                    "role": "routed_experts",
                    "format": "nvfp4",
                    "layout": {
                        "expert_axis": 0,
                        "split": {
                            "axis": 1,
                            "parts": ["gate_proj", "up_proj"],
                            "mode": "interleaved",
                        },
                    },
                    "name": "{parent}.{expert}.{part}.weight",
                    "aux": {
                        "block_scale": {"key": "{key}_scale", "select": "same"},
                        "amax": {"key": "{key}_amax", "select": "expert"},
                        "outer_scale_denominator": "{key}_outer_scale_denominator",
                    },
                }
            ],
        }
    )
    plan = source_checkpoint.inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    assert len(plan.weights) == 4
    gate0 = plan.weights["model.llm.layers.0.mlp.experts.0.gate_proj.weight"]
    up1 = plan.weights["model.llm.layers.0.mlp.experts.1.up_proj.weight"]
    assert gate0.logical_shape == (4, 32)
    assert gate0.weight.selection == (0, slice(0, None, 2), slice(None))
    assert up1.weight.selection == (1, slice(1, None, 2), slice(None))
    assert gate0.auxiliary["block_scale"].shard == "aux.safetensors"
    assert gate0.auxiliary["amax"].selection == (0,)
    assert up1.auxiliary["outer_scale_denominator"].selection == ()


def test_weight_packed_mxfp4_and_block_fp8_cross_shard(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    save_file(
        {
            "layers.0.experts.0.w1.weight_packed": torch.zeros(
                (4, 16), dtype=torch.uint8
            ),
            "layers.0.attn.q.weight": torch.zeros((32, 32), dtype=torch.float8_e4m3fn),
            "embed.weight": torch.zeros((4, 32), dtype=torch.bfloat16),
        },
        tmp_path / "main.safetensors",
    )
    save_file(
        {
            "layers.0.experts.0.w1.weight_scale": torch.full(
                (4, 1), 127, dtype=torch.uint8
            ),
            "layers.0.attn.q.scale": torch.full((1, 1), 127, dtype=torch.uint8),
        },
        tmp_path / "scales.safetensors",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layers.0.experts.0.w1.weight_packed": "main.safetensors",
                    "layers.0.attn.q.weight": "main.safetensors",
                    "embed.weight": "main.safetensors",
                    "layers.0.experts.0.w1.weight_scale": "scales.safetensors",
                    "layers.0.attn.q.scale": "scales.safetensors",
                }
            }
        )
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "exclude": ["embed.weight"],
            "weights": [
                {
                    "pattern": "layers.*.experts.*.w1.weight_packed",
                    "role": "routed_experts",
                    "format": "mxfp4",
                    "name": "{module}.weight",
                    "aux": {"block_scale": "{module}.weight_scale"},
                },
                {
                    "pattern": "layers.*.attn.q.weight",
                    "role": "attention",
                    "format": {
                        "type": "block_fp8",
                        "block_shape": [32, 32],
                        "scale_encoding": "UE8M0",
                    },
                    "aux": {"block_scale": "{module}.scale"},
                },
            ],
        }
    )
    plan = source_checkpoint.inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    assert set(plan.weights) == {
        "layers.0.experts.0.w1.weight",
        "layers.0.attn.q.weight",
    }
    assert set(plan.passthrough_tensors) == {"embed.weight"}
    assert plan.weights["layers.0.experts.0.w1.weight"].logical_shape == (4, 32)
    assert (
        plan.weights["layers.0.experts.0.w1.weight"].auxiliary["block_scale"].shard
        == "scales.safetensors"
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"when": {}},
        {"format": ["bf16"]},
        {"name": "{key.upper}"},
        {"pattern": []},
        {"layout": {"expert_axis": True}},
        {"layout": {"expert_axis": 0, "split": {"axis": 1, "parts": ["a", "a"]}}},
        {"shape": [False, 3]},
        {"name": "{expert}"},
    ],
)
def test_reject_invalid_rule(rules, bad):
    rules["weights"][0].update(bad)
    with pytest.raises(ValueError):
        ConfigSourceLayout(rules)


def test_duplicate_key(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"version":1,"version":1}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        ConfigSourceLayout.from_json(path)


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("dtype", "BF16"),
        ("odd", "split"),
        ("overlap", "matched weights"),
        ("duplicate", "Duplicate logical"),
        ("unmatched", "matched no"),
    ],
)
def test_reject_bad_mapping(rules, failure, reason):
    tensors = {"q.weight": source_checkpoint.TensorRef("x", "q.weight", "BF16", (3, 4))}
    first, gate, _ = rules["weights"]
    if failure == "dtype":
        tensors["q.weight"] = source_checkpoint.TensorRef(
            "x", "q.weight", "F32", (3, 4)
        )
    elif failure == "odd":
        key = PREFIX + ".gate_up_proj"
        tensors[key] = source_checkpoint.TensorRef("x", key, "BF16", (2, 5, 4))
    elif failure == "overlap":
        rules["weights"].append(first)
    elif failure == "duplicate":
        gate["name"] = "{parent}.{expert}.weight"
        key = PREFIX + ".gate_up_proj"
        tensors[key] = source_checkpoint.TensorRef("x", key, "BF16", (2, 6, 4))
    layout = ConfigSourceLayout(rules)
    with pytest.raises(ValueError, match=reason):
        if failure == "unmatched":
            layout.match(tensors, full=True)
        else:
            list(layout.iter_projections({}, tensors))


def test_subset_and_dedup(rules):
    rules["weights"][0]["pattern"] = ["*.weight", "q.weight"]
    layout = ConfigSourceLayout(rules)
    assert list(layout.iter_projections({}, {})) == []
    ref = source_checkpoint.TensorRef("x", "q.weight", "BF16", (2, 4))
    assert len(list(layout.iter_projections({}, {"q.weight": ref}))) == 1
