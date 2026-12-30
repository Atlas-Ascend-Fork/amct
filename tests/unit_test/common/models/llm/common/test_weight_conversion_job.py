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

"""Exercise per-weight conversion through the checkpoint and deploy selection APIs."""

import json

import pytest
import torch
from safetensors.torch import save_file

from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    build_tensor_deploy_plan,
    load_deploy_selection,
)


def checkpoint(root, config, shards, sidecar=None):
    (root / "config.json").write_text(json.dumps(config))
    index = {}
    for shard, tensors in shards.items():
        save_file(tensors, root / shard)
        index.update(dict.fromkeys(tensors, shard))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    if sidecar is not None:
        (root / "hf_quant_config.json").write_text(json.dumps(sidecar))
    return index


def test_batch_rejects_unselected_fp8_weight_missing_its_scale(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        attach_weight_conversion_jobs,
    )

    index = checkpoint(
        tmp_path,
        {
            "model_type": "glm_moe_dsa",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
            },
        },
        {
            "data.safetensors": {
                "selected.weight": torch.ones((2, 32), dtype=torch.bfloat16),
                "bad.weight": torch.ones((2, 32)).to(torch.float8_e4m3fn),
            }
        },
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        BF16,
        LogicalProjection,
        WeightFormat,
    )

    class _MissingScaleLayout:
        def iter_projections(self, config, tensors):
            del config
            yield LogicalProjection(
                "selected.weight",
                "linear",
                tensors["selected.weight"],
                format_hint=BF16,
                evidence=("test",),
            )
            yield LogicalProjection(
                "bad.weight",
                "linear",
                tensors["bad.weight"],
                format_hint=WeightFormat(
                    "block_fp8", "F8_E4M3", (32, 32), "F32", "plain", "multiply"
                ),
                auxiliary={"block_scale": None},
                evidence=("test",),
            )

    source = inspect_source_checkpoint(tmp_path, layout_adapter=_MissingScaleLayout())
    assert set(source.weights) == {"selected.weight"}
    selection = DeploySelection((QuantLayerRule("selected", QuantSpec("mxfp", 8, 8)),))
    plan = build_tensor_deploy_plan(index, selection)
    with pytest.raises(
        ValueError, match=r"data\.safetensors:bad\.weight: Missing block_scale"
    ):
        attach_weight_conversion_jobs(plan, source)
    assert not plan.weight_conversion_jobs


def test_cross_shard_block_fp8_plans_and_executes_all_three_paths(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        attach_weight_conversion_jobs,
        execute_weight_conversion,
    )

    projection = "layers.8.attn.wq_a"
    other = "layers.9.attn.wq_a"
    unselected = "layers.9.attn.wkv"
    bf16_key = "layers.9.ffn.gate.weight"
    fp32_key = "layers.8.ffn.gate.weight"
    raw = torch.full((2, 64), 1.5).to(torch.float8_e4m3fn)
    scale = torch.tensor([[126, 128]], dtype=torch.uint8)
    fp32 = torch.full((2, 64), 0.1234567)
    config = {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [32, 32],
        },
    }
    index = checkpoint(
        tmp_path,
        config,
        {
            "weights.safetensors": {
                projection + ".weight": raw,
                other + ".weight": raw.clone(),
                unselected + ".weight": raw.clone(),
                fp32_key: fp32,
                bf16_key: fp32.bfloat16(),
            },
            "scales.safetensors": {
                projection + ".scale": scale,
                other + ".scale": scale.clone(),
                unselected + ".scale": scale.clone(),
            },
        },
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": "layers.*.attn.*.weight",
                    "role": "mla",
                    "format": {
                        "type": "block_fp8",
                        "block_shape": [32, 32],
                        "scale_encoding": "UE8M0",
                    },
                    "aux": {"block_scale": "{module}.scale"},
                },
                {
                    "pattern": "layers.9.ffn.gate.weight",
                    "role": "router",
                    "format": "bf16",
                },
                {
                    "pattern": "layers.8.ffn.gate.weight",
                    "role": "router",
                    "format": "fp32",
                },
            ],
        }
    )
    source = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not source.diagnostics
    config_path = tmp_path / "selection.json"
    for bits in (8, 4):
        config_path.write_text(
            json.dumps(
                {
                    "quant_layers": [
                        {
                            "pattern": "layers.*.attn.wq_a",
                            "quant_dtype": "mxfp",
                            "w_bits": bits,
                            "a_bits": 8,
                        }
                    ]
                }
            )
        )
        selection = load_deploy_selection(config_path)
        selection_plan = build_tensor_deploy_plan(index, selection)
        deploy_plan = attach_weight_conversion_jobs(selection_plan, source)
        assert deploy_plan.module_schemes is selection_plan.module_schemes
        jobs = deploy_plan.weight_conversion_jobs
        job = jobs[projection + ".weight"]
        assert job.quant_spec is deploy_plan.module_schemes[projection].spec
        assert job.source.auxiliary["block_scale"].shard == "scales.safetensors"
        assert jobs[other + ".weight"] is not job
        default = jobs[unselected + ".weight"]
        assert default.steps == ("to_bf16",) and default.quant_spec is None
        expected = torch.tensor([[0.75] * 32 + [3.0] * 32] * 2, dtype=torch.bfloat16)
        assert torch.equal(
            execute_weight_conversion(tmp_path, default)[unselected + ".weight"],
            expected,
        )
        assert bf16_key not in jobs
        assert fp32_key not in jobs
        assert deploy_plan.passthrough_map[bf16_key] == index[bf16_key]
        assert deploy_plan.passthrough_map[fp32_key] == index[fp32_key]
        assert deploy_plan.passthrough_tensors[bf16_key].storage_dtype == "BF16"
        assert deploy_plan.passthrough_tensors[fp32_key].storage_dtype == "F32"
        output = execute_weight_conversion(tmp_path, job)
        assert len(job.steps) == (1 if bits == 8 else 2)
        if bits == 8:
            assert torch.equal(
                output[projection + ".weight"].view(torch.uint8), raw.view(torch.uint8)
            )
            assert torch.equal(output[projection + ".weight_scale"], scale.repeat(2, 1))
        else:
            assert output[projection + ".weight"].shape == (2, 32)
            assert output[projection + ".weight"].dtype == torch.uint8


def test_inkling_selects_expert_and_interleaved_rows(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        execute_weight_conversion,
        plan_weight_conversion,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        BF16,
    )

    prefix = "model.llm.layers.17.mlp.experts"
    key = prefix + ".w13_weight"
    # Distinct raw values for each expert and parity, even if the scales are correct.
    code = torch.tensor([[0xA2, 0xB3], [0xC4, 0xD5]], dtype=torch.uint8)
    code = code.repeat(1, 2).unsqueeze(-1).repeat(1, 1, 16)
    scale = torch.ones((2, 4, 2))
    scale[1, 1::2] = 2.0
    scale = scale.to(torch.float8_e4m3fn)
    sidecar = {
        "model": {
            "parameter_groups": [
                {
                    "tensors": [key],
                    "output_dtype": "uint8",
                    "weight_transform": "nvfp4_nearest",
                    "weight_block_shape": [1, 16],
                    "weight_scale_format": "amax_denominator",
                }
            ]
        }
    }
    checkpoint(
        tmp_path,
        {"model_type": "inkling2"},
        {
            "weight.safetensors": {key: code, key + "_scale": scale},
            "extra.safetensors": {
                key + "_amax": torch.tensor([1.0, 3.0]),
                key + "_outer_scale_denominator": torch.tensor([2.0]),
            },
        },
        sidecar,
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": key,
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
                    "aux": {
                        "block_scale": {"key": "{key}_scale", "select": "same"},
                        "amax": {"key": "{key}_amax", "select": "expert"},
                        "outer_scale_denominator": {
                            "key": "{key}_outer_scale_denominator",
                            "select": "all",
                        },
                    },
                }
            ],
        }
    )
    source = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not source.diagnostics
    name = prefix + ".1.up_proj.weight"
    read = source.weights[name]
    assert read.weight.key == key
    assert read.logical_shape == (2, 32)
    result = execute_weight_conversion(tmp_path, plan_weight_conversion(read, BF16))[
        name
    ]
    expected = torch.tensor([9.0, -9.0], dtype=torch.bfloat16).repeat(2, 16)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))


def test_glm_fp32_scale_and_invalid_inkling_dependency(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        execute_weight_conversion,
        plan_weight_conversion,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        BF16,
    )

    name = "model.layers.78.self_attn.q_a_proj"
    checkpoint(
        tmp_path,
        {
            "model_type": "glm_moe_dsa",
            "num_hidden_layers": 78,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            },
        },
        {
            "glm.safetensors": {
                name + ".weight": torch.ones((3, 64)).to(torch.float8_e4m3fn),
                name + ".weight_scale_inv": torch.tensor([[0.125]]),
            },
        },
    )
    source = inspect_source_checkpoint(
        tmp_path,
        layout_adapter=ConfigSourceLayout(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": name + ".weight",
                        "role": "mtp.mla",
                        "format": {
                            "type": "block_fp8",
                            "block_shape": [128, 128],
                            "scale_encoding": "float",
                        },
                        "aux": {"block_scale": "{module}.weight_scale_inv"},
                    }
                ],
            }
        ),
    )
    assert not source.diagnostics
    weight = source.weights[name + ".weight"]
    assert weight.module_role == "mtp.mla"
    job = plan_weight_conversion(weight, BF16)
    assert torch.equal(
        execute_weight_conversion(tmp_path, job)[weight.logical_name],
        torch.full((3, 64), 0.125, dtype=torch.bfloat16),
    )
    key = "model.llm.layers.17.mlp.experts.w2_weight"
    checkpoint(
        tmp_path,
        {"model_type": "inkling2"},
        {
            "inkling.safetensors": {
                key: torch.zeros((2, 3, 16), dtype=torch.uint8),
                key + "_scale": torch.ones((2, 3, 2)).to(torch.float8_e4m3fn),
                key + "_amax": torch.ones(2),
            },
        },
        {
            "model": {
                "parameter_groups": [
                    {
                        "tensors": [key],
                        "output_dtype": "uint8",
                        "weight_transform": "nvfp4_nearest",
                        "weight_block_shape": [1, 16],
                        "weight_scale_format": "amax_denominator",
                    }
                ]
            }
        },
    )
    with pytest.raises(ValueError, match="outer_scale_denominator"):
        inspect_source_checkpoint(
            tmp_path,
            layout_adapter=ConfigSourceLayout(
                {
                    "version": 1,
                    "weights": [
                        {
                            "pattern": key,
                            "role": "routed_experts",
                            "format": "nvfp4",
                            "layout": {"expert_axis": 0},
                            "name": "{parent}.{expert}.down_proj.weight",
                            "aux": {
                                "block_scale": {"key": "{key}_scale", "select": "same"},
                                "amax": {"key": "{key}_amax", "select": "expert"},
                                "outer_scale_denominator": {
                                    "key": "{key}_outer_scale_denominator",
                                    "select": "all",
                                },
                            },
                        }
                    ],
                }
            ),
        )


def test_int8_and_int4_conversion_jobs_match_existing_quantizer(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        adapt_payload,
    )
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        attach_weight_conversion_jobs,
        execute_weight_conversion,
        plan_weight_conversion,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        INT4,
        INT8,
    )
    from amct_pytorch.quantization.dtypes.int import QuantDequantInt

    bf16_mod = "model.layers.0.self_attn.q_a_proj"
    fp8_mod = "model.layers.0.mlp.up_proj"
    bf16_w = torch.tensor(
        [
            [0.25, -0.5, 1.0, -1.5],
            [-2.0, 0.75, 0.5, 1.25],
            [1.5, -1.0, 0.25, 0.0],
            [-0.75, 2.0, -0.25, 0.5],
        ],
        dtype=torch.bfloat16,
    )
    fp8_raw = torch.full((4, 32), 1.5).to(torch.float8_e4m3fn)
    fp8_scale = torch.tensor([[0.5]], dtype=torch.float32)
    index = checkpoint(
        tmp_path,
        {
            "model_type": "glm_moe_dsa",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            },
        },
        {
            "data.safetensors": {
                bf16_mod + ".weight": bf16_w,
                fp8_mod + ".weight": fp8_raw,
                fp8_mod + ".weight_scale_inv": fp8_scale,
            }
        },
    )
    source = inspect_source_checkpoint(
        tmp_path,
        layout_adapter=ConfigSourceLayout(
            {
                "version": 1,
                "weights": [
                    {"pattern": bf16_mod + ".weight", "role": "mla", "format": "bf16"},
                    {
                        "pattern": fp8_mod + ".weight",
                        "role": "mlp",
                        "format": {
                            "type": "block_fp8",
                            "block_shape": [128, 128],
                            "scale_encoding": "float",
                        },
                        "aux": {"block_scale": "{module}.weight_scale_inv"},
                    },
                ],
            }
        ),
    )
    assert not source.diagnostics

    selection = DeploySelection(
        (
            QuantLayerRule(bf16_mod, QuantSpec("int", 8, 8)),
            QuantLayerRule(fp8_mod, QuantSpec("int", 8, 8)),
        )
    )
    plan = build_tensor_deploy_plan(index, selection)
    jobs = attach_weight_conversion_jobs(plan, source).weight_conversion_jobs

    bf16_job = jobs[bf16_mod + ".weight"]
    assert bf16_job.target_format == INT8
    assert bf16_job.steps == ("bf16_to_int8",)
    bf16_out = execute_weight_conversion(tmp_path, bf16_job)
    raw_int8 = QuantDequantInt(bits=8).export_deploy(bf16_w)
    expected_int8 = adapt_payload(
        bf16_mod + ".weight",
        {
            bf16_mod + ".weight": raw_int8["qweight"],
            bf16_mod + ".weight_scale": raw_int8["weight_scale"],
        },
        quant_dtype="int",
        weight_bits=8,
        activation_bits=8,
    )
    assert bf16_out.keys() == expected_int8.keys()
    for key, expected in expected_int8.items():
        assert torch.equal(bf16_out[key], expected)

    fp8_job = jobs[fp8_mod + ".weight"]
    assert fp8_job.steps == ("to_bf16", "bf16_to_int8")
    fp8_out = execute_weight_conversion(tmp_path, fp8_job)
    assert fp8_out[fp8_mod + ".weight"].dtype == torch.int8
    assert fp8_out[fp8_mod + ".weight_scale"].dtype == torch.bfloat16
    assert fp8_out[fp8_mod + ".weight_offset"].dtype == torch.bfloat16
    assert torch.equal(
        fp8_out[fp8_mod + ".weight_offset"],
        torch.zeros((4, 1), dtype=torch.bfloat16),
    )

    int4_job = plan_weight_conversion(source.weights[bf16_mod + ".weight"], INT4)
    assert int4_job.steps == ("bf16_to_int4",)
    int4_out = execute_weight_conversion(tmp_path, int4_job)
    expected_int4 = QuantDequantInt(bits=4).export_deploy(bf16_w)
    assert int4_out.keys() == {
        bf16_mod + ".weight",
        bf16_mod + ".weight_scale",
        bf16_mod + ".weight_bias",
    }
    assert torch.equal(int4_out[bf16_mod + ".weight"], expected_int4["qweight"])
    assert torch.equal(
        int4_out[bf16_mod + ".weight_scale"], expected_int4["weight_scale"]
    )
    assert torch.equal(
        int4_out[bf16_mod + ".weight_bias"], expected_int4["weight_bias"]
    )


def test_mxfp4_passthrough_preserves_signed_zero_nibbles(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        execute_weight_conversion,
        plan_weight_conversion,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        MXFP4,
    )

    key = "layers.0.ffn.experts.0.w1.weight"
    scale_key = "layers.0.ffn.experts.0.w1.scale"
    shard = "model.safetensors"
    raw = torch.full((2, 16), 0x80, dtype=torch.uint8).view(torch.int8)
    scale = torch.full((2, 1), 127, dtype=torch.uint8)
    checkpoint(
        tmp_path,
        {
            "model_type": "deepseek_v41",
            "quantization_config": {
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [32, 32],
                "expert_dtype": "fp4",
            },
        },
        {shard: {key: raw, scale_key: scale}},
    )
    source = inspect_source_checkpoint(
        tmp_path,
        layout_adapter=ConfigSourceLayout(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": key,
                        "role": "routed_experts",
                        "format": "mxfp4",
                        "aux": {"block_scale": "{module}.scale"},
                    }
                ],
            }
        ),
    )
    assert not source.diagnostics
    job = plan_weight_conversion(source.weights[key], MXFP4)
    assert job.steps == ()
    out = execute_weight_conversion(tmp_path, job)
    assert torch.equal(out[key], raw.view(torch.uint8))
    assert torch.equal(out[key.removesuffix(".weight") + ".weight_scale"], scale)


def test_inkling_mxfp8_to_int8_guard_case(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        execute_weight_conversion,
        plan_weight_conversion,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        BF16,
        INT8,
    )

    stem = "model.llm.layers.20.mlp.experts"
    key = stem + ".w2_weight"
    scale_key = key + "_scale"
    shard = "model-00001-of-00001.safetensors"
    weight = torch.linspace(-2.0, 2.0, steps=2 * 4 * 64).reshape(2, 4, 64)
    weight = weight.to(torch.float8_e4m3fn)
    scale = torch.tensor(
        [
            [[126, 128], [127, 127], [128, 126], [127, 128]],
            [[127, 127], [128, 128], [126, 127], [127, 126]],
        ],
        dtype=torch.uint8,
    )
    sidecar = {
        "model": {
            "parameter_groups": [
                {
                    "tensors": [key],
                    "output_dtype": "float8_e4m3fn",
                    "weight_transform": "mxfp8_nearest",
                    "weight_block_shape": [32, 32],
                }
            ]
        }
    }
    checkpoint(
        tmp_path,
        {"model_type": "inkling2_loop"},
        {shard: {key: weight, scale_key: scale}},
        sidecar,
    )
    name = stem + ".0.down_proj.weight"
    source = inspect_source_checkpoint(
        tmp_path,
        layout_adapter=ConfigSourceLayout(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": key,
                        "role": "routed_experts",
                        "format": "mxfp8",
                        "layout": {"expert_axis": 0},
                        "name": "{parent}.{expert}.down_proj.weight",
                        "aux": {
                            "block_scale": {"key": "{key}_scale", "select": "same"}
                        },
                    }
                ],
            }
        ),
    )
    assert not source.diagnostics
    bf16 = execute_weight_conversion(
        tmp_path, plan_weight_conversion(source.weights[name], BF16)
    )[name]
    job = plan_weight_conversion(source.weights[name], INT8)
    assert job.steps == ("to_bf16", "bf16_to_int8")
    out = execute_weight_conversion(tmp_path, job)
    q_weight = out[name]
    q_scale = out[name.removesuffix(".weight") + ".weight_scale"]
    reconstructed = q_weight.float() * q_scale.float()
    max_err_units = (
        ((reconstructed - bf16.float()).abs() / q_scale.float()).max().item()
    )
    assert max_err_units <= 2.0


def test_execute_weight_conversion_reuses_open_shards_without_reopening(
    tmp_path, monkeypatch
):
    from safetensors import safe_open

    from amct_pytorch.common.models.llm.common.deployment import weight_conversion
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        BF16,
    )

    key = "layers.8.attn.wq_a"
    raw = torch.full((2, 32), 1.5).to(torch.float8_e4m3fn)
    scale = torch.tensor([[128]], dtype=torch.uint8)
    checkpoint(
        tmp_path,
        {
            "model_type": "deepseek_v41",
            "quantization_config": {
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [32, 32],
            },
        },
        {
            "weights.safetensors": {key + ".weight": raw},
            "scales.safetensors": {key + ".scale": scale},
        },
    )
    source = inspect_source_checkpoint(
        tmp_path,
        layout_adapter=ConfigSourceLayout(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": key + ".weight",
                        "role": "mla",
                        "format": {
                            "type": "block_fp8",
                            "block_shape": [32, 32],
                            "scale_encoding": "UE8M0",
                        },
                        "aux": {"block_scale": "{module}.scale"},
                    }
                ],
            }
        ),
    )
    job = weight_conversion.plan_weight_conversion(
        source.weights[key + ".weight"], BF16
    )
    expected = torch.full((2, 32), 3.0, dtype=torch.bfloat16)

    with (
        safe_open(tmp_path / "weights.safetensors", framework="pt", device="cpu") as hw,
        safe_open(tmp_path / "scales.safetensors", framework="pt", device="cpu") as hs,
    ):
        # All shards cached: neither directory scan nor safe_open may run.
        monkeypatch.setattr(
            weight_conversion,
            "collect_safetensors_files",
            lambda *_: pytest.fail("unexpected directory scan"),
        )
        monkeypatch.setattr(
            weight_conversion,
            "safe_open",
            lambda *_, **__: pytest.fail("unexpected safe_open"),
        )
        out = weight_conversion.execute_weight_conversion(
            tmp_path,
            job,
            open_shards={"weights.safetensors": hw, "scales.safetensors": hs},
        )
        assert torch.equal(out[key + ".weight"], expected)

    # Partial cache: only weights.safetensors cached, scale falls back cleanly.
    monkeypatch.undo()
    with safe_open(
        tmp_path / "weights.safetensors", framework="pt", device="cpu"
    ) as hw:
        out = weight_conversion.execute_weight_conversion(
            tmp_path, job, open_shards={"weights.safetensors": hw}
        )
        assert torch.equal(out[key + ".weight"], expected)


def test_bf16_to_hifp8_job_plans_executes_and_rejects_nonfinite(tmp_path, monkeypatch):
    from amct_pytorch.common.models.llm.common.deployment import weight_conversion
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        HIFP8,
    )
    from amct_pytorch.quantization.dtypes import hifp_impl

    def fake_hif8_pack(weight):
        scale = weight.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 16.0
        codes = (weight.float() / scale).abs().clamp(max=127).to(torch.uint8)
        return codes, scale

    monkeypatch.setattr(hifp_impl, "hif8_pack", fake_hif8_pack)
    good = torch.tensor([[1.0, -2.0, 0.5], [0.25, 4.0, -0.5]], dtype=torch.bfloat16)
    bad = torch.tensor(
        [[1.0, float("nan"), 0.5], [0.25, 4.0, -0.5]], dtype=torch.bfloat16
    )
    index = checkpoint(
        tmp_path,
        {"model_type": "qwen3"},
        {"model.safetensors": {"good.weight": good, "bad.weight": bad}},
    )
    source = inspect_source_checkpoint(
        tmp_path,
        layout_adapter=ConfigSourceLayout(
            {
                "version": 1,
                "weights": [
                    {"pattern": "*.weight", "role": "linear", "format": "bf16"}
                ],
            }
        ),
    )
    selection = DeploySelection(
        (
            QuantLayerRule("good", QuantSpec("hifp", 8, 8)),
            QuantLayerRule("bad", QuantSpec("hifp", 8, 8)),
        )
    )
    plan = build_tensor_deploy_plan(index, selection)
    plan = weight_conversion.attach_weight_conversion_jobs(plan, source)

    good_job = plan.weight_conversion_jobs["good.weight"]
    assert good_job.target_format == HIFP8
    assert good_job.steps == ("bf16_to_hifp8",)
    assert good_job.output["weight"].dtype == "U8"
    assert good_job.output["weight"].shape == (2, 3)
    assert good_job.output["channel_scale"].key == "good.weight_scale"
    assert good_job.output["channel_scale"].dtype == "F32"
    assert good_job.output["channel_scale"].shape == (2, 1)

    exported = weight_conversion.execute_weight_conversion(tmp_path, good_job)
    expected_codes, expected_scale = fake_hif8_pack(good)
    assert torch.equal(exported["good.weight"], expected_codes)
    assert torch.equal(exported["good.weight_scale"], expected_scale)

    bad_job = plan.weight_conversion_jobs["bad.weight"]
    with pytest.raises(ValueError, match="finite"):
        weight_conversion.execute_weight_conversion(tmp_path, bad_job)


def test_attach_weight_conversion_jobs_rejects_identity_passthrough_collision():
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        MtpSelectionReport,
        ResolvedDeployPlan,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        attach_weight_conversion_jobs,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        FP32,
        SourceCheckpointPlan,
        TensorRef,
        WeightReadPlan,
    )

    key = "layers.0.gate.weight"
    ref = TensorRef("model.safetensors", key, "F32", (2, 4))
    read = WeightReadPlan(key, (2, 4), "router", FP32, ref, {}, ("test",))
    source = SourceCheckpointPlan(
        source_id="collision",
        weights={key: read},
        diagnostics={},
        passthrough_tensors={key: ref},
    )
    empty = frozenset()
    plan = ResolvedDeployPlan(
        module_schemes={},
        ignored_modules=empty,
        unselected_weight_modules=frozenset({"layers.0.gate"}),
        match_counts={},
        mtp=MtpSelectionReport(empty, empty, empty),
    )
    with pytest.raises(ValueError, match="collides with existing passthrough"):
        attach_weight_conversion_jobs(plan, source)
