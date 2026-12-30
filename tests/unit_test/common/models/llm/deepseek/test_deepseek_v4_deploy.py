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

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    make_description_from_plan,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import get_quant_scheme
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    BF16,
    FP32,
)
from amct_pytorch.common.models.llm.deepseek.deepseek_v4.deepseekv4 import (
    DeepseekV4,
)
from amct_pytorch.quantization.dtypes import hifp_impl
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

SHARD = "model.safetensors"
PACKED = "layers.0.ffn.experts.0.w1"
SHARED = "layers.0.ffn.shared_experts.w1"
MTP = "mtp.0.attn.wq_a"
WO_A = "layers.0.attn.wo_a"
PLAIN = "layers.0.attn.wq_a"


def _args(**overrides):
    values = {
        "model_name": "deepseek_v4",
        "model": "/fake/model",
        "output_dir": "/fake/output",
        "deploy_platform": "A3",
        "quant_dtype": None,
        "granularity": "tensor",
        "deploy_format": "ascend",
        "quant_layers_config": None,
        "source_config": None,
        "deploy_selection": None,
        "algos": [],
        "attn_linear_param_dir": None,
        "attn_cache_param_dir": None,
        "moe_mlp_param_dir": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _rule(pattern):
    return QuantLayerRule(pattern, QuantSpec("int", 8, 8))


def _hifp_rule(pattern):
    return QuantLayerRule(pattern, QuantSpec("hifp", 8, 8))


@pytest.fixture
def tensor_deploy_args(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v4"}), encoding="utf-8"
    )
    save_file(
        {f"{PLAIN}.weight": torch.ones(2, 4, dtype=torch.bfloat16)},
        str(model_dir / SHARD),
    )
    return _args(
        trust_remote_code=True,
        model=str(model_dir),
        output_dir=str(tmp_path / "output"),
        deploy_selection=DeploySelection((_rule(PLAIN),)),
    )


@pytest.mark.parametrize(
    "platform,dtype",
    [
        ("A3", "int"),
        ("ascend950", "int"),
        ("ascend950", "mxfp"),
        ("ascend950", "hifp"),
    ],
)
@pytest.mark.parametrize("existing_output", [False, True])
def test_tensor_init_loads_checkpoint_metadata(
    tensor_deploy_args, tmp_path, platform, dtype, existing_output
):
    args = tensor_deploy_args
    args.deploy_platform = platform
    args.deploy_selection = DeploySelection(
        (QuantLayerRule(PLAIN, QuantSpec(dtype, 8, 8)),)
    )
    if existing_output:
        (tmp_path / "output").mkdir()

    model = DeepseekV4(args)

    assert model.config == {"model_type": "deepseek_v4"}
    assert model.quant_dtype == dtype
    assert model.model_path == tmp_path / "model"
    assert model.output_dir == tmp_path / "output"
    assert model.safetensors_files == frozenset(
        {(tmp_path / "model" / SHARD).resolve()}
    )


@pytest.mark.parametrize("output_path", ["model", "model/output", "."])
def test_tensor_init_rejects_overlapping_directories(
    tensor_deploy_args, tmp_path, output_path
):
    tensor_deploy_args.output_dir = str(tmp_path / output_path)

    with pytest.raises(ValueError, match="must not overlap"):
        DeepseekV4(tensor_deploy_args)


@pytest.mark.parametrize("output_is_file", [False, True])
def test_tensor_init_rejects_nonempty_or_file_output(
    tensor_deploy_args, tmp_path, output_is_file
):
    output = tmp_path / "output"
    if output_is_file:
        existing = output
    else:
        output.mkdir()
        existing = output / "existing.txt"
    existing.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="must be new or empty"):
        DeepseekV4(tensor_deploy_args)

    assert existing.read_text(encoding="utf-8") == "keep"


def test_validate_deploy_args_requires_a3_structured_int_json(tmp_path):
    path = tmp_path / "layers.json"
    path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": PACKED,
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    args = _args(quant_layers_config=str(path))

    DeepseekV4.validate_deploy_args(args)

    assert args.quant_dtype == "int"
    assert args.deploy_selection.uses_structured_rules


@pytest.mark.parametrize(
    ("platform", "dtype"),
    [
        ("A3", "int"),
        ("ascend950", "int"),
        ("ascend950", "mxfp"),
        ("ascend950", "hifp"),
    ],
)
def test_validate_deploy_args_accepts_dsv4_supported_platform_dtype(platform, dtype):
    selection = DeploySelection((QuantLayerRule(PACKED, QuantSpec(dtype, 8, 8)),))
    args = _args(
        deploy_platform=platform,
        quant_dtype=dtype,
        deploy_selection=selection,
    )

    DeepseekV4.validate_deploy_args(args)

    assert args.quant_dtype == dtype
    assert args.deploy_platform == platform


def test_validate_deploy_args_requires_model_name():
    with pytest.raises(ValueError, match="--model_name is required"):
        DeepseekV4.validate_deploy_args(_args(model_name=""))


def test_validate_deploy_args_empty_scheme_allows_dequant_only(tmp_path):
    path = tmp_path / "dequant_only.json"
    path.write_text(
        json.dumps({"quant_layers": [], "ignore_layers": []}), encoding="utf-8"
    )
    blocked = _args(quant_layers_config=str(path), quant_dtype="")
    with pytest.raises(ValueError, match="allow_quantized_source"):
        DeepseekV4.validate_deploy_args(blocked)

    args = _args(
        quant_layers_config=str(path),
        quant_dtype="",
        allow_quantized_source=True,
    )
    DeepseekV4.validate_deploy_args(args)
    assert args.quant_dtype == ""
    assert args.deploy_selection.uses_structured_rules

    with_source = _args(
        quant_layers_config=str(path),
        quant_dtype="",
        allow_quantized_source=True,
        source_config="source_config.json",
    )
    with pytest.raises(ValueError, match="--source_config.*nonempty"):
        DeepseekV4.validate_deploy_args(with_source)


def test_v4_candidates_selection_and_conversion_policies():
    model = DeepseekV4.__new__(DeepseekV4)
    model.config = {"text_config": {"o_groups": 2, "o_lora_rank": 32}}
    model.args = _args(
        deploy_platform="ascend950",
        quant_dtype="hifp",
        deploy_selection=DeploySelection((_hifp_rule(PLAIN), _hifp_rule(WO_A))),
    )
    assert model.get_deploy_capabilities() == {
        "A3": frozenset({"int"}),
        "ascend950": frozenset({"int", "mxfp", "hifp"}),
    }
    names = {PLAIN, WO_A, PACKED, SHARED, MTP, "embed", "layers.0.attn_norm"}
    assert model.get_deploy_candidates(names) == {PLAIN, WO_A, PACKED, SHARED, MTP}
    model.validate_deploy_selection({PLAIN, WO_A, MTP})
    with pytest.raises(ValueError, match="Unsupported DeepSeek V4"):
        model.validate_deploy_selection({"embed"})

    assert model.unselected_mxfp4_format is FP32
    assert model.hifp8_groups(WO_A, (64, 64)) == 2
    assert model.hifp8_groups(PLAIN, (64, 64)) == 1
    with pytest.raises(ValueError, match="o_groups \\* o_lora_rank"):
        model.hifp8_groups(WO_A, (32, 64))

    model.args = _args(
        quant_dtype="int", deploy_selection=DeploySelection((_rule(PLAIN),))
    )
    assert model.unselected_mxfp4_format is BF16


def test_v4_generic_hifp_workflow_writes_grouped_wo_a_and_strips_metadata(
    tmp_path, monkeypatch
):
    groups, rank, columns = 2, 32, 64
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v4",
                "expert_dtype": "fp4",
                "text_config": {"o_groups": groups, "o_lora_rank": rank},
                "quantization_config": {"quant_method": "fp8"},
            }
        ),
        encoding="utf-8",
    )
    tensors = {
        "layers.0.attn_norm.weight": torch.ones((columns,), dtype=torch.bfloat16),
        f"{PACKED}.weight": torch.full((4, 32), 0x11, dtype=torch.uint8).view(
            torch.int8
        ),
        f"{PACKED}.scale": torch.full((4, 2), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
    }
    for name in (PLAIN, WO_A):
        tensors[f"{name}.weight"] = torch.ones(
            (groups * rank, columns), dtype=torch.float8_e4m3fn
        )
        tensors[f"{name}.scale"] = torch.full((1, 1), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
    save_file(tensors, str(src / SHARD))

    src_cfg = tmp_path / "source_config.json"
    src_cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": "layers.*.attn.*.weight",
                        "role": "mla",
                        "format": {
                            "type": "block_fp8",
                            "block_shape": [128, 128],
                            "scale_encoding": "UE8M0",
                        },
                        "aux": {"block_scale": "{module}.scale"},
                    },
                    {
                        "pattern": "layers.*.ffn.experts.*.w1.weight",
                        "role": "routed_experts",
                        "format": "mxfp4",
                        "aux": {"block_scale": "{module}.scale"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": PLAIN,
                        "quant_dtype": "hifp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                    {
                        "pattern": WO_A,
                        "quant_dtype": "hifp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hifp_impl,
        "hif8_pack",
        lambda weight: (
            torch.full(weight.shape, 7, dtype=torch.uint8),
            torch.arange(1, weight.shape[0] + 1, dtype=torch.float32).view(-1, 1),
        ),
    )

    args = _args(
        trust_remote_code=True,
        model=str(src),
        output_dir=str(dst),
        deploy_platform="ascend950",
        quant_layers_config=str(rules_path),
        source_config=str(src_cfg),
        device="cpu",
        seed=42,
    )
    result = LlmDeployWorkflow(args).run()
    output = load_file(str(dst / SHARD))

    assert output[f"{PLAIN}.weight"].dtype == torch.uint8
    assert output[f"{PLAIN}.weight_scale"].dtype == torch.float32
    assert output[f"{WO_A}.weight"].shape == (groups * rank, columns)
    assert output[f"{WO_A}.weight_scale"].shape == (groups * rank, 1)
    assert torch.equal(
        output[f"{WO_A}.weight_scale"].view(groups, rank),
        output[f"{WO_A}.weight_scale"].view(groups, rank)[0].expand(groups, rank),
    )
    assert output[f"{PACKED}.weight"].dtype == torch.float32
    assert f"{PLAIN}.scale" not in output
    assert f"{WO_A}.scale" not in output
    assert f"{PACKED}.scale" not in output

    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in out_cfg
    assert "expert_dtype" not in out_cfg
    report = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed", report


def test_make_description_marks_hifp_modules():
    names = {f"{PLAIN}.weight", f"{PLAIN}.weight_scale", "norm.weight"}
    plan = SimpleNamespace(
        module_schemes={PLAIN: get_quant_scheme(QuantSpec("hifp", 8, 8))},
        selected_modules=frozenset({PLAIN}),
    )

    description = make_description_from_plan(names, plan)

    assert description[PLAIN + ".weight"] == "W8A8_HIFP8"
    assert description[PLAIN + ".weight_scale"] == "W8A8_HIFP8"
    assert description["norm.weight"] == "FLOAT"


def test_make_description_marks_selected_mtp_modules_as_w8a8_dynamic():
    output_names = {
        f"{MTP}.weight",
        f"{MTP}.weight_scale",
        f"{MTP}.weight_offset",
        "mtp.0.attn.q_norm.weight",
    }
    plan = SimpleNamespace(
        module_schemes={MTP: get_quant_scheme(QuantSpec("int", 8, 8))},
        selected_modules=frozenset({MTP}),
    )

    description = make_description_from_plan(output_names, plan)

    assert description[MTP + ".weight"] == "W8A8_DYNAMIC"
    assert description[MTP + ".weight_scale"] == "W8A8_DYNAMIC"
    assert description[MTP + ".weight_offset"] == "W8A8_DYNAMIC"
    assert description["mtp.0.attn.q_norm.weight"] == "FLOAT"


@pytest.mark.parametrize("ignore", [(), (MTP,)])
def test_v4_requires_single_declared_dtype(ignore):
    selection = DeploySelection((_rule(PLAIN), _hifp_rule(MTP)), ignore)
    args = _args(deploy_platform="ascend950", deploy_selection=selection)
    with pytest.raises(ValueError, match="single.*quant_dtype.*hifp.*int"):
        DeepseekV4.validate_deploy_args(args)


def test_v4_generic_mxfp_mixed_workflow_converts_attn_and_keeps_bf16_mtp(tmp_path):
    rows, cols = 64, 64
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v4",
                "expert_dtype": "fp4",
                "n_routed_experts": 1,
                "quantization_config": {"quant_method": "fp8"},
            }
        ),
        encoding="utf-8",
    )
    tensors = {
        "layers.0.attn_norm.weight": torch.ones((cols,), dtype=torch.bfloat16),
        f"{PLAIN}.weight": torch.ones((rows, cols), dtype=torch.float8_e4m3fn),
        f"{PLAIN}.scale": torch.full((1, 1), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        f"{SHARED}.weight": torch.ones((rows, cols), dtype=torch.float8_e4m3fn),
        f"{SHARED}.scale": torch.full((1, 1), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        f"{PACKED}.weight": torch.full((rows, cols // 2), 0x11, dtype=torch.uint8).view(
            torch.int8
        ),
        f"{PACKED}.scale": torch.full((rows, cols // 32), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        f"{MTP}.weight": torch.ones((rows, cols), dtype=torch.float8_e4m3fn),
        f"{MTP}.scale": torch.full((1, 1), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
    }
    save_file(tensors, str(src / SHARD))

    src_cfg = tmp_path / "source_config.json"
    src_cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": [
                            "layers.*.attn.wq_a.weight",
                            "layers.*.ffn.shared_experts.w1.weight",
                            "mtp.*.attn.wq_a.weight",
                        ],
                        "role": "linear",
                        "format": {
                            "type": "block_fp8",
                            "block_shape": [128, 128],
                            "scale_encoding": "UE8M0",
                        },
                        "aux": {"block_scale": "{module}.scale"},
                    },
                    {
                        "pattern": "layers.*.ffn.experts.*.w1.weight",
                        "role": "routed_experts",
                        "format": "mxfp4",
                        "aux": {"block_scale": "{module}.scale"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {"pattern": PLAIN, "quant_dtype": "mxfp", "w_bits": 8, "a_bits": 8},
                    {
                        "pattern": SHARED,
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                    {
                        "pattern": PACKED,
                        "quant_dtype": "mxfp",
                        "w_bits": 4,
                        "a_bits": 4,
                    },
                ],
                "ignore_layers": ["mtp.*"],
            }
        ),
        encoding="utf-8",
    )

    args = _args(
        trust_remote_code=True,
        model=str(src),
        output_dir=str(dst),
        deploy_platform="ascend950",
        quant_layers_config=str(rules_path),
        source_config=str(src_cfg),
        device="cpu",
        seed=42,
    )
    result = LlmDeployWorkflow(args).run()
    output = load_file(str(dst / SHARD))

    assert output[f"{PLAIN}.weight"].dtype == torch.float8_e4m3fn
    assert output[f"{PLAIN}.weight_scale"].dtype == torch.uint8
    assert output[f"{SHARED}.weight"].dtype == torch.float8_e4m3fn
    assert output[f"{SHARED}.weight_scale"].dtype == torch.uint8
    assert output[f"{PACKED}.weight"].dtype == torch.uint8
    assert output[f"{PACKED}.weight_scale"].dtype == torch.uint8
    assert output[f"{MTP}.weight"].dtype == torch.bfloat16
    assert f"{MTP}.scale" not in output
    assert f"{MTP}.weight_scale" not in output

    desc = json.loads(
        (dst / "quant_model_description.json").read_text(encoding="utf-8")
    )
    assert desc[f"{PLAIN}.weight"] == "W8A8_MXFP8"
    assert desc[f"{SHARED}.weight"] == "W8A8_MXFP8"
    assert desc[f"{PACKED}.weight"] == "W4A4_MXFP4"
    assert desc[f"{MTP}.weight"] == "FLOAT"

    report = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed", report
