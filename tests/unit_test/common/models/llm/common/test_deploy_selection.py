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

"""Deploy-only selection schema, glob semantics and argument contract."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    build_tensor_deploy_plan,
    load_deploy_selection,
    match_deploy_modules,
    prepare_deploy_args,
    validate_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import get_quant_scheme
from amct_pytorch.quantization.bit_policy import BitPolicy

STANDARD_BF16_SOURCE_CONFIG = (
    Path(__file__).resolve().parents[6]
    / "amct_pytorch/configs/deploy/common/source_standard_bf16.json"
)


def _structured_rules(*patterns, quant_dtype="int"):
    return tuple(
        QuantLayerRule(pattern, QuantSpec(quant_dtype, 8, 8)) for pattern in patterns
    )


def test_tensor_validation_requires_json_for_tensor_deploy():
    args = SimpleNamespace(
        model_name="deepseek_v4", granularity="tensor", quant_dtype=""
    )
    with pytest.raises(ValueError, match="requires --quant_layers_config"):
        prepare_deploy_args(args)


def test_tensor_validation_rejects_prebuilt_legacy_selection():
    args = SimpleNamespace(
        model_name="qwen3_5",
        granularity="tensor",
        quant_dtype="int",
        quant_layers_config=None,
        deploy_selection=DeploySelection(("model.layers.*.mlp.down_proj",)),
    )
    with pytest.raises(ValueError, match="quant_layers_config"):
        prepare_deploy_args(args)


def test_tensor_validation_requires_source_config(tmp_path):
    config = tmp_path / "selection.json"
    config.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "model.layers.*.mlp.down_proj",
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    args = SimpleNamespace(
        model_name="qwen3_5",
        granularity="tensor",
        quant_dtype="",
        quant_layers_config=str(config),
    )
    with pytest.raises(ValueError, match="requires --source_config"):
        prepare_deploy_args(args)

    args.source_config = str(tmp_path / "missing_source_config.json")
    with pytest.raises(ValueError, match="--source_config must be an existing file"):
        prepare_deploy_args(args)


def test_tensor_validation_rejects_legacy_json_rules(tmp_path):
    config = tmp_path / "selection.json"
    config.write_text(json.dumps({"quant_layers": ["model.layers.*"]}))
    args = SimpleNamespace(
        model_name="qwen3_5",
        granularity="tensor",
        quant_dtype="int",
        quant_layers_config=str(config),
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
    )
    with pytest.raises(ValueError, match="structured rules"):
        prepare_deploy_args(args)


def test_prepare_deploy_args_leaves_model_specific_dtype_to_adapter(tmp_path):
    config = tmp_path / "selection.json"
    config.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "model.layers.*.mlp.down_proj",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    args = SimpleNamespace(
        model_name="deepseek_v4_1",
        granularity="tensor",
        quant_dtype="",
        deploy_platform="ascend950",
        quant_layers_config=str(config),
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
    )

    prepare_deploy_args(args)

    assert args.quant_dtype == ""
    assert args.deploy_selection.uses_structured_rules


@pytest.mark.cpu
@pytest.mark.parametrize("invalid", [{"output_dtype": "fp32"}, {"quant_layers": ["*"]}])
def test_bf16_selection_rejects_invalid_fields(tmp_path, invalid):
    config = tmp_path / "rules.json"
    config.write_text(
        json.dumps({"mode": "dequantize", "output_dtype": "bf16", **invalid})
    )
    with pytest.raises(ValueError, match="requires only mode and output_dtype=bf16"):
        load_deploy_selection(config)


@pytest.mark.parametrize("quant_dtype", ["hifp", "hifp8"])
def test_tensor_hifp_requires_json(quant_dtype):
    with pytest.raises(ValueError, match="requires --quant_layers_config"):
        prepare_deploy_args(
            SimpleNamespace(granularity="tensor", quant_dtype=quant_dtype)
        )


@pytest.mark.parametrize("platform", ["ascend950", "A3"])
def test_tensor_hifp_validates_platform_with_structured_json(tmp_path, platform):
    config = tmp_path / "selection.json"
    pattern = "model.layers.*.mlp.down_proj"
    config.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": pattern,
                        "quant_dtype": "hifp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        granularity="tensor",
        quant_dtype="",
        deploy_platform=platform,
        quant_layers_config=str(config),
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
    )

    if platform == "A3":
        with pytest.raises(ValueError, match="does not support quant_dtype"):
            prepare_deploy_args(args)
    else:
        prepare_deploy_args(args)
        assert args.deploy_selection.quant_layers == _structured_rules(
            pattern, quant_dtype="hifp"
        )
        assert args.quant_dtype == ""


def test_load_preserves_legacy_string_rules_for_model_adapters(tmp_path):
    path = tmp_path / "layers.json"
    path.write_text(json.dumps({"quant_layers": ["model.*", "model.*"]}))
    assert load_deploy_selection(path) == DeploySelection(("model.*",), ())


def test_load_structured_quant_rules(tmp_path):
    path = tmp_path / "layers.json"
    path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "model.layers.*.self_attn.q_proj",
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                    {
                        "pattern": "model.layers.*.mlp.down_proj",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                ],
                "ignore_layers": ["model.layers.1.*"],
            }
        )
    )

    assert load_deploy_selection(path) == DeploySelection(
        (
            QuantLayerRule("model.layers.*.self_attn.q_proj", QuantSpec("int", 8, 8)),
            QuantLayerRule("model.layers.*.mlp.down_proj", QuantSpec("mxfp", 8, 8)),
        ),
        ("model.layers.1.*",),
    )


@pytest.mark.parametrize(
    "filename,quant_dtype",
    [
        ("qwen3_6/qwen3_6_w8a8_int.json", "int"),
        ("qwen3_6/qwen3_6_w8a8_mxfp8.json", "mxfp"),
        ("qwen3_6_moe/qwen3_6_moe_w8a8_int.json", "int"),
        ("qwen3_6_moe/qwen3_6_moe_w8a8_mxfp8.json", "mxfp"),
    ],
)
def test_qwen3_6_linear_attention_configs_select_only_linear_projections(
    filename, quant_dtype
):
    import amct_pytorch

    config_path = (
        Path(amct_pytorch.__file__).parent / "configs" / "deploy" / "qwen" / filename
    )
    selection = load_deploy_selection(config_path)
    linear_patterns = {
        "model.language_model.layers.*.linear_attn." + projection
        for projection in (
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
        )
    }

    assert selection.uses_structured_rules
    assert {
        rule.pattern for rule in selection.quant_layers if "linear_attn" in rule.pattern
    } == linear_patterns
    assert all(
        rule.quant_spec == QuantSpec(quant_dtype, 8, 8)
        for rule in selection.quant_layers
    )
    assert "model.language_model.layers.*.linear_attn.*" not in selection.ignore_layers


def test_structured_tensor_args_do_not_require_global_dtype_or_bit_policy(tmp_path):
    path = tmp_path / "layers.json"
    path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "model.language_model.layers.*.mlp.gate_proj",
                        "quant_dtype": "mxfp",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    args = SimpleNamespace(
        deploy_platform="ascend950",
        model_name="qwen3_6",
        granularity="tensor",
        quant_dtype=None,
        quant_layers_config=str(path),
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
        bit_config=None,
        algos=[],
    )

    prepare_deploy_args(args)

    assert args.deploy_selection.uses_structured_rules
    assert not hasattr(args, "bit_policy")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("algos", ["lwc"]),
        ("attn_linear_param_dir", "params"),
        ("attn_cache_param_dir", "params"),
        ("moe_mlp_param_dir", "params"),
    ],
)
def test_prepare_deploy_args_rejects_ptq_only_arguments(tmp_path, field, value):
    path = tmp_path / "layers.json"
    path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "model.layers.*.mlp.gate_proj",
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    args = SimpleNamespace(
        deploy_platform="ascend950",
        model_name="qwen3_6",
        granularity="tensor",
        quant_layers_config=str(path),
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
        **{field: value},
    )

    with pytest.raises(ValueError, match=f"does not consume --{field}"):
        prepare_deploy_args(args)


@pytest.mark.parametrize(
    "rule, message",
    [
        (
            {"quant_dtype": "int", "w_bits": 8, "a_bits": 8},
            "pattern",
        ),
        (
            {"pattern": "model.*", "w_bits": 8, "a_bits": 8},
            "quant_dtype",
        ),
        (
            {
                "pattern": "model.*",
                "quant_dtype": "fp8",
                "w_bits": 8,
                "a_bits": 8,
            },
            "quant_dtype",
        ),
        (
            {
                "pattern": "model.*",
                "quant_dtype": [],
                "w_bits": 8,
                "a_bits": 8,
            },
            "quant_dtype",
        ),
        (
            {
                "pattern": "model.*",
                "quant_dtype": "int",
                "w_bits": True,
                "a_bits": 8,
            },
            "w_bits",
        ),
        (
            {
                "pattern": "model.*.weight",
                "quant_dtype": "int",
                "w_bits": 8,
                "a_bits": 8,
            },
            "weight",
        ),
        (
            {
                "pattern": "model.*",
                "quant_dtype": "int",
                "w_bits": 8,
                "a_bits": 8,
                "group_size": 128,
            },
            "group_size",
        ),
    ],
)
def test_reject_invalid_structured_quant_rule(tmp_path, rule, message):
    path = tmp_path / "layers.json"
    path.write_text(json.dumps({"quant_layers": [rule]}))

    with pytest.raises(ValueError, match=message):
        load_deploy_selection(path)


def test_reject_mixed_legacy_and_structured_quant_rules(tmp_path):
    path = tmp_path / "layers.json"
    path.write_text(
        json.dumps(
            {
                "quant_layers": [
                    "model.layers.*.self_attn.q_proj",
                    {
                        "pattern": "model.layers.*.mlp.down_proj",
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    },
                ]
            }
        )
    )

    with pytest.raises(ValueError, match="same schema"):
        load_deploy_selection(path)


@pytest.mark.parametrize(
    "data",
    [
        [],
        {},
        {"quant_layers": "*"},
        {"quant_layers": [1]},
        {"quant_layers": [" "]},
        {"quant_layers": ["*"], "ignore_layers": None},
        {"quant_layers": ["*"], "ignore_layers": [False]},
        {"quant_layers": ["*"], "ignored_layers": []},
    ],
)
def test_reject_invalid_schema(tmp_path, data):
    path = tmp_path / "layers.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="quant_layers|ignore_layers|fields|object"):
        load_deploy_selection(path)


def test_empty_quant_layers_is_dequant_only_selection(tmp_path):
    path = tmp_path / "dequant_only.json"
    path.write_text(json.dumps({"quant_layers": [], "ignore_layers": []}))
    selection = load_deploy_selection(path)
    assert selection.quant_layers == ()
    assert selection.uses_structured_rules is True


def test_invalid_json_reports_source(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{")
    with pytest.raises(ValueError, match="broken.json"):
        load_deploy_selection(path)


def test_missing_file_reports_source(tmp_path):
    with pytest.raises(ValueError, match="missing.json"):
        load_deploy_selection(tmp_path / "missing.json")


def test_ignore_precedence_and_raw_match_counts():
    names = {"model.layers.0.q", "model.layers.78.q", "model.norm"}
    rules = DeploySelection(
        _structured_rules("model.layers.*.q"),
        ("model.layers.78.*", "model.norm"),
    )
    selected, counts = match_deploy_modules(names, rules)
    assert selected == {"model.layers.0.q"}
    assert counts == {"model.layers.*.q": 2, "model.layers.78.*": 1, "model.norm": 1}


def test_full_case_sensitive_glob_and_question_mark():
    names = {
        "model.layers.0.q",
        "model.layers.10.q",
        "MODEL.layers.0.q",
        "prefix.model.layers.0.q",
    }
    selected, _ = match_deploy_modules(
        names, DeploySelection(_structured_rules("model.layers.?.q"), ())
    )
    assert selected == {"model.layers.0.q"}


@pytest.mark.parametrize(
    "rules",
    [
        DeploySelection(_structured_rules("missing.*"), ()),
        DeploySelection(_structured_rules("model.*", "missing.*"), ("missing.*",)),
    ],
)
def test_unmatched_rule_is_an_error(rules):
    with pytest.raises(ValueError, match="missing"):
        match_deploy_modules({"model.q"}, rules)


def test_empty_final_selection_is_an_error():
    with pytest.raises(ValueError, match="No modules"):
        match_deploy_modules(
            {"model.q"}, DeploySelection(_structured_rules("*"), ("*",))
        )


def test_duplicate_rules_do_not_double_count():
    with pytest.raises(ValueError, match="multiple quant_layers patterns"):
        match_deploy_modules(
            {"model.q"}, DeploySelection(_structured_rules("*", "*"), ())
        )


def _module_policy():
    return BitPolicy(
        {group: {"w_bits": 8, "a_bits": 8} for group in ("attn-linear", "mlp", "moe")}
    )


def test_public_plan_resolves_ignore_and_explicit_bits():
    import amct_pytorch.common.models.llm.common.deployment.deploy_selection as selection

    names = [
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.mlp.experts.0.up_proj",
        "lm_head",
    ]
    weights = {name + ".weight": "one.safetensors" for name in names}
    weights[names[0] + ".bias"] = "one.safetensors"
    plan = selection.build_tensor_deploy_plan(
        weights, DeploySelection(_structured_rules("*"), ("lm_head",))
    )
    assert plan.quant_layers == {name: 8 for name in names[:2]}
    assert plan.selected_weight_keys == {name + ".weight" for name in names[:2]}
    assert plan.ignored_modules == {"lm_head"}
    assert plan.unselected_weight_modules == {"lm_head"}
    assert plan.module_bits[names[0]] == (8, 8)


def test_structured_plan_resolves_per_module_schemes_without_bit_policy():
    q_proj = "model.layers.0.self_attn.q_proj"
    down_proj = "model.layers.0.mlp.down_proj"
    selection = DeploySelection(
        (
            QuantLayerRule("*.self_attn.q_proj", QuantSpec("int", 8, 8)),
            QuantLayerRule("*.mlp.down_proj", QuantSpec("mxfp", 8, 8)),
        )
    )

    plan = build_tensor_deploy_plan(
        {
            q_proj + ".weight": "one.safetensors",
            down_proj + ".weight": "one.safetensors",
        },
        selection,
    )

    assert plan.module_schemes == {
        q_proj: get_quant_scheme(QuantSpec("int", 8, 8)),
        down_proj: get_quant_scheme(QuantSpec("mxfp", 8, 8)),
    }
    assert plan.module_bits == {q_proj: (8, 8), down_proj: (8, 8)}
    assert plan.quant_layers == {q_proj: 8, down_proj: 8}


def test_structured_plan_rejects_overlapping_quant_rules():
    name = "model.layers.0.self_attn.q_proj"
    selection = DeploySelection(
        (
            QuantLayerRule("model.layers.*.self_attn.*", QuantSpec("int", 8, 8)),
            QuantLayerRule("*.q_proj", QuantSpec("int", 8, 8)),
        )
    )

    with pytest.raises(ValueError, match="multiple quant_layers patterns.*q_proj"):
        build_tensor_deploy_plan({name + ".weight": "one.safetensors"}, selection)


def test_structured_plan_ignore_precedence_suppresses_quant_rule_overlap():
    selected = "model.layers.0.self_attn.q_proj"
    ignored = "model.layers.1.self_attn.q_proj"
    selection = DeploySelection(
        (
            QuantLayerRule("model.layers.*.self_attn.*", QuantSpec("int", 8, 8)),
            QuantLayerRule("model.layers.1.*", QuantSpec("mxfp", 8, 8)),
        ),
        ("model.layers.1.*",),
    )

    plan = build_tensor_deploy_plan(
        {
            selected + ".weight": "one.safetensors",
            ignored + ".weight": "one.safetensors",
        },
        selection,
    )

    assert plan.module_schemes == {selected: get_quant_scheme(QuantSpec("int", 8, 8))}
    assert plan.ignored_modules == {ignored}


def test_structured_plan_rejects_unsupported_int_w4a8_spec():
    name = "model.layers.0.self_attn.q_proj"

    with pytest.raises(ValueError, match="W8A8"):
        build_tensor_deploy_plan(
            {name + ".weight": "one.safetensors"},
            DeploySelection((QuantLayerRule(name, QuantSpec("int", 4, 8)),)),
        )


def test_missing_group_is_not_implicit_16_or_global_fallback():
    import amct_pytorch.common.models.llm.common.deployment.deploy_selection as selection

    with pytest.raises(ValueError, match="structured"):
        selection.build_tensor_deploy_plan(
            {"model.layers.0.self_attn.o_proj.weight": "x"},
            DeploySelection(("*",)),
        )


@pytest.mark.parametrize(
    "ignore,quant, status",
    [
        (("model.layers.2.*",), ("model.layers.*.self_attn.o_proj",), "fully_ignored"),
        ((), ("model.layers.0.*",), "not_selected"),
        ((), ("model.layers.*.self_attn.o_proj",), "selected"),
        (
            ("model.layers.2.eh_proj",),
            ("model.layers.*.self_attn.o_proj",),
            "partially_ignored",
        ),
    ],
)
def test_mtp_report_does_not_change_selection(ignore, quant, status):
    import amct_pytorch.common.models.llm.common.deployment.deploy_selection as selection

    weights = {
        name + ".weight": "x"
        for name in (
            "model.layers.0.self_attn.o_proj",
            "model.layers.2.self_attn.o_proj",
            "model.layers.2.eh_proj",
        )
    }
    plan = selection.build_tensor_deploy_plan(
        weights,
        DeploySelection(_structured_rules(*quant), ignore),
        config=SimpleNamespace(num_hidden_layers=2, num_nextn_predict_layers=1),
    )
    assert plan.mtp.status == status
    assert ("model.layers.2.self_attn.o_proj" in plan.selected_modules) == (
        status in {"selected", "partially_ignored"}
    )
    assert len(plan.mtp.modules) == 2


def test_mtp_report_supports_nested_dict_text_config_and_language_model_prefix():
    import amct_pytorch.common.models.llm.common.deployment.deploy_selection as selection

    weights = {
        "model.language_model.layers.0.mlp.gate_proj.weight": "x",
        "model.language_model.layers.2.mlp.gate_proj.weight": "x",
        "model.language_model.layers.2.eh_proj.weight": "x",
    }
    plan = selection.build_tensor_deploy_plan(
        weights,
        DeploySelection(
            _structured_rules("model.language_model.layers.0.mlp.gate_proj"),
            ("model.language_model.layers.2.*",),
        ),
        config={
            "model_type": "glm5_next",
            "text_config": {
                "num_hidden_layers": 2,
                "num_nextn_predict_layers": 1,
            },
        },
    )
    assert plan.mtp.modules == frozenset(
        {
            "model.language_model.layers.2.mlp.gate_proj",
            "model.language_model.layers.2.eh_proj",
        }
    )
    assert plan.mtp.status == "fully_ignored"
    assert not plan.mtp.selected


def test_no_mtp_and_nonweight_selection_rejected():
    import amct_pytorch.common.models.llm.common.deployment.deploy_selection as selection

    weights = {"model.layers.0.self_attn.o_proj.weight": "x"}
    plan = selection.build_tensor_deploy_plan(
        weights, DeploySelection(_structured_rules("*"))
    )
    assert plan.mtp.status == "not_present"
    with pytest.raises(ValueError, match="weight"):
        selection.build_tensor_deploy_plan(
            {"model.layers.0.self_attn.o_proj.bias": "x"},
            DeploySelection(_structured_rules("*")),
        )


def test_mtp_log_distinguishes_planned_and_exported_with_bits():
    import amct_pytorch.common.models.llm.common.deployment.deploy_selection as selection

    messages = []
    sink = selection.logger.add(
        lambda message: messages.append(str(message)), format="{message}"
    )
    name = "model.layers.2.self_attn.o_proj"
    report = selection.MtpSelectionReport(
        frozenset({name}), frozenset(), frozenset({name})
    )
    try:
        selection.log_mtp_selection(report, module_bits={name: (8, 8)})
        selection.log_mtp_selection(
            report,
            phase="exported",
            quantized_modules={name},
            module_bits={name: (8, 8)},
        )
    finally:
        selection.logger.remove(sink)
    assert "planned" in messages[0] and "quantized=0" in messages[0]
    assert "exported" in messages[1] and "quantized=1" in messages[1]
    assert "(8, 8)" in messages[0] and name in messages[0]


def test_unmatched_ignore_warns_and_is_recorded_without_changing_selection():
    import amct_pytorch.common.models.llm.common.deployment.deploy_selection as selection

    name = "model.layers.0.self_attn.o_proj"
    absent = "model.layers.*.shared_head.head"
    messages = []
    sink = selection.logger.add(
        lambda message: messages.append(str(message)), format="{level}: {message}"
    )
    try:
        plan = selection.build_tensor_deploy_plan(
            {name + ".weight": "x"},
            DeploySelection(_structured_rules(name), (absent,)),
        )
    finally:
        selection.logger.remove(sink)
    assert plan.quant_layers == {name: 8}
    assert plan.ignored_modules == frozenset()
    assert plan.unmatched_ignore_patterns == {absent}
    assert plan.match_counts[absent] == 0
    assert any(
        "WARNING" in message and "ignore_layers" in message and absent in message
        for message in messages
    )


def test_ascend_plan_requires_adapter_capabilities():
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        validate_tensor_deploy_plan,
    )

    with pytest.raises(ValueError, match="Deployment.*adapter.*get_deploy_candidates"):
        validate_tensor_deploy_plan(SimpleNamespace(), {}, SimpleNamespace())


def test_ascend_plan_accepts_mixed_quant_dtypes_before_export():
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        validate_tensor_deploy_plan,
    )

    names = {
        "model.layers.0.self_attn.q_proj": QuantSpec("int", 8, 8),
        "model.layers.0.mlp.down_proj": QuantSpec("mxfp", 8, 8),
    }
    plan = build_tensor_deploy_plan(
        {name + ".weight": "one.safetensors" for name in names},
        DeploySelection(
            tuple(QuantLayerRule(name, spec) for name, spec in names.items())
        ),
    )
    adapter = SimpleNamespace(
        args=SimpleNamespace(deploy_platform="ascend950"),
        get_deploy_candidates=lambda module_names: module_names,
        validate_deploy_selection=lambda selected: None,
    )

    resolved = validate_tensor_deploy_plan(
        plan,
        {name + ".weight": "one.safetensors" for name in names},
        adapter,
    )
    assert {
        name: scheme.spec for name, scheme in resolved.module_schemes.items()
    } == names


@pytest.mark.parametrize(
    "platform, quant_dtype, message",
    [
        ("A3", "mxfp", "quant_dtype values"),
        ("A2", "int", "does not support Deployment platform"),
    ],
)
def test_ascend_plan_rejects_unsupported_platform_contract(
    platform, quant_dtype, message
):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        validate_tensor_deploy_plan,
    )

    name = "model.layers.0.self_attn.q_proj"
    plan = build_tensor_deploy_plan(
        {name + ".weight": "one.safetensors"},
        DeploySelection((QuantLayerRule(name, QuantSpec(quant_dtype, 8, 8)),)),
    )
    adapter = SimpleNamespace(
        args=SimpleNamespace(deploy_platform=platform),
        get_deploy_capabilities=lambda: {"A3": frozenset({"int"})},
        get_deploy_candidates=lambda module_names: module_names,
        validate_deploy_selection=lambda selected: None,
    )

    with pytest.raises(ValueError, match=message):
        validate_tensor_deploy_plan(
            plan, {name + ".weight": "one.safetensors"}, adapter
        )


def test_selected_rules_share_registered_scheme_and_exclude_ignored_spec():
    spec = QuantSpec("int", 8, 8)
    selection = DeploySelection(
        (
            QuantLayerRule("a.*", spec),
            QuantLayerRule("b", QuantSpec("int", 8, 8)),
            QuantLayerRule("c", QuantSpec("mxfp", 4, 4)),
        ),
        ignore_layers=("c",),
    )
    deploy_plan = build_tensor_deploy_plan(
        dict.fromkeys(("a.0.weight", "b.weight", "c.weight"), "one.safetensors"),
        selection,
    )
    assert deploy_plan.selected_modules == {"a.0", "b"}
    assert deploy_plan.selected_weight_keys == {"a.0.weight", "b.weight"}
    assert (
        deploy_plan.module_schemes["a.0"]
        is deploy_plan.module_schemes["b"]
        is get_quant_scheme(spec)
    )
    assert deploy_plan.match_counts["c"] == 1
    assert deploy_plan.ignored_modules == deploy_plan.unselected_weight_modules == {"c"}


def test_configured_schemes_preserve_first_use_and_include_ignored(monkeypatch):
    from amct_pytorch.common.models.llm.common.deployment import schemes

    first = QuantSpec("mxfp", 4, 8)
    second = QuantSpec("mxfp", 4, 4)
    selection = DeploySelection(
        (
            QuantLayerRule("a", first),
            QuantLayerRule("b", second),
            QuantLayerRule("c", first),
        ),
        ignore_layers=("b",),
    )
    lookups = []

    def lookup(spec):
        lookups.append(spec)
        return get_quant_scheme(spec)

    monkeypatch.setattr(schemes, "get_quant_scheme", lookup)
    declared = schemes.configured_schemes(selection)
    assert lookups == [first, second]
    assert declared == (get_quant_scheme(first), get_quant_scheme(second))
    assert schemes.validate_selection_quant_scheme(selection) is None
    assert schemes.validate_platform_quant_scheme(selection, "ascend950") is None
    plan = build_tensor_deploy_plan(
        dict.fromkeys(("a.weight", "b.weight", "c.weight"), "one"), selection
    )
    assert schemes.effective_schemes(plan.module_schemes.values()) == (declared[0],)


@pytest.mark.parametrize(
    ("dtype", "activation"),
    [("int", 4), ("int", 8), ("hifp", 8)],
)
@pytest.mark.parametrize("position", [0, 1, 2])
def test_invalid_declaration_rejected_even_when_ignored(dtype, activation, position):
    from amct_pytorch.common.models.llm.common.deployment import schemes

    rules = list(_structured_rules("a", "b"))
    rules.insert(position, QuantLayerRule("skip", QuantSpec(dtype, 4, activation)))
    selection = DeploySelection(tuple(rules), ignore_layers=("skip",))
    message = (
        rf"quant_layers\[{position}\].*skip.*Unsupported deployment quantization scheme"
    )
    with pytest.raises(ValueError, match=message):
        schemes.validate_selection_quant_scheme(selection)
    with pytest.raises(ValueError, match=message):
        schemes.validate_platform_quant_scheme(selection, "ascend950")
    with pytest.raises(ValueError, match=message):
        build_tensor_deploy_plan(
            {"a.weight": "one", "b.weight": "one", "skip.weight": "one"}, selection
        )


def test_platform_checks_all_dtypes_before_registry_even_for_ignored_rules(tmp_path):
    config = tmp_path / "selection.json"
    config.write_text(
        json.dumps(
            {
                "quant_layers": [
                    {"pattern": "a", "quant_dtype": "int", "w_bits": 4, "a_bits": 8},
                    {"pattern": "b", "quant_dtype": "mxfp", "w_bits": 4, "a_bits": 4},
                ],
                "ignore_layers": ["b"],
            }
        )
    )
    args = SimpleNamespace(
        granularity="tensor",
        quant_layers_config=config,
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
    )
    with pytest.raises(ValueError, match=r"quant_layers\[1\].*b.*A3.*mxfp"):
        prepare_deploy_args(args)
    assert not getattr(args, "_deploy_args_prepared", False)
    args.deploy_platform = "ascend950"
    with pytest.raises(
        ValueError, match=r"quant_layers\[0\].*a.*Unsupported deployment"
    ):
        prepare_deploy_args(args)


def test_first_invalid_declaration_precedes_module_matching():
    selection = DeploySelection(
        (
            QuantLayerRule("keep", QuantSpec("int", 8, 8)),
            QuantLayerRule("absent", QuantSpec("int", 4, 8)),
            QuantLayerRule("later", QuantSpec("hifp", 4, 8)),
        )
    )
    with pytest.raises(
        ValueError, match=r"quant_layers\[1\].*absent.*Unsupported deployment"
    ):
        build_tensor_deploy_plan({"keep.weight": "one"}, selection)


def test_structured_plan_accepts_weight_packed_mxfp4_modules():
    up_proj = "model.layers.0.mlp.up_proj"
    selection = DeploySelection(
        (QuantLayerRule("*.mlp.up_proj", QuantSpec("hifp", 4, 4)),)
    )
    plan = build_tensor_deploy_plan(
        {
            up_proj + ".weight_packed": "one.safetensors",
            up_proj + ".weight_scale": "one.safetensors",
        },
        selection,
    )
    assert plan.module_quant_specs == {up_proj: QuantSpec("hifp", 4, 4)}
    assert plan.selected_weight_keys == {up_proj + ".weight"}
    assert plan.selected_modules == {up_proj}


def test_source_config_rejects_empty_quant_layers_even_with_allow_quantized_source(
    tmp_path,
):
    config = tmp_path / "dequant_only.json"
    config.write_text(json.dumps({"quant_layers": [], "ignore_layers": []}))
    args = SimpleNamespace(
        granularity="tensor",
        quant_layers_config=config,
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
        allow_quantized_source=True,
    )
    with pytest.raises(ValueError, match="source_config.*nonempty quant_layers"):
        prepare_deploy_args(args)


def test_mtp_report_recognizes_model_mtp_layers_prefix():
    weight_map = {
        "model.layers.0.mlp.down_proj.weight": "one.safetensors",
        "model.mtp_layers.0.mlp.down_proj.weight": "one.safetensors",
    }
    selection = DeploySelection(
        (QuantLayerRule("*.mlp.down_proj", QuantSpec("int", 8, 8)),),
        ("model.mtp_layers.*",),
    )
    plan = build_tensor_deploy_plan(weight_map, selection)
    assert plan.mtp.modules == frozenset({"model.mtp_layers.0.mlp.down_proj"})
    assert plan.mtp.status == "fully_ignored"

    unignored = DeploySelection(
        (QuantLayerRule("*.mlp.down_proj", QuantSpec("int", 8, 8)),)
    )
    selected_plan = build_tensor_deploy_plan(weight_map, unignored)
    assert selected_plan.mtp.selected == frozenset({"model.mtp_layers.0.mlp.down_proj"})
    adapter = SimpleNamespace(
        args=SimpleNamespace(deploy_platform="A3"),
        get_deploy_candidates=lambda names: set(names),
        validate_deploy_selection=lambda selected: None,
    )
    with pytest.raises(ValueError, match="MTP quantization is not supported"):
        validate_tensor_deploy_plan(selected_plan, weight_map, adapter)
