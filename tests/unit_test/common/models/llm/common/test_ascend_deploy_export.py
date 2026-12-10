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

import importlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file


def adapt(weight_name, payload, quant_dtype="int"):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    return module.adapt_payload(weight_name, payload, quant_dtype)


def test_dynamic_payload_preserves_weight_and_original_scale():
    weight = torch.tensor([[64, -127], [0, 0]], dtype=torch.int8)
    scale = torch.tensor([[2.0 / 127], [1e-9]], dtype=torch.float32)
    payload = {"x.weight": weight, "x.weight_scale": scale}
    result = adapt("x.weight", payload)
    assert set(result) == {"x.weight", "x.weight_scale", "x.weight_offset"}
    assert result["x.weight"] is weight
    assert result["x.weight_scale"].dtype == torch.bfloat16
    assert result["x.weight_scale"].shape == (2, 1)
    assert torch.equal(result["x.weight_scale"], scale.to(torch.bfloat16))
    assert result["x.weight_offset"].dtype == torch.bfloat16
    assert torch.equal(result["x.weight_offset"], torch.zeros(2, 1))
    assert payload["x.weight_scale"] is scale
    assert scale.dtype == torch.float32
    assert "x.weight_offset" not in payload


def test_mxfp8_payload_preserves_weight_and_e8m0_scale_without_offset():
    weight = torch.ones(2, 64).to(torch.float8_e4m3fn)
    scale = torch.ones(2, 2, dtype=torch.uint8)

    result = adapt(
        "x.weight",
        {"x.weight": weight, "x.weight_scale": scale},
        quant_dtype="mxfp",
    )

    assert set(result) == {"x.weight", "x.weight_scale"}
    assert result["x.weight"] is weight
    assert result["x.weight_scale"] is scale


def test_hifp_payload_is_rejected_by_shared_adapter():
    weight = torch.ones(2, 64, dtype=torch.int8)
    scale = torch.ones(2, 1, dtype=torch.float32)
    # DeepSeek V4.1 exports HIFP through its adapter-specific converter.
    with pytest.raises(ValueError, match="does not support hifp"):
        adapt(
            "x.weight",
            {"x.weight": weight, "x.weight_scale": scale},
            quant_dtype="hifp",
        )


@pytest.mark.parametrize(
    "weight,scale",
    [
        (torch.ones(2, 64), torch.ones(2, 2, dtype=torch.uint8)),
        (
            torch.ones(2, 64).to(torch.float8_e4m3fn),
            torch.ones(2, 2),
        ),
        (
            torch.ones(2, 63).to(torch.float8_e4m3fn),
            torch.ones(2, 2, dtype=torch.uint8),
        ),
        (
            torch.ones(2, 64).to(torch.float8_e4m3fn),
            torch.ones(2, 1, dtype=torch.uint8),
        ),
    ],
)
def test_mxfp8_rejects_invalid_payload_dtype_or_shape(weight, scale):
    with pytest.raises(ValueError, match="x.weight"):
        adapt(
            "x.weight",
            {"x.weight": weight, "x.weight_scale": scale},
            quant_dtype="mxfp",
        )


@pytest.mark.parametrize(
    "weight,scale",
    [
        (torch.ones(2, 3), torch.ones(2, 1)),
        (torch.ones(2, dtype=torch.int8), torch.ones(2, 1)),
        (torch.ones(2, 3, dtype=torch.int8), torch.ones(2)),
        (torch.ones(2, 3, dtype=torch.int8), torch.ones(3, 1)),
        (torch.ones(2, 3, dtype=torch.int8), torch.ones(2, 1, dtype=torch.int32)),
    ],
)
def test_rejects_invalid_payload_dtype_or_shape(weight, scale):
    with pytest.raises(ValueError, match="x.weight"):
        adapt("x.weight", {"x.weight": weight, "x.weight_scale": scale})


@pytest.mark.parametrize(
    "value", [0.0, -1.0, float("nan"), float("inf"), 1e-45, 3.4e38]
)
def test_rejects_scale_invalid_after_bf16_conversion(value):
    with pytest.raises(ValueError, match="scale"):
        adapt(
            "x.weight",
            {
                "x.weight": torch.ones(2, 3, dtype=torch.int8),
                "x.weight_scale": torch.full((2, 1), value),
            },
        )


@pytest.mark.parametrize("extra", [None, "weight_bias", "input_scale", "weight_offset"])
def test_rejects_missing_scale_or_unexpected_payload(extra):
    payload = {"x.weight": torch.ones(2, 3, dtype=torch.int8)}
    if extra:
        payload.update(
            {"x.weight_scale": torch.ones(2, 1), "x." + extra: torch.ones(2, 1)}
        )
    with pytest.raises(ValueError, match="payload"):
        adapt("x.weight", payload)


def test_description_tracks_actual_tensors():
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    names = {
        "x.weight",
        "x.weight_scale",
        "x.weight_offset",
        "x.bias",
        "model.layers.2.eh_proj.weight",
        "model.norm.weight",
    }
    desc = module.make_description(names, frozenset({"x"}))
    assert desc == {
        "version": "1.0.0",
        "model_quant_type": "W8A8_DYNAMIC",
        "metadata": {},
        "group_size": 0,
        "is_rot_used": False,
        "x.weight": "W8A8_DYNAMIC",
        "x.weight_scale": "W8A8_DYNAMIC",
        "x.weight_offset": "W8A8_DYNAMIC",
        "x.bias": "FLOAT",
        "model.layers.2.eh_proj.weight": "FLOAT",
        "model.norm.weight": "FLOAT",
    }


def test_mxfp8_description_tracks_weight_and_scale_without_offset():
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    names = {"x.weight", "x.weight_scale", "x.bias", "model.norm.weight"}

    desc = module.make_description(names, frozenset({"x"}), quant_dtype="mxfp")

    assert desc == {
        "version": "1.0.0",
        "model_quant_type": "W8A8_MXFP8",
        "metadata": {},
        "group_size": 32,
        "optional": {},
        "x.weight": "W8A8_MXFP8",
        "x.weight_scale": "W8A8_MXFP8",
        "x.bias": "FLOAT",
        "model.norm.weight": "FLOAT",
    }


def test_description_from_plan_uses_module_quant_spec():
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        QuantSpec,
    )

    plan = SimpleNamespace(
        module_quant_specs={"x": QuantSpec("mxfp", 8, 8)},
        selected_modules=frozenset({"x"}),
    )

    desc = module.make_description_from_plan(
        {"x.weight", "x.weight_scale", "model.norm.weight"}, plan
    )

    assert desc["model_quant_type"] == "W8A8_MXFP8"
    assert desc["x.weight"] == "W8A8_MXFP8"
    assert desc["model.norm.weight"] == "FLOAT"


@pytest.mark.cpu
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_description_uses_per_module_schemes_without_global_quant_type(
    tmp_path, reverse
):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        QuantSpec,
    )

    specs = [
        ("int8", QuantSpec("int", 8, 8)),
        ("mxfp8", QuantSpec("mxfp", 8, 8)),
        ("mxfp4", QuantSpec("mxfp", 4, 8)),
        ("hifp8", QuantSpec("hifp", 8, 8)),
    ]
    if reverse:
        specs.reverse()
    names = {
        name + suffix for name, _ in specs for suffix in (".weight", ".weight_scale")
    }
    names.update({"int8.weight_offset", "model.norm.weight"})
    plan = SimpleNamespace(
        module_quant_specs=dict(specs), selected_modules=frozenset(dict(specs))
    )

    desc = module.make_description_from_plan(names, plan)

    from amct_pytorch.common.models.llm.common.deployment.schemes import (
        QuantSchemeKey,
        get_quant_scheme,
    )

    first_spec = specs[0][1]
    expected = get_quant_scheme(
        QuantSchemeKey(
            first_spec.quant_dtype,
            first_spec.weight_bits,
            first_spec.activation_bits,
        )
    ).globals_dict()
    expected = {
        **expected,
        "model.norm.weight": "FLOAT",
    }
    expected["group_size"] = max(
        get_quant_scheme(
            QuantSchemeKey(
                spec.quant_dtype,
                spec.weight_bits,
                spec.activation_bits,
            )
        ).group_size
        for _, spec in specs
    )
    for name, quant_type in (
        ("int8", "W8A8_DYNAMIC"),
        ("mxfp8", "W8A8_MXFP8"),
        ("mxfp4", "W4A8_MXFP"),
        ("hifp8", "W8A8_HIFP8"),
    ):
        expected[name + ".weight"] = quant_type
        expected[name + ".weight_scale"] = quant_type
    expected["int8.weight_offset"] = "W8A8_DYNAMIC"
    assert desc == expected

    tensors = {
        "int8.weight": torch.ones(2, 64, dtype=torch.int8),
        "int8.weight_scale": torch.ones(2, 1, dtype=torch.bfloat16),
        "int8.weight_offset": torch.zeros(2, 1, dtype=torch.bfloat16),
        "mxfp8.weight": torch.ones(2, 64).to(torch.float8_e4m3fn),
        "mxfp8.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
        "mxfp4.weight": torch.ones(2, 32, dtype=torch.uint8),
        "mxfp4.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
        "hifp8.weight": torch.ones(2, 64, dtype=torch.uint8),
        "hifp8.weight_scale": torch.ones(2, 1),
        "model.norm.weight": torch.ones(2, 64, dtype=torch.bfloat16),
    }
    save_file(tensors, str(tmp_path / "one.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(
                        tensor.numel() * tensor.element_size()
                        for tensor in tensors.values()
                    )
                },
                "weight_map": dict.fromkeys(tensors, "one.safetensors"),
            }
        )
    )
    (tmp_path / "quant_model_description.json").write_text(json.dumps(desc))
    validation = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    ).validate_artifacts(tmp_path, plan)
    assert validation["status"] == "passed"


def test_mixed_non_mxfp_description_uses_scheme_group_size():
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        QuantSpec,
    )

    plan = SimpleNamespace(
        module_quant_specs={
            "int8": QuantSpec("int", 8, 8),
            "hifp8": QuantSpec("hifp", 8, 8),
        },
        selected_modules=frozenset({"int8", "hifp8"}),
    )

    description = module.make_description_from_plan(
        {
            "int8.weight",
            "int8.weight_scale",
            "int8.weight_offset",
            "hifp8.weight",
            "hifp8.weight_scale",
        },
        plan,
    )

    assert description["group_size"] == 0


def test_mxfp8_description_rejects_weight_offset():
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    names = {"x.weight", "x.weight_scale", "x.weight_offset"}

    with pytest.raises(ValueError, match="weight_offset"):
        module.make_description(names, frozenset({"x"}), quant_dtype="mxfp")


@pytest.mark.parametrize("missing", ["weight", "weight_scale", "weight_offset"])
def test_description_rejects_incomplete_selected_payload(missing):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    names = {"x.weight", "x.weight_scale", "x.weight_offset"} - {"x." + missing}
    with pytest.raises(ValueError, match="missing"):
        module.make_description(names, frozenset({"x"}))
