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

from types import SimpleNamespace

import pytest

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    prepare_deploy_args,
    validate_deploy_cli_args,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    QUANT_SCHEMES,
    QuantSpec,
    get_quant_scheme,
    resolve_deploy_platform,
    validate_platform_quant_scheme,
    validate_selection_quant_scheme,
)


def test_deployment_modules_are_available_from_new_path():
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        make_description_from_plan as description,
    )
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        QuantSpec as SelectionSpec,
    )

    assert callable(description)
    assert SelectionSpec is QuantSpec


def test_missing_deploy_platform_defaults_to_a3():
    assert resolve_deploy_platform(None) == "A3"
    assert resolve_deploy_platform("") == "A3"
    assert resolve_deploy_platform("ascend950") == "ascend950"


@pytest.mark.parametrize(
    "key, model_quant_type",
    [
        (QuantSpec("int", 8, 8), "W8A8_DYNAMIC"),
        (QuantSpec("mxfp", 8, 8), "W8A8_MXFP8"),
        (QuantSpec("mxfp", 4, 4), "W4A4_MXFP4"),
        (QuantSpec("hifp", 8, 8), "W8A8_HIFP8"),
        (QuantSpec("hifp", 4, 4), "W4A4_HIFP4"),
    ],
)
def test_supported_ascend_scheme_has_vllm_metadata(key, model_quant_type):
    scheme = get_quant_scheme(key)

    assert scheme is QUANT_SCHEMES[key]
    assert scheme.spec == key
    assert hash(scheme.spec) == hash(key)
    assert (scheme.quant_dtype, scheme.weight_bits, scheme.activation_bits) == (
        key.quant_dtype,
        key.weight_bits,
        key.activation_bits,
    )
    assert scheme.model_quant_type == model_quant_type
    assert scheme.globals_dict()["model_quant_type"] == model_quant_type


@pytest.mark.parametrize(
    "key",
    [
        QuantSpec("fp", 8, 8),
        QuantSpec("int", 4, 8),
        QuantSpec("hifp", 4, 8),
    ],
)
def test_unsupported_ascend_scheme_is_rejected(key):
    with pytest.raises(ValueError, match="Unsupported deployment quantization scheme"):
        get_quant_scheme(key)


def test_prepare_deploy_args_requires_existing_tensor_json_file(tmp_path):
    args = SimpleNamespace(
        deploy_format="ascend",
        granularity="tensor",
        quant_layers_config=str(tmp_path / "missing.json"),
    )

    with pytest.raises(ValueError, match="existing file"):
        prepare_deploy_args(args)


def test_cli_validator_does_not_require_global_quant_dtype(tmp_path):
    path = tmp_path / "layers.json"
    path.write_text("{}", encoding="utf-8")
    source_path = tmp_path / "source.json"
    source_path.write_text("{}", encoding="utf-8")
    args = SimpleNamespace(
        deploy_format="ascend",
        granularity="tensor",
        quant_layers_config=str(path),
        source_config=str(source_path),
        quant_dtype="",
    )

    validate_deploy_cli_args(args)


def test_empty_selection_scheme_helpers_return_none():
    empty = DeploySelection((), ())
    assert validate_selection_quant_scheme(empty) is None
    assert validate_platform_quant_scheme(empty, "ascend950") is None


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"quant_target": None}, "Block deployment requires --quant_target"),
        ({"quant_dtype": None}, "Block deployment requires --quant_dtype"),
        ({"granularity": "model"}, "block or tensor"),
    ],
)
def test_prepare_deploy_args_rejects_invalid_recipe(overrides, match):
    args = SimpleNamespace(
        granularity="block",
        quant_target=["attn-linear"],
        quant_dtype="int",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=match):
        prepare_deploy_args(args)


def test_prepare_deploy_args_block_ignores_quant_layers_config(tmp_path):
    missing = str(tmp_path / "missing.json")
    args = SimpleNamespace(
        granularity="block",
        quant_target=["attn-linear"],
        quant_dtype="int",
        quant_layers_config=missing,
    )

    prepare_deploy_args(args)

    assert args.quant_layers_config == missing
    assert args._deploy_args_prepared is True
