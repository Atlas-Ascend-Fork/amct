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

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import get_quant_scheme
from amct_pytorch.common.models.llm.kimi.kimi_k3.kimi_k3 import KimiK3

Q_A = "language_model.model.layers.0.self_attn.q_a_proj"
Q_B = "language_model.model.layers.0.self_attn.q_b_proj"
EXPERT = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"


def _args(model, output, **overrides):
    values = {
        "model": str(model),
        "output_dir": str(output),
        "granularity": "tensor",
        "deploy_platform": "ascend950",
        "quant_dtype": None,
        "device": "cpu",
        "algos": [],
        "attn_linear_param_dir": "",
        "attn_cache_param_dir": "",
        "moe_mlp_param_dir": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_model(tmp_path, *, config=None, tensors=None):
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "output"
    model_dir.mkdir()
    model_config = config or {
        "model_type": "kimi_k3",
        "text_config": {"num_experts": 1},
    }
    (model_dir / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    if tensors is None:
        tensors = {"placeholder.weight": torch.ones(1, 1, dtype=torch.bfloat16)}
    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir, output_dir


def test_init_and_deploy_args(tmp_path):
    model_dir, output_dir = _write_model(
        tmp_path, tensors={"other.weight": torch.ones(1, 1, dtype=torch.bfloat16)}
    )
    args = _args(model_dir, output_dir)
    model = KimiK3(args)

    assert model.config["model_type"] == "kimi_k3"
    assert args.quant_dtype == "mxfp"
    assert model.safetensors_files
    assert KimiK3.get_deploy_capabilities() == {"ascend950": frozenset({"mxfp"})}


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"granularity": "block"}, NotImplementedError),
        ({"deploy_platform": "A3"}, ValueError),
        ({"quant_dtype": "int"}, ValueError),
    ],
)
def test_validate_deploy_args_rejects_unsupported_options(tmp_path, overrides, error):
    args = _args(tmp_path / "model", tmp_path / "output", **overrides)
    with pytest.raises(error):
        KimiK3.validate_deploy_args(args)


def test_module_helpers_and_candidates():
    assert KimiK3._is_expert(EXPERT)
    assert not KimiK3._is_expert(Q_A)
    assert KimiK3._is_supported_module(EXPERT)
    assert KimiK3._is_supported_module(Q_A)
    assert KimiK3._is_supported_module("language_model.model.layers.3.self_attn.o_proj")
    assert KimiK3._is_supported_module(
        "language_model.model.layers.92.self_attn.o_proj"
    )
    assert not KimiK3._is_supported_module(
        "language_model.model.layers.4.self_attn.o_proj"
    )
    assert not KimiK3._is_supported_module("other.weight")
    adapter = KimiK3.__new__(KimiK3)
    assert adapter.get_deploy_candidates({Q_A, "other"}) == {Q_A}


def test_validate_selection_rejects_unsupported_and_partial_experts(tmp_path):
    model_dir, output_dir = _write_model(tmp_path)
    model = KimiK3(_args(model_dir, output_dir))
    with pytest.raises(ValueError, match="Unsupported Kimi-K3"):
        model.validate_deploy_selection({"language_model.model.layers.0.mlp.down_proj"})
    with pytest.raises(ValueError, match="all native MXFP4"):
        model.validate_deploy_selection({EXPERT})
    model.validate_deploy_selection({Q_A})
    assert model._num_experts() == 1


def test_validate_selection_accepts_complete_native_experts(tmp_path):
    model_dir, output_dir = _write_model(tmp_path)
    model = KimiK3(_args(model_dir, output_dir))
    selected = {
        f"language_model.model.layers.{layer}.block_sparse_moe.experts.0.w{projection}"
        for layer in range(1, 93)
        for projection in (1, 2, 3)
    }

    model.validate_deploy_selection(selected)


def test_validate_quant_specs_enforces_w4a8_experts_and_w8a8_linear(tmp_path):
    model_dir, output_dir = _write_model(tmp_path)
    model = KimiK3(_args(model_dir, output_dir))
    w4a8 = get_quant_scheme(QuantSpec("mxfp", 4, 8))
    w8a8 = get_quant_scheme(QuantSpec("mxfp", 8, 8))

    model.validate_deploy_quant_specs({EXPERT: w4a8, Q_A: w8a8})
    with pytest.raises(ValueError, match="All native Kimi-K3 routed expert"):
        model.validate_deploy_quant_specs({Q_A: w8a8})
    with pytest.raises(ValueError, match="must use mxfp W4A8"):
        model.validate_deploy_quant_specs({EXPERT: w8a8})
    with pytest.raises(ValueError, match="must use mxfp W8A8"):
        model.validate_deploy_quant_specs({EXPERT: w4a8, Q_A: w4a8})


def test_kimi_rejects_ignored_non_mxfp_declaration(tmp_path):
    selection = DeploySelection(
        (
            QuantLayerRule(Q_A, QuantSpec("mxfp", 8, 8)),
            QuantLayerRule(Q_B, QuantSpec("int", 8, 8)),
        ),
        ignore_layers=(Q_B,),
    )
    with pytest.raises(ValueError, match="Kimi-K3.*mxfp.*int"):
        KimiK3.validate_deploy_args(
            _args(tmp_path, tmp_path, deploy_selection=selection)
        )
