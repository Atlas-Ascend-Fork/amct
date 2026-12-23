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

import argparse
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from amct_pytorch.algorithms.quant import AlgoBuildContext, register_algorithms
from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY
from amct_pytorch.common.models.llm.common.quant_apply import (
    QuantGatedMLP,
    apply_quant_to_attn,
    apply_quant_to_moe_mlp,
    set_model_to_observe,
)
from amct_pytorch.quantization.bit_policy import BitPolicy
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_base import (
    ActivationQuantizer,
    WeightQuantizer,
)

_MLP_BIT_POLICY = BitPolicy(
    {
        "mlp": {
            "gate_proj": {"w_bits": 8, "a_bits": 8},
            "up_proj": {"w_bits": 8, "a_bits": 8},
            "down_proj": {"w_bits": 8, "a_bits": 8},
        },
        "moe": {
            "routed": {
                "gate_proj": {"w_bits": 8, "a_bits": 8},
                "up_proj": {"w_bits": 8, "a_bits": 8},
                "down_proj": {"w_bits": 8, "a_bits": 8},
            },
            "shared": {
                "gate_proj": {"w_bits": 8, "a_bits": 8},
                "up_proj": {"w_bits": 8, "a_bits": 8},
                "down_proj": {"w_bits": 8, "a_bits": 8},
            },
        },
        "attn-linear": {
            "q_proj": {"w_bits": 8, "a_bits": 8},
            "k_proj": {"w_bits": 8, "a_bits": 8},
            "v_proj": {"w_bits": 8, "a_bits": 8},
            "o_proj": {"w_bits": 8, "a_bits": 8},
        },
    }
)

register_algorithms()
register_dtype()


# ---- set_model_to_observe ------------------------------------------------


_MOCK_QUANT_ARGS = SimpleNamespace(
    w_bits=8,
    quant_dtype="int",
    algos=["lac", "lwc"],
    w_size=(4, 8),
    is_per_tensor=True,
    k_size=128,
)


def _model_with_observe_modules():
    model = nn.Module()
    model.act_quantizer = ActivationQuantizer(_MOCK_QUANT_ARGS, bits=8)
    model.weight_quantizer = WeightQuantizer(_MOCK_QUANT_ARGS)
    model.structure_algorithm = ALGO_REGISTRY.get("let")(
        _MOCK_QUANT_ARGS, AlgoBuildContext(dim_size=8)
    )
    model.linear = nn.Linear(4, 4)
    return model


class _ObserveModuleWithCallback(nn.Module):
    def __init__(self):
        super().__init__()
        self.is_observe = False
        self.callback_count = 0
        setattr(self, "set_" + "observe", self._record_callback)

    def _record_callback(self, flag):
        self.callback_count += 1


@pytest.mark.parametrize("flag", [True, False])
def test_set_model_to_observe_synchronizes_all_state_modules(flag):
    model = _model_with_observe_modules()
    state_modules = [
        module for module in model.modules() if hasattr(module, "is_observe")
    ]
    for module in state_modules:
        module.is_observe = not flag

    set_model_to_observe(model, flag)

    assert state_modules
    assert all(module.is_observe is flag for module in state_modules)
    assert model.act_quantizer.is_observe is flag
    assert model.act_quantizer.algorithms["lac"].is_observe is flag
    assert model.act_quantizer.quant_obj.is_observe is flag
    assert model.weight_quantizer.is_observe is flag
    assert model.weight_quantizer.algorithms["lwc"].is_observe is flag
    assert model.weight_quantizer.quant_obj.is_observe is flag
    assert model.structure_algorithm.is_observe is flag


def test_set_model_to_observe_assigns_state_without_invoking_module_callback():
    model = _ObserveModuleWithCallback()

    set_model_to_observe(model, True)

    assert model.is_observe is True
    assert model.callback_count == 0


# ---- apply_quant_to_attn / apply_quant_to_moe_mlp -------------------------


class _FakeQuantWrapper(nn.Module):
    """Records the wrapped child so we can assert replacement behavior."""

    def __init__(self, args, original, group=None):
        super().__init__()
        self.args = args
        self.original = original
        self.group = group


def _decoder_layer():
    layer = nn.Module()
    layer.self_attn = nn.Linear(8, 8)
    layer.mlp = nn.Linear(8, 8)
    return layer


def test_apply_quant_to_attn_replaces_self_attn_child():
    layer = _decoder_layer()
    original_attn = layer.self_attn

    apply_quant_to_attn(args=object(), model=layer, cls=_FakeQuantWrapper)

    assert isinstance(layer.self_attn, _FakeQuantWrapper)
    assert layer.self_attn.original is original_attn
    # Sibling MLP should remain untouched.
    assert isinstance(layer.mlp, nn.Linear)


def test_apply_quant_to_attn_recurses_into_grandchildren():
    outer = nn.Module()
    outer.block = _decoder_layer()
    apply_quant_to_attn(args=object(), model=outer, cls=_FakeQuantWrapper)
    assert isinstance(outer.block.self_attn, _FakeQuantWrapper)


def test_apply_quant_to_moe_mlp_wraps_dense_mlp():
    layer = nn.Module()
    layer.mlp = nn.Linear(8, 8)  # dense mlp without `experts`
    original_mlp = layer.mlp
    apply_quant_to_moe_mlp(args=object(), model=layer, cls=_FakeQuantWrapper)
    assert isinstance(layer.mlp, _FakeQuantWrapper)
    assert layer.mlp.original is original_mlp


def test_apply_quant_to_moe_mlp_does_not_wrap_when_mlp_has_experts():
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.ModuleList([nn.Linear(4, 4)])
    original_mlp = layer.mlp
    apply_quant_to_moe_mlp(args=object(), model=layer, cls=_FakeQuantWrapper)
    # The MLP itself stays the same — experts are wrapped in-place instead.
    assert layer.mlp is original_mlp
    assert isinstance(layer.mlp.experts[0], _FakeQuantWrapper)


def test_apply_quant_to_moe_mlp_skips_none_experts():
    layer = nn.Module()
    layer.experts = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
    layer.experts[1] = None  # sparse expert slot
    apply_quant_to_moe_mlp(args=object(), model=layer, cls=_FakeQuantWrapper)
    assert isinstance(layer.experts[0], _FakeQuantWrapper)
    assert layer.experts[1] is None


def test_apply_quant_to_moe_mlp_with_routed_expert_bits():
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.ModuleList([nn.Linear(4, 4)])
    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        bit_policy=_MLP_BIT_POLICY,
        quant_target=["moe"],
        algos=[],
        quant_dtype="int",
    )
    apply_quant_to_moe_mlp(args=args, model=layer, cls=_FakeQuantWrapper)
    assert isinstance(layer.mlp.experts[0], _FakeQuantWrapper)
    assert layer.mlp.experts[0].group == "moe.routed"


def test_apply_quant_to_moe_mlp_with_shared_experts():
    layer = nn.Module()
    layer.shared_experts = nn.Linear(4, 4)
    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        bit_policy=_MLP_BIT_POLICY,
        quant_target=["moe"],
        algos=[],
        quant_dtype="int",
    )
    apply_quant_to_moe_mlp(args=args, model=layer, cls=_FakeQuantWrapper)
    assert isinstance(layer.shared_experts, _FakeQuantWrapper)
    assert layer.shared_experts.group == "moe.shared"


class _FakeMLP(nn.Module):
    def __init__(self, hidden_size=8, intermediate_size=16):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.act_fn = nn.SiLU()
        self.up_proj = nn.Linear(hidden_size, intermediate_size)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size)
        self.down_proj = nn.Linear(intermediate_size, hidden_size)


def test_quant_gated_mlp_forward_uses_input_and_hidden_transform(monkeypatch):
    cmds = []

    class _RecordingTransform(nn.Module):
        def __init__(self, label):
            super().__init__()
            self.label = label

        def forward(self, x, **kwargs):
            cmds.append(self.label)
            return x

    transforms = iter(
        (_RecordingTransform("input_xform"), _RecordingTransform("hidden_xform"))
    )
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.common.quant_apply.build_algorithms_by_target",
        lambda *args, **kwargs: next(transforms),
    )
    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        quant_dtype="int",
        quant_target=["mlp"],
        algos=["let"],
        bit_policy=_MLP_BIT_POLICY,
    )
    mlp = _FakeMLP()
    gated = QuantGatedMLP(args, mlp)
    for proj in (gated.gate_proj, gated.up_proj):
        assert proj.algo_refs["structure"] is gated.input_transform
        assert proj.algo_refs["activation"] is gated.input_quant
    assert gated.down_proj.algo_refs["structure"] is gated.hidden_transform
    assert gated.down_proj.algo_refs["activation"] is gated.hidden_quant

    x = torch.randn(2, 8)
    gated(x)
    assert cmds.count("input_xform") == 4
    assert cmds.count("hidden_xform") == 2


def test_quant_gated_mlp_forward_passthrough_when_quant_disabled():
    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        quant_dtype="int",
        quant_target=["mlp"],
        algos=[],
        bit_policy=_MLP_BIT_POLICY,
    )
    mlp = _FakeMLP()
    gated = QuantGatedMLP(args, mlp)
    x = torch.randn(2, 8)
    y = gated(x)
    assert y.shape == (2, mlp.hidden_size)


def test_quant_gated_mlp_export_ptq_params_returns_module_params(monkeypatch):
    from amct_pytorch.common.models.llm.common.ptq_params import PtqParamHandler

    monkeypatch.setattr(PtqParamHandler, "export_module", lambda m: {"sub": {"k": 1}})
    monkeypatch.setattr(PtqParamHandler, "export_trainable_module", lambda m: {})

    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        quant_dtype="int",
        quant_target=["mlp"],
        algos=[],
        bit_policy=_MLP_BIT_POLICY,
    )
    mlp = _FakeMLP()
    gated = QuantGatedMLP(args, mlp)
    result = gated.export_ptq_params()
    assert result == {"sub": {"k": 1}}
    trainable = False

    from amct_pytorch.common.models.llm.common.ptq_params import PtqParamHandler

    monkeypatch.setattr(PtqParamHandler, "export_module", lambda m: {})
    monkeypatch.setattr(
        PtqParamHandler,
        "export_trainable_module",
        lambda m: trainable or {"trainable": [1]},
    )

    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        quant_dtype="int",
        quant_target=["mlp"],
        algos=[],
        bit_policy=_MLP_BIT_POLICY,
    )
    mlp = _FakeMLP()
    gated = QuantGatedMLP(args, mlp)
    result = gated.export_ptq_params()
    assert result == {"trainable": [1]}


def test_quant_gated_mlp_load_ptq_params_nested_dicts(monkeypatch):
    loaded = {}
    from amct_pytorch.common.models.llm.common.ptq_params import PtqParamHandler

    monkeypatch.setattr(
        PtqParamHandler, "load_module", lambda m, p: loaded.update({"module": True})
    )
    monkeypatch.setattr(
        PtqParamHandler,
        "load_trainable_module",
        lambda m, p: loaded.update({"trainable": True}),
    )

    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        quant_dtype="int",
        quant_target=["mlp"],
        algos=[],
        bit_policy=_MLP_BIT_POLICY,
    )
    mlp = _FakeMLP()
    gated = QuantGatedMLP(args, mlp)
    gated.load_ptq_params({"a": {"b": "c"}, "d": {"e": "f"}})
    assert loaded.get("module") is True


def test_quant_gated_mlp_load_ptq_params_non_nested(monkeypatch):
    loaded = {}
    from amct_pytorch.common.models.llm.common.ptq_params import PtqParamHandler

    monkeypatch.setattr(
        PtqParamHandler, "load_module", lambda m, p: loaded.update({"module": True})
    )
    monkeypatch.setattr(
        PtqParamHandler,
        "load_trainable_module",
        lambda m, p: loaded.update({"trainable": True}),
    )

    args = argparse.Namespace(
        k_size=128,
        w_bits=8,
        a_bits=8,
        quant_dtype="int",
        quant_target=["mlp"],
        algos=[],
        bit_policy=_MLP_BIT_POLICY,
    )
    mlp = _FakeMLP()
    gated = QuantGatedMLP(args, mlp)
    gated.load_ptq_params({"some_key": [1, 2, 3]})
    assert loaded.get("trainable") is True


def test_quant_gated_mlp_forward():
    args = SimpleNamespace(
        algos=[],
        quant_dtype="int",
        w_bits=8,
        a_bits=8,
        quant_target=["mlp"],
        k_size=128,
    )
    mlp = QuantGatedMLP(args, _FakeMLP(hidden_size=4, intermediate_size=8))
    x = torch.randn(2, 4)
    out = mlp(x)
    assert out.shape == (2, 4)
