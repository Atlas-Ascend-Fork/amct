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
"""Analysis units: grouping, naming, membership."""

import ast
import dataclasses
from pathlib import Path

import pytest
import torch.nn as nn

from amct_pytorch.experimental.analysis import unit_builder
from amct_pytorch.experimental.analysis.constants import (
    ANALYSIS_SUPPORTED_MODELS,
    UNIT_KINDS,
)
from amct_pytorch.experimental.analysis.errors import ModelNotRegistered
from amct_pytorch.experimental.analysis.unit_builder import (
    ACTIVATION_SWITCH_KINDS,
    AnalysisUnit,
    AnalysisUnitBuilder,
    build_units,
    is_quantized_linear,
    quantized_linears,
    resolve_unit_map,
)
from amct_pytorch.experimental.analysis.unit_map import UNIT_MAPS
from amct_pytorch.experimental.analysis.variant import build_inventory

DENSE_MAP = {
    "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
    "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
    "top": {"lm_head": ["lm_head"]},
}
MLA_MAP = {
    "attn": {
        "mla": ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"],
        "o": ["o_proj"],
    },
    "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
    "top": {"lm_head": ["lm_head"]},
}
MOE_MAP = {
    "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
    "mlp": {"moe": ["experts"]},
    "top": {"lm_head": ["lm_head"]},
}
NESTED_QKV_MAP = {
    "attn": {"qkv": ["qkv"], "o": ["o_proj"]},
    "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
    "top": {"lm_head": ["lm_head"]},
}
ATTN_ONLY_MAP = {"attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]}}
FUSED_ATTN_MAP = {
    "attn": {"qkv": ["qkv_proj"], "o": ["o_proj"]},
    "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
    "top": {"lm_head": ["lm_head"]},
}
FUSED_MLP_MAP = {
    "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
    "mlp": {"gate_up": ["gate_up_proj"], "down": ["down_proj"]},
    "top": {"lm_head": ["lm_head"]},
}
NESTED_HEAD_MAP = {
    "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
    "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
    "top": {"lm_head": ["model.lm_head"]},
}
HYBRID_MLP_MAP = {
    "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
    "mlp": {
        "moe": ["experts"],
        "gate_up": ["gate_proj", "up_proj"],
        "down": ["down_proj"],
    },
    "top": {"lm_head": ["lm_head"]},
}
"""What a DeepSeek-V3 style adapter declares: dense layers and MoE layers alike."""

_MLA_NAMES = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
_MISSING = object()


class _StubQuantizer(nn.Module):
    """Stands in for WeightQuantizer: the switch the analysis toggles."""


class _StubQuantLinear(nn.Module):
    """The duck shape of QuantLinear: 'linear' plus 'weight_quantizer'."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.weight_quantizer = _StubQuantizer()


class _StubActivation(nn.Module):
    """Stands in for ActivationQuantizer: the switch, and no weight behind it.

    It carries ``is_observe`` because that attribute *is* the predicate the
    analysis uses -- every quantizer in the tree exposes it, and the weight
    quantizers are excluded by the wrapper that contains them.
    """

    def __init__(self):
        super().__init__()
        self.is_observe = False


class _StubPassThrough(nn.Module):
    """What apply_quant_to_attn leaves behind for an untargeted projection."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)


class _StubMatmul(nn.Module):
    """QuantizedMatmul shape: a quantizer but neither 'linear' nor a weight one."""

    def __init__(self):
        super().__init__()
        self.quantizer = _StubQuantizer()


def _make_projection(name, plain, matmul):
    """Return the stub projection ``name`` should be, per the test's request."""
    if name in plain:
        return _StubPassThrough()
    if name in matmul:
        return _StubMatmul()
    return _StubQuantLinear()


class _StubSelfAttn(nn.Module):
    """Attention projections, in registration order, replaceable per test."""

    def __init__(
        self, names=("q_proj", "k_proj", "v_proj", "o_proj"), plain=(), matmul=()
    ):
        super().__init__()
        for name in names:
            setattr(self, name, _make_projection(name, plain, matmul))


class _StubMlp(nn.Module):
    """A dense MLP: gate and up are separate, down follows them."""

    def __init__(
        self, names=("gate_proj", "up_proj", "down_proj"), plain=(), matmul=()
    ):
        super().__init__()
        for name in names:
            setattr(self, name, _make_projection(name, plain, matmul))


class _StubExpert(nn.Module):
    """One expert: three quantized projections of its own."""

    def __init__(self):
        super().__init__()
        self.gate_proj = _StubQuantLinear()
        self.up_proj = _StubQuantLinear()
        self.down_proj = _StubQuantLinear()


class _StubMoeMlp(nn.Module):
    """Router first, then routed experts, then the shared experts."""

    def __init__(
        self, num_experts=2, router="gate", shared=True, quantize_router=False
    ):
        super().__init__()
        router_module = _StubQuantLinear() if quantize_router else nn.Linear(2, 2)
        setattr(self, router, router_module)
        self.experts = nn.ModuleList([_StubExpert() for _ in range(num_experts)])
        if shared:
            self.shared_experts = _StubExpert()


class _StubNestedAttn(nn.Module):
    """q/k/v living one level deeper, under a fused container called 'qkv'."""

    def __init__(self):
        super().__init__()
        fused = nn.Module()
        fused.q_proj = _StubQuantLinear()
        fused.k_proj = _StubQuantLinear()
        fused.v_proj = _StubQuantLinear()
        self.qkv = fused
        self.o_proj = _StubQuantLinear()


class _StubFusedAttn(nn.Module):
    """A checkpoint that really fused q/k/v into one weight."""

    def __init__(self):
        super().__init__()
        self.qkv_proj = _StubQuantLinear()
        self.o_proj = _StubQuantLinear()


class _StubLinearAttn(nn.Module):
    """The recurrent attention container of Qwen3-Next / HyV3."""

    def __init__(self):
        super().__init__()
        self.in_proj_qkvz = _StubQuantLinear()
        self.in_proj_ba = _StubQuantLinear()
        self.out_proj = _StubQuantLinear()


class _StubDenseLayer(nn.Module):
    """The plain transformer layer: self attention followed by a dense MLP."""

    def __init__(self, attn=None, mlp=None, **ignored):
        super().__init__()
        self.self_attn = _StubSelfAttn(**(attn or {}))
        self.mlp = _StubMlp(**(mlp or {}))


class _StubAttnOnlyLayer(nn.Module):
    """A layer holding attention alone, as some export graphs do."""

    def __init__(self, attn=None, **ignored):
        super().__init__()
        self.self_attn = _StubSelfAttn(**(attn or {}))


class _StubMlaLayer(nn.Module):
    """DeepSeek's compressed attention: every projection is one MLA unit."""

    def __init__(self, attn=None, mlp=None, **ignored):
        super().__init__()
        kwargs = {"names": _MLA_NAMES}
        kwargs.update(attn or {})
        self.self_attn = _StubSelfAttn(**kwargs)
        self.mlp = _StubMlp(**(mlp or {}))


class _StubMoeLayer(nn.Module):
    """A MoE layer: the router picks, the experts do the work."""

    def __init__(
        self,
        num_experts=2,
        router="gate",
        shared=True,
        quantize_router=False,
        attn=None,
        **ignored,
    ):
        super().__init__()
        self.self_attn = _StubSelfAttn(**(attn or {}))
        self.mlp = _StubMoeMlp(
            num_experts=num_experts,
            router=router,
            shared=shared,
            quantize_router=quantize_router,
        )


class _StubLinearAttnLayer(nn.Module):
    """Qwen3-Next / HyV3: a recurrent container plus a normal MLP."""

    def __init__(self, mlp=None, **ignored):
        super().__init__()
        self.linear_attn = _StubLinearAttn()
        self.mlp = _StubMlp(**(mlp or {}))


class _StubFusedAttnLayer(nn.Module):
    """A checkpoint that fused q/k/v, declared by its fused name."""

    def __init__(self, mlp=None, **ignored):
        super().__init__()
        self.self_attn = _StubFusedAttn()
        self.mlp = _StubMlp(**(mlp or {}))


class _StubNestedAttnLayer(nn.Module):
    """q/k/v one level deeper, addressed through the fused container."""

    def __init__(self, mlp=None, **ignored):
        super().__init__()
        self.self_attn = _StubNestedAttn()
        self.mlp = _StubMlp(**(mlp or {}))


class _PlainLayer(nn.Module):
    """A layer where nothing was quantized: no wrapper anywhere."""

    def __init__(self, **ignored):
        super().__init__()
        self.self_attn = _StubSelfAttn(
            plain=("q_proj", "k_proj", "v_proj", "o_proj"),
            matmul=("q_proj", "k_proj", "v_proj", "o_proj"),
        )
        self.mlp = _StubMlp(
            plain=("gate_proj", "up_proj", "down_proj"),
            matmul=("gate_proj", "up_proj", "down_proj"),
        )


class _StubModel(nn.Module):
    """A whole model: a stack of layers, then the head registered last."""

    def __init__(
        self,
        num_layers=2,
        layer=_StubDenseLayer,
        layer_classes=None,
        stack="layers",
        lm_head=True,
        lm_head_nested=False,
        **layer_kwargs,
    ):
        super().__init__()
        self.model = nn.Module()
        classes = layer_classes or [layer] * num_layers
        built = [cls(**layer_kwargs) for cls in classes]
        setattr(self.model, stack, nn.ModuleList(built))
        if lm_head:
            head = _StubQuantLinear()
            if lm_head_nested:
                self.model.lm_head = head
            else:
                self.lm_head = head


class _StubFlatModel(nn.Module):
    """One block at the root of ``model``, whose own path carries no digit."""

    def __init__(self, num_experts=2):
        super().__init__()
        self.model = nn.Module()
        self.model.self_attn = _StubSelfAttn()
        self.model.mlp = _StubMoeMlp(num_experts=num_experts, shared=False)
        self.lm_head = _StubQuantLinear()


class _StubSubBlock(nn.Module):
    """A block nested inside another block; hosts ``mlp``, so it is a block."""

    def __init__(self, num_experts=2):
        super().__init__()
        self.mlp = _StubMoeMlp(num_experts=num_experts, shared=False)


class _StubNestedBlockModel(nn.Module):
    """A digit-free outer block holding two digit-carrying inner blocks."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        holder = nn.Module()
        holder.self_attn = _StubSelfAttn()
        holder.sub = nn.ModuleList([_StubSubBlock() for _ in range(2)])
        self.model.holder = holder
        self.lm_head = _StubQuantLinear()


def _paths(model, modules):
    """Real qualified names of ``modules``, straight out of the model."""
    index = {id(module): name for name, module in model.named_modules()}
    return [index[id(module)] for module in modules]


def _summary(units):
    """The report-facing identity of every unit, in emission order."""
    return [(unit.kind, unit.name, unit.layer_idx) for unit in units]


def _claimed_ids(units):
    """Identity of every member claimed by some unit."""
    return [id(module) for unit in units for module in unit.members]


def _builder(unit_map, model_name=""):
    """A builder that reads ``unit_map`` instead of the registry."""
    return AnalysisUnitBuilder(unit_map, model_name=model_name)


def test_a_dense_layer_under_a_hybrid_declaration_keeps_its_dense_units():
    """A DeepSeek-V3 style adapter declares moe *and* gate_up/down.

    Only the layers that really hold ``experts`` may become a ``moe`` unit; a
    dense layer of the same model must still be scored as gate_up plus down.
    """
    model = _StubModel(layer=_StubDenseLayer)
    units = _builder(HYBRID_MLP_MAP).build(model)

    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("gate_up", "model.layers.0.mlp.gate_up", 0),
        ("down", "model.layers.0.mlp.down", 0),
        ("qkv", "model.layers.1.attn.qkv", 1),
        ("o", "model.layers.1.attn.o", 1),
        ("gate_up", "model.layers.1.mlp.gate_up", 1),
        ("down", "model.layers.1.mlp.down", 1),
        ("lm_head", "top.lm_head", None),
    ]


def _fake_adapter(monkeypatch, model_name="demo", unit_map=_MISSING, table=None):
    """Put ``unit_map`` into the package table under ``model_name``."""
    if table is not None:
        monkeypatch.setattr(unit_builder, "UNIT_MAPS", table)
    elif unit_map is not _MISSING:
        monkeypatch.setattr(unit_builder, "UNIT_MAPS", {model_name: unit_map})
    else:
        monkeypatch.setattr(unit_builder, "UNIT_MAPS", {})


class _ActQuantizerOnly(nn.Module):
    """Only the activation quantizer plus a linear: not the weight wrapper."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.input_quantizer = _StubQuantizer()


class _QuantizerOnly(nn.Module):
    """A weight quantizer with no linear: nothing to toggle on a real input."""

    def __init__(self):
        super().__init__()
        self.weight_quantizer = _StubQuantizer()


def test_is_quantized_linear_needs_a_weight_quantizer_and_a_linear_together():
    """The duck shape is the pair, so a half-match must not be toggled."""
    assert is_quantized_linear(_StubQuantLinear())

    assert not is_quantized_linear(nn.Linear(2, 2))
    assert not is_quantized_linear(_StubPassThrough())
    assert not is_quantized_linear(_StubMatmul())
    assert not is_quantized_linear(_ActQuantizerOnly())
    assert not is_quantized_linear(_QuantizerOnly())


def test_quantized_linears_walks_the_model_in_registration_order():
    """The walk follows ``named_modules``, not the order anything was declared."""
    model = _StubModel(
        num_layers=1,
        attn={"names": ("o_proj", "v_proj", "q_proj")},
        mlp={"names": ("down_proj", "gate_proj")},
    )

    found = [name for name, _ in quantized_linears(model)]

    assert found == [
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.0.mlp.gate_proj",
        "lm_head",
    ]


def test_unit_members_follow_the_declared_order_not_the_registration_order():
    """Membership order is what the report shows, so the declaration wins."""
    model = _StubModel(
        num_layers=1,
        attn={"names": ("o_proj", "v_proj", "k_proj", "q_proj")},
        mlp={"names": ("down_proj", "gate_proj")},
    )

    units = _builder(ATTN_ONLY_MAP).build(model)

    assert _paths(model, units[0].members) == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    ]
    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("other", "model.layers.0.mlp.down_proj", 0),
        ("other", "model.layers.0.mlp.gate_proj", 0),
        ("other", "lm_head", None),
    ]


def test_a_model_without_any_quantized_wrapper_is_an_error_not_an_empty_result():
    """An unquantized model has nothing to toggle: say so, do not report zeros."""
    model = _StubModel(layer=_PlainLayer, lm_head=False)

    with pytest.raises(ModelNotRegistered) as excinfo:
        _builder(DENSE_MAP).build(model)

    assert "the model holds no quantized linear wrapper" in str(excinfo.value)
    assert "apply quantization before running the analysis" in str(excinfo.value)

    with pytest.raises(ModelNotRegistered) as named:
        _builder(DENSE_MAP, model_name="demo").build(nn.Module())

    assert "model 'demo' holds no quantized linear wrapper" in str(named.value)


def test_a_dense_model_groups_projections_and_names_units_by_role_label():
    """The report reads unit names, so naming must follow role plus kind."""
    model = _StubModel(num_layers=2)
    units = _builder(DENSE_MAP).build(model)

    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("gate_up", "model.layers.0.mlp.gate_up", 0),
        ("down", "model.layers.0.mlp.down", 0),
        ("qkv", "model.layers.1.attn.qkv", 1),
        ("o", "model.layers.1.attn.o", 1),
        ("gate_up", "model.layers.1.mlp.gate_up", 1),
        ("down", "model.layers.1.mlp.down", 1),
        ("lm_head", "top.lm_head", None),
    ]
    assert _paths(model, units[0].members) == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    ]
    assert _paths(model, units[2].members) == [
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
    ]
    assert _paths(model, units[8].members) == ["lm_head"]


def test_a_checkpoint_that_really_fused_qkv_is_declared_by_its_fused_name():
    """Fusion is a property of the checkpoint, and the adapter must say so."""
    model = _StubModel(num_layers=1, layer=_StubFusedAttnLayer)
    units = _builder(FUSED_ATTN_MAP).build(model)

    assert [unit.kind for unit in units] == ["qkv", "o", "gate_up", "down", "lm_head"]
    assert _paths(model, units[0].members) == ["model.layers.0.self_attn.qkv_proj"]


def test_a_fused_gate_up_projection_still_forms_one_gate_up_unit():
    """gate_up fused into one weight is still scored as one gate_up unit."""
    model = _StubModel(num_layers=1, mlp={"names": ("gate_up_proj", "down_proj")})
    units = _builder(FUSED_MLP_MAP).build(model)

    assert [unit.kind for unit in units] == ["qkv", "o", "gate_up", "down", "lm_head"]
    assert _paths(model, units[2].members) == ["model.layers.0.mlp.gate_up_proj"]


def test_a_declared_name_may_address_a_container_of_wrappers():
    """q/k/v hidden under a fused container are claimed through that container."""
    model = _StubModel(num_layers=1, layer=_StubNestedAttnLayer)
    units = _builder(NESTED_QKV_MAP).build(model)

    assert [unit.kind for unit in units] == ["qkv", "o", "gate_up", "down", "lm_head"]
    assert _paths(model, units[0].members) == [
        "model.layers.0.self_attn.qkv.q_proj",
        "model.layers.0.self_attn.qkv.k_proj",
        "model.layers.0.self_attn.qkv.v_proj",
    ]
    assert _paths(model, units[1].members) == ["model.layers.0.self_attn.o_proj"]


def test_mla_units_are_emitted_in_role_kind_order_not_declaration_order():
    """Emission order comes from the builder's role/kind table, not the adapter."""
    model = _StubModel(num_layers=1, layer=_StubMlaLayer)
    units = _builder(MLA_MAP).build(model)

    assert _summary(units) == [
        ("o", "model.layers.0.attn.o", 0),
        ("mla", "model.layers.0.attn.mla", 0),
        ("gate_up", "model.layers.0.mlp.gate_up", 0),
        ("down", "model.layers.0.mlp.down", 0),
        ("lm_head", "top.lm_head", None),
    ]
    assert _paths(model, units[1].members) == [
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.q_b_proj",
        "model.layers.0.self_attn.kv_a_proj_with_mqa",
        "model.layers.0.self_attn.kv_b_proj",
    ]


def test_a_moe_layer_becomes_one_unit_holding_every_expert_but_no_router():
    """Experts are one sensitivity unit; the router is not part of the math."""
    model = _StubModel(num_layers=1, layer=_StubMoeLayer)
    units = _builder(MOE_MAP).build(model)

    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("moe", "model.layers.0.mlp.moe", 0),
        ("lm_head", "top.lm_head", None),
    ]
    assert _paths(model, units[2].members) == [
        "model.layers.0.mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.0.up_proj",
        "model.layers.0.mlp.experts.0.down_proj",
        "model.layers.0.mlp.experts.1.gate_proj",
        "model.layers.0.mlp.experts.1.up_proj",
        "model.layers.0.mlp.experts.1.down_proj",
        "model.layers.0.mlp.shared_experts.gate_proj",
        "model.layers.0.mlp.shared_experts.up_proj",
        "model.layers.0.mlp.shared_experts.down_proj",
    ]


def test_a_quantized_router_never_joins_the_moe_unit():
    """A quantized router is reported on its own instead of silently grouped."""
    model = _StubModel(num_layers=1, layer=_StubMoeLayer, quantize_router=True)
    units = _builder(MOE_MAP).build(model)

    assert [unit.kind for unit in units] == ["qkv", "o", "moe", "lm_head", "other"]
    assert _summary(units)[-1] == ("other", "model.layers.0.mlp.gate", 0)
    assert "model.layers.0.mlp.gate" not in _paths(model, units[2].members)


def test_a_router_child_called_router_is_excluded_in_the_same_way():
    """Both router spellings in the wild ('gate' and 'router') are excluded."""
    model = _StubModel(
        num_layers=1, layer=_StubMoeLayer, router="router", quantize_router=True
    )
    units = _builder(MOE_MAP).build(model)

    assert _summary(units)[-1] == ("other", "model.layers.0.mlp.router", 0)
    assert len(units[2].members) == 9


def test_a_moe_layer_without_shared_experts_still_forms_one_moe_unit():
    """Shared experts are optional; the moe unit must not depend on them."""
    model = _StubModel(num_layers=1, layer=_StubMoeLayer, shared=False)
    units = _builder(MOE_MAP).build(model)

    assert _summary(units)[2] == ("moe", "model.layers.0.mlp.moe", 0)
    assert len(units[2].members) == 6


def test_a_model_that_mixes_dense_and_moe_layers_gets_both_shapes():
    """One adapter covers both layer shapes, so per-layer decisions are needed."""
    model = _StubModel(layer_classes=[_StubDenseLayer, _StubMoeLayer])
    units = _builder(HYBRID_MLP_MAP).build(model)

    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("gate_up", "model.layers.0.mlp.gate_up", 0),
        ("down", "model.layers.0.mlp.down", 0),
        ("qkv", "model.layers.1.attn.qkv", 1),
        ("o", "model.layers.1.attn.o", 1),
        ("moe", "model.layers.1.mlp.moe", 1),
        ("lm_head", "top.lm_head", None),
    ]


def test_a_recurrent_attention_container_is_one_whole_unit():
    """linear_attn is grouped by the builder itself, no declaration needed."""
    model = _StubModel(num_layers=1, layer=_StubLinearAttnLayer)
    units = _builder(DENSE_MAP).build(model)

    assert _summary(units) == [
        ("linear_attn", "model.layers.0.linear_attn", 0),
        ("gate_up", "model.layers.0.mlp.gate_up", 0),
        ("down", "model.layers.0.mlp.down", 0),
        ("lm_head", "top.lm_head", None),
    ]
    assert _paths(model, units[0].members) == [
        "model.layers.0.linear_attn.in_proj_qkvz",
        "model.layers.0.linear_attn.in_proj_ba",
        "model.layers.0.linear_attn.out_proj",
    ]


def test_projections_no_declaration_claimed_become_other_units():
    """Nothing quantized may vanish from the report just because it is unnamed."""
    model = _StubModel(num_layers=1, layer=_StubDenseLayer)
    units = _builder(ATTN_ONLY_MAP).build(model)

    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("other", "model.layers.0.mlp.gate_proj", 0),
        ("other", "model.layers.0.mlp.up_proj", 0),
        ("other", "model.layers.0.mlp.down_proj", 0),
        ("other", "lm_head", None),
    ]
    assert [len(unit.members) for unit in units[2:]] == [1, 1, 1, 1]


def test_an_unclaimed_expert_wrapper_carries_the_layer_index_not_the_expert_index():
    """`layer_idx` is the index of the enclosing block, never the expert number.

    An MoE layer holds `model.layers.0.mlp.experts.1.gate_proj`, whose *last*
    numeric component is the expert index.  Scoring per layer -- the noise
    floor and the monotonicity check -- groups units by that index, so an
    expert would be filed under a layer it is not in.
    """
    model = _StubModel(num_layers=1, layer=_StubMoeLayer, num_experts=2, shared=False)
    units = _builder(ATTN_ONLY_MAP).build(model)

    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("other", "model.layers.0.mlp.experts.0.gate_proj", 0),
        ("other", "model.layers.0.mlp.experts.0.up_proj", 0),
        ("other", "model.layers.0.mlp.experts.0.down_proj", 0),
        ("other", "model.layers.0.mlp.experts.1.gate_proj", 0),
        ("other", "model.layers.0.mlp.experts.1.up_proj", 0),
        ("other", "model.layers.0.mlp.experts.1.down_proj", 0),
        ("other", "lm_head", None),
    ]


def test_every_unclaimed_expert_of_a_deep_stack_keeps_its_own_block_index():
    """Reading the first number instead of the last would still be a guess.

    Three MoE blocks of two experts each: containment in the block is what
    decides the index, so `layers.2` experts report 2 and not the expert number.
    """
    model = _StubModel(layer_classes=[_StubMoeLayer] * 3, num_experts=2, shared=False)
    units = _builder(ATTN_ONLY_MAP).build(model)

    others = [row for row in _summary(units) if row[0] == "other"]
    assert len(others) == 19
    assert others[-1] == ("other", "lm_head", None)
    for layer in range(3):
        rows = [row for row in others if row[1].startswith(f"model.layers.{layer}.")]
        assert len(rows) == 6
        assert {row[2] for row in rows} == {layer}


def test_the_layer_index_fallback_reads_the_outermost_number():
    """Outside every block, only the outermost number can mean a layer."""
    assert unit_builder._layer_index("model.layers.0.blocks.1.attn.q_proj") == 0
    assert unit_builder._layer_index("model.layers.17.mlp.down_proj") == 17
    assert unit_builder._layer_index("model.lm_head") is None
    assert unit_builder._layer_index("lm_head") is None


def test_an_unclaimed_wrapper_inside_a_digit_free_block_reports_no_layer_index():
    """Containment decides the index, so a digit-free block gives no index.

    The single block is ``model``, whose path has no number, while the unclaimed
    wrappers below it do (``model.mlp.experts.0.gate_proj``).  Reading the
    wrapper's own path would file expert 0 under layer 0 and expert 1 under
    layer 1, reporting two layers of a model that has one block.  Containment
    says the wrapper belongs to ``model``, which has no index, so the answer is
    ``None`` -- the same ``None`` the enclosing block itself carries.
    """
    units = _builder(ATTN_ONLY_MAP).build(_StubFlatModel())

    assert _summary(units) == [
        ("qkv", "model.attn.qkv", None),
        ("o", "model.attn.o", None),
        ("other", "model.mlp.experts.0.gate_proj", None),
        ("other", "model.mlp.experts.0.up_proj", None),
        ("other", "model.mlp.experts.0.down_proj", None),
        ("other", "model.mlp.experts.1.gate_proj", None),
        ("other", "model.mlp.experts.1.up_proj", None),
        ("other", "model.mlp.experts.1.down_proj", None),
        ("other", "lm_head", None),
    ]


def test_the_innermost_block_wins_when_blocks_nest():
    """A wrapper inside two blocks takes the index of the inner one.

    ``model.holder`` is a block without a number and ``model.holder.sub.0`` and
    ``.sub.1`` are blocks with one, so every expert wrapper is contained by two
    blocks.  The longest matching prefix is the innermost block; letting the
    outer one win would report ``None`` for all twelve experts and merge two
    layers into one.  Two experts per block keep the inner index distinguishable
    from the number an outermost-digit reading would find.
    """
    units = _builder(ATTN_ONLY_MAP).build(_StubNestedBlockModel())
    rows = _summary(units)

    assert rows[:2] == [
        ("qkv", "model.holder.attn.qkv", None),
        ("o", "model.holder.attn.o", None),
    ]
    assert rows[-1] == ("other", "lm_head", None)
    experts = rows[2:-1]
    assert len(experts) == 12
    assert [row[2] for row in experts] == [0] * 6 + [1] * 6
    assert all(".sub.0." in row[1] for row in experts[:6])
    assert all(".sub.1." in row[1] for row in experts[6:])


def test_a_fused_checkpoint_under_an_unfused_declaration_reports_the_gap():
    """A wrong adapter must surface as an 'other' unit, not as a silent skip."""
    model = _StubModel(num_layers=1, layer=_StubFusedAttnLayer)
    units = _builder(DENSE_MAP).build(model)

    assert [unit.kind for unit in units] == ["o", "gate_up", "down", "lm_head", "other"]
    assert ("other", "model.layers.0.self_attn.qkv_proj", 0) in _summary(units)


def test_an_unquantized_projection_is_neither_a_member_nor_an_other_unit():
    """Only quantized wrappers are switches, so unquantized ones are invisible."""
    model = _StubModel(num_layers=1, attn={"plain": ("o_proj",)})
    units = _builder(DENSE_MAP).build(model)

    assert [unit.kind for unit in units] == ["qkv", "gate_up", "down", "lm_head"]
    assert len(units[0].members) == 3


def test_a_quantized_matmul_is_not_mistaken_for_a_linear_wrapper():
    """QuantizedMatmul has a quantizer but no weight wrapper to toggle."""
    model = _StubModel(num_layers=1, attn={"matmul": ("q_proj",)})
    units = _builder(DENSE_MAP).build(model)

    assert [unit.kind for unit in units] == ["qkv", "o", "gate_up", "down", "lm_head"]
    assert _paths(model, units[0].members) == [
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    ]
    # The matmul is neither a member nor an ``other`` unit: only a module that
    # holds a weight wrapper is togglable, and this one holds a quantizer alone.
    assert id(model.model.layers[0].self_attn.q_proj) not in _claimed_ids(units)


def test_the_head_is_declared_on_the_root_and_never_carries_a_layer_index():
    """The head belongs to no decoder layer, so its layer index stays empty."""
    model = _StubModel(num_layers=3)
    units = _builder(DENSE_MAP).build(model)

    assert _summary(units)[-1] == ("lm_head", "top.lm_head", None)
    assert _paths(model, units[-1].members) == ["lm_head"]


def test_a_head_registered_under_the_inner_module_is_still_a_top_unit():
    """Head placement differs per model; the declared path must be honoured."""
    model = _StubModel(num_layers=1, lm_head_nested=True)
    units = _builder(NESTED_HEAD_MAP).build(model)

    assert _summary(units)[-1] == ("lm_head", "top.lm_head", None)
    assert _paths(model, units[-1].members) == ["model.lm_head"]


def test_a_head_whose_declared_name_does_not_resolve_falls_back_to_other():
    """A stale head path must not drop the head from the analysis."""
    model = _StubModel(num_layers=1, lm_head_nested=True)
    units = _builder(DENSE_MAP).build(model)

    assert ("other", "model.lm_head", None) in _summary(units)
    assert "lm_head" not in [unit.kind for unit in units]


def test_a_model_without_a_head_has_no_top_unit():
    """Encoder style graphs have no head; nothing may be invented for them."""
    model = _StubModel(num_layers=2, lm_head=False)
    units = _builder(DENSE_MAP).build(model)

    assert _summary(units)[-1] == ("down", "model.layers.1.mlp.down", 1)
    assert [unit.kind for unit in units] == ["qkv", "o", "gate_up", "down"] * 2


def test_every_wrapper_is_claimed_exactly_once():
    """Toggling a switch twice, or never, would silently corrupt the score."""
    model = _StubModel(
        layer_classes=[_StubDenseLayer, _StubMoeLayer], quantize_router=True
    )
    units = _builder(HYBRID_MLP_MAP).build(model)

    claimed = _claimed_ids(units)
    assert len(set(claimed)) == len(claimed)
    assert sorted(claimed) == sorted(
        id(module) for _, module in quantized_linears(model)
    )


def test_blocks_are_recognized_by_structure_not_by_the_stack_name():
    """Model stacks are called layers, h, blocks or decoder in the wild."""
    model = _StubModel(num_layers=1, stack="h")
    units = _builder(DENSE_MAP).build(model)

    assert _summary(units) == [
        ("qkv", "model.h.0.attn.qkv", 0),
        ("o", "model.h.0.attn.o", 0),
        ("gate_up", "model.h.0.mlp.gate_up", 0),
        ("down", "model.h.0.mlp.down", 0),
        ("lm_head", "top.lm_head", None),
    ]


def test_unit_members_are_the_real_modules_of_the_model():
    """The switch executor must receive live modules, not copies or names."""
    model = _StubModel(num_layers=1)
    units = _builder(DENSE_MAP).build(model)

    known = {name for name, _ in model.named_modules()}
    for unit in units:
        paths = _paths(model, unit.members)
        assert paths
        assert set(paths) <= known
        assert all(
            path == "lm_head" or path.startswith("model.layers.0.") for path in paths
        )


def test_units_are_dataclasses_with_the_section_3_2_fields():
    """Downstream scoring and reporting rely on this exact field layout."""
    assert dataclasses.is_dataclass(AnalysisUnit)
    assert [field.name for field in dataclasses.fields(AnalysisUnit)] == [
        "kind",
        "name",
        "layer_idx",
        "members",
    ]


def test_every_emitted_kind_is_a_declared_unit_kind():
    """A kind outside UNIT_KINDS would break the report's grouping contract."""
    model = _StubModel(
        layer_classes=[
            _StubDenseLayer,
            _StubMoeLayer,
            _StubLinearAttnLayer,
            _StubFusedAttnLayer,
        ]
    )
    units = _builder(HYBRID_MLP_MAP).build(model)

    assert units
    assert {unit.kind for unit in units} <= set(UNIT_KINDS)


def _adapter_class(module_name="analysis_fake_adapter"):
    """A class whose ``__module__`` points at a synthetic adapter module."""

    class _Adapter:
        """Stand-in for the model builder an adapter registers."""

    _Adapter.__module__ = module_name
    return _Adapter


def test_resolve_unit_map_returns_the_normalized_declaration(monkeypatch):
    """The builder consumes tuples, so lists in the declaration must not leak."""
    _fake_adapter(monkeypatch, unit_map=DENSE_MAP)

    resolved = resolve_unit_map("demo")

    assert resolved == {
        "attn": {"qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",)},
        "mlp": {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)},
        "top": {"lm_head": ("lm_head",)},
    }
    assert all(
        isinstance(names, tuple)
        for kinds in resolved.values()
        for names in kinds.values()
    )


def test_an_unknown_name_lists_the_models_that_are_available(monkeypatch):
    """A typo in the model name must say what *is* known, and where to add one."""
    _fake_adapter(monkeypatch, table={"known": DENSE_MAP})

    with pytest.raises(ModelNotRegistered) as excinfo:
        resolve_unit_map("unknown")

    text = str(excinfo.value)
    assert "'unknown' is not registered for analysis" in text
    assert "Available keys: known" in text
    assert unit_builder._UNIT_MAP_MODULE in text


def test_a_registered_model_missing_from_the_table_is_told_what_to_add(monkeypatch):
    """The message has to be actionable: name the module, the key and the schema."""
    _fake_adapter(monkeypatch, unit_map=_MISSING)

    with pytest.raises(ModelNotRegistered) as excinfo:
        resolve_unit_map("demo")

    text = str(excinfo.value)
    assert "amct_pytorch.experimental.analysis.unit_map" in text
    assert "\"demo\"" in text or "'demo'" in text
    assert "q_a_proj" not in text
    assert "q_proj" in text and "gate_up" in text and "lm_head" in text
    assert "moe models declare mlp.moe" in text
    assert "MLA models declare attn.mla" in text


@pytest.mark.parametrize(
    "declared,detail",
    [
        ([("attn", "qkv")], "the constant is a list, not a mapping"),
        ({"attm": {"qkv": ["q_proj"]}}, "unknown role 'attm', valid roles are attn"),
        ({"attn": ["qkv"]}, "role 'attn' maps to a list, not a mapping"),
        (
            {"attn": {"qqkv": ["q_proj"]}},
            "unknown unit kind 'qqkv', valid kinds are qkv",
        ),
        (
            {"attn": {"gate_up": ["gate_proj"]}},
            "kind 'gate_up' cannot be declared under role 'attn', which takes qkv, o, mla",
        ),
        (
            {"attn": {"linear_attn": ["in_proj"]}},
            "kind 'linear_attn' cannot be declared under role 'attn', which takes "
            "qkv, o, mla ('linear_attn' is assigned by the builder itself)",
        ),
        ({"attn": {"qkv": "q_proj"}}, "attn.qkv maps to a str, not a sequence"),
        ({"attn": {"qkv": []}}, "attn.qkv declares an empty name list"),
        ({"attn": {"qkv": [""]}}, "attn.qkv declares the non-string or blank name ''"),
        ({"attn": {"qkv": [3]}}, "attn.qkv declares the non-string or blank name 3"),
    ],
)
def test_a_declaration_that_cannot_be_honored_is_rejected_with_a_reason(
    monkeypatch, declared, detail
):
    """Every schema violation names the offending path, never a bare type error."""
    _fake_adapter(monkeypatch, unit_map=declared)

    with pytest.raises(ModelNotRegistered) as excinfo:
        resolve_unit_map("demo")

    text = str(excinfo.value)
    assert detail in text
    assert "the unit map of model 'demo'" in text
    assert "(from amct_pytorch.experimental.analysis.unit_map) is invalid" in text
    assert text.rstrip().endswith(unit_builder._UNIT_MAP_SCHEMA), "schema is quoted"


def test_a_valid_partial_declaration_keeps_only_what_it_declares(monkeypatch):
    """Roles absent from the declaration are absent from the normalized map."""
    _fake_adapter(monkeypatch, unit_map=ATTN_ONLY_MAP)

    resolved = resolve_unit_map("demo")

    assert set(resolved) == {"attn"}
    assert set(resolved["attn"]) == {"qkv", "o"}


def test_build_units_reads_the_declaration_of_a_registered_adapter(monkeypatch):
    """The whole path: registry, adapter module, declaration, real modules."""
    _fake_adapter(monkeypatch, unit_map=DENSE_MAP)
    model = _StubModel(num_layers=1)

    units = build_units(model, model_name="demo")

    assert _summary(units) == [
        ("qkv", "model.layers.0.attn.qkv", 0),
        ("o", "model.layers.0.attn.o", 0),
        ("gate_up", "model.layers.0.mlp.gate_up", 0),
        ("down", "model.layers.0.mlp.down", 0),
        ("lm_head", "top.lm_head", None),
    ]


def test_build_units_names_the_model_when_nothing_is_quantized(monkeypatch):
    """An unquantized checkpoint is a setup mistake, not an empty report."""
    _fake_adapter(monkeypatch, unit_map=DENSE_MAP)
    model = _StubModel(num_layers=1, layer=_PlainLayer, lm_head=False)

    with pytest.raises(ModelNotRegistered) as excinfo:
        build_units(model, model_name="demo")

    text = str(excinfo.value)
    assert "model 'demo' holds no quantized linear wrapper" in text
    assert "'weight_quantizer' and 'linear'" in text
    assert "apply quantization before running the analysis" in text


def test_the_wrapper_free_message_falls_back_to_a_generic_subject():
    """Without a model name the same failure still explains itself."""
    model = _StubModel(num_layers=1, layer=_PlainLayer, lm_head=False)

    with pytest.raises(ModelNotRegistered) as excinfo:
        _builder(DENSE_MAP).build(model)

    text = str(excinfo.value)
    assert "[model_not_registered] the model holds no quantized linear wrapper" in text
    assert "model '" not in text, "no name means no invented subject"


# --- the per-adapter child-name override ------------------------------------------


class _StubAttn(nn.Module):
    """A role container holding the projections an attention declares."""

    def __init__(self):
        super().__init__()
        self.q_proj = _StubQuantLinear()
        self.o_proj = _StubQuantLinear()


class _StubFFN(nn.Module):
    """A role container holding the projections a feed-forward declares."""

    def __init__(self):
        super().__init__()
        self.gate_proj = _StubQuantLinear()
        self.up_proj = _StubQuantLinear()
        self.down_proj = _StubQuantLinear()


class RenamedBlock(nn.Module):
    """A block whose attention and feed-forward use non-HF child names."""

    def __init__(self):
        super().__init__()
        self.attn = _StubAttn()
        self.ffn = _StubFFN()


class RenamedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([RenamedBlock() for _ in range(2)])
        self.lm_head = _StubQuantLinear()


RENAMED_MAP = {
    "children": {"attn": ["attn"], "mlp": ["ffn"]},
    "attn": {"qkv": ["q_proj"], "o": ["o_proj"]},
    "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
    "top": {"lm_head": ["lm_head"]},
}


def test_children_overrides_reach_the_units():
    model = RenamedModel()
    units = AnalysisUnitBuilder(RENAMED_MAP).build(model)
    kinds = [unit.kind for unit in units]
    # Two blocks x (qkv + o + gate_up + down) + one lm_head; nothing falls
    # through to `other` because the declared children were walked.
    assert kinds == [
        "qkv",
        "o",
        "gate_up",
        "down",
        "qkv",
        "o",
        "gate_up",
        "down",
        "lm_head",
    ]


def test_the_overridden_names_still_name_units_by_role():
    model = RenamedModel()
    units = AnalysisUnitBuilder(RENAMED_MAP).build(model)
    assert units[0].name.endswith("attn.qkv")
    assert units[2].name.endswith("mlp.gate_up")


def test_without_the_override_the_renamed_children_fall_to_other():
    model = RenamedModel()
    standard_map = {
        "attn": {"qkv": ["q_proj"], "o": ["o_proj"]},
        "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
        "top": {"lm_head": ["lm_head"]},
    }
    units = AnalysisUnitBuilder(standard_map).build(model)
    # Top units are emitted before the `other` sweep: the lm_head stays a
    # declared unit, and every block projection falls through.
    assert units[0].kind == "lm_head"
    assert all(unit.kind == "other" for unit in units[1:])


def test_an_unoverridden_role_keeps_its_default_child():
    model = RenamedModel()
    model.layers[0].self_attn = _StubAttn()
    partial = {
        "children": {"mlp": ["ffn"]},
        "attn": {"qkv": ["q_proj"], "o": ["o_proj"]},
        "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
    }
    units = AnalysisUnitBuilder(partial).build(model)
    kinds = [unit.kind for unit in units]
    # Block 0's default self_attn child resolves qkv and o alongside the
    # renamed ffn; block 1 has no self_attn, so its attention projections
    # fall through to `other` -- the override is per role, not per block.
    assert kinds[:4] == ["qkv", "o", "gate_up", "down"]
    assert kinds[4:6] == ["gate_up", "down"]
    assert kinds[6:] == ["other"] * 5


def test_children_accepts_several_names_per_role():
    class TwinBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_a = _StubAttn()
            self.attn_b = _StubAttn()

    class TwinModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([TwinBlock()])

    unit_map = {
        "children": {"attn": ["attn_a", "attn_b"]},
        "attn": {"qkv": ["q_proj"], "o": ["o_proj"]},
    }
    units = AnalysisUnitBuilder(unit_map).build(TwinModel())
    assert [unit.kind for unit in units] == ["qkv", "o", "qkv", "o"]


def test_each_container_of_a_multi_child_role_gets_its_own_unit_name():
    """Two containers under one role must not collapse onto one name.

    A unit name is part of a variant's cache label; two units sharing it means
    the second is served the first one's measured losses instead of being
    measured, and ``_merge_rows`` then refuses the run for identity drift.
    """

    class TwinBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_a = _StubAttn()
            self.attn_b = _StubAttn()

    class TwinModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([TwinBlock()])

    unit_map = {
        "children": {"attn": ["attn_a", "attn_b"]},
        "attn": {"qkv": ["q_proj"], "o": ["o_proj"]},
    }
    names = [unit.name for unit in AnalysisUnitBuilder(unit_map).build(TwinModel())]
    assert len(names) == len(set(names))
    assert names == [
        "layers.0.attn_a.qkv",
        "layers.0.attn_a.o",
        "layers.0.attn_b.qkv",
        "layers.0.attn_b.o",
    ]


def test_a_role_with_one_child_keeps_the_role_based_name():
    """The renaming above must not move the names the reports already use."""

    class OneBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = _StubAttn()

    class OneModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([OneBlock()])

    unit_map = {
        "children": {"attn": ["ffn"]},
        "attn": {"qkv": ["q_proj"], "o": ["o_proj"]},
    }
    names = [unit.name for unit in AnalysisUnitBuilder(unit_map).build(OneModel())]
    assert names == ["layers.0.attn.qkv", "layers.0.attn.o"]


@pytest.mark.parametrize(
    "declared, message",
    [
        ({"children": {"nope": ["x"]}}, "unknown role"),
        ({"children": {"attn": "self_attn"}}, "must be a sequence"),
        ({"children": {"attn": []}}, "empty name list"),
        ({"children": {"attn": [5]}}, "non-string or blank"),
    ],
)
def test_a_bad_children_declaration_is_rejected(declared, message):
    unit_map = dict(declared)
    unit_map.setdefault("attn", {"qkv": ["q_proj"]})
    with pytest.raises(ModelNotRegistered, match=message):
        AnalysisUnitBuilder(unit_map).build(RenamedModel())


# --- stacked role containers (LongCat's dual attention) -----------------------------


class _MlaContainer(nn.Module):
    """A single MLA with both spellings a checkpoint may carry."""

    def __init__(self):
        super().__init__()
        self.q_a_proj = _StubQuantLinear()
        self.q_b_proj = _StubQuantLinear()
        self.o_proj = _StubQuantLinear()


class StackedModel(nn.Module):
    """Blocks whose attention child is the ModuleList itself (LongCat)."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(2):
            block = nn.Module()
            block.self_attn = nn.ModuleList([_MlaContainer(), _MlaContainer()])
            self.layers.append(block)


def test_a_stacked_attention_resolves_every_projection_of_every_entry():
    unit_map = {
        "children": {"attn": ["self_attn"]},
        "attn": {"mla": ["q_a_proj", "q_b_proj", "o_proj"]},
    }
    units = AnalysisUnitBuilder(unit_map).build(StackedModel())
    assert [unit.kind for unit in units] == ["mla", "mla"]
    # Six members per unit: three projections from each stacked entry.
    assert all(len(unit.members) == 6 for unit in units)


# --- every registered adapter declares a valid map -------------------------------


def _registry_name_of(decorator: object) -> str | None:
    """The registry name an ``@MODEL_REGISTRY.register(name=...)`` decorator sets."""
    if not isinstance(decorator, ast.Call):
        return None
    func = decorator.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "register"
        and isinstance(func.value, ast.Name)
        and func.value.id == "MODEL_REGISTRY"
    ):
        return None
    for keyword in decorator.keywords:
        if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
            return keyword.value.value
    return None


def _base_name(base: object) -> str | None:
    """The class name a base expression spells, ignoring any module prefix."""
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return None


def _registered_adapters(root: Path) -> dict[str, bool]:
    """Map each registry name to whether its adapter can build a torch model.

    Deploy-only adapters are registered so the deploy path can find them, but
    they never subclass ``BaseModel`` and never construct a model, so the
    analysis cannot group them.  The distinction is derived from the source
    rather than kept in a list, so a newly registered deploy-only adapter does
    not have to be added by hand before this test passes.
    """
    bases: dict[str, set[str]] = {}
    registered: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases[node.name] = {
                name for base in node.bases if (name := _base_name(base)) is not None
            }
            for decorator in node.decorator_list:
                name = _registry_name_of(decorator)
                if name is not None:
                    registered.append((name, node.name))

    def builds_a_model(class_name: str, stack: frozenset[str]) -> bool:
        if class_name == "BaseModel":
            return True
        if class_name in stack:
            # A cycle cannot lead to ``BaseModel`` that the class did not
            # already inherit directly.
            return False
        parents = bases.get(class_name)
        if parents is None:
            # A base the tree does not define cannot be traced; assuming it
            # does not build a model would let a map-less architecture slip
            # through, so ask for a map instead.
            return True
        return any(builds_a_model(base, stack | {class_name}) for base in parents)

    return {name: builds_a_model(cls, frozenset()) for name, cls in registered}


def test_every_supported_model_is_registered_and_has_a_valid_unit_map() -> None:
    """The analysis may promise only the models it names in its supported set.

    ``ANALYSIS_SUPPORTED_MODELS`` is that promise, so it is also the scope of
    this guard: each name there must resolve to a registered adapter that
    builds a torch model, and that adapter must have a unit map.  Guarding the
    whole registry instead would fail whenever the target branch registers a
    deploy-only adapter this package never analyses.
    """
    root = Path(__file__).resolve().parents[4] / "amct_pytorch/common/models/llm"
    adapters = _registered_adapters(root)

    unsupported = sorted(
        name for name in ANALYSIS_SUPPORTED_MODELS if name not in adapters
    )
    assert not unsupported, (
        f"supported models the registry does not know: {unsupported}"
    )

    unmapped = sorted(
        name for name in ANALYSIS_SUPPORTED_MODELS if name not in UNIT_MAPS
    )
    assert not unmapped, f"supported models without a unit map: {unmapped}"

    for model_name in sorted(ANALYSIS_SUPPORTED_MODELS):
        # A deploy-only adapter cannot be handed to the analysis at all, so a
        # supported entry must be one that builds a model.
        assert adapters[model_name], (
            f"supported model builds no torch model: {model_name}"
        )

    for model_name, declared in sorted(UNIT_MAPS.items()):
        normalized = unit_builder._normalize_unit_map(
            declared, unit_builder._UNIT_MAP_MODULE, model_name
        )
        # Every entry must at least declare its attention projections; one
        # that declares none would score every projection as `other` and
        # silently shrink the report.
        assert "attn" in normalized and normalized["attn"], model_name


# --- activation switches ------------------------------------------------------------------


def test_an_activation_switch_joins_the_unit_whose_block_holds_it() -> None:
    """``inp_afq`` is a sibling of the projections, not a child of one.

    Subtree containment therefore cannot reach it, which is why every one of
    them used to be reported as owned by nobody and the per-unit scores
    described weight quantization alone.
    """
    model = _StubModel(layer=_StubDenseLayer)
    attn = model.model.layers[0].self_attn
    attn.inp_afq = _StubActivation()
    attn.o_proj_afq = _StubActivation()
    units = AnalysisUnitBuilder(DENSE_MAP).build(model)
    qkv = next(u for u in units if u.kind == "qkv")
    o_unit = next(u for u in units if u.kind == "o")
    assert attn.inp_afq in qkv.members
    assert attn.o_proj_afq in o_unit.members
    assert attn.inp_afq not in o_unit.members


def test_a_dead_matmul_switch_is_never_claimed() -> None:
    """``qk_matmul``'s quantizers only run under ``attn-cache``.

    The analysis quantizes ``mlp`` + ``attn-linear``, so those nodes exist in
    the tree and never execute.  Claiming them would put a hundred dead toggles
    into every per-unit variant.
    """
    model = _StubModel(layer=_StubDenseLayer)
    attn = model.model.layers[0].self_attn
    matmul = nn.Module()
    matmul.l_node = _StubActivation()
    matmul.r_node = _StubActivation()
    attn.qk_matmul = matmul
    units = AnalysisUnitBuilder(DENSE_MAP).build(model)
    claimed = {id(m) for unit in units for m in unit.members}
    assert id(matmul.l_node) not in claimed
    assert id(matmul.r_node) not in claimed


def test_an_unknown_activation_name_stays_unclaimed() -> None:
    """A switch this table does not know is visible, not silently absorbed."""
    model = _StubModel(layer=_StubDenseLayer)
    attn = model.model.layers[0].self_attn
    attn.mystery_quant = _StubActivation()
    units = AnalysisUnitBuilder(DENSE_MAP).build(model)
    claimed = {id(m) for unit in units for m in unit.members}
    assert id(attn.mystery_quant) not in claimed
    inventory = build_inventory(model, units)
    assert "model.layers.0.self_attn.mystery_quant" in inventory.unassigned


def test_the_activation_table_covers_the_names_the_adapters_use() -> None:
    """The four live switches, and nothing that only exists as a dead one."""
    assert ACTIVATION_SWITCH_KINDS["inp_afq"] == "qkv"
    assert ACTIVATION_SWITCH_KINDS["o_proj_afq"] == "o"
    assert ACTIVATION_SWITCH_KINDS["input_quant"] == "gate_up"
    assert ACTIVATION_SWITCH_KINDS["hidden_quant"] == "down"
    for dead in ("l_node", "r_node"):
        assert dead not in ACTIVATION_SWITCH_KINDS


@pytest.mark.parametrize(
    "declared",
    [
        {"nope": ["x"]},
        {"attn": "self_attn"},
        {"attn": []},
        {"attn": [5]},
        {"attn": [""]},
    ],
)
def test_both_children_paths_reject_with_the_same_detail(declared):
    """One validator, two callers: the messages must not drift apart.

    ``_normalize_unit_map`` checks a declaration from ``UNIT_MAPS`` and
    ``_resolve_children`` checks one handed straight to the public builder;
    they used to carry two hand-written copies of the same five checks with
    different wording.
    """
    unit_map = {"attn": {"qkv": ["q_proj"]}, "children": declared}
    with pytest.raises(ModelNotRegistered) as direct:
        AnalysisUnitBuilder(unit_map)
    with pytest.raises(ModelNotRegistered) as normalized:
        unit_builder._normalize_unit_map(dict(unit_map), "mod", "m")
    direct_detail = str(direct.value).removeprefix("[model_not_registered] ")
    assert direct_detail in str(normalized.value)
    assert unit_builder.CHILDREN_KEY in direct_detail
