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
import copy
import io
import weakref
from types import SimpleNamespace

import torch
import torch.nn as nn

from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_linear import QuantLinear

register_dtype()


def _args(algos=(), quant_dtype="int", w_bits=8):
    return SimpleNamespace(
        algos=list(algos),
        quant_dtype=quant_dtype,
        w_bits=w_bits,
        quant_target=[],
    )


def _make_linear_and_quant(in_features=4, out_features=8):
    linear = nn.Linear(in_features, out_features)
    return linear, QuantLinear(_args(), linear, w_bits=8, name="proj", a_bits=16)


def test_quant_linear_init_records_weight_size_in_args():
    linear, q = _make_linear_and_quant(4, 8)
    # args.w_size mutated as side effect
    assert tuple(q.args.w_size) == (8, 4)
    assert q.eval_mode is False
    assert q.cached_eval_weight is None
    assert isinstance(q.algo_refs["structure"], nn.Identity)
    assert isinstance(q.algo_refs["activation"], nn.Identity)


def test_quant_linear_train_forward_observe_quantizer_matches_plain_linear():
    linear, q = _make_linear_and_quant(4, 8)
    q.weight_quantizer.is_observe = True
    x = torch.randn(2, 4)
    expected = linear(x)
    assert torch.allclose(q(x), expected, atol=1e-6)


def test_quant_linear_train_forward_quantized_weight_changes_output():
    linear, q = _make_linear_and_quant(4, 8)
    # Make weights large so int8 quantization is visible.
    with torch.no_grad():
        linear.weight.copy_(
            torch.linspace(-10, 10, steps=linear.weight.numel()).reshape_as(
                linear.weight
            )
        )
    x = torch.randn(2, 4)
    plain = linear(x)
    quantized = q(x)
    assert quantized.shape == plain.shape
    # Output should not be exactly equal once quantization is taken.
    assert not torch.allclose(quantized, plain, atol=1e-7)


def test_quant_linear_eval_mode_caches_quantized_weight():
    linear, q = _make_linear_and_quant(4, 8)
    q.eval_mode = True
    x = torch.randn(2, 4)
    out_first = q(x)
    cached = q.cached_eval_weight
    assert cached is not None
    # Second call with the same transform must reuse the cache.
    out_second = q(x)
    assert q.cached_eval_weight is cached
    assert torch.equal(out_first, out_second)


def test_quant_linear_eval_mode_invalidates_cache_when_structure_changes():
    linear, q = _make_linear_and_quant(4, 8)
    q.eval_mode = True

    def transform(weight, inv_t=False, name=None):
        return weight  # identity-but-distinct callable

    def transform_other(weight, inv_t=False, name=None):
        return weight

    x = torch.randn(2, 4)
    q.algo_refs["structure"] = transform
    q(x)
    first_cached = q.cached_eval_weight
    q.algo_refs["structure"] = transform_other
    q(x)
    assert q.cached_eval_weight is not first_cached


def test_quant_linear_distinguishes_structures_with_reused_id(monkeypatch):
    # Simulate reuse deterministically, independently of the Python allocator.
    monkeypatch.setattr(
        "amct_pytorch.quantization.modules.quant_linear.id",
        lambda _: 7,
        raising=False,
    )
    linear, q = _make_linear_and_quant(4, 2)
    q.eval_mode = True
    with torch.no_grad():
        linear.weight.fill_(1.0)
        linear.bias.zero_()
    x = torch.ones(1, 4)

    def scale(factor):
        return lambda weight, **kwargs: (
            weight * factor if kwargs.get("inv_t") else weight
        )

    first = scale(1)
    q.algo_refs["structure"] = first
    q(x)
    cached = q.cached_eval_weight
    q(x)
    assert q.cached_eval_weight is cached
    released = weakref.ref(first)
    q.algo_refs["structure"] = None
    del first
    assert released() is None
    q.algo_refs["structure"] = scale(2)
    result = q(x)
    torch.testing.assert_close(result, torch.full_like(result, 8.0))


def test_quant_linear_rebuilds_for_non_weakrefable_structure(caplog):
    class Scale:
        __slots__ = ()

        def __call__(self, weight, **kwargs):
            return weight * 2 if kwargs.get("inv_t") else weight

    linear, q = _make_linear_and_quant(4, 2)
    q.algo_refs["structure"] = Scale()
    q.eval_mode = True
    with torch.no_grad():
        linear.weight.fill_(1.0)
        linear.bias.zero_()
    x = torch.ones(1, 4)
    with caplog.at_level("DEBUG", logger="Log"):
        first = q(x)
        cached = q.cached_eval_weight
        second = q(x)
    torch.testing.assert_close(first, torch.full_like(first, 8.0))
    torch.testing.assert_close(second, first)
    assert cached is not None and q.cached_eval_weight is not None
    assert q.cached_eval_weight is not cached
    assert q._cached_transform_ref is None
    assert caplog.text.count("cannot be weakly referenced") == 2


def test_quant_linear_structure_ref_does_not_break_serialization():
    _, q = _make_linear_and_quant(4, 2)
    q.eval_mode = True
    x = torch.ones(1, 4)
    expected = q(x)
    buffer = io.BytesIO()
    torch.save(q, buffer)
    restored = copy.deepcopy(q)
    torch.testing.assert_close(restored(x), expected)


def test_quant_linear_uses_structure_transform_with_inv_t_and_name():
    linear = nn.Linear(4, 8)
    captured = {}

    def transform(tensor, inv_t=False, name=None):
        if inv_t:
            captured["inv_t"] = inv_t
            captured["name"] = name
            return tensor * 0  # easy to verify path was taken
        return tensor

    q = QuantLinear(
        _args(), linear, w_bits=8, name="proj", a_bits=16, structure=transform
    )
    out = q(torch.zeros(1, 4))
    assert captured == {"inv_t": True, "name": "proj"}
    # weight zeroed -> output is bias only.
    assert torch.allclose(out, linear.bias.expand_as(out), atol=1e-6)


def test_quant_linear_forward_applies_structure_then_activation_from_refs():
    linear = nn.Linear(4, 8)
    cmds = []

    def structure(x, inv_t=False, name=None):
        cmds.append("structure")
        return x

    def activation(x):
        cmds.append("activation")
        return x

    q = QuantLinear(
        _args(),
        linear,
        w_bits=8,
        name="proj",
        a_bits=16,
        structure=structure,
        activation=activation,
    )
    q(torch.zeros(1, 4))
    assert cmds[:2] == ["structure", "activation"]
    assert cmds.count("structure") == 2


def test_quant_linear_export_deploy_returns_quant_dtype_payload():
    _, q = _make_linear_and_quant(4, 8)
    out = q.export_deploy()
    assert "qweight" in out
    assert "weight_scale" in out


def test_quant_linear_export_deploy_applies_own_structure_and_activation_refs():
    linear = nn.Linear(4, 8)
    seen = {}

    class _Structure(nn.Module):
        algo_name = "LET"

        def forward(self, weight, inv_t=False, name=None):
            seen["inv_t"] = inv_t
            seen["name"] = name
            return weight

        def export_deploy_params(self):
            return {"let_scale": torch.ones(1)}

    class _Activation(nn.Module):
        algo_names = ("LAC",)

        def export_deploy_params(self):
            return {}

    q = QuantLinear(
        _args(),
        linear,
        w_bits=8,
        name="proj",
        a_bits=4,
        structure=_Structure(),
        activation=_Activation(),
    )
    out = q.export_deploy()
    assert seen == {"inv_t": True, "name": "proj"}
    assert torch.equal(out["let_scale"], torch.ones(1))
    assert q.deploy_a_bits() == 4
    assert q.algo_names() == ("LET", "LAC")


def test_quant_linear_records_refs_without_registering_modules():
    structure = nn.Linear(4, 4)
    activation = nn.Linear(4, 4)
    q = QuantLinear(
        _args(),
        nn.Linear(4, 8),
        w_bits=8,
        name="proj",
        a_bits=16,
        structure=structure,
        activation=activation,
    )
    assert q.algo_refs["structure"] is structure
    assert q.algo_refs["activation"] is activation
    names = [name for name, _ in q.named_modules()]
    assert not any("structure" in name or "activation" in name for name in names)
    assert not any("algo_refs" in key for key in q.state_dict())
