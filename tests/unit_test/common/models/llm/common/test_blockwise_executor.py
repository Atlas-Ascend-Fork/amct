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
"""Unit tests for blockwise node execution and vLLM type tables."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from amct_pytorch.algorithms.quant import (
    AlgoBuildContext,
    register_algorithms,
)
from amct_pytorch.algorithms.quant.flatquant import FlatQuant
from amct_pytorch.algorithms.quant.let import LET
from amct_pytorch.common.models.llm.common.deploy_contracts import DeployNode
from amct_pytorch.common.models.llm.common.deployment.blockwise.executor import (
    export_layer,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    make_blockwise_description,
)
from amct_pytorch.common.models.llm.common.deployment.vllm_adapter import (
    VLLMQuantTypeSpec,
    adapt_blockwise_payload,
    build_quant_type,
)
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.dtypes.int_impl import scale_fp32_to_u64
from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer
from amct_pytorch.quantization.modules.quant_linear import QuantLinear
from amct_pytorch.quantization.modules.quant_matmul import QuantizedMatmul

W = VLLMQuantTypeSpec
KEY = "model.layers.0.q_proj.weight"


def make_args(**overrides):
    values = {
        "w_bits": 8,
        "a_bits": 8,
        "quant_dtype": "int",
        "algos": [],
        "block_size_col": 128,
        "scale_dtype": "fp32",
        "is_per_tensor": True,
        "quant_target": ["attn-linear"],
        "k_size": 4,
        "w_size": (4, 4),
    }
    values.update(overrides)
    register_algorithms()
    register_dtype()
    return SimpleNamespace(**values)


def make_quant_linear(
    args,
    w_bits=8,
    a_bits=8,
    in_features=4,
    name="q_proj",
    *,
    structure=None,
    activation=None,
):
    return QuantLinear(
        args,
        nn.Linear(in_features, 4),
        w_bits=w_bits,
        a_bits=a_bits,
        name=name,
        structure=structure,
        activation=activation,
    )


def make_weight_node(module, key=KEY):
    return DeployNode(
        key=key,
        module=module,
        quant_dtype=_module_quant_dtype(module),
        source_checkpoint_name=key,
    )


def _module_quant_dtype(module):
    if isinstance(module, QuantizedMatmul):
        return module.quant_args.quant_dtype
    return module.weight_quantizer.args.quant_dtype


def make_cache_node(key, matmul, side):
    return DeployNode(
        key=key,
        module=matmul,
        quant_dtype=_module_quant_dtype(matmul),
        side=side,
    )


def _param(key, suffix):
    return f"{key.removesuffix('.weight')}.{suffix}"


def _fill_lac(module):
    module.algorithms["lac"].maxval.fill_(1.0)
    module.algorithms["lac"].minval.fill_(-1.0)


def _lac_activation(args, bits=8):
    activation = ActivationQuantizer(args, bits=bits)
    _fill_lac(activation)
    return activation


def _record_export(monkeypatch, quantizer):
    seen = []
    original = quantizer.export_deploy
    monkeypatch.setattr(
        quantizer,
        "export_deploy",
        lambda weight: seen.append(weight.detach().clone()) or original(weight),
    )
    return seen


def make_cache_matmul(args, l_bits=8, r_bits=8, dim=4, lac=False):
    matmul = QuantizedMatmul(args, l_bits, r_bits, dim, dim)
    for node in (matmul.l_node, matmul.r_node) if lac else ():
        _fill_lac(node)
    return matmul


class _MultiActivation(nn.Module):
    def __init__(self, bits=8):
        super().__init__()
        self.bits, self.args, self.algo_names = (
            bits,
            SimpleNamespace(quant_dtype="int"),
            ("FOO", "LAC"),
        )

    def export_deploy_params(self):
        return {"foo_param": torch.ones(1), "lac_maxval": torch.ones(1)}


class _Structure(nn.Module):
    def __init__(self, algo_name, params):
        super().__init__()
        self.algo_name, self.params = algo_name, params

    def export_deploy_params(self):
        return dict(self.params)

    def forward(self, x, inv_t=False, name=None):
        return x


_ACTIVATIONS = {"multi": lambda args: _MultiActivation()}


def _build_structure(tag, args):
    if tag == "custom":
        return _Structure("CUSTOM", {"custom_param": torch.ones(1)})
    return None


def _build_activation(tag, args):
    builder = _ACTIVATIONS.get(tag)
    return builder(args) if builder else None


@pytest.mark.parametrize(
    "case",
    [
        (None, None, 8, 8, "W8A8_DYNAMIC", ""),
        (None, None, 16, 16, "FLOAT", ""),
        ("custom", None, 8, 8, "W8A8_CUSTOM_DYNAMIC", "custom_param"),
        (None, "multi", 8, 8, "W8A8_FOO_LAC_DYNAMIC", "foo_param lac_maxval"),
    ],
)
def test_export_weight_node_scenarios(case):
    structure, activation, w_bits, a_bits, expected, params = case
    args = make_args(w_bits=w_bits, a_bits=a_bits, algos=[])
    structure_module = _build_structure(structure, args)
    activation_module = _build_activation(activation, args)
    linear = make_quant_linear(
        args,
        w_bits,
        a_bits,
        8,
        structure=structure_module,
        activation=activation_module,
    )
    node = make_weight_node(linear)

    result = export_layer([node])
    qt = result.tensor_name_to_quant_type_map
    assert qt[node.key] == expected
    assert node.key in result.tensors
    assert result.replaced_source_tensor_names == frozenset({node.key})
    for name in params.split():
        assert qt[_param(node.key, name)] == expected
        assert _param(node.key, name) in result.tensors
    if expected == "FLOAT":
        assert set(result.tensors) == {node.key}
        assert torch.equal(result.tensors[node.key], linear.linear.weight)
    elif structure is None and activation is None:
        assert set(result.tensors) == {
            node.key,
            _param(node.key, "weight_scale"),
            _param(node.key, "weight_offset"),
        }


def test_export_weight_node_requires_weight(monkeypatch):
    args = make_args()
    linear = make_quant_linear(args)
    monkeypatch.setattr(linear.weight_quantizer, "export_deploy", lambda weight: {})
    with pytest.raises(RuntimeError, match="did not write a weight"):
        export_layer([make_weight_node(linear)])


def test_export_cache_branches():
    args = make_args(quant_target=["attn-cache"])
    matmul = make_cache_matmul(args)
    matmul.l_node = _MultiActivation()
    result = export_layer([make_cache_node("q_cache", matmul, "left")])
    qt = result.tensor_name_to_quant_type_map
    assert qt["q_cache.foo_param"] == "CACHE_A8_INT_FOO_LAC"
    assert "q_cache.foo_param" in result.tensors
    assert "q_cache.lac_maxval" in result.tensors
    args = make_args(algos=["let", "lac"], quant_target=["attn-cache"])
    matmul = make_cache_matmul(args, lac=True)
    nodes = [
        make_cache_node("q_cache", matmul, "left"),
        make_cache_node("k_cache", matmul, "right"),
    ]
    weight = make_quant_linear(args, 8, 8, activation=_lac_activation(args))
    weight_node = make_weight_node(weight)
    result = export_layer([*nodes, weight_node])
    qt = result.tensor_name_to_quant_type_map
    assert "q_cache.lac_maxval" in result.tensors
    assert "k_cache.let_scale" in result.tensors
    assert qt["q_cache.lac_maxval"] == "CACHE_A8_INT_LAC_LET"
    assert qt[KEY] == "W8A8_LAC_DYNAMIC"
    assert KEY in result.tensors
    args = make_args(algos=[], quant_target=["attn-cache"])
    node = make_cache_node("q_cache", make_cache_matmul(args), "left")
    assert export_layer([node]).tensors == {}
    args = make_args(quant_dtype="mxfp", algos=["let"], quant_target=["attn-cache"])
    matmul = make_cache_matmul(args, 16, 8)
    assert matmul.left_transform is None
    assert matmul.right_transform is not None
    nodes = [
        make_cache_node("q_cache", matmul, "left"),
        make_cache_node("k_cache", matmul, "right"),
    ]
    result = export_layer(nodes)
    qt = result.tensor_name_to_quant_type_map
    assert qt["k_cache.let_scale"] == "CACHE_A8_MXFP8_LET"
    assert "k_cache.let_scale" in result.tensors
    assert "q_cache.let_scale" not in result.tensors
    assert "q_cache.let_scale" not in qt
    args = make_args(algos=["flatquant"], quant_target=["attn-cache"], k_size=2)
    matmul = make_cache_matmul(args, dim=8)
    nodes = [
        make_cache_node("q_cache", matmul, "left"),
        make_cache_node("k_cache", matmul, "right"),
    ]
    result = export_layer(nodes)
    qt = result.tensor_name_to_quant_type_map
    assert qt["q_cache.left_trans"] == "CACHE_A8_INT_FLATQUANT"
    assert "k_cache.right_trans" in result.tensors


@pytest.mark.parametrize(
    "kind,algo,scale,dtype,w_bits,in_features,dim,expected",
    [
        ("fold", "let", 0.0, "int", 8, 4, 4, "W8A8_LET_DYNAMIC"),
        ("fold", "flatquant", 0.0, "int", 4, 8, 8, "W4A4_FLATQUANT_DYNAMIC"),
        ("mixed", "let", 0.0, "int", 16, 8, 8, "FLOAT"),
    ],
)
def test_export_structure_folds_and_16bit(
    kind, algo, scale, dtype, w_bits, in_features, dim, expected, monkeypatch
):
    args = make_args(
        quant_dtype=dtype,
        w_bits=w_bits,
        a_bits=w_bits,
        algos=["let", "lac"] if kind == "mixed" else [],
    )
    ctx = AlgoBuildContext(dim_size=dim, matrix_size=4)
    structure = None
    if algo == "let":
        structure = LET(args, ctx)
        structure.log_scale.data.fill_(scale)
    elif algo == "flatquant":
        structure = FlatQuant(args, ctx)
    linear = make_quant_linear(args, w_bits, w_bits, in_features, structure=structure)
    node = make_weight_node(linear)
    nodes = [node]
    quant_key = None
    if kind == "mixed":
        quant_structure = LET(args, AlgoBuildContext(dim_size=8))
        quant_activation = _lac_activation(args)
        quant = make_quant_linear(
            args,
            w_bits=4,
            a_bits=8,
            in_features=8,
            name="down_proj",
            structure=quant_structure,
            activation=quant_activation,
        )
        quant_key = "model.layers.0.mlp.down_proj.weight"
        nodes.append(make_weight_node(quant, key=quant_key))
    if kind == "fold":
        seen = _record_export(monkeypatch, linear.weight_quantizer)
    else:

        def fail_export(_weight):
            raise AssertionError("16/16 structure must not export a weight")

        monkeypatch.setattr(linear.weight_quantizer, "export_deploy", fail_export)
    result = export_layer(nodes)
    qt = result.tensor_name_to_quant_type_map
    assert qt[node.key] == expected
    assert node.key in result.tensors
    sources = {node.key} if quant_key is None else {node.key, quant_key}
    assert result.replaced_source_tensor_names == frozenset(sources)
    if kind == "fold":
        assert len(seen) == 1
        assert torch.equal(seen[0], structure(linear.linear.weight, True, node.key))
        if algo == "let":
            assert _param(node.key, "let_scale") in result.tensors
        else:
            assert _param(node.key, "weight_offset") in result.tensors
            assert _param(node.key, "weight_bias") in result.tensors
            assert _param(node.key, "scale_bias") not in result.tensors
    else:
        assert torch.equal(result.tensors[node.key], linear.linear.weight)
        if quant_key is not None:
            assert qt[quant_key] == "W4A8_LAC_LET_DYNAMIC"
            assert quant_key in result.tensors
            assert (
                result.tensors[_param(quant_key, "weight_scale")].dtype == torch.float32
            )
            assert _param(quant_key, "weight_offset") in result.tensors
            assert _param(quant_key, "weight_bias") in result.tensors


@pytest.mark.parametrize(
    "dtype,bits,algo_names,expected",
    [
        ("int", 8, ("LAC",), "CACHE_A8_INT_LAC"),
        ("int", 8, ("LET", "FOO", "LAC"), "CACHE_A8_INT_FOO_LAC_LET"),
        ("mxfp", 4, (), "CACHE_A4_MXFP4_DYNAMIC"),
        ("mxfp", 16, ("LET",), "FLOAT"),
        ("mxfp", 8, ("LHT",), "CACHE_A8_MXFP8_LHT"),
    ],
)
def test_build_quant_type_cache_matrix(dtype, bits, algo_names, expected):
    spec = VLLMQuantTypeSpec(dtype, None, bits, algo_names)
    assert build_quant_type(spec) == expected


@pytest.mark.parametrize(
    "spec,expected",
    [
        (W("int", 8, 8), "W8A8_DYNAMIC"),
        (W("int", 16, 16), "FLOAT"),
        (W("int", 4, 4), "W4A4_DYNAMIC"),
        (W("int", 4, 8), "W4A8_DYNAMIC"),
        (W("int", 4, 16), "W4A16"),
        (W("mxfp", 4, 8), "W4A8_MXFP"),
        (W("mxfp", 4, 4), "W4A4_MXFP4"),
        (W("mxfp", 4, 16), "W4A16_MXFP4"),
        (W("mxfp", 8, 16), "W8A16_MXFP8"),
        (W("mxfp", 4, 4, ("LHT",)), "W4A4_MXFP4_LHT"),
        (W("int", 4, 4, ("LHT",)), "W4A4_LHT_DYNAMIC"),
        (W("hifp", 4, 4), "W4A4_HIFP4"),
        (
            W("int", 4, 4, ("LET", "FOO", "LAC")),
            "W4A4_FOO_LAC_LET_DYNAMIC",
        ),
        (W("int", 8, 8, ("CUSTOM",)), "W8A8_CUSTOM_DYNAMIC"),
    ],
)
def test_build_quant_type_weight_matrix(spec, expected):
    assert build_quant_type(spec) == expected


def test_adapt_blockwise_payload_and_description():
    scale = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
    qweight = torch.zeros(2, 2, dtype=torch.int8)
    base = {"qweight": qweight, "weight_scale": scale}
    with_bias = {**base, "weight_bias": torch.ones(2, 2, dtype=torch.int32)}
    spec = W("int", 8, 8)
    payloads = [
        adapt_blockwise_payload(base, spec),
        adapt_blockwise_payload(with_bias, spec),
    ]
    assert set(payloads[0]) == {"weight", "weight_scale", "weight_offset"}
    assert torch.allclose(payloads[0]["weight_scale"], scale)
    assert torch.equal(payloads[0]["weight_offset"], torch.zeros_like(scale))
    assert set(payloads[1]) == {
        "weight",
        "weight_scale",
        "weight_offset",
        "weight_bias",
    }
    assert "scale_bias" not in payloads[1]
    description = make_blockwise_description(
        {"a.weight", "a.weight_scale", "b.weight"},
        {
            "a.weight": "W8A8_DYNAMIC",
            "a.weight_scale": "W8A8_DYNAMIC",
            "b.weight": "FLOAT",
        },
    )
    assert description["model_quant_type"] == "W8A8_DYNAMIC"
    assert description["group_size"] == 0
    assert description["b.weight"] == "FLOAT"
    mx = make_blockwise_description(
        {"a.weight"}, {"a.weight": "W4A4_MXFP4", "a.weight_scale": "W4A4_MXFP4"}
    )
    assert mx["group_size"] == 32
    hif4 = make_blockwise_description({"a.weight"}, {"a.weight": "W4A4_HIFP4"})
    assert hif4["group_size"] == 64
    hif4_mxfp = make_blockwise_description(
        {"a.weight", "b.weight"},
        {"a.weight": "W4A4_MXFP4", "b.weight": "W4A4_HIFP4"},
    )
    assert hif4_mxfp["group_size"] == 64
    hif8 = make_blockwise_description({"a.weight"}, {"a.weight": "W8A8_HIFP8"})
    assert hif8["group_size"] == 0
    non_float = make_blockwise_description(
        {"a.weight", "b.weight", "c.weight", "d.weight"},
        {
            "a.weight": "FLOAT",
            "b.weight": "W8A8_DYNAMIC",
            "c.weight": "W4A4_MXFP4",
            "d.weight": "W4A4_MXFP4",
        },
    )
    assert non_float["model_quant_type"] == "W8A8_DYNAMIC"
    assert non_float["group_size"] == 32
    assert (
        make_blockwise_description(
            {"a.weight", "cache"},
            {"a.weight": "FLOAT", "cache": "CACHE_A8_INT_LAC"},
        )["model_quant_type"]
        == "FLOAT"
    )


def test_adapt_blockwise_payload_decodes_int4_scale_and_preserves_params():
    scale = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
    packed_scale = scale_fp32_to_u64(scale)
    bias = torch.ones(2, dtype=torch.float32)
    payload = adapt_blockwise_payload(
        {
            "qweight": torch.zeros(2, 2, dtype=torch.int8),
            "weight_scale": packed_scale,
            "weight_bias": bias,
            "let_scale": torch.ones(2, 1),
        },
        W("int", 4, 8),
    )
    assert set(payload) == {
        "weight",
        "weight_scale",
        "weight_offset",
        "weight_bias",
        "let_scale",
    }
    assert payload["weight_scale"].dtype == torch.float32
    torch.testing.assert_close(payload["weight_scale"], scale)
    assert payload["weight_offset"].dtype == torch.float32
    assert torch.equal(payload["weight_offset"], torch.zeros_like(scale))
    assert payload["weight_bias"] is bias
    assert payload["let_scale"].equal(torch.ones(2, 1))


def test_adapt_blockwise_payload_adds_offset_when_activation_is_16bit():
    scale = torch.tensor([[0.5]], dtype=torch.float32)
    payload = adapt_blockwise_payload(
        {
            "qweight": torch.zeros(1, 2, dtype=torch.int8),
            "weight_scale": scale_fp32_to_u64(scale),
        },
        W("int", 4, 16),
    )
    assert set(payload) == {"weight", "weight_scale", "weight_offset"}
    assert payload["weight_scale"].dtype == torch.float32
    torch.testing.assert_close(payload["weight_scale"], scale)
    assert torch.equal(payload["weight_offset"], torch.zeros_like(scale))
    w8_scale = torch.tensor([[0.25]], dtype=torch.float32)
    w8_payload = adapt_blockwise_payload(
        {"qweight": torch.zeros(1, 2, dtype=torch.int8), "weight_scale": w8_scale},
        W("int", 8, 16),
    )
    assert set(w8_payload) == {"weight", "weight_scale", "weight_offset"}
    assert torch.equal(w8_payload["weight_offset"], torch.zeros_like(w8_scale))
