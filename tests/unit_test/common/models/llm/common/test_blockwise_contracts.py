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
"""Unit tests for the blockwise deploy contract."""

from types import SimpleNamespace

import pytest
import torch.nn as nn

from amct_pytorch.algorithms.quant import AlgoBuildContext
from amct_pytorch.algorithms.quant.let import LET
from amct_pytorch.common.models.llm.common.base import BaseModel
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_linear import QuantLinear
from amct_pytorch.quantization.modules.quant_matmul import QuantizedMatmul

BUILDER = object.__new__(BaseModel)
BUILDER.quant_dtype = "int"
BUILDER.get_layer_weight_prefix = lambda layer_idx: "p."


def make_args(**overrides):
    values = {
        "w_bits": 8,
        "a_bits": 8,
        "quant_dtype": "int",
        "algos": [],
        "block_size_col": 128,
        "scale_dtype": "fp32",
        "is_per_tensor": False,
        "quant_target": ["attn-linear"],
        "k_size": 4,
        "quant_args": None,
    }
    values.update(overrides)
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
    register_dtype()
    return QuantLinear(
        args,
        nn.Linear(in_features, 4),
        w_bits=w_bits,
        a_bits=a_bits,
        name=name,
        structure=structure,
        activation=activation,
    )


def make_matmul(args, bits):
    return QuantizedMatmul(args, l_bits=bits, r_bits=bits, left_dim=4, right_dim=4)


def test_iter_deploy_bindings_uses_host_algo_refs_and_emits_nested_cache():
    args = make_args(algos=["let"], quant_target=["attn-linear", "attn-cache"])
    inp_transform = LET(args, AlgoBuildContext(dim_size=4))
    out_transform = LET(args, AlgoBuildContext(dim_size=4))
    inp_afq, o_proj_afq = nn.Identity(), nn.Identity()
    refs = [(inp_transform, inp_afq)] * 3 + [(out_transform, o_proj_afq)]
    projections = [
        make_quant_linear(args, name=name, structure=structure, activation=activation)
        for name, (structure, activation) in zip(
            ("q_proj", "k_proj", "v_proj", "o_proj"), refs
        )
    ]
    attn = nn.Module()
    attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj = projections
    nested = nn.Module()
    nested.hidden = make_quant_linear(args, name="hidden")
    nested.qk_matmul = nested_qk_matmul = make_matmul(args, 8)
    attn.nested = nested
    attn.qk_matmul, attn.pv_matmul = qk_matmul, pv_matmul = (
        make_matmul(args, 8),
        make_matmul(args, 8),
    )
    block = nn.Module()
    block.self_attn = attn
    nodes = list(BUILDER.iter_deploy_bindings(0, block))
    weight_nodes = [node for node in nodes if node.kind == "weight"]
    cache_nodes = {node.key: node for node in nodes if node.kind == "cache"}
    assert [node.module for node in weight_nodes] == [*projections, nested.hidden]
    transforms = [inp_transform] * 3 + [out_transform]
    assert [
        node.module.algo_refs["structure"] for node in weight_nodes[:4]
    ] == transforms
    assert weight_nodes[4].key == "p.self_attn.nested.hidden.weight"
    assert set(cache_nodes) == {
        "p.self_attn.q_cache",
        "p.self_attn.k_cache",
        "p.self_attn.p_cache",
        "p.self_attn.v_cache",
        "p.self_attn.nested.q_cache",
        "p.self_attn.nested.k_cache",
    }
    for key, matmul, side in (
        ("p.self_attn.q_cache", qk_matmul, "left"),
        ("p.self_attn.k_cache", qk_matmul, "right"),
        ("p.self_attn.p_cache", pv_matmul, "left"),
        ("p.self_attn.v_cache", pv_matmul, "right"),
        ("p.self_attn.nested.q_cache", nested_qk_matmul, "left"),
        ("p.self_attn.nested.k_cache", nested_qk_matmul, "right"),
    ):
        assert cache_nodes[key].module is matmul
        assert cache_nodes[key].side == side


def test_iter_deploy_bindings_rejects_unknown_cache_matmul():
    args = make_args(quant_target=["attn-cache"])
    block = nn.Module()
    block.custom_matmul = make_matmul(args, 8)
    with pytest.raises(ValueError, match="no cache node names configured"):
        list(BUILDER.iter_deploy_bindings(0, block))


def test_import_boundaries():
    import inspect
    from pathlib import Path

    from amct_pytorch.algorithms.quant import auto_clip, flatquant, let
    from amct_pytorch.common.models.llm.common.deployment import blockwise
    from amct_pytorch.quantization.modules import quant_base

    for module in (let, flatquant, auto_clip, quant_base):
        assert "deployment.blockwise" not in inspect.getsource(module)

    package_dir = Path(blockwise.__file__).parent
    assert not (package_dir / "workflow.py").exists()
    sources = [path.read_text(encoding="utf-8") for path in package_dir.glob("*.py")]
    assert all("amct_pytorch.workflows" not in source for source in sources)
    assert all("from ...workflows" not in source for source in sources)
