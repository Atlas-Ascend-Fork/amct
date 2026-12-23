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
"""Tests for LongcatLite adapter initialization and basic properties."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from amct_pytorch.common.models.llm.common.base import BaseModel
from amct_pytorch.common.models.llm.common.ptq_units import make_ptq_unit
from amct_pytorch.common.models.llm.longcat.longcat_lite.longcat_lite import (
    _save_tensor,
)
from amct_pytorch.common.models.llm.longcat.longcat_lite.longcat_lite import LongcatLite


def test_save_tensor_with_bare_filename(tmp_path):
    tensors = [torch.arange(4, dtype=torch.float32)]
    original_dir = os.getcwd()
    os.chdir(tmp_path)
    try:
        _save_tensor("block_0_mlp_0_in.pkl", tensors)
    finally:
        os.chdir(original_dir)
    loaded = torch.load(tmp_path / "block_0_mlp_0_in.pkl", weights_only=True)
    assert torch.equal(loaded, tensors[0])


def test_save_tensor_with_directory(tmp_path):
    tensors = [torch.arange(4, dtype=torch.float32)]
    path = tmp_path / "nested" / "block_0_mlp_0_in.pkl"

    _save_tensor(str(path), tensors)

    loaded = torch.load(path, weights_only=True)
    assert torch.equal(loaded, tensors[0])


def _make_args(**extra):
    base = {
        "model": "/tmp/fake_model",
        "trust_remote_code": True,
        "quant_target": ["mlp"],
        "device": "cpu",
        "data_dir": "/tmp/fake_data",
        "output_dir": "/tmp/fake_output",
        "quant_dtype": "int8",
        "w_bits": 8,
        "a_bits": 8,
        "algos": [],
        "cali_bsz": 2,
    }
    base.update(extra)
    return SimpleNamespace(**base)


def _mock_hf_deps(
    mock_config, mock_tokenizer, mock_from_config, mock_init_empty, num_layers=2
):
    mock_config.return_value = MagicMock(num_layers=num_layers)
    mock_tokenizer.return_value = MagicMock()
    mock_from_config.return_value = MagicMock()
    mock_init_empty.return_value.__enter__.return_value = None
    mock_init_empty.return_value.__exit__.return_value = None


class TestLongcatLiteAdapter:
    @patch("amct_pytorch.common.models.llm.common.base.AutoConfig.from_pretrained")
    @patch("amct_pytorch.common.models.llm.common.base.AutoTokenizer.from_pretrained")
    @patch(
        "amct_pytorch.common.models.llm.common.base.AutoModelForCausalLM.from_config"
    )
    @patch("amct_pytorch.common.models.llm.common.base.init_empty_weights")
    def test_longcat_lite_init(
        self, mock_init_empty, mock_from_config, mock_tokenizer, mock_config
    ):
        _mock_hf_deps(
            mock_config, mock_tokenizer, mock_from_config, mock_init_empty, num_layers=4
        )
        model = LongcatLite(_make_args())
        assert model.num_layers == 4

    @patch("amct_pytorch.common.models.llm.common.base.AutoConfig.from_pretrained")
    @patch("amct_pytorch.common.models.llm.common.base.AutoTokenizer.from_pretrained")
    @patch(
        "amct_pytorch.common.models.llm.common.base.AutoModelForCausalLM.from_config"
    )
    @patch("amct_pytorch.common.models.llm.common.base.init_empty_weights")
    def test_longcat_lite_get_layer_weight_prefix(
        self, mock_init_empty, mock_from_config, mock_tokenizer, mock_config
    ):
        _mock_hf_deps(mock_config, mock_tokenizer, mock_from_config, mock_init_empty)
        model = LongcatLite(_make_args())
        assert model.get_layer_weight_prefix(0) == "model.layers.0."

    @patch("amct_pytorch.common.models.llm.common.base.AutoConfig.from_pretrained")
    @patch("amct_pytorch.common.models.llm.common.base.AutoTokenizer.from_pretrained")
    @patch(
        "amct_pytorch.common.models.llm.common.base.AutoModelForCausalLM.from_config"
    )
    @patch("amct_pytorch.common.models.llm.common.base.init_empty_weights")
    def test_longcat_lite_set_safe_attn_impl(
        self, mock_init_empty, mock_from_config, mock_tokenizer, mock_config
    ):
        _mock_hf_deps(mock_config, mock_tokenizer, mock_from_config, mock_init_empty)
        model = LongcatLite(_make_args())
        assert model.config._attn_implementation == "eager"

    @patch("amct_pytorch.common.models.llm.common.base.AutoConfig.from_pretrained")
    @patch("amct_pytorch.common.models.llm.common.base.AutoTokenizer.from_pretrained")
    @patch(
        "amct_pytorch.common.models.llm.common.base.AutoModelForCausalLM.from_config"
    )
    @patch("amct_pytorch.common.models.llm.common.base.init_empty_weights")
    def test_longcat_lite_load_unit_inputs_uses_named_cached_input(
        self, mock_init_empty, mock_from_config, mock_tokenizer, mock_config, tmp_path
    ):
        _mock_hf_deps(mock_config, mock_tokenizer, mock_from_config, mock_init_empty)
        model = LongcatLite(_make_args())
        expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        torch.save(expected, tmp_path / "block_1_mlp_0_in.pkl")
        unit = make_ptq_unit(
            "mlp",
            "mlp_0",
            layer_idx=1,
            module=None,
            metadata={"input_name": "mlp_0"},
        )

        with patch.object(
            BaseModel, "load_unit_inputs", return_value=(None, {"mask": "kept"})
        ):
            cached_inps, kwargs = model.load_unit_inputs(str(tmp_path), unit)

        assert torch.equal(cached_inps, expected)
        assert kwargs == {"mask": "kept"}


def test_iter_ptq_units_for_load_excludes_identity_experts():
    from amct_pytorch.common.models.llm.longcat.moe_common import QuantLongcatExperts

    model = LongcatLite.__new__(LongcatLite)
    model.quant_target = ["moe"]
    experts = QuantLongcatExperts.__new__(QuantLongcatExperts)
    torch.nn.Module.__init__(experts)
    experts.num_routed_experts = 2
    experts.expert_modules = torch.nn.ModuleList(
        [torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), torch.nn.Identity()]
    )
    block = torch.nn.Module()
    block.nested_moe = torch.nn.Module()
    block.nested_moe.experts = experts
    # Loading must never construct materialized training experts.
    with patch.object(
        experts,
        "build_ptq_expert_module",
        side_effect=AssertionError("temporary expert during load"),
    ):
        units = list(model.iter_ptq_units(3, block, for_load=True))
    assert len(units) == 2
    for idx, unit in enumerate(units):
        assert unit.module is experts.expert_modules[idx]
        assert unit.save_name == f"expert_{idx}"
        assert unit.metadata == {"expert_idx": idx, "input_name": "moe"}


def test_quant_longcat_experts_uses_moe_routed_bit_policy():
    from amct_pytorch.common.models.llm.longcat.moe_common import QuantLongcatExperts
    from amct_pytorch.quantization.bit_policy import BitPolicy
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    args = SimpleNamespace(
        bit_policy=BitPolicy(
            {
                "w_bits": 16,
                "a_bits": 16,
                "mlp": {"w_bits": 8, "a_bits": 8},
                "moe": {"routed": {"w_bits": 4, "a_bits": 4}},
            }
        ),
        quant_dtype="int",
        algos=[],
        k_size=4,
    )
    packed = torch.nn.Module()
    packed.num_routed_experts = 2
    packed.total_experts = 3
    packed.hidden_size = 4
    packed.intermediate_size = 8
    packed.act_fn = torch.nn.SiLU()
    packed.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 16, 4))
    packed.down_proj = torch.nn.Parameter(torch.zeros(2, 4, 8))

    experts = QuantLongcatExperts(args, packed)
    routed_mod = experts.expert_modules[0]
    ptq_mod = experts.build_ptq_expert_module(0)
    assert routed_mod.group == "moe.routed"
    assert ptq_mod.group == "moe.routed"
    assert routed_mod.gate_proj.weight_quantizer.bits == 4
    assert routed_mod.input_quant.bits == 4
    assert ptq_mod.gate_proj.weight_quantizer.bits == 4
    assert ptq_mod.input_quant.bits == 4


def test_layerwise_unit_filter_drops_router_classifier():
    model = LongcatLite.__new__(LongcatLite)
    assert model.layerwise_unit_filter(0, "mlp.router.classifier") is False
    assert model.layerwise_unit_filter(0, "self_attn.0.q_a_proj") is True
    assert model.layerwise_unit_filter(0, "mlps.0.gate_proj") is True


def test_layerwise_block_logs_packed_experts_with_layer_number(monkeypatch):
    from amct_pytorch.common.models.llm.longcat.longcat_lite import longcat_lite

    messages = []
    monkeypatch.setattr(
        longcat_lite.LOGGER,
        "logi",
        lambda message, module=None: messages.append(message),
    )
    model = LongcatLite.__new__(LongcatLite)
    model.args = SimpleNamespace(layerwise=True)
    model.quant_target = ["moe"]
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Module()
    model.block = lambda layer_idx: layer

    result = model.build_quant_block(3)

    assert result is layer
    assert layer.mlp.experts is not None
    assert any(
        "layer 3: routed MoE experts are packed 3D parameters" in message
        for message in messages
    )
