# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""CPU mixed-bit deployment payloads, before any external model loader."""

import importlib
import types

import pytest
import torch

from amct_pytorch.common.models.llm.common.base import BaseModel


class HostMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size = self.intermediate_size = 2
        self.act_fn = torch.nn.functional.silu
        self.gate_proj = torch.nn.Linear(2, 2, bias=False)
        self.up_proj = torch.nn.Linear(2, 2, bias=False)
        self.down_proj = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            for module in [self.gate_proj, self.up_proj, self.down_proj]:
                module.weight.copy_(torch.tensor([[1.0, -0.5], [0.25, 0.75]]))


class HostExportBoundary:
    """Supplied CPU weights bypass external checkpoint/model loading only."""

    quant_target = []
    deploy_name = BaseModel.deploy_name
    deploy_key = BaseModel.deploy_key
    source_checkpoint_name = BaseModel.source_checkpoint_name
    _weight_map_cached = BaseModel._weight_map_cached
    packed_expert_runtime_root = BaseModel.packed_expert_runtime_root
    packed_expert_checkpoint_root = BaseModel.packed_expert_checkpoint_root
    packed_expert_output_to_source = BaseModel.packed_expert_output_to_source

    iter_deploy_bindings = BaseModel.iter_deploy_bindings

    def __init__(self, block):
        self.block = block
        self.args = types.SimpleNamespace(device="cpu")
        self.quant_dtype = "int"

    def build_quant_block(self, layer_idx):
        return self.block

    def iter_ptq_units(self, layer_idx, block, for_load=False):
        return iter(())

    def load_selected_layer_ptq_params(self, *args, **kwargs):
        return {}

    def get_layer_weight_prefix(self, layer_idx):
        return "model.layers.0.mlp."


def load_export_modules():
    importlib.import_module("amct_pytorch.quantization.dtypes.int")
    return {
        "policy": importlib.import_module("amct_pytorch.quantization.bit_policy"),
        "apply": importlib.import_module(
            "amct_pytorch.common.models.llm.common.quant_apply"
        ),
        "export": importlib.import_module(
            "amct_pytorch.common.models.llm.common.deployment.deploy_export"
        ),
        "linear": importlib.import_module(
            "amct_pytorch.quantization.modules.quant_linear"
        ),
    }


@pytest.fixture
def export_api():
    return load_export_modules()


def quant_block(api, config):
    arguments = types.SimpleNamespace(
        w_bits=8,
        a_bits=8,
        quant_dtype="int",
        algos=[],
        k_size=128,
        bit_policy=api.get("policy").BitPolicy(config),
    )
    with torch.random.fork_rng(devices=[]):
        return api.get("apply").QuantGatedMLP(arguments, HostMLP())


def export_payload(api, block):
    result = api.get("export").export_block_deploy(HostExportBoundary(block), 0)
    return result.tensors


def test_int8_policy_keeps_quantized_payload_and_scale(export_api):
    block = quant_block(export_api, {"w_bits": 8, "a_bits": 8})

    tensors = export_payload(export_api, block)

    for name in ["gate_proj", "up_proj", "down_proj"]:
        key = f"model.layers.0.mlp.{name}.weight"
        assert torch.equal(
            tensors.get(key), torch.tensor([[127, -64], [42, 127]], dtype=torch.int8)
        )
        assert torch.allclose(
            tensors.get(key.replace(".weight", ".weight_scale")),
            torch.tensor([[1 / 127], [0.75 / 127]], dtype=torch.float32),
        )


def test_float_export_preserves_supported_structure_transform_and_forward(
    export_api, monkeypatch
):
    def transform(tensor, *, inv_t=False, name=None):
        if inv_t:
            assert name == "gate_proj"
            return tensor + 0.125
        return tensor

    transform.export_deploy_params = lambda: {}
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.common.quant_apply.build_algorithms_by_target",
        lambda *args, **kwargs: transform,
    )
    block = quant_block(export_api, {"w_bits": 16, "a_bits": 16})

    inputs = torch.tensor([[1.0, -1.0]])

    output = block.gate_proj(inputs)
    payload = block.gate_proj.export_deploy()

    expected = torch.tensor([[1.125, -0.375], [0.375, 0.875]])
    assert torch.equal(payload.get("qweight"), expected)
    assert set(payload) == {"qweight"}
    assert torch.equal(
        torch.nn.functional.linear(inputs, payload.get("qweight")), output
    )


def test_mixed_bit_policy_export(export_api):
    block = quant_block(
        export_api,
        {"w_bits": 8, "a_bits": 8, "mlp": {"gate_proj": {"w_bits": 16, "a_bits": 16}}},
    )
    tensors = export_payload(export_api, block)
    key = "model.layers.0.mlp.gate_proj.weight"
    assert key in tensors
    assert torch.equal(tensors[key], block.gate_proj.linear.weight)
    assert key + "_scale" not in tensors
    assert tensors["model.layers.0.mlp.up_proj.weight"].dtype == torch.int8
    # Both gate and up projections consume input_quant, whose policy is gate.a.
    assert block.up_proj.a_bits == block.input_quant.bits == 16
    assert block.down_proj.a_bits == block.hidden_quant.bits == 8

    block = quant_block(export_api, {"w_bits": 8, "a_bits": 16})
    tensors = export_payload(export_api, block)
    for name in ("gate_proj", "up_proj", "down_proj"):
        module = getattr(block, name)
        assert (module.w_bits, module.a_bits) == (8, 16)
        assert tensors[f"model.layers.0.mlp.{name}.weight"].dtype == torch.int8
    assert block.input_quant.bits == block.gate_proj.a_bits
    assert block.hidden_quant.bits == block.down_proj.a_bits
    inputs = torch.tensor([[0.31, -0.97]])
    assert torch.isfinite(block(inputs)).all()
    assert torch.equal(block.input_quant(inputs), inputs)


def test_quantlinear_requires_explicit_activation_bits(export_api):
    # CLI arguments do not define a_bits; omitted metadata must never silently become A16.
    args = types.SimpleNamespace(quant_dtype="int", algos=[], w_bits=8)
    with pytest.raises(TypeError, match="a_bits"):
        export_api["linear"].QuantLinear(args, torch.nn.Linear(2, 2), w_bits=8)
