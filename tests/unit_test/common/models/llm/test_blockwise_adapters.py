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
"""Adapter-level deploy node declarations for MoE-only recipes."""

from types import SimpleNamespace

import pytest
import torch.nn as nn
from transformers.models.longcat_flash import configuration_longcat_flash as lc_cfg
from transformers.models.longcat_flash.modeling_longcat_flash import LongcatFlashMLA
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3Config
from transformers.models.qwen3_5 import modeling_qwen3_5 as m35
from transformers.models.qwen3_next import modeling_qwen3_next as m3n

import amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.deepseekv3_2 as dsv32
import amct_pytorch.common.models.llm.longcat.longcat_lite.quant_module as lc_quant
from amct_pytorch.algorithms.quant import register_algorithms
from amct_pytorch.common.models.llm.common.deployment.blockwise.executor import (
    export_layer,
)
from amct_pytorch.common.models.llm.common.quant_apply import QuantGatedMLP
from amct_pytorch.common.models.llm.deepseek.deepseek_v4.deepseekv4 import DeepseekV4
from amct_pytorch.common.models.llm.glm.glm5_2.glm5_2 import GLM5_2
from amct_pytorch.common.models.llm.hyv3.hyv3 import HyV3
from amct_pytorch.common.models.llm.longcat.longcat_lite.longcat_lite import LongcatLite
from amct_pytorch.common.models.llm.longcat.longcat_next.longcat_next import LongcatNext
from amct_pytorch.common.models.llm.qwen.qwen3.quant_module import QuantQwen3Attn
from amct_pytorch.common.models.llm.qwen.qwen3.qwen3 import Qwen3
from amct_pytorch.common.models.llm.qwen.qwen3.qwen3_moe import Qwen3Moe
from amct_pytorch.common.models.llm.qwen.qwen3_5.quant_module import (
    QuantQwen35Attn,
    QuantQwen35LinearAttn,
)
from amct_pytorch.common.models.llm.qwen.qwen3_5.qwen3_5 import Qwen3_5
from amct_pytorch.common.models.llm.qwen.qwen3_next.quant_module import (
    QuantQwen3NextAttn,
    QuantQwen3NextLinearAttn,
)
from amct_pytorch.common.models.llm.qwen.qwen3_next.qwen3_next import Qwen3Next
from amct_pytorch.quantization.bit_policy import BitPolicy
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_linear import QuantLinear
from amct_pytorch.quantization.modules.quant_matmul import QuantizedMatmul


class HostMLP(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.hidden_size = self.intermediate_size = hidden_size
        self.act_fn = nn.SiLU()
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(self, name, nn.Linear(hidden_size, hidden_size, bias=False))


def _make_args(quant_target, bit_policy, k_size, algos=(), w_bits=8, a_bits=8):
    register_algorithms()
    register_dtype()
    return SimpleNamespace(
        algos=list(algos),
        quant_dtype="int",
        w_bits=w_bits,
        a_bits=a_bits,
        quant_target=list(quant_target),
        k_size=k_size,
        device="cpu",
        block_size_col=128,
        scale_dtype="fp32",
        is_per_tensor=False,
        bit_policy=bit_policy,
    )


def _quant_args(quant_target=("moe",), w_bits=8, a_bits=8, algos=()):
    policy = BitPolicy({"w_bits": w_bits, "a_bits": a_bits})
    return _make_args(
        quant_target, policy, 4, algos=algos, w_bits=w_bits, a_bits=a_bits
    )


def _gated_mlp(args, group="moe.routed"):
    return QuantGatedMLP(args, HostMLP(), group=group)


def _adapter(cls, weight_map=None, quant_dtype="int"):
    model = cls.__new__(cls)
    model._weight_map = dict(weight_map or {})
    model._weight_map_cached = lambda: model._weight_map
    model.quant_dtype = quant_dtype
    return model


def _quant_owner(args, names):
    owner = nn.Module()
    for name in names:
        module = QuantLinear(
            args,
            nn.Linear(4, 4, bias=False),
            a_bits=8,
            name=name,
        )
        setattr(owner, name, module)
    return owner


def _node_keys(nodes):
    return [node.key for node in nodes]


_MOE_ADAPTERS = [DeepseekV4, Qwen3Moe]
_PACKED = {
    "gate_proj": "gate_up_proj",
    "up_proj": "gate_up_proj",
    "down_proj": "down_proj",
}


@pytest.mark.parametrize("adapter_cls", _MOE_ADAPTERS)
def test_moe_only_build_nodes_keeps_mlp_when_attention_is_unwrapped(adapter_cls):
    args = (
        _compat_args(("moe",), algos=["let"])
        if adapter_cls is Qwen3Moe
        else _quant_args(algos=("let",))
    )
    is_v4 = adapter_cls is DeepseekV4
    mlp = _gated_mlp(args)
    block = nn.Module()
    setattr(block, "attn" if is_v4 else "self_attn", nn.Module())
    setattr(block, "ffn" if is_v4 else "mlp", mlp)
    nodes = list(_adapter(adapter_cls).iter_deploy_bindings(0, block))
    expected = {"w1", "w2", "w3"} if is_v4 else {"gate_proj", "up_proj", "down_proj"}
    assert nodes
    assert all(node.kind == "weight" for node in nodes)
    assert {node.key.rsplit(".", 2)[-2] for node in nodes} == expected


def test_dsv4_deploy_bindings_cover_experts_compressor_and_indexer():
    expert_args = _quant_args()
    weight_map = {
        "layers.0.ffn.experts.gate_up_proj": "shard.safetensors",
        "layers.0.ffn.experts.down_proj": "shard.safetensors",
    }
    model = _adapter(DeepseekV4, weight_map)
    block = nn.Module()
    block.ffn = nn.Module()
    block.ffn.experts = nn.ModuleList([_gated_mlp(expert_args)])
    block.ffn.shared_experts = _gated_mlp(expert_args, group="moe.shared")

    args = _quant_args(("attn-linear", "attn-cache"))
    prefix = "layers.0.attn."
    attn = _quant_owner(args, ("wq_a", "wkv", "wq_b", "wo_b"))
    attn.wo_a = QuantLinear(
        args,
        nn.Linear(4, 4, bias=False),
        w_bits=8,
        a_bits=16,
        name="wo_a",
    )
    cprefix = f"{prefix}compressor."
    attn.compressor = _quant_owner(args, ("wkv", "wgate"))
    attn.qk_matmul = QuantizedMatmul(args, l_bits=8, r_bits=8, left_dim=4, right_dim=4)
    attn.pv_matmul = QuantizedMatmul(args, l_bits=8, r_bits=8, left_dim=4, right_dim=4)
    ip = f"{prefix}indexer."
    attn.indexer = _quant_owner(args, ("wq_b", "weights_proj"))
    block.attn = attn

    nodes = list(model.iter_deploy_bindings(0, block))
    bindings = {node.key: node for node in nodes}
    for owner in ("experts.0", "shared_experts"):
        for proj in ("w1", "w3", "w2"):
            assert f"layers.0.ffn.{owner}.{proj}.weight" in bindings
    for projection, source in (
        ("w1", "layers.0.ffn.experts.gate_up_proj"),
        ("w3", "layers.0.ffn.experts.gate_up_proj"),
        ("w2", "layers.0.ffn.experts.down_proj"),
    ):
        key = f"layers.0.ffn.experts.0.{projection}.weight"
        assert bindings[key].source_checkpoint_name == source

    expert_nodes = [node for node in nodes if ".ffn." in node.key]
    result = export_layer(expert_nodes)
    assert set(weight_map) <= result.replaced_source_tensor_names
    assert all(node.key in result.tensors for node in expert_nodes)

    by_key = bindings
    assert {
        node.key for node in nodes if node.kind == "weight" and ".attn." in node.key
    } == {
        *[f"{prefix}{n}.weight" for n in ("wq_a", "wkv", "wq_b", "wo_b", "wo_a")],
        f"{cprefix}wkv.weight",
        f"{cprefix}wgate.weight",
        f"{ip}wq_b.weight",
        f"{ip}weights_proj.weight",
    }
    assert {node.key for node in nodes if node.kind == "cache"} == {
        f"{prefix}q_cache",
        f"{prefix}k_cache",
        f"{prefix}p_cache",
        f"{prefix}v_cache",
    }
    assert by_key[f"{prefix}wo_a.weight"].module is attn.wo_a
    for key, matmul, side in (
        (f"{prefix}q_cache", attn.qk_matmul, "left"),
        (f"{prefix}k_cache", attn.qk_matmul, "right"),
        (f"{prefix}p_cache", attn.pv_matmul, "left"),
        (f"{prefix}v_cache", attn.pv_matmul, "right"),
    ):
        assert (by_key[key].module, by_key[key].side) == (matmul, side)


_EXPERT_VIEW_CASES = [(Qwen3Moe, _PACKED), (LongcatLite, None)]


@pytest.mark.parametrize("adapter_cls,packed", _EXPERT_VIEW_CASES)
def test_moe_expert_view_bindings_use_checkpoint_sources(adapter_cls, packed):
    base = "model.layers.0.mlp.experts"
    weight_map = {f"{base}.{s}": "shard.safetensors" for s in (packed or {}).values()}
    model = _adapter(adapter_cls, weight_map)
    block = nn.Module()
    block.mlp = nn.Module()
    block.mlp.experts = nn.Module()
    block.mlp.experts.expert_modules = nn.ModuleList([_gated_mlp(_quant_args())])
    bindings = {b.key: b for b in model.iter_deploy_bindings(0, block)}
    assert all("expert_modules" not in key for key in bindings)
    for name in ("gate_proj", "up_proj", "down_proj"):
        key = f"{base}.0.{name}.weight"
        expected = key if packed is None else f"{base}.{packed[name]}"
        assert bindings[key].source_checkpoint_name == expected
    if packed is None:
        assert all(b.source_checkpoint_name == b.key for b in bindings.values())


def test_source_checkpoint_name_keeps_outputs_without_packed_source():
    for adapter_cls, key in (
        (HyV3, "model.layers.0.self_attn.q_proj.weight"),
        (HyV3, "model.layers.0.mlp.shared_experts.gate_proj.weight"),
        (DeepseekV4, "layers.0.ffn.shared_experts.w1.weight"),
    ):
        assert _adapter(adapter_cls).source_checkpoint_name(key) == key

    for source_prefix in ("mlp.shared_mlp", "mlp.shared_experts"):
        key = f"model.layers.0.{source_prefix}.gate_proj.weight"
        model = _adapter(HyV3, {key: "shard.safetensors"})
        block = nn.Module()
        block.mlp = nn.Module()
        block.mlp.shared_experts = _gated_mlp(_quant_args(), group="moe.shared")
        bindings = {b.key: b for b in model.iter_deploy_bindings(0, block)}
        assert key in bindings
        assert bindings[key].source_checkpoint_name == key


_LINEAR_NAMES = (
    "q_proj k_proj v_proj o_proj out_proj in_proj_qkv in_proj_qkvz in_proj_z "
    "in_proj_b in_proj_a q_a_proj q_b_proj kv_a_proj_with_mqa kv_b_proj"
).split()
_LINEAR_BITS = {name: {"w_bits": 8, "a_bits": 8} for name in _LINEAR_NAMES}
_MLP_BITS = {name: {"w_bits": 8, "a_bits": 8} for name in _PACKED}


def _compat_args(quant_target=("attn-linear",), algos=()):
    policy = BitPolicy(
        {
            "attn-linear": _LINEAR_BITS,
            "attn-cache": {"q": 8, "k": 8, "p": 8, "v": 8},
            "mlp": _MLP_BITS,
        }
    )
    args = _make_args(quant_target, policy, 128, algos=algos)
    args.__dict__.update(q_bits=8, k_bits=8, p_bits=8, v_bits=8)
    return args


_CFG = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
}
_LIN_CFG = {
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
}


def _longcat_mla():
    return LongcatFlashMLA(
        lc_cfg.LongcatFlashConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            q_lora_rank=32,
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=8,
        ),
        layer_idx=0,
    )


_ATTN_CASES = [
    (Qwen3, Qwen3Attention, QuantQwen3Attn, Qwen3Config),
    (Qwen3_5, m35.Qwen3_5Attention, QuantQwen35Attn, m35.Qwen3_5TextConfig),
    (Qwen3Next, m3n.Qwen3NextAttention, QuantQwen3NextAttn, m3n.Qwen3NextConfig),
    (LongcatNext, LongcatFlashMLA, lc_quant.QuantLongcatMLA, None),
]


@pytest.mark.parametrize("adapter,attn_cls,wrapper_cls,cfg_cls", _ATTN_CASES)
def test_qwen_and_longcat_adapter_deploy_nodes(adapter, attn_cls, wrapper_cls, cfg_cls):
    if cfg_cls is None:
        attn = _longcat_mla()
    else:
        attn = attn_cls(cfg_cls(**_CFG), layer_idx=0)
    for target in ("attn-linear", "attn-cache"):
        algos = ["let"]
        args = _compat_args((target,), algos=algos)
        qattn = wrapper_cls(args, attn)
        block = nn.Module()
        block.self_attn = nn.ModuleList([qattn]) if adapter is LongcatNext else qattn
        model = _adapter(adapter)
        model.args = args
        nodes = list(model.iter_deploy_bindings(0, block))
        assert nodes
        if target == "attn-cache":
            assert any(node.kind == "cache" for node in nodes)
            assert all(
                node.key.endswith(("q_cache", "k_cache", "p_cache", "v_cache"))
                for node in nodes
            )
        else:
            assert any(node.kind == "weight" for node in nodes)
            assert any("q_proj" in node.key or "q_a_proj" in node.key for node in nodes)


_LIN_CASES = [
    (Qwen3_5, m35.Qwen3_5GatedDeltaNet, QuantQwen35LinearAttn),
    (Qwen3Next, m3n.Qwen3NextGatedDeltaNet, QuantQwen3NextLinearAttn),
]


@pytest.mark.parametrize("adapter,delta_cls,wrapper_cls", _LIN_CASES)
def test_qwen_hybrid_linear_attn_adapter_nodes(adapter, delta_cls, wrapper_cls):
    cfg_cls = m35.Qwen3_5TextConfig if adapter is Qwen3_5 else m3n.Qwen3NextConfig
    cfg = cfg_cls(**_CFG, **_LIN_CFG)
    delta = delta_cls(cfg, layer_idx=0)
    delta.config = cfg
    args = _compat_args(("attn-linear",), algos=["let"])
    qattn = wrapper_cls(args, delta)
    block = nn.Module()
    block.linear_attn = qattn
    model = _adapter(adapter)
    model.args = args
    nodes = list(model.iter_deploy_bindings(0, block))
    assert nodes
    assert all(node.kind == "weight" for node in nodes)
    assert any(node.key.endswith("linear_attn.out_proj.weight") for node in nodes)
    cache_args = _compat_args(("attn-cache",))
    cache_block = nn.Module()
    cache_block.linear_attn = wrapper_cls(cache_args, delta)
    model.args = cache_args
    assert list(model.iter_deploy_bindings(0, cache_block)) == []


def test_dsv32_default_deploy_bindings_include_nested_indexer():
    args = _quant_args(("attn-linear",))
    model = dsv32.DeepseekV32.__new__(dsv32.DeepseekV32)
    model.quant_dtype = args.quant_dtype
    prefix = "model.layers.0.self_attn."
    block = nn.Module()
    block.self_attn = _quant_owner(args, ("q_b_proj", "o_proj"))
    block.self_attn.indexer = _quant_owner(args, ("wq_b",))
    nodes = list(model.iter_deploy_bindings(0, block))
    assert _node_keys(nodes) == [
        f"{prefix}q_b_proj.weight",
        f"{prefix}o_proj.weight",
        f"{prefix}indexer.wq_b.weight",
    ]


def test_glm52_deploy_bindings_include_qk_cache():
    args = _quant_args(("attn-linear", "attn-cache"))
    model = GLM5_2.__new__(GLM5_2)
    model.quant_dtype = args.quant_dtype
    prefix = "model.layers.0.self_attn."
    names = ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj")
    attn = _quant_owner(args, names)
    attn.qk_matmul = QuantizedMatmul(args, l_bits=8, r_bits=8)
    ip = f"{prefix}indexer."
    idx = _quant_owner(args, ("wq_b", "wk"))
    idx.weights_proj = nn.Linear(4, 4)
    idx.qk_matmul = QuantizedMatmul(args, l_bits=8, r_bits=8)
    attn.indexer = idx
    block = nn.Module()
    block.self_attn = attn
    nodes = list(model.iter_deploy_bindings(0, block))
    by_key = {node.key: node for node in nodes}
    weight_keys = {
        *[f"{prefix}{n}.weight" for n in names],
        f"{ip}wq_b.weight",
        f"{ip}wk.weight",
    }
    assert {node.key for node in nodes if node.kind == "weight"} == weight_keys
    assert {node.key for node in nodes if node.kind == "cache"} == {
        f"{prefix}q_cache",
        f"{prefix}k_cache",
        f"{ip}q_cache",
        f"{ip}k_cache",
    }
    q_cache = by_key[f"{prefix}q_cache"]
    k_cache = by_key[f"{prefix}k_cache"]
    assert (q_cache.module, q_cache.side) == (attn.qk_matmul, "left")
    assert (k_cache.module, k_cache.side) == (attn.qk_matmul, "right")
    assert (by_key[f"{ip}q_cache"].module, by_key[f"{ip}q_cache"].side) == (
        idx.qk_matmul,
        "left",
    )
    assert (by_key[f"{ip}k_cache"].module, by_key[f"{ip}k_cache"].side) == (
        idx.qk_matmul,
        "right",
    )
