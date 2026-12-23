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

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Tests for GLM5_2 adapter with mocked HuggingFace model loading."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from accelerate import init_empty_weights
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaDecoderLayer

from amct_pytorch.algorithms.quant import register_algorithms
from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.glm.glm5_2.glm5_2 import GLM5_2
from amct_pytorch.common.models.llm.glm.glm5_2.quant_module import (
    QuantGlmIndexer,
    QuantGlmMoeDsaAttention,
)
from amct_pytorch.quantization.bit_policy import BitPolicy
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_linear import QuantLinear

register_algorithms()

FROM_PRETRAINED = 'from_pretrained'
QUANT_TARGET_MLP = 'mlp'
QUANT_TARGET_MOE = 'moe'
W_BITS = 'w_bits'
A_BITS = 'a_bits'
GATE_PROJ = 'gate_proj'
DOWN_PROJ = 'down_proj'
UP_PROJ = 'up_proj'


def _make_glm5_config(num_layers=2):
    return GlmMoeDsaConfig(
        num_hidden_layers=num_layers,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=64,
        qk_rope_head_dim=16,
        qk_nope_head_dim=16,
        v_head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=100,
        max_position_embeddings=512,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        tie_word_embeddings=False,
        mlp_layer_types=["dense"] * num_layers,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        index_topk=512,
        index_n_heads=8,
        index_head_dim=32,
        indexer_types=["full"] * num_layers,
    )


def _make_mock_args(
    model_path="/tmp/fake_glm5", quant_target=(QUANT_TARGET_MLP,), **extra
):
    base = {
        "model": model_path,
        "trust_remote_code": True,
        "quant_target": list(quant_target),
        "device": "cpu",
        "data_dir": "/tmp/fake_data",
        "output_dir": "/tmp/fake_output",
        "quant_dtype": "int8",
        W_BITS: 8,
        A_BITS: 8,
        "algos": [],
        "cali_bsz": 2,
    }
    base.update(extra)
    return SimpleNamespace(**base)


def _mock_base_deps(monkeypatch, cfg):
    """Mock BaseModel HF dependencies with a given GlmMoeDsaConfig."""
    fake_tokenizer = MagicMock()
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.common.base.AutoConfig",
        type("FakeAC", (), {FROM_PRETRAINED: staticmethod(lambda *a, **kw: cfg)})(),
    )
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.common.base.AutoTokenizer",
        type(
            "FakeAT",
            (),
            {FROM_PRETRAINED: staticmethod(lambda *a, **kw: fake_tokenizer)},
        )(),
    )
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.common.base.init_empty_weights",
        lambda: MagicMock(__enter__=lambda s: None, __exit__=lambda *a: None),
    )
    with init_empty_weights():
        empty_model = AutoModelForCausalLM.from_config(
            cfg, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.common.base.AutoModelForCausalLM",
        type(
            "FakeAMFCLM",
            (),
            {
                FROM_PRETRAINED: staticmethod(lambda *a, **kw: empty_model),
                "from_config": staticmethod(lambda *a, **kw: empty_model),
            },
        )(),
    )
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.common.base.get_weight_mappings",
        lambda path: {},
    )
    monkeypatch.setattr(
        "compressed_tensors.utils.safetensors_load.get_weight_mappings",
        lambda path: {},
    )
    # GLM5_2 imports get_weight_mappings at module level via "from X import Y".
    # Patching the source module alone does NOT affect the local reference in
    # glm5_2.py's namespace — we must patch the adapter module directly.
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.glm.glm5_2.glm5_2.get_weight_mappings",
        lambda path: {},
    )


class TestGLM5_2Mocked:
    """Tests for GLM5_2 adapter with mocked HF dependencies."""

    @staticmethod
    def test_glm5_2_init(monkeypatch):
        """Verify GLM5_2.__init__ sets num_layers, cls, and quant_target."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MOE])
        model = GLM5_2(args)
        assert model.num_layers == 2
        assert model.cls is GlmMoeDsaDecoderLayer
        assert model.quant_target == [QUANT_TARGET_MOE]

    @staticmethod
    def test_glm5_2_reject_mlp_quant(monkeypatch):
        """Verify parse_quant_mode raises ValueError for quant_target=['mlp']."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MLP])
        with pytest.raises(ValueError, match="does not support quant_target='mlp'"):
            GLM5_2(args)

    @staticmethod
    def test_glm5_2_accept_moe_quant(monkeypatch):
        """Verify quant_target=['moe'] works without error."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MOE])
        model = GLM5_2(args)
        assert model.quant_target == [QUANT_TARGET_MOE]

    @staticmethod
    def test_glm5_2_get_layer_weight_prefix(monkeypatch):
        """Verify get_layer_weight_prefix returns model.layers.{idx}."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MOE])
        model = GLM5_2(args)
        assert model.get_layer_weight_prefix(0) == "model.layers.0."
        assert model.get_layer_weight_prefix(1) == "model.layers.1."

    @staticmethod
    def test_glm5_2_load_layer_weight_calls_pack_experts(monkeypatch):
        """Verify load_layer_weight calls pack_gated_expert_weights with expert_prefix."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MOE])
        model = GLM5_2(args)

        fake_sd = {"some.weight": torch.randn(4, 4)}
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.load_layer_weight",
            lambda self, prefix: fake_sd,
        )

        captured = {}

        def _mock_pack(state_dict, expert_prefix="mlp.experts"):
            captured["expert_prefix"] = expert_prefix
            captured["state_dict"] = state_dict
            return dict(state_dict)

        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.glm5_2.pack_gated_expert_weights",
            _mock_pack,
        )
        result = model.load_layer_weight("model.layers.0.")
        assert captured["expert_prefix"] == "mlp.experts"
        assert captured["state_dict"] is fake_sd
        assert result is not fake_sd

    @staticmethod
    def test_glm5_2_register(monkeypatch):
        """Verify the adapter is registered in MODEL_REGISTRY with correct name/family."""

        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MOE])
        model = GLM5_2(args)
        assert model is not None

        assert "glm5_2" in MODEL_REGISTRY
        item = MODEL_REGISTRY.get_item("glm5_2")
        assert item.name == "glm5_2"
        assert item.target is GLM5_2
        assert item.metadata.get("family") == "glm"
        assert item.metadata.get("task") == "llm"

    @staticmethod
    def test_glm5_2_build_quant_block_moe_packed(monkeypatch):
        """Verify build_quant_block replaces packed experts with QuantGatedExperts."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MOE])
        model = GLM5_2(args)

        dl = nn.Module()
        packed = type("PE", (), {"gate_up_proj": None, "down_proj": None})()
        moe = nn.Module()
        moe.experts = packed
        dl.mlp = moe
        monkeypatch.setattr(model, "block", lambda idx: dl)
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.glm5_2.QuantGatedExperts",
            lambda args_in, experts: setattr(experts, "_q", True) or experts,
        )
        result = model.build_quant_block(0)
        assert result is dl
        assert hasattr(result.mlp.experts, "_q")

    @staticmethod
    def test_glm5_2_build_quant_block_moe_shared_experts(monkeypatch):
        """Verify build_quant_block creates QuantGatedMLP for shared experts."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=[QUANT_TARGET_MOE])
        model = GLM5_2(args)

        dl = nn.Module()
        packed = type("PE", (), {"gate_up_proj": None, "down_proj": None})()
        moe = nn.Module()
        moe.experts = packed
        shared = nn.Linear(4, 4)
        moe.shared_experts = shared
        dl.mlp = moe
        monkeypatch.setattr(model, "block", lambda idx: dl)
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.glm5_2.QuantGatedExperts",
            lambda args_in, experts: experts,
        )
        captured = {}

        def _mock_quant_gated_mlp(args_in, module, group=None):
            captured["group"] = group
            captured["module"] = module
            return module

        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.glm5_2.QuantGatedMLP",
            _mock_quant_gated_mlp,
        )
        model.build_quant_block(0)
        assert captured.get("group") == "moe.shared"
        assert captured.get("module") is shared

    @staticmethod
    def test_glm5_2_float_model_delegates(monkeypatch):
        """Verify float_model delegates to BaseModel."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        model = GLM5_2(_make_mock_args(quant_target=[QUANT_TARGET_MOE]))
        mock_result = MagicMock()
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.float_model",
            lambda self: mock_result,
        )
        assert model.float_model() is mock_result

    @staticmethod
    def test_glm5_2_do_head_forward_delegates(monkeypatch):
        """Verify do_head_forward delegates to BaseModel."""
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        model = GLM5_2(_make_mock_args(quant_target=[QUANT_TARGET_MOE]))
        mock_result = [torch.randn(2, 4, 100)]
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.do_head_forward",
            lambda self, inps: mock_result,
        )
        result = model.do_head_forward([torch.randn(2, 4, 8)])
        assert result is mock_result


# ---------------------------------------------------------------------------
# Helpers for quant_module tests
# ---------------------------------------------------------------------------

QUANT_TARGET_ATTN_LINEAR = 'attn-linear'


def _register_dtype_once():
    """Register dtype entries (idempotent)."""
    register_dtype()


def _make_quant_args(quant_target=("attn-linear",), quant_dtype="int", algos=()):
    """Construct args for QuantGlmMoeDsaAttention.__init__."""
    cfg = {
        "w_bits": 8,
        "a_bits": 8,
        "attn-linear": {
            "q_a_proj": {"w_bits": 16, "a_bits": 16},
            "q_b_proj": {"w_bits": 8, "a_bits": 8},
            "kv_a_proj_with_mqa": {"w_bits": 16, "a_bits": 16},
            "o_proj": {"w_bits": 8, "a_bits": 8},
            "wq_b": {"w_bits": 8, "a_bits": 8},
            "wk": {"w_bits": 16, "a_bits": 16},
        },
    }
    policy = BitPolicy(cfg)
    return SimpleNamespace(
        quant_target=list(quant_target),
        bit_policy=policy,
        algos=list(algos),
        device="cpu",
        w_bits=8,
        a_bits=8,
        quant_dtype=quant_dtype,
        k_size=128,
    )


def _make_mock_attn_module(with_indexer=True):
    """Construct a mock GlmMoeDsaAttention with all required attributes."""
    attn = SimpleNamespace(
        config=SimpleNamespace(hidden_size=64),
        num_heads=4,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_head_dim=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        scaling=1.0,
        skip_topk=False,
        num_key_value_groups=1,
        q_a_layernorm=nn.LayerNorm(64),
        kv_a_layernorm=nn.LayerNorm(32),
        q_a_proj=nn.Linear(64, 64, bias=False),
        q_b_proj=nn.Linear(64, 4 * 32, bias=False),
        kv_a_proj_with_mqa=nn.Linear(64, 32 + 16, bias=False),
        kv_b_proj=nn.Linear(32, 4 * 32, bias=False),
        o_proj=nn.Linear(4 * 16, 64, bias=False),
        indexer=None,
    )
    if with_indexer:
        indexer = SimpleNamespace(
            n_heads=4,
            head_dim=32,
            qk_rope_head_dim=16,
            index_topk=4,
            q_lora_rank=64,
            softmax_scale=32**-0.5,
            wq_b=nn.Linear(64, 4 * 32, bias=False),
            wk=nn.Linear(64, 32, bias=False),
            k_norm=nn.LayerNorm(32),
            weights_proj=nn.Linear(64, 4, bias=False),
        )
        attn.indexer = indexer
    return attn


def _make_real_quant_linear(in_f=4, out_f=4, name="test_ql"):
    """Create a real QuantLinear for isinstance checks in iter_deploy_bindings."""
    _register_dtype_once()
    args = SimpleNamespace(
        quant_dtype="int",
        algos=[],
        w_bits=8,
        w_size=(out_f, in_f),
    )
    linear = nn.Linear(in_f, out_f, bias=False)
    return QuantLinear(args, linear, w_bits=8, name=name, a_bits=16)


# ---------------------------------------------------------------------------
# A. GLM5_2 block-level methods (A1-A10)
# ---------------------------------------------------------------------------


class TestGLM5_2BlockMethods:
    """Tests for GLM5_2 block-level methods."""

    @staticmethod
    def _make_model(monkeypatch, quant_target=None):
        if quant_target is None:
            quant_target = [QUANT_TARGET_MOE]
        cfg = _make_glm5_config(num_layers=2)
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(quant_target=quant_target)
        return GLM5_2(args)

    def test_block_loads_layer(self, monkeypatch):
        """block() loads weights via load_state_dict(strict=True)."""
        model = self._make_model(monkeypatch)
        fake_layer = MagicMock()
        monkeypatch.setattr(model, "cls", lambda *a, **kw: fake_layer)
        fake_sd = {"some.weight": torch.randn(4, 4)}
        monkeypatch.setattr(model, "load_layer_weight", lambda prefix: fake_sd)
        result = model.block(0)
        assert result is fake_layer
        fake_layer.load_state_dict.assert_called_once_with(fake_sd, strict=True)
        fake_layer.eval.assert_called_once()
        fake_layer.eval.return_value.to.assert_called_once_with(torch.bfloat16)

    def test_build_block_for_forward_captures_topk(self, monkeypatch):
        """_build_block_for_forward hooks forward to capture topk_indices."""
        model = self._make_model(monkeypatch)
        fake_topk = torch.tensor([[1, 2], [3, 4]])
        fake_hidden = torch.randn(2, 4, 8)
        fake_block = MagicMock()
        fake_block.forward = lambda *a, **kw: (fake_hidden, fake_topk)
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel._build_block_for_forward",
            lambda self, layer_idx, use_quant_block=False: fake_block,
        )
        result = model._build_block_for_forward(0)
        result.forward(
            position_embeddings=(fake_hidden, fake_hidden),
            use_cache=False,
            extra={"values": [fake_hidden]},
        )
        state = model.export_eval_state()
        assert len(state) == 1
        torch.testing.assert_close(state[0], fake_topk)
        assert state[0].device.type == "cpu"

    @pytest.mark.parametrize("checkpoint_layer", [0, 1, 2])
    def test_indexshare_resumes_each_sample_and_refreshes_full(
        self, monkeypatch, tmp_path, checkpoint_layer
    ):
        model = self._make_model(monkeypatch)
        model.config.indexer_types = ["full", "shared", "shared", "full"]
        model.num_layers = 4
        seen = []

        class FakeBlock:
            def __init__(self, layer_idx):
                self.layer_idx = layer_idx

            def forward(self, hidden_states, prev_topk_indices=None):
                seen.append(prev_topk_indices)
                indices = (
                    hidden_states[..., :1].to(torch.int32)
                    if self.layer_idx in (0, 3)
                    else prev_topk_indices
                )
                return hidden_states + indices.to(hidden_states.dtype), indices

        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel._build_block_for_forward",
            lambda self, layer_idx, use_quant_block=False: FakeBlock(layer_idx),
        )
        samples = [torch.ones(1, 4, 1), torch.full((1, 4, 1), 3.0)]
        block = model._build_block_for_forward(0)
        outputs = [block.forward(sample)[0] for sample in samples]
        from amct_pytorch.common.evaluate.eval_checkpoint import EvalCheckpointManager

        args = SimpleNamespace(
            model_name="glm5_2",
            quant_dtype="int",
            eval_mode="quant",
            output_dir=str(tmp_path),
        )
        manager = EvalCheckpointManager(args, 4)

        def resume(layer_idx, outputs):
            state = model.export_eval_state()
            manager.save(layer_idx, outputs, state)
            completed_idx, restored_outputs, state = manager.load()
            restored_model = self._make_model(monkeypatch)
            restored_model.config.indexer_types = ["full", "shared", "shared", "full"]
            restored_model.num_layers = 4
            assert restored_model.restore_eval_state(
                state, completed_idx, restored_outputs
            )
            return restored_model, restored_outputs

        if checkpoint_layer == 0:
            model, outputs = resume(0, outputs)
        for layer_idx in (1, 2):
            block = model._build_block_for_forward(layer_idx)
            outputs = [block.forward(sample)[0] for sample in outputs]
            if checkpoint_layer == layer_idx:
                model, outputs = resume(layer_idx, outputs)
        assert seen[2][0, 0, 0] == 1
        assert seen[3][0, 0, 0] == 3
        assert seen[4][0, 0, 0] == 1
        assert seen[5][0, 0, 0] == 3
        block = model._build_block_for_forward(3)
        outputs = [block.forward(sample)[0] for sample in outputs]
        assert seen[-2][0, 0, 0] == 1
        assert seen[-1][0, 0, 0] == 3
        torch.testing.assert_close(outputs[0], torch.full((1, 4, 1), 8.0))
        torch.testing.assert_close(outputs[1], torch.full((1, 4, 1), 24.0))

        continuous_model = self._make_model(monkeypatch)
        continuous_model.config.indexer_types = ["full", "shared", "shared", "full"]
        continuous_model.num_layers = 4
        continuous_outputs = samples
        for layer_idx in range(4):
            block = continuous_model._build_block_for_forward(layer_idx)
            continuous_outputs = [
                block.forward(sample)[0] for sample in continuous_outputs
            ]
        for resumed, continuous in zip(outputs, continuous_outputs):
            torch.testing.assert_close(resumed, continuous)

    def test_missing_kwargs_rejected_only_for_glm_resume(self, monkeypatch):
        model = self._make_model(monkeypatch)
        model.config.indexer_types = ["full", "shared"]
        assert model.restore_eval_state(None, 0, [torch.ones(1, 2, 1)]) is False
        model.config.indexer_types = ["full", "full"]
        assert model.restore_eval_state(None, 0, [torch.ones(1, 2, 1)]) is False
        assert model.restore_eval_state(None, -1, [torch.ones(1, 2, 1)]) is True
        assert model.restore_eval_state(None, 1, [torch.ones(1, 2, 1)]) is True
        from amct_pytorch.common.models.llm.common.base import BaseModel

        assert (
            BaseModel.restore_eval_state(model, None, 0, [torch.ones(1, 2, 1)]) is True
        )

    @pytest.mark.parametrize(
        "indices",
        [
            None,
            "invalid",
            [0, 1],
            {"prev_topk_indices": torch.zeros(1, 2, 1, dtype=torch.int32)},
        ],
    )
    def test_restore_rejects_invalid_indexer_state(self, monkeypatch, indices):
        model = self._make_model(monkeypatch)
        model.config.indexer_types = ["full", "shared"]
        state = [indices]
        assert model.restore_eval_state(state, 0, [torch.ones(1, 2, 1)]) is False
        assert model.export_eval_state() == []

    def test_get_block_forward_kwargs_keeps_per_sample_topk_out(self, monkeypatch):
        """Shared kwargs must not contain a single sample's IndexShare state."""
        model = self._make_model(monkeypatch)
        fake_topk = torch.tensor([[1, 2], [3, 4]])
        model._dsa_topk_indices = [fake_topk]
        kwargs = model.get_block_forward_kwargs()
        assert "prev_topk_indices" not in kwargs

    def test_get_block_forward_kwargs_no_topk(self, monkeypatch):
        """get_block_forward_kwargs omits prev_topk_indices when None."""
        model = self._make_model(monkeypatch)
        model._dsa_topk_indices = []
        kwargs = model.get_block_forward_kwargs()
        assert "prev_topk_indices" not in kwargs

    def test_build_quant_block_attn_linear(self, monkeypatch):
        """build_quant_block applies attn quantization for attn-linear target."""
        model = self._make_model(monkeypatch, quant_target=["attn-linear"])
        dl = nn.Module()
        dl.mlp = nn.Linear(4, 4)
        monkeypatch.setattr(model, "block", lambda idx: dl)
        called = {"attn": False}

        def _fake_apply(args, layer, cls):
            called["attn"] = True

        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.glm5_2.apply_quant_to_attn",
            _fake_apply,
        )
        model.build_quant_block(0)
        assert called["attn"] is True

    def test_build_quant_block_mlp_none_raises(self, monkeypatch):
        """build_quant_block raises ValueError when mlp is missing."""
        model = self._make_model(monkeypatch, quant_target=["moe"])
        dl = nn.Module()
        monkeypatch.setattr(model, "block", lambda idx: dl)
        with pytest.raises(ValueError, match="MLP not found"):
            model.build_quant_block(0)

    def test_build_quant_block_dense_mlp(self, monkeypatch):
        """build_quant_block uses QuantGatedMLP for dense MLP (no experts)."""
        model = self._make_model(monkeypatch, quant_target=["moe"])
        dl = nn.Module()
        dl.mlp = nn.Linear(4, 4)
        monkeypatch.setattr(model, "block", lambda idx: dl)
        captured = {}

        def _mock_qgmlp(args, module, group=None):
            captured["group"] = group
            captured["module"] = module
            return module

        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.glm5_2.QuantGatedMLP",
            _mock_qgmlp,
        )
        model.build_quant_block(0)
        assert captured.get("group") == "mlp"

    def test_iter_deploy_bindings_moe_path(self, monkeypatch):
        """iter_deploy_bindings translates MoE expert paths correctly."""
        model = self._make_model(monkeypatch)
        block = nn.Module()
        block.mlp = nn.Module()
        block.mlp.experts = nn.Module()
        experts_list = nn.ModuleList()
        expert0 = nn.Module()
        expert0.gate_proj = _make_real_quant_linear(name="gate_proj")
        experts_list.append(expert0)
        block.mlp.experts.expert_modules = experts_list
        bindings = list(model.iter_deploy_bindings(0, block))
        paths = [b[0] for b in bindings]
        assert "model.layers.0.mlp.experts.0.gate_proj.weight" in paths

    def test_iter_deploy_bindings_non_moe_path(self, monkeypatch):
        """iter_deploy_bindings yields non-MoE QuantLinear paths directly."""
        model = self._make_model(monkeypatch)
        block = nn.Module()
        block.self_attn = nn.Module()
        block.self_attn.q_a_proj = _make_real_quant_linear(name="q_a_proj")
        bindings = list(model.iter_deploy_bindings(0, block))
        paths = [b[0] for b in bindings]
        assert "model.layers.0.self_attn.q_a_proj.weight" in paths

    def test_trivial_delegations(self, monkeypatch):
        """Verify trivial delegation methods call super()."""
        model = self._make_model(monkeypatch)
        # load_embed_state_dict
        mock_result = MagicMock()
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.load_embed_state_dict",
            lambda self: mock_result,
        )
        assert model.load_embed_state_dict() is mock_result
        # do_embedding_forward
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.do_embedding_forward",
            lambda self, *a, **kw: mock_result,
        )
        assert model.do_embedding_forward(None) is mock_result
        # do_block_forward
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.do_block_forward",
            lambda self, *a, **kw: mock_result,
        )
        assert model.do_block_forward(0, None) is mock_result
        # iter_ptq_units
        yielded = [("unit0", MagicMock())]
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.iter_ptq_units",
            lambda self, *a, **kw: iter(yielded),
        )
        assert list(model.iter_ptq_units(0, MagicMock())) == yielded
        # load_unit_inputs
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.common.base.BaseModel.load_unit_inputs",
            lambda self, *a, **kw: mock_result,
        )
        assert model.load_unit_inputs("/tmp", MagicMock()) is mock_result


# ---------------------------------------------------------------------------
# B. QuantGlmMoeDsaAttention tests (B1-B6)
# ---------------------------------------------------------------------------


class TestQuantGlmMoeDsaAttention:
    """Tests for QuantGlmMoeDsaAttention init and forward."""

    @staticmethod
    def test_init_without_quant(monkeypatch):
        """__init__ without attn-linear keeps raw nn.Linear for all projections."""
        _register_dtype_once()

        args = _make_quant_args(quant_target=["moe"])
        attn_module = _make_mock_attn_module(with_indexer=True)
        quant_attn = QuantGlmMoeDsaAttention(args, attn_module)

        assert isinstance(quant_attn.q_a_proj, nn.Linear)
        assert isinstance(quant_attn.q_b_proj, nn.Linear)
        assert isinstance(quant_attn.kv_a_proj_with_mqa, nn.Linear)
        assert isinstance(quant_attn.kv_b_proj, nn.Linear)
        assert isinstance(quant_attn.o_proj, nn.Linear)
        assert isinstance(quant_attn.indexer.wq_b, nn.Linear)
        assert isinstance(quant_attn.indexer.wk, nn.Linear)
        assert isinstance(quant_attn.inp_afq, nn.Identity)
        assert isinstance(quant_attn.q_b_proj_afq, nn.Identity)
        assert isinstance(quant_attn.o_proj_afq, nn.Identity)
        assert isinstance(quant_attn.q_cache_quantizer, nn.Identity)
        assert isinstance(quant_attn.k_cache_quantizer, nn.Identity)

    @staticmethod
    def _patch_structure_transforms(monkeypatch):
        """Mock build_algorithms_by_target to return None for structure target."""
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.quant_module.build_algorithms_by_target",
            lambda args, target, *ctor_args: (
                None if target == "structure" else nn.ModuleDict()
            ),
        )

    @staticmethod
    def _mock_rotary_and_attention(monkeypatch, batch=2, heads=4, seq=4, v_dim=16):
        """Mock apply_rotary_pos_emb_interleave and eager_attention_forward."""
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.quant_module.apply_rotary_pos_emb_interleave",
            lambda q, k, cos, sin: (q, k),
        )
        fake_attn_out = torch.randn(batch, heads, seq, v_dim)
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.quant_module.eager_attention_forward",
            lambda *a, **kw: (fake_attn_out, None),
        )

    def test_init_with_quant_and_indexer(self):
        """__init__ with attn-linear target: INT mode quantizes q_b/o/wq_b, not q_a/kv_a/wk."""
        _register_dtype_once()

        args = _make_quant_args(quant_target=["attn-linear"], algos=["let"])
        attn_module = _make_mock_attn_module(with_indexer=True)
        quant_attn = QuantGlmMoeDsaAttention(args, attn_module)

        assert isinstance(quant_attn.q_a_proj, nn.Linear)
        assert isinstance(quant_attn.q_b_proj, QuantLinear)
        assert isinstance(quant_attn.kv_a_proj_with_mqa, nn.Linear)
        assert isinstance(quant_attn.o_proj, QuantLinear)
        assert isinstance(quant_attn.kv_b_proj, nn.Linear)
        assert isinstance(quant_attn.indexer.wq_b, QuantLinear)
        assert isinstance(quant_attn.indexer.wk, nn.Linear)
        assert isinstance(quant_attn.indexer.weights_proj, nn.Linear)
        assert hasattr(quant_attn, "inp_afq")
        assert hasattr(quant_attn, "q_b_proj_afq")
        assert hasattr(quant_attn, "o_proj_afq")
        assert (
            quant_attn.q_b_proj.algo_refs["structure"] is quant_attn.q_input_transform
        )
        assert quant_attn.o_proj.algo_refs["structure"] is quant_attn.o_output_transform
        assert quant_attn.q_b_proj.algo_refs["activation"] is quant_attn.q_b_proj_afq
        assert quant_attn.o_proj.algo_refs["activation"] is quant_attn.o_proj_afq
        assert (
            quant_attn.indexer.wq_b.algo_refs["activation"] is quant_attn.indexer.qr_afq
        )

    def test_init_with_quant_mxfp_binds_q_a_and_kv_a_refs(self, monkeypatch):
        """MXFP mode quantizes q_a/kv_a and binds inp_afq to both and indexer.wk."""
        _register_dtype_once()
        self._patch_structure_transforms(monkeypatch)

        args = _make_quant_args(quant_target=["attn-linear"], quant_dtype="mxfp")
        attn_module = _make_mock_attn_module(with_indexer=True)
        quant_attn = QuantGlmMoeDsaAttention(args, attn_module)

        assert quant_attn.q_a_proj.algo_refs["activation"] is quant_attn.inp_afq
        assert (
            quant_attn.kv_a_proj_with_mqa.algo_refs["activation"] is quant_attn.inp_afq
        )
        assert quant_attn.indexer.wk.algo_refs["activation"] is quant_attn.inp_afq

    def test_init_shared_layer_no_indexer(self, monkeypatch):
        """__init__ with indexer=None (shared layer) skips indexer quantization."""
        _register_dtype_once()
        self._patch_structure_transforms(monkeypatch)

        args = _make_quant_args(quant_target=["attn-linear"])
        attn_module = _make_mock_attn_module(with_indexer=False)
        quant_attn = QuantGlmMoeDsaAttention(args, attn_module)

        assert quant_attn.indexer is None

    def test_init_attn_cache_creates_cache_quantizers(self, monkeypatch):
        """attn-cache target creates ActivationQuantizer for q/k cache."""
        _register_dtype_once()
        self._patch_structure_transforms(monkeypatch)

        args = _make_quant_args(quant_target=["attn-cache"])
        attn_module = _make_mock_attn_module(with_indexer=True)
        quant_attn = QuantGlmMoeDsaAttention(args, attn_module)

        from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer

        assert isinstance(quant_attn.q_cache_quantizer, ActivationQuantizer)
        assert isinstance(quant_attn.k_cache_quantizer, ActivationQuantizer)

    def test_forward_full_layer(self, monkeypatch):
        """forward with indexer and 4D attention_mask."""
        _register_dtype_once()
        self._patch_structure_transforms(monkeypatch)
        self._mock_rotary_and_attention(monkeypatch)

        args = _make_quant_args(quant_target=["attn-linear"])
        attn_module = _make_mock_attn_module(with_indexer=True)
        quant_attn = QuantGlmMoeDsaAttention(args, attn_module)

        fake_topk = torch.zeros(2, 4, 2, dtype=torch.long)
        quant_attn.indexer.forward = MagicMock(return_value=fake_topk)

        hidden = torch.randn(2, 4, 64)
        pos_emb = (torch.randn(2, 4, 16), torch.randn(2, 4, 16))
        mask = torch.zeros(2, 1, 4, 4)

        out, _, topk = quant_attn.forward(hidden, pos_emb, attention_mask=mask)

        assert out.shape == (2, 4, 64)
        assert topk is fake_topk

    def test_forward_pairs_input_and_output_transforms(self, monkeypatch):
        """q_b_proj/o_proj own the same transforms applied to activations."""
        _register_dtype_once()
        self._mock_rotary_and_attention(monkeypatch)
        transforms = iter((_ScalingTransform(2.0), _ScalingTransform(3.0)))
        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.quant_module.build_algorithms_by_target",
            lambda args, target, *ctor_args: (
                next(transforms) if target == "structure" else nn.ModuleDict()
            ),
        )

        args = _make_quant_args(quant_target=["attn-linear"])
        quant_attn = QuantGlmMoeDsaAttention(
            args, _make_mock_attn_module(with_indexer=True)
        )

        assert isinstance(quant_attn.q_input_transform, _ScalingTransform)
        assert isinstance(quant_attn.o_output_transform, _ScalingTransform)
        assert (
            quant_attn.q_b_proj.algo_refs["structure"] is quant_attn.q_input_transform
        )
        assert quant_attn.o_proj.algo_refs["structure"] is quant_attn.o_output_transform

        _run_glm_attn_forward(quant_attn)

        assert quant_attn.q_input_transform.calls == [False, True]
        assert quant_attn.o_output_transform.calls == [False, True]

    def test_forward_passes_raw_inputs_to_indexer(self, monkeypatch):
        """Indexer receives raw hidden_states and q_resid; q_b_proj quantizes itself."""
        _register_dtype_once()
        self._patch_structure_transforms(monkeypatch)
        self._mock_rotary_and_attention(monkeypatch)

        args = _make_quant_args(quant_target=["attn-linear"])
        quant_attn = QuantGlmMoeDsaAttention(
            args, _make_mock_attn_module(with_indexer=True)
        )

        class _Recorder(nn.Module):
            def __init__(self):
                super().__init__()
                self.inputs = []

            def forward(self, x, **kwargs):
                self.inputs.append(x)
                return x + 1

        recorder = _Recorder()
        proj = quant_attn.q_b_proj
        quant_attn.q_b_proj = QuantLinear(
            proj.args,
            proj.linear,
            w_bits=proj.w_bits,
            a_bits=proj.a_bits,
            name=proj.name,
            structure=proj.algo_refs["structure"],
            activation=recorder,
        )
        fake_topk = torch.zeros(2, 4, 2, dtype=torch.long)
        quant_attn.indexer.forward = MagicMock(return_value=fake_topk)
        hidden = torch.randn(2, 4, 64)
        pos_emb = (torch.randn(2, 4, 16), torch.randn(2, 4, 16))
        mask = torch.zeros(2, 1, 4, 4)
        expected_q_resid = quant_attn.q_a_layernorm(quant_attn.q_a_proj(hidden))

        quant_attn.forward(hidden, pos_emb, attention_mask=mask)

        indexer_args = quant_attn.indexer.forward.call_args.args
        assert len(recorder.inputs) == 1
        assert indexer_args[0] is hidden
        assert torch.equal(indexer_args[1], expected_q_resid)

    def test_forward_shared_layer(self, monkeypatch):
        """forward without indexer uses prev_topk_indices."""
        _register_dtype_once()
        self._patch_structure_transforms(monkeypatch)
        self._mock_rotary_and_attention(monkeypatch)

        args = _make_quant_args(quant_target=["attn-linear"])
        attn_module = _make_mock_attn_module(with_indexer=False)
        quant_attn = QuantGlmMoeDsaAttention(args, attn_module)

        fake_topk = torch.zeros(2, 4, 2, dtype=torch.long)
        hidden = torch.randn(2, 4, 64)
        pos_emb = (torch.randn(2, 4, 16), torch.randn(2, 4, 16))
        mask = torch.zeros(2, 1, 4, 4)

        out, _, topk = quant_attn.forward(
            hidden,
            pos_emb,
            attention_mask=mask,
            prev_topk_indices=fake_topk,
        )

        assert out.shape == (2, 4, 64)
        assert topk is fake_topk

    def test_forward_attention_mask_variants(self, monkeypatch):
        """forward handles non-4D mask and None mask."""
        _register_dtype_once()
        self._patch_structure_transforms(monkeypatch)
        self._mock_rotary_and_attention(monkeypatch)

        args = _make_quant_args(quant_target=["attn-linear"])
        fake_topk = torch.zeros(2, 4, 2, dtype=torch.long)
        hidden = torch.randn(2, 4, 64)
        pos_emb = (torch.randn(2, 4, 16), torch.randn(2, 4, 16))

        # Non-4D mask (2D) — shared layer
        attn_2d = QuantGlmMoeDsaAttention(
            args, _make_mock_attn_module(with_indexer=False)
        )
        out_2d, _, _ = attn_2d.forward(
            hidden,
            pos_emb,
            attention_mask=torch.zeros(4, 4),
            prev_topk_indices=fake_topk,
        )
        assert out_2d.shape == (2, 4, 64)

        # None mask — shared layer
        attn_none = QuantGlmMoeDsaAttention(
            args, _make_mock_attn_module(with_indexer=False)
        )
        out_none, _, _ = attn_none.forward(
            hidden,
            pos_emb,
            attention_mask=None,
            prev_topk_indices=fake_topk,
        )
        assert out_none.shape == (2, 4, 64)


class TestQuantGlmIndexer:
    """Tests for QuantGlmIndexer init and forward."""

    @staticmethod
    def _make_mock_indexer():
        return SimpleNamespace(
            n_heads=4,
            head_dim=32,
            qk_rope_head_dim=16,
            index_topk=4,
            q_lora_rank=64,
            softmax_scale=32**-0.5,
            wq_b=nn.Linear(64, 4 * 32, bias=False),
            wk=nn.Linear(64, 32, bias=False),
            k_norm=nn.LayerNorm(32),
            weights_proj=nn.Linear(64, 4, bias=False),
        )

    def test_init_without_quant(self, monkeypatch):
        """__init__ without use_quant keeps raw nn.Linear for all projections."""
        _register_dtype_once()

        args = _make_quant_args(quant_target=["moe"])
        indexer = self._make_mock_indexer()
        bits = args.bit_policy["attn-linear"]
        quant_indexer = QuantGlmIndexer(args, indexer, bits, use_quant=False)

        assert isinstance(quant_indexer.wq_b, nn.Linear)
        assert isinstance(quant_indexer.wk, nn.Linear)
        assert isinstance(quant_indexer.qr_afq, nn.Identity)
        assert isinstance(quant_indexer.q_cache_quantizer, nn.Identity)
        assert isinstance(quant_indexer.k_cache_quantizer, nn.Identity)

    def test_init_with_attn_linear_int(self, monkeypatch):
        """INT mode: wq_b quantized, wk raw nn.Linear, activation quantizer created."""
        _register_dtype_once()
        args = _make_quant_args(
            quant_target=["attn-linear"], quant_dtype="int", algos=["let"]
        )
        indexer = self._make_mock_indexer()
        bits = args.bit_policy["attn-linear"]
        quant_indexer = QuantGlmIndexer(args, indexer, bits, use_quant=True)

        assert isinstance(quant_indexer.wq_b, QuantLinear)
        assert isinstance(quant_indexer.wq_b.algo_refs["structure"], nn.Identity)
        assert quant_indexer.wq_b.algo_refs["activation"] is quant_indexer.qr_afq
        assert isinstance(quant_indexer.wk, nn.Linear)
        assert isinstance(quant_indexer.weights_proj, nn.Linear)
        from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer

        assert isinstance(quant_indexer.qr_afq, ActivationQuantizer)

    def test_init_with_attn_linear_mxfp(self, monkeypatch):
        """MXFP mode: both wq_b and wk quantized; wk requires shared input activation."""
        _register_dtype_once()
        from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer

        args = _make_quant_args(quant_target=["attn-linear"], quant_dtype="mxfp")
        indexer = self._make_mock_indexer()
        bits = args.bit_policy["attn-linear"]

        with pytest.raises(ValueError, match="wk_activation"):
            QuantGlmIndexer(args, indexer, bits, use_quant=True)

        shared_afq = ActivationQuantizer(args, 8)
        quant_indexer = QuantGlmIndexer(
            args, indexer, bits, use_quant=True, wk_activation=shared_afq
        )

        assert isinstance(quant_indexer.wq_b, QuantLinear)
        assert isinstance(quant_indexer.wk, QuantLinear)
        assert quant_indexer.wq_b.algo_refs["activation"] is quant_indexer.qr_afq
        assert quant_indexer.wk.algo_refs["activation"] is shared_afq

    def test_mxfp_wk_forward_applies_shared_input_activation(self, monkeypatch):
        """MXFP mode binds wk_activation and applies it to wk input in forward."""
        _register_dtype_once()
        from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer

        args = _make_quant_args(quant_target=["attn-linear"], quant_dtype="mxfp")
        indexer = self._make_mock_indexer()
        bits = args.bit_policy["attn-linear"]
        shared_afq = ActivationQuantizer(args, 8)
        quant_indexer = QuantGlmIndexer(
            args, indexer, bits, use_quant=True, wk_activation=shared_afq
        )

        assert quant_indexer.wq_b.algo_refs["activation"] is quant_indexer.qr_afq
        assert quant_indexer.wk.algo_refs["activation"] is shared_afq

        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.quant_module.apply_rotary_pos_emb",
            lambda q, k, cos, sin, unsqueeze_dim=0: (q, k),
        )

        calls = []
        outputs = []
        handles = [
            shared_afq.register_forward_hook(
                lambda module, args, output: calls.append(args[0])
            ),
            quant_indexer.wk.register_forward_hook(
                lambda module, args, output: outputs.append(output.detach().clone())
            ),
        ]
        batch, seq, hidden = 2, 4, 64
        hidden_states = torch.linspace(-1.1, 1.7, batch * seq * hidden).reshape(
            batch, seq, hidden
        )
        q_resid = torch.linspace(-0.9, 1.3, batch * seq * hidden).reshape(
            batch, seq, hidden
        )
        pos_emb = (torch.randn(batch, seq, 16), torch.randn(batch, seq, 16))
        mask = torch.zeros(batch, seq, seq)
        try:
            quant_indexer.forward(hidden_states, q_resid, pos_emb, mask, None)
            assert len(calls) == 1
            assert calls[0] is hidden_states

            shared_afq.is_observe = True
            quant_indexer.forward(hidden_states, q_resid, pos_emb, mask, None)
        finally:
            shared_afq.is_observe = False
            for handle in handles:
                handle.remove()

        assert len(outputs) == 2
        assert not torch.allclose(outputs[0], outputs[1])

    def test_init_with_attn_cache(self, monkeypatch):
        """attn-cache target creates cache quantizers."""
        _register_dtype_once()
        args = _make_quant_args(quant_target=["attn-cache"])
        indexer = self._make_mock_indexer()
        bits = args.bit_policy["attn-linear"]
        quant_indexer = QuantGlmIndexer(args, indexer, bits, use_quant=True)

        from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer

        assert isinstance(quant_indexer.q_cache_quantizer, ActivationQuantizer)
        assert isinstance(quant_indexer.k_cache_quantizer, ActivationQuantizer)

    def test_forward_returns_topk_indices(self, monkeypatch):
        """forward produces topk indices of correct shape and dtype."""
        _register_dtype_once()
        args = _make_quant_args(quant_target=["attn-linear"])
        indexer = self._make_mock_indexer()
        bits = args.bit_policy["attn-linear"]
        quant_indexer = QuantGlmIndexer(args, indexer, bits, use_quant=True)

        monkeypatch.setattr(
            "amct_pytorch.common.models.llm.glm.glm5_2.quant_module.apply_rotary_pos_emb",
            lambda q, k, cos, sin, unsqueeze_dim=0: (q, k),
        )

        batch, seq, hidden = 2, 4, 64
        hidden_states = torch.randn(batch, seq, hidden)
        q_resid = torch.randn(batch, seq, hidden)
        pos_emb = (torch.randn(batch, seq, 16), torch.randn(batch, seq, 16))
        mask = torch.zeros(batch, seq, seq)

        topk = quant_indexer.forward(hidden_states, q_resid, pos_emb, mask, None)

        assert topk.shape == (batch, seq, 4)
        assert topk.dtype == torch.int32


# ---------------------------------------------------------------------------
# C. GLM5_2 new functions (lines 156-413)
# ---------------------------------------------------------------------------


def _make_glm5_config_ext(
    num_layers=2, num_nextn=0, first_k_dense=0, indexer_types=None
):
    """Extended config factory with MTP and dense-replace control."""
    kwargs = {
        "num_hidden_layers": num_layers,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "kv_lora_rank": 32,
        "q_lora_rank": 64,
        "qk_rope_head_dim": 16,
        "qk_nope_head_dim": 16,
        "v_head_dim": 16,
        "rms_norm_eps": 1e-6,
        "vocab_size": 100,
        "max_position_embeddings": 512,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "tie_word_embeddings": False,
        "mlp_layer_types": ["dense"] * num_layers,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "index_topk": 512,
        "index_n_heads": 8,
        "index_head_dim": 32,
        "indexer_types": indexer_types
        if indexer_types is not None
        else ["full"] * num_layers,
        "first_k_dense_replace": first_k_dense,
    }
    if num_nextn > 0:
        kwargs["num_nextn_predict_layers"] = num_nextn
    return GlmMoeDsaConfig(**kwargs)


def _make_tensor_bit_policy(w4a8=False):
    """Construct a BitPolicy with per-group entries for tensor mode tests.

    Mirrors the structure AMCT deploy would build from a bit_config YAML:
    - attn-linear: per-name bits (q_a/kv_a/wk=16 to model "not quantized in int")
    - moe.routed: w_bits=4 for w4a8, else 8
    - moe.shared / mlp: 8
    """
    moe_w = 4 if w4a8 else 8
    cfg = {
        W_BITS: 8,
        A_BITS: 8,
        "attn-linear": {
            "q_a_proj": {W_BITS: 16, A_BITS: 16},
            "q_b_proj": {W_BITS: 8, A_BITS: 8},
            "kv_a_proj_with_mqa": {W_BITS: 16, A_BITS: 16},
            "o_proj": {W_BITS: 8, A_BITS: 8},
            "wq_b": {W_BITS: 8, A_BITS: 8},
            "wk": {W_BITS: 16, A_BITS: 16},
        },
        "mlp": {
            GATE_PROJ: {W_BITS: 8, A_BITS: 8},
            DOWN_PROJ: {W_BITS: 8, A_BITS: 8},
            UP_PROJ: {W_BITS: 8, A_BITS: 8},
        },
        "moe": {
            "routed": {
                GATE_PROJ: {W_BITS: moe_w, A_BITS: 8},
                DOWN_PROJ: {W_BITS: moe_w, A_BITS: 8},
                UP_PROJ: {W_BITS: moe_w, A_BITS: 8},
            },
            "shared": {
                GATE_PROJ: {W_BITS: 8, A_BITS: 8},
                DOWN_PROJ: {W_BITS: 8, A_BITS: 8},
                UP_PROJ: {W_BITS: 8, A_BITS: 8},
            },
        },
    }
    return BitPolicy(cfg)


class TestGLM5_2NewFunctions:
    """Tests for GLM5_2 functions at lines 156-413."""

    @staticmethod
    def _make_model(
        monkeypatch,
        num_layers=2,
        num_nextn=0,
        first_k_dense=0,
        indexer_types=None,
        quant_target=None,
        quant_dtype="int8",
    ):
        if quant_target is None:
            quant_target = [QUANT_TARGET_MOE]
        cfg = _make_glm5_config_ext(
            num_layers=num_layers,
            num_nextn=num_nextn,
            first_k_dense=first_k_dense,
            indexer_types=indexer_types,
        )
        _mock_base_deps(monkeypatch, cfg)
        args = _make_mock_args(
            quant_target=quant_target,
            quant_dtype=quant_dtype,
        )
        args.bit_policy = _make_tensor_bit_policy(w4a8=False)
        return GLM5_2(args)

    # -- get_scale_name --

    @pytest.mark.cpu
    def test_get_scale_name_replaces_weight_with_scale(self, monkeypatch):
        """get_scale_name returns (.scale, <name>.scale) for a layered weight."""
        model = self._make_model(monkeypatch, quant_dtype="int8")
        scale_prefix, scale_inv_name = model.get_scale_name(
            "model.layers.0.mlp.up_proj.weight"
        )
        assert scale_prefix == ".scale"
        assert scale_inv_name == "model.layers.0.mlp.up_proj.scale"

    @pytest.mark.cpu
    def test_get_scale_name_with_simple_weight_name(self, monkeypatch):
        """get_scale_name handles simple weight names (no layer path)."""
        model = self._make_model(monkeypatch, quant_dtype="int8")
        scale_prefix, scale_inv_name = model.get_scale_name("lm_head.weight")
        assert scale_prefix == ".scale"
        assert scale_inv_name == "lm_head.scale"

    # -- cache_scheme --

    @pytest.mark.cpu
    def test_cache_scheme_int_skips_kv_keeps_li(self, monkeypatch):
        """cache_scheme for non-mxfp: kv_cache_scheme is None, li_cache_scheme is int."""
        model = self._make_model(monkeypatch, quant_dtype="int8")
        result = model.cache_scheme()
        assert result["kv_cache_scheme"] is None
        assert result["li_cache_scheme"] == {"type": "int", "num_bits": 8}

    @pytest.mark.cpu
    def test_cache_scheme_mxfp(self, monkeypatch):
        """cache_scheme for mxfp: kv/li cache + activation_scheme + quant_method."""
        model = self._make_model(monkeypatch, quant_dtype="mxfp")
        result = model.cache_scheme()
        kv = result["kv_cache_scheme"]
        assert kv["num_bits"] == 8
        assert kv["type"] == "float"
        assert kv["strategy"] == "group"
        assert kv["group_size"] == 128
        assert kv["dynamic"] == "true"
        assert kv["symmetric"] == "true"
        assert result["li_cache_scheme"] == {"type": "float", "num_bits": 8}
        assert result["activation_scheme"] == "dynamic"
        # w8a8 (non-w4a8) mxfp uses quant_method=mxfp8
        assert result["quant_method"] == "mxfp8"

    @pytest.mark.cpu
    def test_cache_scheme_mxfp_w4a8(self, monkeypatch):
        """w4a8-mxfp: quant_method should NOT be set (only w8a8-mxfp sets mxfp8)."""
        model = self._make_model(monkeypatch, quant_dtype="mxfp")
        model.args.bit_policy = BitPolicy(
            {
                "w_bits": 8,
                "a_bits": 8,
                "moe": {"routed": {"w_bits": 4, "a_bits": 8}},
            }
        )
        result = model.cache_scheme()
        assert result["kv_cache_scheme"]["type"] == "float"
        assert result["li_cache_scheme"]["type"] == "float"
        assert result["activation_scheme"] == "dynamic"
        assert "quant_method" not in result

    # -- tensorwise deployment candidates --

    @pytest.mark.cpu
    def test_tensorwise_mxfp_indexer_wk_is_a_deploy_candidate(self, monkeypatch):
        """MXFP JSON can select indexer.wk through the generic tensor path."""
        model = self._make_model(
            monkeypatch,
            num_layers=2,
            first_k_dense=0,
            indexer_types=["full", "shared"],
        )
        names = {
            "model.layers.0.self_attn.indexer.wk",
            "model.layers.1.self_attn.indexer.wk",
        }
        assert model.get_deploy_candidates(names) == {
            "model.layers.0.self_attn.indexer.wk"
        }

    @pytest.mark.cpu
    def test_legacy_tensorwise_generators_are_not_defined_on_glm_adapter(
        self, monkeypatch
    ):
        self._make_model(monkeypatch)
        assert "generate_tensorwise_quant_layers" not in GLM5_2.__dict__
        assert "generate_tensorwise_ignore_layers" not in GLM5_2.__dict__

    @pytest.mark.cpu
    @pytest.mark.parametrize(
        ("config_name", "quant_dtype"),
        [("glm5_2_w8a8_int.json", "int"), ("glm5_2_w8a8_mxfp8.json", "mxfp")],
    )
    def test_tensorwise_json_selects_main_layers_and_ignores_mtp(
        self, monkeypatch, config_name, quant_dtype
    ):
        from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
            build_tensor_deploy_plan,
            load_deploy_selection,
            validate_tensor_deploy_plan,
        )

        model = self._make_model(
            monkeypatch,
            num_layers=78,
            num_nextn=1,
            first_k_dense=1,
            indexer_types=["full"] * 78,
            quant_dtype=quant_dtype,
        )
        main = {
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.kv_a_proj_with_mqa",
            "model.layers.0.self_attn.q_b_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.self_attn.indexer.wq_b",
            "model.layers.0.self_attn.indexer.wk",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.mlp.shared_experts.gate_proj",
            "model.layers.1.mlp.shared_experts.up_proj",
            "model.layers.1.mlp.shared_experts.down_proj",
        }
        main.update(
            f"model.layers.1.mlp.experts.{expert}.{projection}"
            for expert in range(8)
            for projection in ("gate_proj", "up_proj", "down_proj")
        )
        ignored = {
            "model.layers.78.self_attn.o_proj",
            "model.layers.78.mlp.experts.0.gate_proj",
            "model.layers.0.self_attn.kv_b_proj",
            "model.layers.0.self_attn.indexer.weights_proj",
            "model.layers.1.mlp.gate",
            "lm_head",
        }
        if quant_dtype == "int":
            ignored.update(
                {
                    "model.layers.0.self_attn.q_a_proj",
                    "model.layers.0.self_attn.kv_a_proj_with_mqa",
                    "model.layers.0.self_attn.indexer.wk",
                }
            )
        weight_map = {name + ".weight": "model.safetensors" for name in main | ignored}
        config_path = (
            Path(__file__).resolve().parents[5]
            / "amct_pytorch/configs/deploy/glm/glm5_2"
            / config_name
        )
        selection = load_deploy_selection(config_path)
        model.args.deploy_selection = selection
        model.args.deploy_platform = "ascend950"
        plan = build_tensor_deploy_plan(weight_map, selection, config=model.config)
        validate_tensor_deploy_plan(plan, weight_map, model)
        int_only = {
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.kv_a_proj_with_mqa",
            "model.layers.0.self_attn.indexer.wk",
        }
        expected_selected = main - int_only if quant_dtype == "int" else main
        assert plan.selected_modules == expected_selected
        assert ignored <= plan.ignored_modules
        assert not any(
            name.startswith("model.layers.78.") for name in plan.selected_modules
        )

    # -- bits_scheme --

    @pytest.mark.cpu
    def test_bits_scheme_w8a8_single_group(self, monkeypatch):
        """w8a8: bits_scheme returns only Linear group, no MoEGMM."""
        model = self._make_model(
            monkeypatch,
            num_layers=2,
            first_k_dense=0,
            num_nextn=0,
            quant_dtype="int8",
        )
        groups = model.bits_scheme()
        assert len(groups) == 1
        assert groups[0]["targets"] == ["Linear"]
        assert groups[0]["w_bits"] == 8
        assert groups[0]["a_bits"] == 8

    @pytest.mark.cpu
    def test_bits_scheme_w4a8_dual_group(self, monkeypatch):
        """w4a8: bits_scheme returns Linear group + MoEGMM group with w_bits=4."""
        model = self._make_model(
            monkeypatch,
            num_layers=2,
            first_k_dense=0,
            num_nextn=0,
            quant_dtype="int8",
        )
        # Build a bit_policy where moe.routed group default has w_bits=4
        model.args.bit_policy = BitPolicy(
            {
                W_BITS: 8,
                A_BITS: 8,
                "moe": {"routed": {W_BITS: 4, A_BITS: 8}},
            }
        )
        groups = model.bits_scheme()
        assert len(groups) == 2
        assert groups[0]["targets"] == ["Linear"]
        assert groups[1]["targets"] == ["MoEGMM"]
        assert groups[1][W_BITS] == 4
        assert groups[1][A_BITS] == 8


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize("weight_bits", [8, 16])
@pytest.mark.parametrize("quant_dtype", ["int", "mxfp"])
def test_glm_deploy_activation_bits_follow_policy_without_cli_defaults(
    weight_bits, quant_dtype
):
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        export_block_deploy,
        generate_quant_config,
    )

    _register_dtype_once()
    args = _make_quant_args(quant_dtype=quant_dtype)
    # The CLI has no top-level bit arguments; the policy is the source of truth.
    for name in ("w_bits", "a_bits"):
        if hasattr(args, name):
            delattr(args, name)
    args.bit_policy = BitPolicy({"w_bits": weight_bits, "a_bits": 8})
    attention = QuantGlmMoeDsaAttention(args, _make_mock_attn_module())
    assert attention.q_b_proj.a_bits == attention.q_b_proj_afq.bits == 8
    assert attention.o_proj.a_bits == attention.o_proj_afq.bits == 8
    assert attention.indexer.wq_b.a_bits == attention.indexer.qr_afq.bits == 8
    if quant_dtype == "mxfp":
        assert attention.q_a_proj.a_bits == attention.inp_afq.bits == 8
        assert attention.kv_a_proj_with_mqa.a_bits == attention.inp_afq.bits == 8
        assert attention.indexer.wk.a_bits == 8

    class Boundary:
        iter_deploy_bindings = GLM5_2.iter_deploy_bindings

        def __init__(self):
            self.args = SimpleNamespace(device="cpu")

        def build_quant_block(self, layer_idx):
            return attention

        def load_selected_layer_ptq_params(self, *args, **kwargs):
            return None

        def get_layer_weight_prefix(self, layer_idx):
            return "model.layers.0.self_attn."

    ignored, bits = [], {}
    export_block_deploy(Boundary(), 0, ignored, linear_bits=bits)
    config = generate_quant_config(
        None, ignored, is_mx=quant_dtype == "mxfp", linear_bits=bits
    )
    groups = {
        target: group
        for group in config["config_groups"].values()
        for target in group["targets"]
    }
    expected = ["q_b_proj", "o_proj", "indexer.wq_b"]
    if quant_dtype == "mxfp":
        expected += ["q_a_proj", "kv_a_proj_with_mqa", "indexer.wk"]
    for name in expected:
        target = "model.layers.0.self_attn." + name
        assert target not in ignored
        assert bits[target] == (weight_bits, 8)
        assert groups[target]["input_activations"]["num_bits"] == 8


def _make_no_quant_args(quant_target=("attn-linear",)):
    """attn-linear args with all projections at 16 bits (quantization bypassed)."""
    bits = {"w_bits": 16, "a_bits": 16}
    cfg = {
        "w_bits": 16,
        "a_bits": 16,
        "attn-linear": {
            "q_a_proj": dict(bits),
            "q_b_proj": dict(bits),
            "kv_a_proj_with_mqa": dict(bits),
            "o_proj": dict(bits),
            "wq_b": dict(bits),
            "wk": dict(bits),
        },
    }
    return SimpleNamespace(
        quant_target=list(quant_target),
        bit_policy=BitPolicy(cfg),
        algos=[],
        device="cpu",
        w_bits=16,
        a_bits=16,
        quant_dtype="int",
        k_size=128,
    )


class _ScalingTransform:
    """Non-identity transform: activation * scale, weight / scale on inverse."""

    def __init__(self, scale):
        self.scale = scale
        self.calls = []

    def __call__(self, tensor, inv_t=False, name=None):
        self.calls.append(inv_t)
        return tensor / self.scale if inv_t else tensor * self.scale


def _run_glm_attn_forward(quant_attn, topk_width=2):
    hidden = torch.randn(2, 4, 64)
    pos_emb = (torch.randn(2, 4, 16), torch.randn(2, 4, 16))
    mask = torch.zeros(2, 1, 4, 4)
    quant_attn.indexer.forward = MagicMock(
        return_value=torch.zeros(2, 4, topk_width, dtype=torch.long)
    )
    out, _, _ = quant_attn.forward(hidden, pos_emb, attention_mask=mask)
    return out


def test_forward_passes_untransformed_q_resid_to_indexer(monkeypatch):
    """indexer receives q_a_layernorm output before the structure transform."""
    _register_dtype_once()
    TestQuantGlmMoeDsaAttention._mock_rotary_and_attention(monkeypatch)
    transforms = iter((_ScalingTransform(2.0), _ScalingTransform(2.0)))
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.glm.glm5_2.quant_module.build_algorithms_by_target",
        lambda args, target, *ctor_args: (
            next(transforms) if target == "structure" else nn.ModuleDict()
        ),
    )

    quant_attn = QuantGlmMoeDsaAttention(
        _make_quant_args(quant_target=["attn-linear"]),
        _make_mock_attn_module(with_indexer=True),
    )

    layernorm_out = {}
    quant_attn.q_a_layernorm.register_forward_hook(
        lambda module, args, output: layernorm_out.__setitem__("v", output)
    )

    _run_glm_attn_forward(quant_attn)

    indexer_qr = quant_attn.indexer.forward.call_args[0][1]
    assert indexer_qr is layernorm_out["v"]


def test_forward_no_quant_equivalence_under_non_identity_transform(monkeypatch):
    """With quantization disabled, a non-identity transform cancels out."""
    _register_dtype_once()
    TestQuantGlmMoeDsaAttention._patch_structure_transforms(monkeypatch)
    TestQuantGlmMoeDsaAttention._mock_rotary_and_attention(monkeypatch)

    quant_attn = QuantGlmMoeDsaAttention(
        _make_no_quant_args(quant_target=["attn-linear"]),
        _make_mock_attn_module(with_indexer=True),
    )

    plain_out = _run_glm_attn_forward(quant_attn)

    transform = _ScalingTransform(3.0)
    quant_attn.q_input_transform = transform
    quant_attn.o_output_transform = transform
    quant_attn.q_b_proj.algo_refs["structure"] = transform
    quant_attn.o_proj.algo_refs["structure"] = transform
    transformed_out = _run_glm_attn_forward(quant_attn)

    assert torch.allclose(transformed_out, plain_out, atol=1e-5)


class TestGLM5SourceModelType:
    def test_glm5_records_the_checkpoint_model_type(self):
        from amct_pytorch.common.models.llm.glm.glm5.glm5 import GLM5

        adapter = GLM5.__new__(GLM5)
        adapter.model = type(
            "M", (), {"config": SimpleNamespace(model_type="deepseek_v32")}
        )()
        assert adapter.source_model_type({"model_type": "glm5"}) == "glm5"

    def test_glm5_falls_back_to_the_built_config(self):
        from amct_pytorch.common.models.llm.glm.glm5.glm5 import GLM5

        adapter = GLM5.__new__(GLM5)
        adapter.model = type(
            "M", (), {"config": SimpleNamespace(model_type="deepseek_v32")}
        )()
        assert adapter.source_model_type({}) == "deepseek_v32"


class TestGLM52LayerwiseCapture:
    def test_begin_block_forward_pass_resets_the_active_capture(self):
        """Calibration and solved passes each start with an empty index list."""
        adapter = GLM5_2.__new__(GLM5_2)
        adapter._active_dsa_pass = [torch.tensor([1])]
        adapter._dsa_topk_indices = adapter._active_dsa_pass
        adapter.begin_block_forward_pass()
        assert adapter._active_dsa_pass == []
        assert adapter._dsa_topk_indices is adapter._active_dsa_pass


class TestGLM52LayerwiseRecipe:
    def test_glm5_2_filters_raw_and_plain_projections(self):
        adapter = GLM5_2.__new__(GLM5_2)
        adapter.args = SimpleNamespace(quant_dtype="int")
        assert adapter.layerwise_unit_filter(0, "self_attn.q_b_proj") is True
        assert adapter.layerwise_unit_filter(0, "self_attn.kv_b_proj") is False
        assert adapter.layerwise_unit_filter(0, "self_attn.q_a_proj") is False

    def test_glm5_2_rejects_let_recipe(self):
        adapter = GLM5_2.__new__(GLM5_2)
        with pytest.raises(ValueError, match="algorithm 'let' is not supported"):
            adapter.validate_layerwise_recipe(["let"])
