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

from types import SimpleNamespace
from pathlib import Path
from importlib import import_module

import pytest

from amct_pytorch.classic.quantize_layerwise.adapter import resolve_model_type
from amct_pytorch.classic.quantize_layerwise.llm.model_registry import (
    _MODEL_TYPE_REGISTRATIONS,
    get_layerwise_adapter,
)


def _load_adapter(module_name, class_name):
    try:
        module = import_module(
            "amct_pytorch.classic.quantize_layerwise.llm.adapters." + module_name
        )
    except ImportError as error:
        pytest.skip("model dependencies are unavailable: {}".format(error))
    return getattr(module, class_name)


@pytest.mark.parametrize(
    "model_type",
    [
        "qwen3_5_text",
        "qwen3_5_moe_text",
        "qwen3_6",
        "qwen3_6_moe",
    ],
)
def test_qwen35_aliases_resolve_to_private_layerwise_adapters(model_type):
    try:
        adapter_cls = get_layerwise_adapter(model_type)
    except ImportError as error:
        pytest.skip("model dependencies are unavailable: {}".format(error))
    assert adapter_cls.__module__.startswith(
        "amct_pytorch.classic.quantize_layerwise.llm.adapters."
    )
    expected = {
        "qwen3_5_text": "qwen3_5",
        "qwen3_5_moe_text": "qwen3_5_moe",
        "qwen3_6": "qwen3_6",
        "qwen3_6_moe": "qwen3_6_moe",
    }[model_type]
    assert resolve_model_type({"model_type": model_type}) == expected


def test_private_registry_contains_only_layerwise_adapter_modules():
    assert all(
        module_name
        in {
            "glm5",
            "glm5_2",
            "deepseek_v3_2",
            "deepseek_v4",
            "hyv3",
            "longcat_lite",
            "longcat_next",
            "qwen3",
            "qwen3_moe",
            "qwen3_next",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen3_6",
            "qwen3_6_moe",
        }
        for module_name, _ in _MODEL_TYPE_REGISTRATIONS.values()
    )


def test_public_llm_registry_does_not_contain_layerwise_registry_table():
    source = Path("amct_pytorch/common/models/llm/__init__.py").read_text()
    assert "_MODEL_TYPE_REGISTRATIONS" not in source
    assert "def register_llm_model(" not in source


def test_layerwise_embed_prefix_uses_the_private_adapter_hook():
    LayerwiseAdapterMixin = _load_adapter("base", "LayerwiseAdapterMixin")
    adapter = LayerwiseAdapterMixin.__new__(LayerwiseAdapterMixin)
    adapter._embed_base_prefix = lambda: "model.language_model."
    adapter.config = SimpleNamespace(tie_word_embeddings=False)
    assert adapter.embed_prefix("embed_tokens") == "model.language_model.embed_tokens."
    assert adapter.embed_prefix("norm") == "model.language_model.norm."
    assert adapter.embed_prefix("lm_head") == "lm_head."


def test_deepseek_v4_filters_wo_a_and_maps_expert_projection_names():
    LayerwiseDeepseekV4 = _load_adapter("deepseek_v4", "LayerwiseDeepseekV4")
    adapter = LayerwiseDeepseekV4.__new__(LayerwiseDeepseekV4)
    assert adapter.layerwise_unit_filter(0, "attn.wo_a") is False
    assert adapter.layerwise_unit_filter(0, "attn.wq_b") is True
    assert adapter.layerwise_block_path("ffn.experts.0.w1", 0) == (
        "ffn.experts.0.gate_proj"
    )
    assert adapter.layerwise_block_path("ffn.experts.0.w3", 0) == (
        "ffn.experts.0.up_proj"
    )
    assert adapter.layerwise_block_path("ffn.experts.0.w2", 0) == (
        "ffn.experts.0.down_proj"
    )


def test_deepseek_v32_module_prefix_matches_model_and_keeps_checkpoint_prefix():
    LayerwiseDeepseekV32 = _load_adapter("deepseek_v3_2", "LayerwiseDeepseekV32")
    adapter = LayerwiseDeepseekV32.__new__(LayerwiseDeepseekV32)
    adapter.model = SimpleNamespace(layers=[])
    assert adapter.module_prefix(3) == "layers.3."
    assert adapter.get_layer_weight_prefix(3) == "model.layers.3."

    adapter.model = SimpleNamespace(model=SimpleNamespace(layers=[]))
    assert adapter.module_prefix(3) == "model.layers.3."
    assert adapter.get_layer_weight_prefix(3) == "model.layers.3."


def test_glm52_filters_plain_projections_and_rejects_let():
    LayerwiseGLM52 = _load_adapter("glm5_2", "LayerwiseGLM52")
    adapter = LayerwiseGLM52.__new__(LayerwiseGLM52)
    adapter.args = SimpleNamespace(quant_dtype="int")
    assert adapter.layerwise_unit_filter(0, "self_attn.q_b_proj") is True
    assert adapter.layerwise_unit_filter(0, "self_attn.q_a_proj") is False
    assert adapter.layerwise_unit_filter(0, "self_attn.kv_b_proj") is False
    with pytest.raises(ValueError, match="algorithm 'let' is not supported"):
        adapter.validate_layerwise_recipe(["let"])


def test_longcat_filters_router_classifier():
    LayerwiseLongcatLite = _load_adapter("longcat_lite", "LayerwiseLongcatLite")
    adapter = LayerwiseLongcatLite.__new__(LayerwiseLongcatLite)
    assert adapter.layerwise_unit_filter(0, "mlp.router.classifier") is False
    assert adapter.layerwise_unit_filter(0, "mlps.0.gate_proj") is True


def test_qwen35_text_only_checkpoint_uses_model_layers_prefix():
    LayerwiseQwen35 = _load_adapter("qwen3_5", "LayerwiseQwen35")
    adapter = LayerwiseQwen35.__new__(LayerwiseQwen35)
    adapter.raw_config = SimpleNamespace()
    assert adapter._is_multimodal_checkpoint is False
    assert adapter.get_layer_weight_prefix(3) == "model.layers.3."
    assert adapter._embed_base_prefix() == "model."
    assert adapter.module_prefix(3) == "model.layers.3."


def test_qwen35_multimodal_checkpoint_keeps_checkpoint_language_prefix():
    LayerwiseQwen35 = _load_adapter("qwen3_5", "LayerwiseQwen35")
    adapter = LayerwiseQwen35.__new__(LayerwiseQwen35)
    adapter.raw_config = SimpleNamespace(text_config=SimpleNamespace())
    assert adapter._is_multimodal_checkpoint is True
    assert adapter.get_layer_weight_prefix(3) == "model.language_model.layers.3."
    assert adapter._embed_base_prefix() == "model.language_model."
    assert adapter.module_prefix(3) == "model.layers.3."


def test_shared_expert_args_preserves_layerwise_algorithms():
    try:
        from amct_pytorch.classic.quantize_layerwise.llm.helpers import (
            shared_expert_args,
        )
    except ImportError as error:
        pytest.skip("torch dependencies are unavailable: {}".format(error))
    args = SimpleNamespace(algos=["minmax"], layerwise=True)
    copied = shared_expert_args(args)
    assert copied is not args
    assert copied.algos == ["minmax"]
