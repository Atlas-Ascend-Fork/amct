# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm import register_llm_models
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    load_deploy_selection,
)
from amct_pytorch.common.models.llm.hyv4.hyv4 import HyV4

pytestmark = pytest.mark.cpu


@pytest.fixture
def checkpoint(tmp_path, request):
    """Three backbone layers and all 27 native MTP keys, with tiny real tensors."""
    aligned = getattr(request, "param", False)
    hidden, intermediate, dense = (32, 32, 64) if aligned else (4, 3, 6)
    config = {
        "model_type": "hy_v4",
        "architectures": ["HYV4ForCausalLM"],
        "num_hidden_layers": 3,
        "hidden_size": hidden,
        "intermediate_size": dense,
        "moe_intermediate_size": intermediate,
        "n_routed_experts": 2,
        "n_shared_experts": 1,
        "num_nextn_predict_layers": 1,
        "mlp_layer_types": ["dense", "sparse", "sparse"],
        "indexer_types": ["full", "full", "shared"],
    }
    tensors = {}

    def add(name, shape, dtype=torch.bfloat16):
        tensors[name] = (
            torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 17
            + 0.25
        ).to(dtype)

    for layer in range(3):
        prefix = f"model.layers.{layer}."
        add(prefix + "self_attn.learnable_sink_param", (2,), torch.float32)
        add(prefix + "hc_attn_layer.hc_pre.hc_fn", (2, hidden), torch.float32)
        add(prefix + "hc_mlp_layer.hc_pre.hc_scale", (2,), torch.float32)
        add(prefix + "input_layernorm.weight", (hidden,))
        add(prefix + "post_attention_layernorm.weight", (hidden,))
        add(prefix + "self_attn.q_a_proj.weight", (intermediate, hidden))
        add(prefix + "self_attn.q_b_proj.weight", (hidden, intermediate))
        add(prefix + "self_attn.kv_a_proj_with_mqa.weight", (intermediate, hidden))
        add(prefix + "self_attn.kv_b_proj.weight", (hidden, intermediate))
        add(prefix + "self_attn.o_proj.weight", (hidden, hidden))
        add(prefix + "self_attn.linear_gate.weight", (hidden, hidden))
        if config["indexer_types"][layer] == "full":
            add(prefix + "self_attn.indexer.wq_b.weight", (hidden, intermediate))
            add(prefix + "self_attn.indexer.wk.weight", (intermediate, hidden))
            add(prefix + "self_attn.indexer.weights_proj.weight", (2, hidden))
            add(prefix + "self_attn.indexer.k_norm.bias", (intermediate,))
        if layer == 0:
            for projection, shape in (
                ("gate_proj", (dense, hidden)),
                ("up_proj", (dense, hidden)),
                ("down_proj", (hidden, dense)),
            ):
                add(prefix + f"mlp.{projection}.weight", shape)
            add(prefix + "mlp.gate_proj.bias", (dense,))
        else:
            add(prefix + "mlp.experts.gate_up_proj", (2, 2 * intermediate, hidden))
            add(prefix + "mlp.experts.down_proj", (2, hidden, intermediate))
            add(prefix + "mlp.gate.weight", (2, hidden))
            add(prefix + "mlp.gate.e_score_correction_bias", (2,))
            for projection, shape in (
                ("gate_proj", (intermediate, hidden)),
                ("up_proj", (intermediate, hidden)),
                ("down_proj", (hidden, intermediate)),
            ):
                add(prefix + f"mlp.shared_experts.{projection}.weight", shape)
    prefix = "model.mtp_layers.0."
    for norm in (
        "hnorm",
        "enorm",
        "final_layernorm",
        "input_layernorm",
        "post_attention_layernorm",
    ):
        add(prefix + norm + ".weight", (hidden,))
    add(prefix + "eh_proj.weight", (hidden, 2 * hidden))
    add(prefix + "mlp.gate.weight", (2, hidden))
    add(prefix + "mlp.gate.e_score_correction_bias", (2,))
    add(prefix + "mlp.experts.gate_up_proj", (2, 2 * intermediate, hidden))
    add(prefix + "mlp.experts.down_proj", (2, hidden, intermediate))
    for projection, shape in (
        ("gate_proj", (intermediate, hidden)),
        ("up_proj", (intermediate, hidden)),
        ("down_proj", (hidden, intermediate)),
    ):
        add(prefix + f"mlp.shared_experts.{projection}.weight", shape)
    for projection, shape in {
        "q_a_proj": (intermediate, hidden),
        "q_b_proj": (hidden, intermediate),
        "kv_a_proj_with_mqa": (intermediate, hidden),
        "kv_b_proj": (hidden, intermediate),
        "o_proj": (hidden, hidden),
        "linear_gate": (hidden, hidden),
        "indexer.wq_b": (hidden, intermediate),
        "indexer.wk": (intermediate, hidden),
        "indexer.weights_proj": (2, hidden),
    }.items():
        add(prefix + f"self_attn.{projection}.weight", shape)
    for norm in ("q_a_layernorm", "kv_a_layernorm", "indexer.k_norm"):
        add(prefix + f"self_attn.{norm}.weight", (intermediate,))
    add(prefix + "self_attn.indexer.k_norm.bias", (intermediate,))
    add(prefix + "self_attn.learnable_sink_param", (2,))
    add("model.embed_tokens.weight", (5, hidden))
    add("model.norm.weight", (hidden,))
    add("lm_head.weight", (5, hidden))
    add("model.hc_head.hc_head_fn", (2, hidden), torch.float32)
    model, output = tmp_path / "source", tmp_path / "output"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (model / "tokenizer_config.json").write_text(
        '{"test_fixture":true}\n', encoding="utf-8"
    )
    (model / "tokenizer.model").write_bytes(b"tiny support file")
    args = SimpleNamespace(
        model=str(model),
        output_dir=str(output),
        model_name="hy_v4",
        granularity="tensor",
        deploy_platform="A3",
        quant_dtype=None,
        device="cpu",
        algos=[],
        attn_linear_param_dir="",
        attn_cache_param_dir="",
        moe_mlp_param_dir="",
        seed=0,
        deploy_selection=load_deploy_selection(
            Path(__file__).resolve().parents[6]
            / "amct_pytorch/configs/deploy/hy/hy_v4/hy_v4_w8a8_int.json"
        ),
    )

    def write(*, single=False):
        for file in model.glob("*.safetensors*"):
            file.unlink()
        shards = (
            {"model.safetensors": tensors}
            if single
            else {f"part-{i}.safetensors": {} for i in range(3)}
        )
        if not single:
            for i, (name, tensor) in enumerate(tensors.items()):
                # Packed gate/up and down deliberately live in different shards.
                shard = (
                    0
                    if name.endswith("experts.gate_up_proj")
                    else 1
                    if name.endswith("experts.down_proj")
                    else i % 3
                )
                shards[f"part-{shard}.safetensors"][name] = tensor
        mapping = {}
        for filename, values in shards.items():
            save_file(values, str(model / filename))
            mapping.update({name: filename for name in values})
        if not single:
            (model / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": 1, "test_revision": "tiny-hy4"},
                        "weight_map": mapping,
                    }
                ),
                encoding="utf-8",
            )
        return mapping

    mapping = write()
    return SimpleNamespace(
        args=args,
        config=config,
        tensors=tensors,
        model=model,
        output=output,
        mapping=mapping,
        write=write,
    )


def test_registry_and_lightweight_construction(checkpoint):
    register_llm_models()
    assert MODEL_REGISTRY.get("hy_v4") is HyV4
    adapter = HyV4(checkpoint.args)
    assert vars(adapter.config) == checkpoint.config
    assert not checkpoint.output.exists()


def test_roles_and_candidates_are_hyv4_specific(checkpoint):
    model = HyV4(checkpoint.args)
    assert model._deploy_role("model.layers.0.mlp.gate_proj") == "dense"
    assert (
        model._deploy_role("model.layers.1.mlp.experts.1.down_proj") == "routed_expert"
    )
    assert (
        model._deploy_role("model.layers.2.mlp.shared_experts.up_proj")
        == "shared_expert"
    )
    unsupported = {
        "model.layers.1.self_attn.q_a_layernorm",
        "model.layers.0.self_attn.indexer.k_norm",
        "model.layers.0.self_attn.indexer.wq_b",
        "model.layers.0.self_attn.indexer.wk",
        "model.layers.0.self_attn.indexer.weights_proj",
        "model.layers.1.self_attn.linear_gate",
        "model.layers.3.self_attn.o_proj",
        "model.mtp_layers.0.self_attn.o_proj",
        "model.mtp_layers.0.mlp.shared_experts.up_proj",
        "lm_head",
    }
    assert not model.get_deploy_candidates(unsupported)
    with pytest.raises(ValueError, match="Unsupported HY4"):
        model.validate_deploy_selection(unsupported)


def test_config_model_type_is_checked_without_model_construction(checkpoint):
    checkpoint.config["model_type"] = "hy_v3"
    (checkpoint.model / "config.json").write_text(
        json.dumps(checkpoint.config), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="model_type"):
        HyV4(checkpoint.args)


def test_capabilities_follow_shared_deployment_schemes():
    from amct_pytorch.common.models.llm.common.deployment.schemes import (
        PLATFORM_QUANT_DTYPES,
    )

    assert HyV4.get_deploy_capabilities() == dict(PLATFORM_QUANT_DTYPES)
