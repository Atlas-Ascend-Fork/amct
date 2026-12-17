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
"""Which block children and projection names each registered model uses.

The builder walks a model's modules and has to know, per architecture, how a
block names its attention and feed-forward containers and which projections
belong to one unit.  The table lives here rather than in the adapters: the
adapters build and quantize models, and the analysis should not require their
import chain (``transformers``, which pulls ``torch_npu``) just to learn a set
of attribute names.

A model absent from the table is not an error by itself -- it is an error only
when a report is asked for it, and the message names the key to add.  When a
new adapter is registered, add its entry here; the unit-builder tests parse the
model registry and fail when one is missing, so a new architecture cannot be
silently analysed under the wrong roles.

Only ``qwen3`` is in
:data:`~amct_pytorch.experimental.analysis.constants.ANALYSIS_SUPPORTED_MODELS`
today, so the other entries are not reachable from ``analyze_sensitivity``
yet: they are kept, and covered by the tests, so that widening the supported
set is a one-line change rather than a unit-map project.  They are not dead
code in the meantime -- ``AnalysisUnitBuilder`` is public and is exercised
against them directly -- but a reader should not expect the analysis to run
one of them end to end.

Schema, per model:

``attn`` / ``mlp`` / ``top``
    role -> unit kind -> the child names that make up that unit.  The kinds
    each role may declare are fixed in :data:`ROLE_KINDS`.
``children``
    optional role -> the real name(s) a block uses for that role, when they
    differ from the HuggingFace defaults ``self_attn`` / ``mlp``.  Several
    names may be listed for one role (LongCat stacks two attention modules in
    a ``ModuleList``); they are walked in the declared order.
"""

from __future__ import annotations

# The declaration for every model in the registry the analysis can group.
#
# Keys not present here are rejected by :func:`unit_map_for` with a message
# naming this module.
UNIT_MAPS: dict[str, dict[str, dict[str, object]]] = {
    # Dense and MoE Qwen3 layers share one block shape; the MoE variants
    # declare only ``moe`` for the feed-forward role because the dense
    # ``gate_up``/``down`` projections are absent in their MLP.
    "qwen3": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "qwen3_moe": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {"moe": ["experts"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "qwen3_5": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "qwen3_5_moe": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {"moe": ["experts"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "qwen3_6": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "qwen3_6_moe": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {"moe": ["experts"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "qwen3_next": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {"moe": ["experts"]},
        "top": {"lm_head": ["lm_head"]},
    },
    # MLA models: the attention is one unit covering every projection of the
    # low-rank decomposition, because the split is an implementation detail of
    # the same mathematical attention.
    "deepseek_v3_2": {
        "attn": {
            "mla": [
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
            ]
        },
        "mlp": {
            "gate_up": ["gate_proj", "up_proj"],
            "down": ["down_proj"],
            "moe": ["experts"],
        },
        "top": {"lm_head": ["lm_head"]},
    },
    "deepseek_v4": {
        "children": {"attn": ["attn"], "mlp": ["ffn"]},
        "attn": {"mla": ["wq_a", "wq_b", "wkv", "wo_b", "wo_a"]},
        "mlp": {"moe": ["experts"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "glm5": {
        "attn": {
            "mla": [
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
            ]
        },
        "mlp": {
            "gate_up": ["gate_proj", "up_proj"],
            "down": ["down_proj"],
            "moe": ["experts"],
        },
        "top": {"lm_head": ["lm_head"]},
    },
    "glm5_2": {
        "attn": {
            "mla": [
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
            ]
        },
        "mlp": {"moe": ["experts"]},
        "top": {"lm_head": ["lm_head"]},
    },
    "hy_v3": {
        "attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]},
        "mlp": {
            "gate_up": ["gate_proj", "up_proj"],
            "down": ["down_proj"],
            "moe": ["experts"],
        },
        "top": {"lm_head": ["lm_head"]},
    },
    # LongCat stacks two attention modules and two feed-forward containers in
    # ModuleLists; the declared names address the lists and the walk enters
    # every entry of each.
    "longcat_lite": {
        "children": {"attn": ["self_attn"], "mlp": ["mlp", "mlps"]},
        "attn": {
            "mla": [
                "q_proj",
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
            ]
        },
        "mlp": {
            "gate_up": ["gate_proj", "up_proj"],
            "down": ["down_proj"],
            "moe": ["experts"],
        },
        "top": {"lm_head": ["lm_head"]},
    },
    "longcat_next": {
        "children": {"attn": ["self_attn"], "mlp": ["mlp", "mlps"]},
        "attn": {
            "mla": [
                "q_proj",
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
            ]
        },
        "mlp": {
            "gate_up": ["gate_proj", "up_proj"],
            "down": ["down_proj"],
            "moe": ["experts"],
        },
        "top": {"lm_head": ["lm_head"]},
    },
}
