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

from importlib import import_module


_MODEL_TYPE_REGISTRATIONS = {
    "deepseek_v32": ("deepseek_v3_2", "LayerwiseDeepseekV32"),
    "deepseek_v4": ("deepseek_v4", "LayerwiseDeepseekV4"),
    "glm5": ("glm5", "LayerwiseGLM5"),
    "glm_moe_dsa": ("glm5_2", "LayerwiseGLM52"),
    "hy_v3": ("hyv3", "LayerwiseHyV3"),
    "longcat_flash": ("longcat_lite", "LayerwiseLongcatLite"),
    "longcat_next": ("longcat_next", "LayerwiseLongcatNext"),
    "qwen3": ("qwen3", "LayerwiseQwen3"),
    "qwen3_moe": ("qwen3_moe", "LayerwiseQwen3Moe"),
    "qwen3_next": ("qwen3_next", "LayerwiseQwen3Next"),
    "qwen3_5": ("qwen3_5", "LayerwiseQwen35"),
    "qwen3_5_moe": ("qwen3_5_moe", "LayerwiseQwen35Moe"),
    "qwen3_5_text": ("qwen3_5", "LayerwiseQwen35"),
    "qwen3_5_moe_text": ("qwen3_5_moe", "LayerwiseQwen35Moe"),
    "qwen3_6": ("qwen3_6", "LayerwiseQwen36"),
    "qwen3_6_moe": ("qwen3_6_moe", "LayerwiseQwen36Moe"),
}

_DEPLOY_ONLY_MODEL_TYPES = frozenset(
    {"deepseek_v4_1", "glm5_3", "glm5_next", "hy_v4", "inkling2_mini", "kimi_k3"}
)

_MODULES = {
    module_key: "{}.adapters.{}".format(__package__, module_key)
    for module_key, _ in _MODEL_TYPE_REGISTRATIONS.values()
}


_CANONICAL_NAMES = {
    "deepseek_v32": "deepseek_v3_2",
    "deepseek_v4": "deepseek_v4",
    "glm5": "glm5",
    "glm_moe_dsa": "glm5_2",
    "hy_v3": "hy_v3",
    "longcat_flash": "longcat_lite",
    "longcat_next": "longcat_next",
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3_moe",
    "qwen3_next": "qwen3_next",
    "qwen3_5": "qwen3_5",
    "qwen3_5_moe": "qwen3_5_moe",
    "qwen3_5_text": "qwen3_5",
    "qwen3_5_moe_text": "qwen3_5_moe",
    "qwen3_6": "qwen3_6",
    "qwen3_6_moe": "qwen3_6_moe",
}


def register_layerwise_adapter(model_type):
    """Lazily import and return the adapter class for a model type."""
    registration = _MODEL_TYPE_REGISTRATIONS.get(model_type)
    if registration is None:
        return None
    module = import_module(_MODULES[registration[0]])
    return getattr(module, registration[1])


def get_layerwise_adapter(name):
    """Return a layerwise adapter by canonical name or model type."""
    for model_type, canonical in _CANONICAL_NAMES.items():
        if name in (model_type, canonical):
            return register_layerwise_adapter(model_type)
    raise KeyError(name)


def available_llm_model_types():
    return {
        model_type: _CANONICAL_NAMES[model_type]
        for model_type in _MODEL_TYPE_REGISTRATIONS
    }


def is_deployment_only(model_type):
    return model_type in _DEPLOY_ONLY_MODEL_TYPES
