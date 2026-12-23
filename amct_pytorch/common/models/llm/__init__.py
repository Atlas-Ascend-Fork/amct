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

_REGISTERED = False

# HuggingFace model_type -> (registry name, module path).
# Data-driven so one adapter can be imported without the rest of the tree.
# Only adapters that can build PTQ blocks are listed; the deployment-only
# adapters (deepseek_v4_1, glm5_3/glm5_next, hy_v4, inkling2_mini, kimi_k3)
# are intentionally absent and resolve_model_type names them in its error.
_MODEL_TYPE_REGISTRATIONS = {
    'deepseek_v32': ('deepseek_v3_2', '.deepseek.deepseek_v3_2.deepseekv3_2'),
    'deepseek_v4': ('deepseek_v4', '.deepseek.deepseek_v4.deepseekv4'),
    'glm5': ('glm5', '.glm.glm5.glm5'),
    'glm_moe_dsa': ('glm5_2', '.glm.glm5_2.glm5_2'),
    'hy_v3': ('hy_v3', '.hyv3.hyv3'),
    'longcat_flash': ('longcat_lite', '.longcat.longcat_lite.longcat_lite'),
    'longcat_next': ('longcat_next', '.longcat.longcat_next.longcat_next'),
    'qwen3': ('qwen3', '.qwen.qwen3.qwen3'),
    'qwen3_moe': ('qwen3_moe', '.qwen.qwen3.qwen3_moe'),
    'qwen3_next': ('qwen3_next', '.qwen.qwen3_next.qwen3_next'),
    'qwen3_5': ('qwen3_5', '.qwen.qwen3_5.qwen3_5'),
    'qwen3_5_moe': ('qwen3_5_moe', '.qwen.qwen3_5.qwen3_5_moe'),
    # Text-only Qwen3.5 checkpoints use the same adapters.
    'qwen3_5_text': ('qwen3_5', '.qwen.qwen3_5.qwen3_5'),
    'qwen3_5_moe_text': ('qwen3_5_moe', '.qwen.qwen3_5.qwen3_5_moe'),
    'qwen3_6': ('qwen3_6', '.qwen.qwen3_6.qwen3_6'),
    'qwen3_6_moe': ('qwen3_6_moe', '.qwen.qwen3_6.qwen3_6_moe'),
}


def register_llm_models():
    global _REGISTERED
    if _REGISTERED:
        return

    from .deepseek.deepseek_v3_2.deepseekv3_2 import DeepseekV32  # noqa: F401
    from .deepseek.deepseek_v4.deepseekv4 import DeepseekV4  # noqa: F401
    from .deepseek.deepseek_v4_1.deepseekv4_1 import DeepseekV41  # noqa: F401
    from .glm.glm5.glm5 import GLM5  # noqa: F401
    from .glm.glm5_2.glm5_2 import GLM5_2  # noqa: F401
    from .glm.glm5_3.glm5_3 import GLM5_3  # noqa: F401
    from .hyv3.hyv3 import HyV3  # noqa: F401
    from .hyv4.hyv4 import HyV4  # noqa: F401
    from .inkling.inkling2_mini import Inkling2Mini  # noqa: F401
    from .kimi.kimi_k3.kimi_k3 import KimiK3  # noqa: F401
    from .longcat.longcat_lite.longcat_lite import LongcatLite  # noqa: F401
    from .longcat.longcat_next.longcat_next import LongcatNext  # noqa: F401
    from .qwen.qwen3.qwen3 import Qwen3  # noqa: F401
    from .qwen.qwen3.qwen3_moe import Qwen3Moe  # noqa: F401
    from .qwen.qwen3_5.qwen3_5 import Qwen3_5  # noqa: F401
    from .qwen.qwen3_5.qwen3_5_moe import Qwen3_5Moe  # noqa: F401
    from .qwen.qwen3_6.qwen3_6 import Qwen3_6  # noqa: F401
    from .qwen.qwen3_6.qwen3_6_moe import Qwen3_6Moe  # noqa: F401
    from .qwen.qwen3_next.qwen3_next import Qwen3Next  # noqa: F401

    _REGISTERED = True


def register_llm_model(model_type):
    """Import and register the one adapter a checkpoint's model_type names."""
    registration = _MODEL_TYPE_REGISTRATIONS.get(model_type)
    if registration is None:
        return None
    name, module_path = registration
    from importlib import import_module

    import_module(module_path, package=__name__)
    return name


def available_llm_model_types():
    """Return ``{model_type: registry_name}`` without importing any adapter."""
    return {
        model_type: name for model_type, (name, _) in _MODEL_TYPE_REGISTRATIONS.items()
    }


__all__ = [
    "register_llm_models",
    "register_llm_model",
    "available_llm_model_types",
]
