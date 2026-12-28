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

from amct_pytorch.classic.quantize_layerwise.llm.adapters.deepseek_v3_2 import (
    LayerwiseDeepseekV32Mixin,
)
from amct_pytorch.common.models.llm.glm.glm5.glm5 import GLM5


class LayerwiseGLM5(LayerwiseDeepseekV32Mixin, GLM5):
    def source_model_type(self, raw_model_config):
        if isinstance(raw_model_config, dict):
            model_type = raw_model_config.get("model_type")
            if isinstance(model_type, str) and model_type.strip():
                return model_type
        return super().source_model_type(raw_model_config)
