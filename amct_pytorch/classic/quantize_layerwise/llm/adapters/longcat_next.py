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

import torch.nn as nn
from accelerate import init_empty_weights
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from amct_pytorch.classic.quantize_layerwise.llm.adapters.longcat_lite import (
    LayerwiseLongcatLite,
)
from amct_pytorch.common.models.llm.longcat.longcat_next.longcat_next import (
    LongcatNext,
)


class LayerwiseLongcatNext(LayerwiseLongcatLite, LongcatNext):
    def empty_weights_model(self):
        model_cls = get_class_from_dynamic_module(
            "modeling_longcat_ngram.LongcatFlashNgramForCausalLM",
            self.model_path,
        )
        with init_empty_weights():
            model = model_cls(self.config)
            model = model.to(self.model_dtype)
            vocab_size = getattr(
                self.config,
                "text_vocab_plus_multimodal_special_token_size",
                self.config.vocab_size,
            )
            model.lm_head = nn.Linear(
                self.config.hidden_size,
                vocab_size,
                bias=False,
                dtype=self.model_dtype,
            )
        return model
