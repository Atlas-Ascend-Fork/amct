# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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


class ModuleHelper:
    """
    Function: Helper for torch.nn.module
    APIS: get_module, get_parent_module
    """

    def __init__(self, model):
        '''init function'''
        self.named_module_dict = {}
        for name, mod in model.named_modules():
            self.named_module_dict[name] = mod

    @staticmethod
    def replace_module_by_name(model, name, mod):
        """replace module in model by a new mod according to module name"""
        if not isinstance(name, str) or not name:
            raise ValueError('module name must be a non-empty string')
        tokens = name.split('.')
        sub_tokens = tokens[:-1]
        cur_mod = model
        for s in sub_tokens:
            cur_mod = getattr(cur_mod, s)
        setattr(cur_mod, tokens[-1], mod)


def resolve_model_dtype(model_config, *, allow_float32=False):
    """Return the source dtype a checkpoint's config declares.

    Reject declarations outside bfloat16/float16 (plus float32 when explicitly
    allowed, as the full pipeline loads checkpoints as float32-capable models).
    """
    import torch

    if model_config is None:
        return torch.bfloat16
    if not isinstance(model_config, dict):
        raise ValueError(
            'model_config must be a dict or None, got {}.'.format(
                type(model_config).__name__
            )
        )
    raw = model_config.get('torch_dtype') or model_config.get('dtype')
    if raw is None:
        raise ValueError(
            "the checkpoint config.json declares neither 'torch_dtype' nor "
            "'dtype'; quantization cannot infer the source dtype."
        )
    if isinstance(raw, torch.dtype):
        if raw in (torch.bfloat16, torch.float16) or (
            allow_float32 and raw == torch.float32
        ):
            return raw
    if isinstance(raw, str):
        name = raw.strip().lower()
        if name in ('bfloat16', 'bf16'):
            return torch.bfloat16
        if name in ('float16', 'fp16'):
            return torch.float16
        if allow_float32 and name in ('float32', 'fp32'):
            return torch.float32
    raise ValueError(
        "the checkpoint config.json declares torch_dtype {!r}; quantization "
        'supports only bfloat16 and float16 source checkpoints.'.format(raw)
    )
