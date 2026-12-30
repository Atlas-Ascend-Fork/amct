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

import random

import numpy as np
import torch
from transformers import set_seed

__all__ = ['seed_everything']


def seed_everything(seed: int = 0, *, cpu_only: bool = False):
    '''Set random seeds for reproducibility.'''
    random.seed(seed)
    np.random.seed(seed)
    if cpu_only:
        torch.random.default_generator.manual_seed(seed)
        return
    torch.manual_seed(seed)
    # Skip the NPU RNG when torch_npu is not loaded.
    npu = getattr(torch, 'npu', None)
    if npu is not None:
        npu.manual_seed(seed)
        npu.manual_seed_all(seed)
    set_seed(seed)
