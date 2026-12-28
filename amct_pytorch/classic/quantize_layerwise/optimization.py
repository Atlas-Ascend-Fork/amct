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

"""Layerwise training extensions over the public blockwise solver."""

import torch

from amct_pytorch.common.optimization.blockwise_solver import BlockwiseSolver
from amct_pytorch.common.optimization.factory import (
    build_lr_scheduler,
    build_optimizer,
)

__all__ = ['LayerwiseBlockwiseSolver', 'build_layerwise_lr_scheduler']


def build_layerwise_lr_scheduler(args, optimizer):
    """Build the public scheduler, honouring a positive layerwise ``min_lr``."""
    scheduler = build_lr_scheduler(args, optimizer)
    min_lr = getattr(args, 'min_lr', None)
    if (
        isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        and isinstance(min_lr, (int, float))
        and not isinstance(min_lr, bool)
        and min_lr > 0
    ):
        scheduler.eta_min = float(min_lr)
    return scheduler


class LayerwiseBlockwiseSolver(BlockwiseSolver):
    """Blockwise solver whose cosine floor honours the layerwise ``min_lr``."""

    def solve(self, data_loader, forward_kwargs=None):
        if self.optimizer is None:
            self.model = self.model.to(self.args.device)
            param_groups = self._collect_trainable_param_groups(self.model)
            if not param_groups:
                return self.model
            self.optimizer = build_optimizer(self.args, param_groups)
            self.lr_scheduler = build_layerwise_lr_scheduler(self.args, self.optimizer)
        return super().solve(data_loader, forward_kwargs=forward_kwargs)
