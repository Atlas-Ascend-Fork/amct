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

import torch

from amct_pytorch.common.optimization import SOLVER_REGISTRY
from amct_pytorch.common.optimization.base_solver import BaseSolver


@SOLVER_REGISTRY.register(
    name="calibrate",
    description="Forward-only calibration solver for statistics-based algorithms",
)
class CalibrationSolver(BaseSolver):
    """Feed calibration data through a module; collect what it exports."""

    granularity = "calibrate"

    def solve(self, calibration_data, forward_kwargs=None):
        """Run every calibration batch through ``self.model``."""
        self.model = self.model.to(self.args.device)
        kwargs = forward_kwargs or {}
        if hasattr(self.model, 'absorb'):
            # absorb runs its own batch loop over the iterable.
            batches = list(calibration_data)
            self.model.absorb(batches)
            self.current_iter += len(batches)
            return None
        self.model.eval()
        with torch.no_grad():
            for batch in calibration_data:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                inputs = inputs.to(self.args.device)
                self.model(inputs, **kwargs)
                self.current_iter += 1
        # No batch is valid for a weight-only recipe; the caller validates.
        return None

    def finalize(self):
        """Return the parameters the module exported after calibration."""
        for name in ("export_deploy_params", "export_quant_params"):
            export_fn = getattr(self.model, name, None)
            if callable(export_fn):
                return export_fn()
        return super().finalize()
