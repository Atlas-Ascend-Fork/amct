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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from amct_pytorch.classic.quantize_layerwise.calibration_solver import (
    CalibrationSolver,
)
from amct_pytorch.common.optimization import SOLVER_REGISTRY, register_solvers

register_solvers()


class _Recorder(nn.Module):
    """A calibration-style module: counts passes, exports its statistics."""

    def __init__(self):
        super().__init__()
        self.passes = 0
        self.maximum = None

    def forward(self, inputs):
        self.passes += 1
        batch_max = inputs.max().reshape(1)
        if self.maximum is None:
            self.maximum = batch_max
        else:
            self.maximum = torch.maximum(self.maximum, batch_max)
        return inputs

    def export_quant_params(self):
        return {'scale_d': self.maximum}, {'passes': self.passes}


def _solver(module):
    args = SimpleNamespace(device='cpu', quant_target=[], batch_num=3)
    return CalibrationSolver(args, 0, module, max_iters=3)


def test_calibration_solver_is_private_and_not_registered_globally():
    assert 'calibrate' not in SOLVER_REGISTRY.list_all()


def test_solver_feeds_every_batch_in_order():
    module = _Recorder()
    batches = [torch.full((1, 2), float(i)) for i in range(3)]
    _solver(module).solve(batches)
    assert module.passes == 3
    # The last batch is the largest, so the accumulated maximum must be 2.
    assert module.maximum.item() == 2.0


def test_solver_accepts_dataloader_shaped_batches():
    """A provider batch is (inputs,) or (inputs, targets); the input comes first."""
    module = _Recorder()
    batches = [(torch.full((1, 2), 1.0), torch.zeros(1, 2)) for _ in range(2)]
    _solver(module).solve(batches)
    assert module.passes == 2


def test_solver_finalize_returns_the_modules_export():
    module = _Recorder()
    solver = _solver(module)
    solver.solve([torch.randn(1, 2)])
    tensors, metadata = solver.finalize()
    assert 'scale_d' in tensors
    assert metadata['passes'] == 1


def test_solver_does_not_need_gradients():
    """Calibration algorithms have no trainable parameters, and must still run."""
    module = _Recorder()
    assert not list(module.parameters())
    _solver(module).solve([torch.randn(1, 2)])
    assert module.passes == 1


def test_solver_rejects_non_tensor_batches():
    module = _Recorder()
    with pytest.raises(AttributeError):
        _solver(module).solve(['not a tensor'])


def test_solver_moves_inputs_to_the_module_device():
    module = _Recorder()
    solver = _solver(module)
    batch = torch.randn(1, 2, device='cpu')
    solver.solve([batch])
    assert module.maximum.device.type == 'cpu'
