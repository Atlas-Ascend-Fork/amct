#!/usr/bin/env python3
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
"""Unit tests: the shift-value regimes honour the structured-prune alg.

``insert_retrain_pass`` reuses a prune-replaced CompModule (``comp_algs``
keeps ``COMP_ALG_PRUNE``) and only overwrites ``common_config`` with the
shift-value regime, so the ``FP16_FP16`` branch of
``CompModuleBase.forward`` must keep the prune part of ``wts_comp``
running (mask applied AND refreshed) while skipping only the INT8 fake
quant. The STE simulation must consume the pruned weight as well: the
STE output value IS the simulated forward, so pruned rows would
otherwise resurrect in the training value while the record / deploy
graph carries the pruned weight.
"""

import unittest

import pytest
from unittest import mock

import torch

from amct_pytorch.classic.graph_based.amct_pytorch.common.shift_value.const import (
    FP16_FP16,
    FP16_INT8,
    default_shift_value,
)
from amct_pytorch.classic.graph_based.amct_pytorch.common.shift_value.fake_quant import (
    linear_shift_value_fake_quant,
)
from amct_pytorch.classic.graph_based.amct_pytorch.custom_op.comp_module import (
    comp_module_base,
)
from amct_pytorch.classic.graph_based.amct_pytorch.custom_op.comp_module.comp_module_linear import (
    CompModuleLinear,
)

LAYER_NAME = 'prune_sv_layer'


def _prune_mask(weight):
    """Deterministic structured mask: zero every second output row."""
    mask = torch.ones_like(weight)
    mask[::2] = 0
    return mask


def _make_comp_module(regime):
    """CompModuleLinear whose comp_algs mirrors the compress+retrain flow."""
    linear = torch.nn.Linear(64, 32)
    torch.manual_seed(2026)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64) * 0.1)
        linear.bias.copy_(torch.randn(32) * 0.1)
    wts_config = {
        'channel_wise': False,
        'algo': 'arq_retrain',
        'num_bits': 8,
        'update_freq': 0,
        'prune_algo': 'l1_selective_prune',
        'n_out_of_m_type': 'M4N2',
        'prune_axis': 0,
        'layer_name': LAYER_NAME,
    }
    common_config = {
        'layers_name': [LAYER_NAME],
        'device': 'cpu',
        'batch_num': 1,
        'shift_value_regime': regime,
        'fixed_shift_value': default_shift_value(regime),
    }
    module = CompModuleLinear(linear, None, wts_config, common_config)
    # insert_retrain_pass appends COMP_ALG_QUANT onto the prune-replaced
    # module, both stay in comp_algs
    module.comp_algs = ['prune', 'quant']
    return module


def _patch_mask(mask):
    """Patch the record accessors of comp_module_base with ``mask``."""
    return (
        mock.patch.object(comp_module_base, 'add_mask_to_record'),
        mock.patch.object(comp_module_base, 'get_mask_from_record', return_value=mask),
    )


pytestmark = [pytest.mark.cpu, pytest.mark.slow]


class TestFp16Fp16Prune(unittest.TestCase):
    """FP16_FP16 keeps the prune alg, skipping only the INT8 fake quant."""

    def test_prune_runs_and_simulates_the_pruned_weight(self):
        module = _make_comp_module(FP16_FP16)
        linear = module.replaced_module
        mask = _prune_mask(linear.weight)
        inputs = torch.randn(3, 64)
        add_patch, get_patch = _patch_mask(mask)
        with add_patch, get_patch:
            output = module(inputs)

        # the prune part of wts_comp ran in the FP16_FP16 branch (the
        # regression: the plain `return inputs, module.weight` used to
        # bypass _wts_prune entirely, 0 calls)
        self.assertEqual(int(module.prune_cur_batch), 1)
        self.assertFalse(torch.isnan(module.wts_mask).any())

        # the STE forward value is the simulation on the PRUNED weight
        expected = linear_shift_value_fake_quant(
            inputs,
            linear.weight * mask,
            linear.bias,
            default_shift_value(FP16_FP16),
            FP16_FP16,
        )
        self.assertTrue(
            torch.allclose(output.detach(), expected, rtol=1e-5, atol=1e-6),
            'the simulated forward must consume the pruned weight',
        )

        # perturbing only masked (pruned) rows must not change the
        # forward value: the pruned rows may not resurrect through the
        # simulation operand
        with torch.no_grad():
            linear.weight[::2] += torch.randn_like(linear.weight[::2]) * 10.0
        add_patch, get_patch = _patch_mask(mask)
        with add_patch, get_patch:
            output_after = module(inputs)
        self.assertTrue(
            torch.equal(output_after.detach(), output.detach()),
            'masked weight rows must not leak into the simulated forward',
        )

    def test_prune_mask_gates_the_gradient(self):
        module = _make_comp_module(FP16_FP16)
        linear = module.replaced_module
        mask = _prune_mask(linear.weight)
        inputs = torch.randn(3, 64, requires_grad=True)
        add_patch, get_patch = _patch_mask(mask)
        with add_patch, get_patch:
            output = module(inputs)
        output.sum().backward()
        # STE routes the gradient through the proxy graph built from the
        # pruned weight: pruned rows get no gradient, kept rows do
        self.assertIsNotNone(linear.weight.grad)
        self.assertEqual(linear.weight.grad[::2].abs().max().item(), 0.0)
        self.assertGreater(linear.weight.grad[1::2].abs().max().item(), 0.0)
        self.assertIsNotNone(inputs.grad)


class TestFp16Int8Prune(unittest.TestCase):
    """FP16_INT8 (wts_comp path) flows the pruned weight into the STE sim."""

    def test_prune_runs_and_simulates_the_pruned_weight(self):
        module = _make_comp_module(FP16_INT8)
        linear = module.replaced_module
        mask = _prune_mask(linear.weight)
        inputs = torch.randn(3, 64)
        add_patch, get_patch = _patch_mask(mask)
        with add_patch, get_patch:
            output = module(inputs)
            self.assertEqual(int(module.prune_cur_batch), 1)
            # the very same compressed weight the proxy forward used
            # (arq is deterministic for identical operands)
            _, compressed = comp_module_base.CompModuleBase.forward(module, inputs)
        expected = linear_shift_value_fake_quant(
            inputs,
            compressed,
            linear.bias,
            default_shift_value(FP16_INT8),
            FP16_INT8,
            linear,
            module._shift_value_weight_quant_info(),
        )
        self.assertTrue(
            torch.allclose(output.detach(), expected, rtol=1e-5, atol=1e-6),
            'the int8 rebuild must quantize the pruned weight',
        )

        # perturbing only masked rows must not change the forward value
        with torch.no_grad():
            linear.weight[::2] += torch.randn_like(linear.weight[::2]) * 10.0
        add_patch, get_patch = _patch_mask(mask)
        with add_patch, get_patch:
            output_after = module(inputs)
        self.assertTrue(
            torch.allclose(output_after.detach(), output.detach()),
            'masked weight rows must not leak into the simulated forward',
        )


if __name__ == '__main__':
    unittest.main()
