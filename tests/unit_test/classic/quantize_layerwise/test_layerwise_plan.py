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
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from amct_pytorch.classic.quantize_layerwise.algorithms import register_algorithms
from amct_pytorch.classic.quantize_layerwise.artifact_export import (
    normalize_layer_quant_config,
)
from amct_pytorch.classic.quantize_layerwise.config import (
    LayerwiseConfig,
    LayerwiseConfigError,
)
from amct_pytorch.classic.quantize_layerwise.blocks import split_calibration_batches
from amct_pytorch.classic.quantize_layerwise.pipeline import (
    artifact_source,
    layerwise_target_args,
    plan_layer_units,
    quant_target_scope,
    module_has_trainable_params,
    solve_linear,
    targets_for_units,
)
from amct_pytorch.classic.quantize_op.minmax_module import MinMaxQuant
from amct_pytorch.common.models.llm.common.quant_apply import QuantGatedMLP
from amct_pytorch.quantization.bit_policy import BitPolicy
from amct_pytorch.quantization.dtypes import register_dtype

register_dtype()
register_algorithms()


@pytest.fixture(autouse=True)
def _layerwise_algo_registry():
    from amct_pytorch.classic.quantize_layerwise.algorithms.bridge import (
        layerwise_algorithm_registry,
    )

    with layerwise_algorithm_registry():
        yield


HIDDEN = 8
INTERMEDIATE = 16


class _Adapter:
    """Minimal adapter exposing only what planning consumes."""

    def module_prefix(self, layer_idx):
        return f'model.layers.{layer_idx}.'

    def quant_module_path(self, relative_name, layer_idx):
        return f'model.layers.{layer_idx}.{relative_name}'


class _PlainMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size = HIDDEN
        self.intermediate_size = INTERMEDIATE
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)
        self.act_fn = nn.SiLU()


def _quant_args(algos=None):
    return SimpleNamespace(
        quant_dtype='int',
        w_bits=8,
        a_bits=8,
        bit_policy=BitPolicy({'w_bits': 8, 'a_bits': 8}),
        quant_target=['mlp'],
        algos=list(algos or []),
        k_size=8,
        block_size_col=128,
    )


class _Block(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp


def _quant_block():
    return _Block(QuantGatedMLP(_quant_args(), _PlainMLP()))


def _LINEARS(layer_idx):
    """The selection ``get_supported_layers`` reports for a dense FFN."""
    prefix = 'model.layers.{}.mlp.'.format(layer_idx)
    return [prefix + name for name in ('down_proj', 'gate_proj', 'up_proj')]


# ---- artifact_source -----------------------------------------------------
# The classic registry keys a reload class by (algorithm, source type). A unit's
# source type is therefore looked up from the module the plan found, never
# assumed to be ``Linear``: a block-level algorithm's unit is the container it
# replaces, and writing it per Linear would drop everything it trained outside
# the projections.


def test_a_quant_linear_resolves_through_the_float_layer_it_wraps():
    module = _quant_block().mlp.down_proj
    source_type, source_module = artifact_source(['minmax'], module, 'l0')
    assert source_type == 'Linear'
    assert source_module is module.linear


def test_a_non_linear_module_has_no_artifact_contract():
    """A per-Linear recipe must not write an arbitrary module as a Linear."""
    with pytest.raises(LayerwiseConfigError, match='has no artifact contract'):
        artifact_source(['minmax'], nn.Identity(), 'model.layers.0.mlp')


# ---- plan_layer_units ----------------------------------------------------
# The plan maps ``get_supported_layers()``' own selection onto the modules of
# the rebuilt block. Granularity is the algorithm's, so nothing here inspects
# what the selected module is.


def test_plan_maps_the_configured_selection_onto_the_block():
    """``PtqUnit.name`` drops ``mlp.`` -- the artifact path must not."""
    planned = plan_layer_units(_Adapter(), _quant_block(), 3, _LINEARS(3), ['minmax'])
    assert [item.layer_name for item in planned] == [
        'model.layers.3.mlp.down_proj',
        'model.layers.3.mlp.gate_proj',
        'model.layers.3.mlp.up_proj',
    ]
    assert {item.relative_name for item in planned} == {
        'mlp.down_proj',
        'mlp.gate_proj',
        'mlp.up_proj',
    }


def test_plan_carries_the_quant_module_and_the_float_module_it_wraps():
    planned = plan_layer_units(_Adapter(), _quant_block(), 0, _LINEARS(0), ['minmax'])
    down = next(i for i in planned if i.layer_name.endswith('down_proj'))
    assert type(down.module).__name__ == 'QuantLinear'
    assert down.module.linear.out_features == HIDDEN
    assert down.source_type == 'Linear'
    assert down.source_module is down.module.linear


def test_plan_layer_index_is_recorded():
    planned = plan_layer_units(_Adapter(), _quant_block(), 11, _LINEARS(11), ['minmax'])
    assert {item.layer_idx for item in planned} == {11}


def test_plan_skips_units_the_adapter_filters_out():
    class _FilteringAdapter(_Adapter):
        def layerwise_unit_filter(self, layer_idx, relative_name):
            return relative_name != 'mlp.gate_proj'

    planned = plan_layer_units(
        _FilteringAdapter(), _quant_block(), 0, _LINEARS(0), ['minmax']
    )
    assert [item.relative_name for item in planned] == [
        'mlp.down_proj',
        'mlp.up_proj',
    ]


def test_plan_resolves_the_block_path_the_adapter_maps_to():
    class _RenamingBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = QuantGatedMLP(_quant_args(), _PlainMLP()).gate_proj

    class _RenamingAdapter(_Adapter):
        def layerwise_block_path(self, relative_name, layer_idx):
            if relative_name == 'mlp.w1':
                return 'mlp.gate_proj'
            return relative_name

    block = _RenamingBlock()
    planned = plan_layer_units(
        _RenamingAdapter(),
        block,
        0,
        ['model.layers.0.mlp.w1'],
        ['minmax'],
    )
    assert [item.layer_name for item in planned] == ['model.layers.0.mlp.w1']
    assert planned[0].relative_name == 'mlp.w1'
    assert planned[0].block_relative_name == 'mlp.gate_proj'
    assert planned[0].module is block.mlp.gate_proj


def test_plan_refuses_a_selection_the_block_does_not_hold():
    """The config and the rebuilt block must agree about the layer structure."""
    with pytest.raises(RuntimeError, match='no such module'):
        plan_layer_units(
            _Adapter(),
            _Block(nn.Identity()),
            0,
            ['model.layers.0.mlp.down_proj'],
            ['minmax'],
        )


# ---- skip_layers ---------------------------------------------------------


def test_plan_marks_nothing_skipped_without_skip_layers():
    planned = plan_layer_units(_Adapter(), _quant_block(), 1, _LINEARS(1), ['minmax'])
    assert not any(item.skip for item in planned)


def test_skip_layers_matches_single_projection():
    """A user skipping one down_proj must not lose the whole FFN."""
    planned = plan_layer_units(
        _Adapter(),
        _quant_block(),
        0,
        _LINEARS(0),
        ['minmax'],
        skip_layers={'model.layers.0.mlp.down_proj'},
    )
    by_name = {item.layer_name: item.skip for item in planned}
    assert by_name['model.layers.0.mlp.down_proj'] is True
    assert by_name['model.layers.0.mlp.gate_proj'] is False
    assert by_name['model.layers.0.mlp.up_proj'] is False


def test_skip_layers_uses_substring_matching_like_full_pipeline():
    planned = plan_layer_units(
        _Adapter(),
        _quant_block(),
        2,
        _LINEARS(2),
        ['minmax'],
        skip_layers={'model.layers.2'},
    )
    assert all(item.skip for item in planned)


def test_skip_layers_does_not_match_other_layers():
    planned = plan_layer_units(
        _Adapter(),
        _quant_block(),
        2,
        _LINEARS(2),
        ['minmax'],
        skip_layers={'model.layers.7'},
    )
    assert not any(item.skip for item in planned)


def test_skip_layers_matches_projection_suffix_across_layers():
    planned = plan_layer_units(
        _Adapter(),
        _quant_block(),
        5,
        _LINEARS(5),
        ['minmax'],
        skip_layers={'down_proj'},
    )
    by_name = {item.layer_name: item.skip for item in planned}
    assert by_name['model.layers.5.mlp.down_proj'] is True
    assert by_name['model.layers.5.mlp.gate_proj'] is False


def test_a_planned_unit_is_hashable_and_frozen():
    planned = plan_layer_units(_Adapter(), _quant_block(), 0, _LINEARS(0), ['minmax'])[
        0
    ]
    assert hash(planned) is not None
    with pytest.raises(Exception):
        planned.layer_name = 'other'


# ---- unsupported recipes are refused at config parse ----------------------


def _recipe_config(algorithm):
    return {
        'quant_cfg': {
            'weights': {'type': 'int8', 'strategy': 'channel', 'symmetric': True},
            'inputs': {
                'type': 'int8',
                'strategy': 'token',
                'symmetric': True,
                'dynamic': True,
            },
        },
        'algorithm': algorithm,
        'device': 'cpu',
        'batch_num': 2,
        'batch_size': 1,
        'num_calibration_samples': 2,
        'max_seq_length': 16,
    }


@pytest.mark.parametrize('algorithm', [{'auto_smooth': {}}, {'flatquant': {}}])
def test_unsupported_algorithms_are_refused(algorithm):
    with pytest.raises(LayerwiseConfigError, match='cannot be stored'):
        LayerwiseConfig.parse(_recipe_config(algorithm))


# ---- targets_for_units ---------------------------------------------------
# The CLI target set is derived from the units the config actually selects,
# never guessed from the config: a packed-expert model selects no expert unit,
# so it must not be built with 'moe'.


@pytest.mark.parametrize(
    'units,expected',
    [
        (['model.layers.0.mlp.down_proj'], ['mlp']),
        (['model.layers.0.self_attn.q_proj'], ['attn-linear']),
        (['model.layers.0.mlp.experts.3.gate_proj'], ['moe']),
        (['model.layers.0.mlp.shared_experts.up_proj'], ['moe']),
        (
            [
                'model.layers.0.self_attn.q_proj',
                'model.layers.0.mlp.down_proj',
            ],
            ['attn-linear', 'mlp'],
        ),
        (
            [
                'model.layers.0.mlp.down_proj',
                'model.layers.0.self_attn.q_proj',
            ],
            ['attn-linear', 'mlp'],
        ),
        ([], []),
    ],
)
def test_targets_for_units(units, expected):
    assert targets_for_units(units) == expected


def test_targets_for_units_ignores_the_checkpoint_prefix():
    """Only the unit segment decides the target, not which layer it is on."""
    assert targets_for_units(['model.layers.7.self_attn.k_proj']) == ['attn-linear']


# ---- quant_target_scope (C3) ---------------------------------------------
# build_quant_block reads adapter.quant_target; QuantizedMatmul reads
# quant_args.quant_target off the namespace.  Both must move together.


def test_quant_target_scope_pins_both_copies():
    adapter = SimpleNamespace(
        args=SimpleNamespace(quant_target=['mlp'], device='cpu'),
        quant_target=['mlp'],
    )
    with quant_target_scope(adapter, 'moe') as args:
        assert adapter.quant_target == ['moe']
        assert args.quant_target == ['moe']


def test_quant_target_scope_restores_after_success():
    adapter = SimpleNamespace(
        args=SimpleNamespace(quant_target=['mlp']),
        quant_target=['mlp'],
    )
    with quant_target_scope(adapter, 'moe'):
        pass
    assert adapter.quant_target == ['mlp']
    assert adapter.args.quant_target == ['mlp']


def test_quant_target_scope_restores_after_exception():
    adapter = SimpleNamespace(
        args=SimpleNamespace(quant_target=['mlp']),
        quant_target=['mlp'],
    )
    with pytest.raises(RuntimeError):
        with quant_target_scope(adapter, 'moe'):
            raise RuntimeError('layer failed')
    assert adapter.quant_target == ['mlp']
    assert adapter.args.quant_target == ['mlp']


def test_quant_target_scope_replaces_namespace_once():
    adapter = SimpleNamespace(
        args=SimpleNamespace(quant_target=['mlp']),
        quant_target=['mlp'],
    )
    with quant_target_scope(adapter, 'mlp') as first:
        pass
    with quant_target_scope(adapter, 'moe') as second:
        pass
    assert first is second is adapter.args


def test_quant_target_scope_rejects_stale_instance_dict_value():
    """A namespace that still carries quant_target in __dict__ must be rebuilt."""
    adapter = SimpleNamespace(
        args=SimpleNamespace(quant_target=['mlp']),
        quant_target=['mlp'],
    )
    with quant_target_scope(adapter, 'moe') as args:
        assert 'quant_target' not in vars(args)


def test_quant_target_scope_keeps_other_args_attributes():
    adapter = SimpleNamespace(
        args=SimpleNamespace(quant_target=['mlp'], device='npu:0', cali_bsz=4),
        quant_target=['mlp'],
    )
    with quant_target_scope(adapter, 'moe') as args:
        assert args.device == 'npu:0'
        assert args.cali_bsz == 4


def test_quant_target_scope_propagates_direct_namespace_assignment():
    """QuantizedMatmul holds a reference to args, not to the adapter."""
    adapter = SimpleNamespace(
        args=SimpleNamespace(quant_target=['mlp']),
        quant_target=['mlp'],
    )
    args = layerwise_target_args(adapter)
    captured = args  # what a QuantizedMatmul would keep
    with quant_target_scope(adapter, 'moe'):
        assert captured.quant_target == ['moe']


# ---- solve_linear --------------------------------------------------------
# The classic module waits for exactly batch_num passes before it computes
# scale_d, so these drive it with the same split the pipeline uses.


def _blocks(samples, cali_bsz, batch_num, tokens=6):
    activation = torch.randn(samples, tokens, HIDDEN)
    return split_calibration_batches(activation, cali_bsz, batch_num)


def _minmax_config(batch_num, activation=True):
    inputs_cfg = (
        {'quant_type': 'int8', 'symmetric': True, 'strategy': 'token', 'dynamic': True}
        if activation
        else {'enable_quant': False}
    )
    return normalize_layer_quant_config(
        {
            'weights_cfg': {
                'quant_type': 'int8',
                'symmetric': True,
                'strategy': 'channel',
            },
            'inputs_cfg': inputs_cfg,
            'kvcache_cfg': {'enable_quant': False},
        },
        batch_num=batch_num,
    )


def _solve(name, linear, config, blocks, **kwargs):
    return solve_linear(
        linear, name, config, blocks, args=_adapter_args(config), **kwargs
    )


def _adapter_args(config):
    from amct_pytorch.quantization.bit_policy import BitPolicy

    weights = config['weights_cfg']
    return SimpleNamespace(
        quant_dtype='int' if weights['quant_type'] in ('int4', 'int8') else 'fp',
        w_bits=4 if weights['quant_type'] == 'int4' else 8,
        block_size_col=128,
        scale_dtype='fp32',
        w_size=(4, HIDDEN),
        group_size=weights.get('group_size'),
        bit_policy=BitPolicy({'w_bits': 8, 'a_bits': 8}),
        algos=[],
    )


def test_solve_linear_returns_reloadable_params():
    linear = nn.Linear(HIDDEN, 4)
    config = _minmax_config(batch_num=2)
    blocks = _blocks(samples=2, cali_bsz=1, batch_num=2)
    _, tensors, non_tensor = _solve(
        'model.layers.0.mlp.down_proj', linear, config, blocks
    )
    assert 'scale_w' in tensors
    assert 'scale_d' in tensors

    reloaded = MinMaxQuant(linear, 'model.layers.0.mlp.down_proj', config)
    reloaded.load_quant_params(tensors, non_tensor)
    assert torch.equal(reloaded.scale_w, tensors['scale_w'])


def test_solve_linear_weight_only_produces_no_activation_params():
    linear = nn.Linear(HIDDEN, 4)
    config = _minmax_config(batch_num=1, activation=False)
    _, tensors, _ = _solve(
        'l0', linear, config, _blocks(samples=1, cali_bsz=1, batch_num=1)
    )
    assert 'scale_w' in tensors
    assert 'scale_d' not in tensors


def test_solve_linear_detects_a_short_calibration():
    """One pass short leaves scale_d unset -- that must fail, not ship."""
    linear = nn.Linear(HIDDEN, 4)
    config = _minmax_config(batch_num=4)
    with pytest.raises(RuntimeError, match='under-calibrated'):
        _solve('l0', linear, config, [torch.randn(1, 1, HIDDEN)] * 2)


def test_solve_linear_requires_offset_when_asymmetric():
    linear = nn.Linear(HIDDEN, 4)
    config = normalize_layer_quant_config(
        {
            'weights_cfg': {
                'quant_type': 'int8',
                'symmetric': False,
                'strategy': 'channel',
            },
            'inputs_cfg': {'enable_quant': False},
            'kvcache_cfg': {'enable_quant': False},
        },
        batch_num=1,
    )
    _, tensors, _ = _solve(
        'l0', linear, config, _blocks(samples=1, cali_bsz=1, batch_num=1)
    )
    assert 'offset_w' in tensors


def test_solve_linear_routes_through_the_registered_calibration_solver():
    """A calibration algorithm has no trainable params, so CalibrationSolver runs."""
    linear = nn.Linear(HIDDEN, 4)
    config = _minmax_config(batch_num=2)
    blocks = _blocks(samples=2, cali_bsz=1, batch_num=2)
    _, tensors, _ = _solve('l0', linear, config, blocks)
    assert 'scale_d' in tensors


def test_a_module_without_trainable_params_is_calibration():
    """Mainline rule: no trainable params means forward-only calibration."""
    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        WeightAlgoContext,
    )
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        LAYERWISE_ALGO_REGISTRY as ALGO_REGISTRY,
    )

    linear = nn.Linear(HIDDEN, 4)
    config = _minmax_config(batch_num=1)
    algorithm = ALGO_REGISTRY.get_item('minmax').target(
        _adapter_args(config),
        context=WeightAlgoContext(ori_module=linear, layer_name='l0'),
    )
    assert module_has_trainable_params(algorithm) is False


def test_a_module_with_trainable_params_routes_to_the_gradient_solver():
    """Mainline rule: trainable params mean the gradient solver owns the unit."""
    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        QuantAlgorithmBase,
    )

    class _Trainable(QuantAlgorithmBase):
        def __init__(self):
            super().__init__()
            self.clip = nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x

    assert module_has_trainable_params(_Trainable()) is True


def test_a_trainable_algorithm_is_refused_by_the_per_linear_calibration_solver():
    """Gradient recipes are trained on the block; a per-Linear solve must refuse."""
    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        QuantAlgorithmBase,
    )
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        LAYERWISE_ALGO_REGISTRY as ALGO_REGISTRY,
    )

    class _TrainableAlgo(QuantAlgorithmBase):
        def __init__(self, args, w_bits=None, context=None):
            super().__init__()
            self.args = args
            self.clip = nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x

    ALGO_REGISTRY.register(name='trainable_probe_algo', targets=('weight',))(
        _TrainableAlgo
    )
    try:
        linear = nn.Linear(HIDDEN, 4)
        config = {
            'batch_num': 1,
            'weights_cfg': {
                'quant_type': 'int8',
                'symmetric': True,
                'strategy': 'channel',
            },
            'inputs_cfg': {'enable_quant': False},
            'kvcache_cfg': {'enable_quant': False},
            'algorithm': {'trainable_probe_algo': {}},
        }
        with pytest.raises(ValueError, match='trainable parameters'):
            solve_linear(
                linear,
                'l0',
                config,
                [],
                args=_adapter_args(config),
            )
    finally:
        ALGO_REGISTRY._items.pop('trainable_probe_algo', None)


def test_an_algorithm_the_pipeline_cannot_drive_is_named_as_such():
    """A classic-only algorithm parses and then dies in ALGO_REGISTRY."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'hifloat8', 'strategy': 'channel', 'symmetric': True},
        },
        'algorithm': {'mxquant': {}},
        'device': 'cpu',
        'batch_num': 1,
        'batch_size': 1,
        'num_calibration_samples': 1,
        'max_seq_length': 8,
    }
    with pytest.raises(LayerwiseConfigError, match='not available to layerwise'):
        LayerwiseConfig.parse(config)


# ---- plan_units empty-layer coverage --------------------------------------


def _empty_layer_adapter(with_units_in_layer_1):
    import torch.nn as nn

    model = nn.Module()
    layers = nn.ModuleList()
    layer0 = nn.Module()
    layer0.mlp = nn.Module()
    layer0.mlp.down_proj = nn.Linear(HIDDEN, 4, bias=False, dtype=torch.bfloat16)
    layers.append(layer0)
    layer1 = nn.Module()
    layer1.mlp = nn.Module()
    if with_units_in_layer_1:
        layer1.mlp.down_proj = nn.Linear(HIDDEN, 4, bias=False, dtype=torch.bfloat16)
    layers.append(layer1)
    model.layers = layers

    class _Adapter:
        num_layers = 2

        def __init__(self):
            self.model = model

        def module_prefix(self, layer_idx):
            return 'layers.{}.'.format(layer_idx)

    return _Adapter()


def _empty_layer_config(skip_layers):
    return LayerwiseConfig.parse(
        {
            'quant_cfg': {
                'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            },
            'algorithm': {'minmax'},
            'skip_layers': set(skip_layers),
            'device': 'cpu',
        }
    )


def test_plan_units_rejects_an_empty_layer_skip_layers_does_not_cover():
    """A non-empty skip_layers must not hide an unsupported model."""
    from amct_pytorch.classic.quantize_layerwise.pipeline import plan_units

    adapter = _empty_layer_adapter(with_units_in_layer_1=False)
    with pytest.raises(ValueError, match='skip_layers does not cover'):
        plan_units(adapter, _empty_layer_config({'lm_head'}))


def test_plan_units_accepts_an_empty_layer_skip_layers_covers():
    from amct_pytorch.classic.quantize_layerwise.pipeline import plan_units

    adapter = _empty_layer_adapter(with_units_in_layer_1=True)
    per_layer, _ = plan_units(adapter, _empty_layer_config({'layers.1.'}))
    assert per_layer[0] == ['layers.0.mlp.down_proj']
    assert per_layer[1] == []


def test_unplanned_algorithms_do_not_observe_calibration_inputs():
    from amct_pytorch.classic.quantize_layerwise.pipeline import (
        _freeze_unplanned_algorithms,
    )
    from amct_pytorch.common.models.llm.common.quant_apply import set_model_to_observe
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    args = _quant_args(algos=['gptq'])
    planned = QuantLinear(
        args,
        nn.Linear(HIDDEN, 4, bias=False),
        w_bits=8,
        a_bits=8,
        name='planned',
    )
    unplanned = QuantLinear(
        args,
        nn.Linear(HIDDEN, 1, bias=False),
        w_bits=8,
        a_bits=8,
        name='unplanned',
    )
    block = nn.Module()
    block.planned = planned
    block.unplanned = unplanned
    _freeze_unplanned_algorithms(block, [SimpleNamespace(module=planned, skip=False)])
    set_model_to_observe(block, True)
    try:
        planned(torch.randn(1, 2, HIDDEN))
        unplanned(torch.randn(1, 2, HIDDEN))
    finally:
        set_model_to_observe(block, False)

    assert planned.weight_quantizer.algorithms['gptq'].nsamples.item() > 0
    assert unplanned.weight_quantizer.algorithms['gptq'].nsamples.item() == 0
    assert unplanned.weight_quantizer.algorithms['gptq']._observe_frozen is True


def test_unplanned_gradient_trainable_params_are_frozen():
    from amct_pytorch.classic.quantize_layerwise.pipeline import (
        _freeze_unplanned_algorithms,
    )
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    args = _quant_args(algos=['lwc'])
    args.layerwise = True
    planned = QuantLinear(
        args,
        nn.Linear(HIDDEN, 4, bias=False),
        w_bits=8,
        a_bits=8,
        name='planned',
    )
    unplanned = QuantLinear(
        args,
        nn.Linear(HIDDEN, 1, bias=False),
        w_bits=8,
        a_bits=8,
        name='unplanned',
    )
    block = nn.Module()
    block.planned = planned
    block.unplanned = unplanned

    _freeze_unplanned_algorithms(block, [SimpleNamespace(module=planned, skip=False)])

    assert planned.weight_quantizer.trainable_params()
    assert unplanned.weight_quantizer.trainable_params() == []


def test_train_layer_excludes_unplanned_gradient_modules(monkeypatch):
    from amct_pytorch.classic.quantize_layerwise import blocks, pipeline
    from amct_pytorch.common.optimization import SOLVER_REGISTRY
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    args = _quant_args(algos=['lwc'])
    args.layerwise = True
    args.device = 'cpu'
    planned = QuantLinear(
        args,
        nn.Linear(HIDDEN, 4, bias=False),
        w_bits=8,
        a_bits=8,
        name='planned',
    )
    unplanned = QuantLinear(
        args,
        nn.Linear(HIDDEN, 4, bias=False),
        w_bits=8,
        a_bits=8,
        name='unplanned',
    )
    container = nn.Module()
    container.planned = planned
    container.unplanned = unplanned
    block = nn.Module()
    block.container = container

    class _Adapter:
        def __init__(self):
            self.args = args
            self.quant_target = []
            self.num_layers = 1

        def iter_ptq_units(self, layer_idx, block):
            return iter(())

        def get_block_forward_kwargs(self):
            return {}

    class _UnplannedOnlySolver:
        def __init__(self, args, layer_idx, unit, max_iters=1):
            self.unit = unit

        def solve(self, batches, forward_kwargs=None):
            algorithm = unplanned.weight_quantizer.algorithms['lwc']
            with torch.no_grad():
                algorithm.clip_factor_min.add_(1.0)

    unit_input = torch.randn(1, 1, HIDDEN)
    unit_target = torch.randn(1, 1, 4)
    monkeypatch.setattr(
        blocks,
        'capture_layer_unit_io_with_linear_inputs',
        lambda adapter, block, layer_idx, inputs, units, linear_paths=None: (
            {'container': (unit_input, unit_target)},
            None,
            {'layer.container.planned': unit_input},
        ),
    )
    monkeypatch.setattr(
        SOLVER_REGISTRY, 'get', lambda solver_kind: _UnplannedOnlySolver
    )
    item = SimpleNamespace(
        relative_name='container.planned',
        layer_name='layer.container.planned',
        module=planned,
        source_type='Linear',
        source_module=planned.linear,
        skip=False,
    )
    config = SimpleNamespace(
        algorithm_names=('lwc',),
        batch_size=1,
        batch_num=1,
        training={'epochs': 1},
        solver_kind='block',
    )

    with pytest.raises(RuntimeError, match='left every trainable parameter unchanged'):
        pipeline._train_layer(_Adapter(), block, 0, [item], unit_input, config)

    assert planned.weight_quantizer.trainable_params()
    assert unplanned.weight_quantizer.trainable_params() == []
    assert unplanned.weight_quantizer.algorithms['lwc']._observe_frozen is True


def test_train_layer_excludes_unplanned_lac_activation_params(monkeypatch):
    from amct_pytorch.classic.quantize_layerwise import blocks, pipeline
    from amct_pytorch.common.optimization import SOLVER_REGISTRY
    from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    args = _quant_args(algos=['lac'])
    args.layerwise = True
    args.device = 'cpu'
    planned_afq = ActivationQuantizer(args, 8)
    planned = QuantLinear(
        args,
        nn.Linear(HIDDEN, 4, bias=False),
        w_bits=8,
        a_bits=8,
        name='planned',
        activation=planned_afq,
    )
    unplanned_afq = ActivationQuantizer(args, 8)
    unplanned = nn.Module()
    unplanned.hidden_quant = unplanned_afq
    container = nn.Module()
    container.planned = planned
    container.planned_afq = planned_afq
    container.unplanned = unplanned
    block = nn.Module()
    block.container = container

    class _Adapter:
        def __init__(self):
            self.args = args
            self.quant_target = []
            self.num_layers = 1

        def iter_ptq_units(self, layer_idx, block):
            return iter(())

        def get_block_forward_kwargs(self):
            return {}

    class _UnplannedOnlySolver:
        def __init__(self, args, layer_idx, unit, max_iters=1):
            self.unit = unit

        def solve(self, batches, forward_kwargs=None):
            algorithm = unplanned_afq.algorithms['lac']
            with torch.no_grad():
                algorithm.clip_factor_min.add_(1.0)

    unit_input = torch.randn(1, 1, HIDDEN)
    unit_target = torch.randn(1, 1, 4)
    monkeypatch.setattr(
        blocks,
        'capture_layer_unit_io_with_linear_inputs',
        lambda adapter, block, layer_idx, inputs, units, linear_paths=None: (
            {'container': (unit_input, unit_target)},
            None,
            {'layer.container.planned': unit_input},
        ),
    )
    monkeypatch.setattr(
        SOLVER_REGISTRY, 'get', lambda solver_kind: _UnplannedOnlySolver
    )
    item = SimpleNamespace(
        relative_name='container.planned',
        layer_name='layer.container.planned',
        module=planned,
        source_type='Linear',
        source_module=planned.linear,
        skip=False,
    )
    config = SimpleNamespace(
        algorithm_names=('lac',),
        batch_size=1,
        batch_num=1,
        training={'epochs': 1},
        solver_kind='block',
    )

    with pytest.raises(RuntimeError, match='left every trainable parameter unchanged'):
        pipeline._train_layer(_Adapter(), block, 0, [item], unit_input, config)

    assert planned_afq.trainable_params()
    assert unplanned_afq.trainable_params()


def test_layerwise_scheduler_honours_an_explicit_min_lr():
    from types import SimpleNamespace

    import torch
    from amct_pytorch.classic.quantize_layerwise.optimization import (
        build_layerwise_lr_scheduler,
    )

    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter])
    args = SimpleNamespace(
        lr_scheduler='cosine',
        base_lr=1e-3,
        nsamples=64,
        cali_bsz=8,
        epochs=4,
        min_lr=5e-5,
    )
    scheduler = build_layerwise_lr_scheduler(args, optimizer)
    assert scheduler.eta_min == pytest.approx(5e-5)
    args.min_lr = 0.0
    scheduler = build_layerwise_lr_scheduler(args, optimizer)
    assert scheduler.eta_min == pytest.approx(1e-6)


def test_layerwise_blockwise_solver_uses_the_explicit_min_lr():
    from types import SimpleNamespace

    import torch
    from amct_pytorch.classic.quantize_layerwise.optimization import (
        LayerwiseBlockwiseSolver,
    )

    class Unit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))

        def trainable_params(self):
            return [self.p]

        def forward(self, x):
            return x * self.p

    args = SimpleNamespace(
        device='cpu',
        optimizer='adamw',
        base_lr=1e-3,
        weight_decay=0.0,
        lr_scheduler='cosine',
        nsamples=2,
        cali_bsz=1,
        epochs=1,
        min_lr=5e-5,
        quant_target=[],
    )
    solver = LayerwiseBlockwiseSolver(args, 0, Unit(), max_iters=1)
    batches = [(torch.ones(1, 1), torch.zeros(1, 1))]
    solver.solve(batches)
    assert solver.lr_scheduler.eta_min == pytest.approx(5e-5)
