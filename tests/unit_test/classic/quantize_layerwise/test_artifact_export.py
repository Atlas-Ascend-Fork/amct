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

from amct_pytorch.classic.quantize_layerwise.artifact_export import (
    build_calibration_module,
    ensure_classic_registrations,
    normalize_layer_quant_config,
    resolve_artifact_algorithm_name,
)
from amct_pytorch.classic.quantize_op.gptq_module import GPTQuant
from amct_pytorch.classic.quantize_op.linear_awq_module import LinearAWQuant
from amct_pytorch.classic.quantize_op.minmax_module import MinMaxQuant
from amct_pytorch.classic.quantize_op.smooth_quant_module import SmoothQuant

WEIGHT_INT4 = {'quant_type': 'int4', 'symmetric': True, 'strategy': 'channel'}
WEIGHT_INT8 = {'quant_type': 'int8', 'symmetric': True, 'strategy': 'channel'}
ACT_INT8_TOKEN = {
    'quant_type': 'int8',
    'symmetric': True,
    'strategy': 'token',
    'dynamic': True,
}
ACT_INT4_TOKEN = {
    'quant_type': 'int4',
    'symmetric': True,
    'strategy': 'token',
    'dynamic': True,
}


def _layer_config(weights_cfg, inputs_cfg=None):
    return {
        'weights_cfg': weights_cfg,
        'inputs_cfg': inputs_cfg,
        'kvcache_cfg': {'enable_quant': False},
    }


# ---- resolve_artifact_algorithm_name -------------------------------------


@pytest.mark.parametrize(
    'source,expected',
    [
        (None, 'minmax'),
        ('minmax', 'minmax'),
        ('awq', 'awq'),
        ('gptq', 'gptq'),
        ('smoothquant', 'smoothquant'),
    ],
)
def test_resolve_artifact_algorithm_name_maps_to_classic_equivalent(source, expected):
    assert resolve_artifact_algorithm_name(source) == expected


@pytest.mark.parametrize('source', ['auto_smooth', 'flatquant', 'learnable_had'])
def test_resolve_artifact_algorithm_name_rejects_out_of_scope_algorithms(source):
    with pytest.raises(ValueError, match='out of scope'):
        resolve_artifact_algorithm_name(source)


def test_a_stored_gradient_recipe_names_its_own_unit():
    """``lwc`` neither folds into ``minmax`` nor is rejected -- it stores itself."""
    assert resolve_artifact_algorithm_name('lwc') == 'lwc'


def test_let_folds_into_each_paired_linear():
    """``let`` stores its learned scale per Linear as a generic gradient unit."""
    assert resolve_artifact_algorithm_name('let') == 'let'


def test_lac_resolves_to_its_own_reload_class():
    """LAC persists its clip state; the deploy linear applies it with torch ops."""
    assert resolve_artifact_algorithm_name('lac') == 'lac'


def test_resolve_artifact_algorithm_name_rejects_unknown_name():
    with pytest.raises(ValueError, match='no classic artifact equivalent'):
        resolve_artifact_algorithm_name('no_such_algorithm')


def test_resolve_artifact_algorithm_name_rejects_non_str():
    with pytest.raises(TypeError, match='source_algorithm'):
        resolve_artifact_algorithm_name(123)


#: Settings each algorithm reads back from its artifact. Supplied together with
#: the algorithm name so the produced config is reloadable, as it must be.
_ALGORITHM_PARAMS = {
    'smoothquant': {'smooth_strength': 0.5},
    'let': {'smooth_strength': 0.5},
    'awq': {'grids_num': 20},
}


def _params_for(source_algorithm):
    return _ALGORITHM_PARAMS.get(source_algorithm)


# ---- normalize_layer_quant_config ---------------------------------------


def test_inputs_cfg_none_becomes_explicit_disabled():
    """A None inputs_cfg crashes the classic module on None.get()."""
    config = normalize_layer_quant_config(_layer_config(WEIGHT_INT4), batch_num=1)
    assert config['inputs_cfg'] == {'enable_quant': False}


def test_disabled_inputs_cfg_is_preserved():
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT4, {'enable_quant': False}), batch_num=1
    )
    assert config['inputs_cfg'] == {'enable_quant': False}


def test_dynamic_activation_config_is_preserved_verbatim():
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN),
        batch_num=128,
        source_algorithm='minmax',
        algorithm_params=_params_for('minmax'),
    )
    assert config['inputs_cfg'] == ACT_INT8_TOKEN
    assert config['batch_num'] == 128


def test_kvcache_cfg_is_pinned_to_disabled():
    layer_config = _layer_config(WEIGHT_INT4)
    layer_config['kvcache_cfg'] = {'enable_quant': True, 'quant_type': 'hifloat8'}
    config = normalize_layer_quant_config(layer_config, batch_num=1)
    assert config['kvcache_cfg'] == {'enable_quant': False}


def test_source_algorithm_is_recorded_in_quant_config_only():
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT4), batch_num=1, source_algorithm='gptq'
    )
    assert config['source_algorithm'] == 'gptq'
    assert config['algorithm'] == {'gptq': {}}


def test_source_algorithm_omitted_when_not_supplied():
    config = normalize_layer_quant_config(_layer_config(WEIGHT_INT4), batch_num=1)
    assert 'source_algorithm' not in config


# ---- algorithm settings survive into the artifact ------------------------
# The artifact is also the reload input: SmoothQuant.finalize() reads
# smooth_strength from it and search_scale() reads grids_num. Dropping them
# makes those algorithms fail on their own artifact.


def test_smoothquant_strength_is_written_into_the_artifact():
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN),
        batch_num=4,
        source_algorithm='smoothquant',
        algorithm_params={'smooth_strength': 0.5},
    )
    assert config['algorithm'] == {'smoothquant': {'smooth_strength': 0.5}}


def test_awq_grids_num_is_written_into_the_artifact():
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT4),
        batch_num=4,
        source_algorithm='awq',
        algorithm_params={'grids_num': 20},
    )
    assert config['algorithm'] == {'awq': {'grids_num': 20}}


def test_smoothquant_without_its_strength_is_rejected():
    """Silently writing {} produces an artifact that cannot calibrate again."""
    with pytest.raises(ValueError, match='smooth_strength'):
        normalize_layer_quant_config(
            _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN),
            batch_num=4,
            source_algorithm='smoothquant',
        )


def test_awq_without_its_grid_count_is_rejected():
    with pytest.raises(ValueError, match='grids_num'):
        normalize_layer_quant_config(
            _layer_config(WEIGHT_INT4), batch_num=4, source_algorithm='awq'
        )


def test_minmax_needs_no_settings():
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT4), batch_num=4, source_algorithm='minmax'
    )
    assert config['algorithm'] == {'minmax': {}}


def test_the_artifact_records_the_algorithm_that_produced_it():
    """``source_algorithm`` and ``algorithm`` name the same entry here."""
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN),
        batch_num=4,
        source_algorithm='smoothquant',
        algorithm_params={'smooth_strength': 0.7},
    )
    assert config['algorithm'] == {'smoothquant': {'smooth_strength': 0.7}}
    assert config['source_algorithm'] == 'smoothquant'


def test_algorithm_params_must_be_a_mapping():
    with pytest.raises(TypeError, match='algorithm_params must be a dict'):
        normalize_layer_quant_config(
            _layer_config(WEIGHT_INT4),
            batch_num=4,
            source_algorithm='minmax',
            algorithm_params=[('a', 1)],
        )


def test_smoothquant_artifact_can_be_rebuilt_and_finalized():
    """The real regression: a rebuilt module must not see None settings."""
    linear = nn.Linear(16, 8).to(torch.bfloat16)
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN),
        batch_num=2,
        source_algorithm='smoothquant',
        algorithm_params={'smooth_strength': 0.5},
    )
    module = build_calibration_module(linear, 'l0', config)
    for _ in range(2):
        module(torch.randn(1, 4, 16, dtype=torch.bfloat16))
    assert module.finalized
    assert module.smooth_strength == 0.5


def test_normalize_rejects_missing_weights_cfg():
    with pytest.raises(ValueError, match='no weight quantization settings'):
        normalize_layer_quant_config(_layer_config(None), batch_num=1)


@pytest.mark.parametrize('batch_num', [0, -1, 1.0, True, '1'])
def test_normalize_rejects_invalid_batch_num(batch_num):
    with pytest.raises(ValueError, match='batch_num'):
        normalize_layer_quant_config(_layer_config(WEIGHT_INT4), batch_num)


def test_normalize_rejects_non_dict_layer_config():
    with pytest.raises(TypeError, match='layer_config'):
        normalize_layer_quant_config(None, batch_num=1)


def test_normalize_rejects_non_dict_inputs_cfg():
    layer_config = _layer_config(WEIGHT_INT4)
    layer_config['inputs_cfg'] = ['enable_quant']
    with pytest.raises(TypeError, match='inputs_cfg'):
        normalize_layer_quant_config(layer_config, batch_num=1)


# ---- algorithm / quant-type combination checks ---------------------------


def test_w4a16_rejects_smoothquant():
    """SmoothQuant only registers an activation-quantizing deploy op."""
    with pytest.raises(ValueError, match='not supported for quantization type'):
        normalize_layer_quant_config(
            _layer_config(WEIGHT_INT4), batch_num=1, source_algorithm='smoothquant'
        )


def test_w4a16_accepts_plain_weight_minmax():
    config = normalize_layer_quant_config(_layer_config(WEIGHT_INT4), batch_num=1)
    assert config['algorithm'] == {'minmax': {}}


def test_w8a8_accepts_smoothquant():
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN),
        batch_num=1,
        source_algorithm='smoothquant',
        algorithm_params=_params_for('smoothquant'),
    )
    assert config['algorithm'] == {'smoothquant': {'smooth_strength': 0.5}}


# ---- the produced config must construct every classic module -------------


@pytest.mark.parametrize(
    'source,weights_cfg,inputs_cfg,module_cls',
    [
        (None, WEIGHT_INT4, None, MinMaxQuant),
        ('awq', WEIGHT_INT4, None, LinearAWQuant),
        ('gptq', WEIGHT_INT4, None, GPTQuant),
        ('smoothquant', WEIGHT_INT8, ACT_INT8_TOKEN, SmoothQuant),
    ],
)
def test_produced_config_constructs_classic_module(
    source, weights_cfg, inputs_cfg, module_cls
):
    """T3: the artifact config is exactly what convert() hands to the ctor."""
    linear = nn.Linear(8, 4)
    config = normalize_layer_quant_config(
        _layer_config(weights_cfg, inputs_cfg),
        batch_num=1,
        source_algorithm=source,
        algorithm_params=_params_for(source),
    )
    module = module_cls(linear, 'model.layers.0.mlp.down_proj', config)
    assert module.layer_name == 'model.layers.0.mlp.down_proj'
    assert module.wts_type == weights_cfg['quant_type']


def test_produced_config_has_quant_param_keys_for_minmax_reload():
    """Every key the reload path requires is producible from this config."""
    linear = nn.Linear(8, 4)
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN), batch_num=2
    )
    module = MinMaxQuant(linear, 'model.layers.0.mlp.down_proj', config)
    for _ in range(config['batch_num']):
        module(torch.randn(1, 3, 8))
    tensors, metadata = module.export_quant_params()
    assert 'scale_w' in tensors
    assert 'scale_d' in tensors

    reloaded = MinMaxQuant(linear, 'model.layers.0.mlp.down_proj', config)
    reloaded.load_quant_params(tensors, metadata)
    assert torch.equal(reloaded.scale_w, module.scale_w)


def test_produced_config_is_json_serializable():
    import json

    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT4), batch_num=1, source_algorithm='gptq'
    )
    json.dumps(config)
    assert config['algorithm'] == {'gptq': {}}


def test_artifact_config_round_trips_through_to_jsonable():
    from amct_pytorch.common.utils.serialization import to_jsonable

    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN),
        batch_num=4,
        source_algorithm='smoothquant',
        algorithm_params=_params_for('smoothquant'),
    )
    assert to_jsonable(config) == config


def test_normalize_does_not_mutate_input_layer_config():
    layer_config = _layer_config(WEIGHT_INT4)
    original = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in layer_config.items()
    }
    normalize_layer_quant_config(layer_config, batch_num=1)
    assert layer_config == original


def test_normalize_accepts_simple_namespace_free_input():
    """Guards against a caller passing an object instead of the parsed dict."""
    with pytest.raises(TypeError, match='layer_config'):
        normalize_layer_quant_config(
            SimpleNamespace(weights_cfg=WEIGHT_INT4), batch_num=1
        )


# ---- ensure_classic_registrations / build_calibration_module -------------


def test_ensure_classic_registrations_passes_with_current_registry():
    ensure_classic_registrations()


def test_ensure_classic_registrations_reports_unregistered_algorithm(monkeypatch):
    from amct_pytorch.classic.quantize_layerwise import artifact_export as module

    class _EmptyRegistry:
        algo = {}
        quant_to_deploy = {}

    monkeypatch.setattr(module, 'AlgorithmRegistry', _EmptyRegistry)
    with pytest.raises(RuntimeError, match='not registered in the classic registry'):
        ensure_classic_registrations()


def test_ensure_classic_registrations_reports_missing_deploy_module(monkeypatch):
    from amct_pytorch.classic.quantize_layerwise import artifact_export as module
    from amct_pytorch.classic.quantize_op.minmax_module import MinMaxQuant

    class _Registry:
        algo = {'minmax': {'Linear': MinMaxQuant}}
        quant_to_deploy = {MinMaxQuant: []}

    monkeypatch.setattr(module, 'AlgorithmRegistry', _Registry)
    with pytest.raises(RuntimeError, match='no deploy module registered'):
        ensure_classic_registrations()


@pytest.mark.parametrize(
    'source,weights_cfg,inputs_cfg,expected_cls',
    [
        # awq/gptq are weight-only algorithms in the repo's combination table.
        (None, WEIGHT_INT8, ACT_INT8_TOKEN, 'MinMaxQuant'),
        (None, WEIGHT_INT4, None, 'MinMaxQuant'),
        ('awq', WEIGHT_INT4, None, 'LinearAWQuant'),
        ('gptq', WEIGHT_INT4, None, 'GPTQuant'),
        ('smoothquant', WEIGHT_INT8, ACT_INT8_TOKEN, 'SmoothQuant'),
    ],
)
def test_build_calibration_module_matches_reload_class(
    source, weights_cfg, inputs_cfg, expected_cls
):
    """The solver and convert() must resolve the same class from one config."""
    linear = nn.Linear(8, 4)
    config = normalize_layer_quant_config(
        _layer_config(weights_cfg, inputs_cfg),
        batch_num=2,
        source_algorithm=source,
        algorithm_params=_params_for(source),
    )
    module = build_calibration_module(linear, 'model.layers.0.mlp.down_proj', config)
    assert type(module).__name__ == expected_cls


def test_build_calibration_module_rejects_multi_algorithm_config():
    config = normalize_layer_quant_config(_layer_config(WEIGHT_INT4), batch_num=1)
    config['algorithm'] = {'minmax': {}, 'awq': {}}
    with pytest.raises(ValueError, match='resolve to different classes'):
        build_calibration_module(nn.Linear(8, 4), 'l0', config)


def test_build_calibration_module_accepts_the_generic_gradient_class():
    config = normalize_layer_quant_config(_layer_config(WEIGHT_INT4), batch_num=1)
    config['algorithm'] = {'lwc': {}, 'lac': {}}
    config['inputs_cfg'] = {
        'enable_quant': True,
        'quant_type': 'int8',
        'symmetric': True,
        'strategy': 'tensor',
        'dynamic': None,
    }
    module = build_calibration_module(nn.Linear(8, 4), 'l0', config)
    assert type(module).__name__ == 'GenericLinearQuant'


def test_build_calibration_module_rejects_unknown_algorithm():
    config = normalize_layer_quant_config(_layer_config(WEIGHT_INT4), batch_num=1)
    config['algorithm'] = {'no_such_algorithm': {}}
    with pytest.raises(ValueError, match='not registered in the classic registry'):
        build_calibration_module(nn.Linear(8, 4), 'l0', config)


def test_built_minmax_module_produces_activation_params_by_itself():
    """The classic module owns the math; the pipeline must not duplicate it."""
    linear = nn.Linear(8, 4)
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN), batch_num=2
    )
    module = build_calibration_module(linear, 'model.layers.0.mlp.down_proj', config)
    for _ in range(2):
        module(torch.randn(1, 3, 8))
    tensors, _ = module.export_quant_params()
    assert 'scale_w' in tensors
    assert 'scale_d' in tensors


def test_built_minmax_module_skips_activation_params_without_calibration():
    """One batch short of batch_num leaves scale_d None -- the pipeline checks it."""
    linear = nn.Linear(8, 4)
    config = normalize_layer_quant_config(
        _layer_config(WEIGHT_INT8, ACT_INT8_TOKEN), batch_num=2
    )
    module = build_calibration_module(linear, 'model.layers.0.mlp.down_proj', config)
    module(torch.randn(1, 3, 8))
    tensors, _ = module.export_quant_params()
    assert 'scale_d' not in tensors


def test_multi_algorithm_recipe_checks_every_algorithm_against_the_table():
    """A composite recipe cannot bypass the dtype/algorithm combination gate."""
    with pytest.raises(ValueError, match='not supported for quantization type'):
        normalize_layer_quant_config(
            _layer_config(WEIGHT_INT8),
            batch_num=1,
            source_algorithm=['lwc', 'smoothquant'],
            algorithm_params={'lwc': {}, 'smoothquant': {'smooth_strength': 0.5}},
        )
