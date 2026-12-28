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
import json
import os

import pytest
import torch
from torch import nn

from amct_pytorch.classic.quantize_layerwise.config import (
    LayerwiseConfig,
    LayerwiseConfigError,
    resolve_calibration_shape,
    resolve_device,
    resolve_quant_result_dir,
)
from amct_pytorch.classic.quantize_layerwise.adapter import read_model_config
from amct_pytorch.classic.quant_result import (
    MANIFEST_NAME,
    compute_model_fingerprint,
    load_quant_manifest,
    reload_quant_params,
    validate_source_model,
)
from amct_pytorch.classic.quantize import _resolve_pipeline, quantize

WEIGHT_ONLY = {
    'quant_cfg': {
        'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
    },
    'algorithm': {'minmax'},
    'skip_layers': {'lm_head'},
    'device': 'cpu',
}


def _full_config(config):
    """The full pipeline rejects layerwise-only fields; keep the recipe."""
    return {
        key: value
        for key, value in config.items()
        if key
        in (
            'algorithm',
            'batch_num',
            'pipeline',
            'quant_cfg',
            'skip_layers',
            'trust_remote_code',
        )
    }


# ---- a real, tiny Qwen3 checkpoint ---------------------------------------


def _write_tokenizer(directory):
    """A deterministic byte-level tokenizer, so the test needs no download."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocabulary = {
        char: index for index, char in enumerate('abcdefghijklmnopqrstuvwxyz ')
    }
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token=' '))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern='', behavior='isolated')
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(os.path.join(directory, 'tokenizer.json'))
    with open(
        os.path.join(directory, 'tokenizer_config.json'), 'w', encoding='utf-8'
    ) as handle:
        json.dump({'tokenizer_class': 'PreTrainedTokenizerFast'}, handle)


@pytest.fixture(scope='module')
def tiny_checkpoint(tmp_path_factory):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    directory = tmp_path_factory.mktemp('tiny_qwen3')
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(directory)
    _write_tokenizer(str(directory))
    return str(directory)


@pytest.fixture(scope='module')
def tiny_artifact(tiny_checkpoint, tmp_path_factory):
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    result_dir = tmp_path_factory.mktemp('layerwise_out')
    quantize_layerwise(tiny_checkpoint, WEIGHT_ONLY, str(result_dir))
    return str(result_dir)


@pytest.fixture(scope='module')
def tiny_float_model(tiny_checkpoint):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )


# ---- calibration shape ---------------------------------------------------


def test_two_calibration_keys_derive_the_third():
    assert resolve_calibration_shape({'batch_num': 8, 'batch_size': 2}) == (8, 2, 16)
    assert resolve_calibration_shape(
        {'batch_num': 8, 'num_calibration_samples': 16}
    ) == (
        8,
        2,
        16,
    )
    assert resolve_calibration_shape(
        {'batch_size': 4, 'num_calibration_samples': 16}
    ) == (
        4,
        4,
        16,
    )


def test_no_calibration_keys_applies_defaults():
    assert resolve_calibration_shape({}) == (128, 1, 128)


def test_inconsistent_calibration_shape_is_rejected():
    with pytest.raises(LayerwiseConfigError, match='must equal batch_size'):
        resolve_calibration_shape(
            {'batch_num': 4, 'batch_size': 2, 'num_calibration_samples': 16}
        )


# ---- device resolution ---------------------------------------------------


def test_an_explicit_device_is_taken_as_given():
    """``cpu`` has to work: the unit tests and a correctness run depend on it."""
    assert resolve_device('cpu') == 'cpu'
    assert resolve_device('npu:3') == 'npu:3'


def test_a_missing_device_is_refused_when_no_npu_is_available(monkeypatch):
    """No NPU is an error, not a silent CPU fallback: the run would crawl."""
    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, 'npu', SimpleNamespace(is_available=lambda: False), raising=False
    )

    with pytest.raises(LayerwiseConfigError, match='probes for an NPU'):
        resolve_device(None)


def test_the_probe_returns_the_default_device_when_an_npu_is_there(monkeypatch):
    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, 'npu', SimpleNamespace(is_available=lambda: True), raising=False
    )

    assert resolve_device(None) == 'npu:0'


def test_a_non_string_device_is_refused():
    with pytest.raises(LayerwiseConfigError, match='non-empty str'):
        resolve_device(0)


# ---- result directory ----------------------------------------------------


def test_a_missing_result_directory_resolves_to_the_convention():
    assert resolve_quant_result_dir(None).endswith('quant_result')


def test_a_named_result_directory_is_absolutized():
    resolved = resolve_quant_result_dir('out/quant')
    assert os.path.isabs(resolved)
    assert resolved.endswith(os.path.join('out', 'quant'))


# ---- sampling seed -------------------------------------------------------


def test_the_recipe_seed_reaches_the_calibration_loader(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """Omitting ``seed`` used a hardcoded 42 with no way to change it."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    seen = {}

    from amct_pytorch.classic.quantize_layerwise import data as _layerwise_data

    def record(config, tokenizer, seed=None):
        seen['seed'] = config.seed if seed is None else seed
        return [
            torch.randint(0, 64, (1, config.seq_len), generator=torch.Generator())
            for _ in range(config.num_samples)
        ]

    monkeypatch.setattr(_layerwise_data, 'load_calibration_samples', record)
    result_dir = tmp_path / 'seeded'
    result_dir.mkdir()
    quantize_layerwise(
        tiny_checkpoint, dict(ACTIVATION_CONFIG, seed=7), str(result_dir)
    )

    assert seen['seed'] == 7


def test_a_seed_that_is_not_a_non_negative_int_is_refused():
    with pytest.raises(LayerwiseConfigError, match='config.seed'):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, seed=-1))
    with pytest.raises(LayerwiseConfigError, match='config.seed'):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, seed=True))


# ---- config validation ---------------------------------------------------


def test_an_explicit_min_lr_reaches_the_scheduler_config():
    parsed = LayerwiseConfig.parse(dict(WEIGHT_ONLY, min_lr=5e-5))
    assert parsed.training['min_lr'] == pytest.approx(5e-5)
    assert parsed.adapter_args('/model', 'qwen3').min_lr == pytest.approx(5e-5)


def test_an_unset_min_lr_keeps_the_scheduler_floor():
    parsed = LayerwiseConfig.parse(dict(WEIGHT_ONLY))
    assert parsed.training['min_lr'] is None
    assert parsed.adapter_args('/model', 'qwen3').min_lr is None


def test_unknown_config_key_is_rejected():
    with pytest.raises(LayerwiseConfigError, match="does not support 1 field"):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, learing_rate=1e-5))


def test_kvcache_quantization_is_rejected():
    config = {
        'quant_cfg': {
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            'kvcache': {'type': 'hifloat8', 'symmetric': True, 'strategy': 'tensor'},
        },
    }
    with pytest.raises(LayerwiseConfigError, match='KV-cache'):
        LayerwiseConfig.parse(config)


def test_per_token_activation_quantization_follows_the_classic_parser():
    """Layerwise no longer adds a "token must be dynamic" restriction."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            'inputs': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'token',
                'dynamic': False,
            },
        },
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config)
    assert parsed.activation_enabled
    assert parsed.quant_cfg.inputs_cfg.strategy == 'token'


def test_w4a8_recipe_is_accepted_with_matching_int_family():
    """W4A8 (int8 activations + int4 weights) used to be rejected twice."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int4', 'symmetric': True, 'strategy': 'channel'},
            'inputs': {'type': 'int8', 'symmetric': True, 'strategy': 'tensor'},
        },
        'algorithm': {'minmax'},
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config)
    args = parsed.adapter_args('/model', 'qwen3')
    assert (args.quant_dtype, args.w_bits, args.a_bits) == ('int', 4, 8)


def test_mixed_dtype_families_are_rejected():
    """One adapter drives weights and activations with one quant_dtype name."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int4', 'symmetric': True, 'strategy': 'channel'},
            'inputs': {'type': 'hifloat8', 'symmetric': True, 'strategy': 'tensor'},
        },
        'device': 'cpu',
    }
    with pytest.raises(LayerwiseConfigError, match='same dtype family'):
        LayerwiseConfig.parse(config)


def test_static_activation_quantization_is_supported_per_tensor():
    """Static activations are the per-tensor path, and the artifact stores it."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            'inputs': {'type': 'int8', 'symmetric': True, 'strategy': 'tensor'},
        },
        'algorithm': {'minmax'},
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config)
    assert parsed.activation_enabled
    assert parsed.quant_cfg.inputs_cfg.get_value() == {
        'quant_type': 'int8',
        'symmetric': True,
        'strategy': 'tensor',
        'dynamic': None,
    }
    # The activation statistics have to be measured, so a calibration pass runs.
    assert parsed.quant_cfg.inputs_cfg.strategy == 'tensor'


def test_tensor_strategy_weights_are_accepted():
    """The classic pipeline supports per-tensor weight scales; layerwise does too."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'tensor'},
        },
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config)
    assert parsed.quant_cfg.weights_cfg.strategy == 'tensor'


def test_fuzzy_quant_cfg_is_accepted():
    """Per-layer wildcard settings are a classic capability, not refused here."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            '*down_proj.weights': {
                'type': 'int4',
                'symmetric': True,
                'strategy': 'channel',
            },
        },
        'algorithm': {'minmax'},
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config)
    layer_cfg = parsed.layer_config('model.layers.0.mlp.down_proj')
    assert layer_cfg['weights_cfg']['quant_type'] == 'int4'
    assert (
        parsed.layer_config('model.layers.0.mlp.gate_proj')['weights_cfg']['quant_type']
        == 'int8'
    )


def test_w4a16_smoothquant_is_rejected():
    """smoothquant's activation statistics cannot be dropped from a W4A16 run."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int4', 'symmetric': True, 'strategy': 'channel'},
        },
        'algorithm': {'smoothquant': {'smooth_strength': 0.5}},
    }
    with pytest.raises(
        LayerwiseConfigError, match='not supported for quantization type'
    ):
        LayerwiseConfig.parse(config)


def test_calibration_only_algorithms_have_no_trainable_params():
    """Solver choice follows trainable params, not a solver name on the algorithm."""
    config = dict(WEIGHT_ONLY, algorithm={'minmax'})
    parsed = LayerwiseConfig.parse(config)
    assert parsed.adapter_args('/model', 'qwen3').algos == ['minmax']
    from amct_pytorch.classic.quantize_layerwise.algorithms import register_algorithms
    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        WeightAlgoContext,
    )
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        LAYERWISE_ALGO_REGISTRY as ALGO_REGISTRY,
    )
    from amct_pytorch.classic.quantize_layerwise.pipeline import (
        module_has_trainable_params,
    )

    register_algorithms()
    args = parsed.adapter_args('/model', 'qwen3')
    args.w_size = (8, 8)
    algorithm = ALGO_REGISTRY.get_item('minmax').target(
        args, args.w_bits, context=WeightAlgoContext(layer_name='l0')
    )
    assert module_has_trainable_params(algorithm) is False


def test_lac_accepts_is_per_tensor_and_reaches_the_adapter_args():
    config = dict(
        ACTIVATION_CONFIG,
        algorithm={'lac': {'is_per_tensor': True}},
    )
    parsed = LayerwiseConfig.parse(config)
    assert parsed.solver_kind == 'block'
    args = parsed.adapter_args('/model', 'qwen3')
    assert args.algos == ['lac']
    assert args.is_per_tensor is True


def test_lac_requires_activation_quantization():
    config = dict(WEIGHT_ONLY, algorithm={'lac'})
    with pytest.raises(LayerwiseConfigError, match='quant_cfg.inputs'):
        LayerwiseConfig.parse(config)


def test_two_algorithms_are_rejected():
    """A Linear cannot combine calibration and gradient algorithms."""
    config = dict(WEIGHT_ONLY, algorithm={'minmax', 'lwc'})
    with pytest.raises(LayerwiseConfigError, match='cannot combine calibration'):
        LayerwiseConfig.parse(config)


@pytest.mark.parametrize(
    'algorithm,weights_config',
    [
        (
            'autoround',
            {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'tensor',
            },
        ),
        (
            'autoround',
            {
                'type': 'int4',
                'symmetric': True,
                'strategy': 'group',
                'group_size': 32,
            },
        ),
    ],
)
def test_gradient_recipes_reject_non_channel_weight_granularity(
    algorithm, weights_config
):
    if weights_config['strategy'] == 'group':
        config = dict(
            WEIGHT_ONLY,
            algorithm={algorithm},
            quant_cfg={'weights': weights_config},
        )
    else:
        config = dict(
            ACTIVATION_CONFIG,
            algorithm={algorithm},
            quant_cfg={
                'weights': weights_config,
                'inputs': {
                    'type': 'int8',
                    'symmetric': True,
                    'strategy': 'token',
                    'dynamic': True,
                },
            },
        )
    with pytest.raises(LayerwiseConfigError, match='per-channel weight'):
        LayerwiseConfig.parse(config)


def test_gradient_recipes_reject_asymmetric_weights():
    config = dict(
        ACTIVATION_CONFIG,
        algorithm={'autoround'},
        quant_cfg={
            'weights': {
                'type': 'int8',
                'symmetric': False,
                'strategy': 'channel',
            },
            'inputs': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'token',
                'dynamic': True,
            },
        },
    )
    with pytest.raises(
        LayerwiseConfigError, match='only support symmetric weight quantization'
    ):
        LayerwiseConfig.parse(config)


@pytest.mark.parametrize('algorithm', ['lwc', 'autoround'])
def test_weight_only_gradient_recipes_reject_asymmetric_weights(algorithm):
    config = dict(
        WEIGHT_ONLY,
        algorithm={algorithm},
        quant_cfg={
            'weights': {
                'type': 'int8',
                'symmetric': False,
                'strategy': 'channel',
            },
        },
    )
    with pytest.raises(LayerwiseConfigError, match='require symmetric weight'):
        LayerwiseConfig.parse(config)


def test_gradient_recipes_reject_fuzzy_weight_granularity_override():
    config = dict(
        WEIGHT_ONLY,
        algorithm={'lwc'},
        quant_cfg={
            'weights': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'channel',
            },
            '*down_proj.weights': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'tensor',
            },
        },
    )
    with pytest.raises(LayerwiseConfigError, match='per-channel weight'):
        LayerwiseConfig.parse(config)


def test_gradient_recipes_reject_fuzzy_group_weight_override():
    config = dict(
        WEIGHT_ONLY,
        algorithm={'lwc'},
        quant_cfg={
            'weights': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'channel',
            },
            '*down_proj.weights': {
                'type': 'int4',
                'symmetric': True,
                'strategy': 'group',
                'group_size': 32,
            },
        },
    )
    with pytest.raises(LayerwiseConfigError, match='per-channel weight'):
        LayerwiseConfig.parse(config)


def test_gradient_recipes_reject_fuzzy_static_activation_override():
    config = dict(
        ACTIVATION_CONFIG,
        algorithm={'lac'},
        quant_cfg={
            'weights': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'channel',
            },
            'inputs': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'token',
                'dynamic': True,
            },
            '*q_proj.inputs': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'tensor',
            },
        },
    )
    with pytest.raises(LayerwiseConfigError, match='dynamic per-token'):
        LayerwiseConfig.parse(config)


def test_gradient_recipes_reject_static_activation_quantization():
    config = dict(
        WEIGHT_ONLY,
        algorithm={'lac'},
        quant_cfg={
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            'inputs': {'type': 'int8', 'symmetric': True, 'strategy': 'tensor'},
        },
    )
    with pytest.raises(LayerwiseConfigError, match='dynamic per-token'):
        LayerwiseConfig.parse(config)


def test_a_gradient_recipe_passes_the_dtype_combination_table():
    """lwc/autoround are listed for the int combinations the layerwise path solves."""
    for algorithm in ('lwc', 'autoround'):
        config = dict(ACTIVATION_CONFIG, algorithm={algorithm})
        parsed = LayerwiseConfig.parse(config)
        assert parsed.algorithm_names == [algorithm]


@pytest.mark.parametrize('algorithm', ['lwc', 'autoround', 'lac', 'let'])
def test_gradient_recipes_are_rejected_on_int8_int4(algorithm):
    config = dict(
        ACTIVATION_CONFIG,
        algorithm={algorithm},
        quant_cfg={
            'weights': {
                'type': 'int4',
                'symmetric': True,
                'strategy': 'channel',
            },
            'inputs': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'tensor',
            },
        },
    )
    with pytest.raises(
        LayerwiseConfigError,
        match='not supported for quantization type combination',
    ):
        LayerwiseConfig.parse(config)


def test_two_gradient_algorithms_are_accepted():
    config = dict(ACTIVATION_CONFIG, algorithm={'lwc', 'lac'})
    parsed = LayerwiseConfig.parse(config)
    assert set(parsed.algorithm_names) == {'lwc', 'lac'}
    assert set(parsed.adapter_args('/model', 'qwen3').algos) == {'lwc', 'lac'}
    quant_config = parsed.artifact_quant_config(
        parsed.layer_config('model.layers.0.mlp.down_proj')
    )
    assert set(quant_config['algorithm']) == {'lwc', 'lac'}
    assert set(quant_config['source_algorithm']) == {'lwc', 'lac'}


def test_a_gradient_recipe_is_accepted_and_selects_the_block_solver():
    """``lwc`` trains with gradients, and the recipe says so through metadata."""
    config = dict(WEIGHT_ONLY, algorithm={'lwc'})
    parsed = LayerwiseConfig.parse(config)
    assert parsed.source_algorithm == 'lwc'
    assert parsed.solver_kind == 'block'
    assert parsed.adapter_args('/model', 'qwen3').algos == ['lwc']


def test_a_gradient_recipe_defaults_to_skipping_lm_head():
    """Without an explicit skip_layers, gradient recipes leave lm_head in float."""
    config = {key: value for key, value in WEIGHT_ONLY.items() if key != 'skip_layers'}
    parsed = LayerwiseConfig.parse(dict(config, algorithm={'lwc'}))
    assert parsed.skip_layers == {'lm_head'}


def test_an_explicit_empty_skip_layers_is_kept_for_a_gradient_recipe():
    """An explicit skip_layers is the user's choice, not replaced by a default."""
    parsed = LayerwiseConfig.parse(
        dict(WEIGHT_ONLY, algorithm={'lwc'}, skip_layers=set())
    )
    assert parsed.skip_layers == set()


def test_calibration_only_algorithms_keep_the_calibration_solver():
    """The solver comes from metadata, so the two recipes cannot disagree."""
    config = dict(WEIGHT_ONLY, algorithm={'minmax'})
    parsed = LayerwiseConfig.parse(config)
    assert parsed.solver_kind == 'calibrate'
    assert parsed.adapter_args('/model', 'qwen3').algos == ['minmax']


def test_parsed_config_exposes_the_resolved_recipe():
    parsed = LayerwiseConfig.parse(dict(WEIGHT_ONLY, batch_num=16))
    assert parsed.batch_num == 16
    assert parsed.source_algorithm == 'minmax'
    assert parsed.skip_layers == {'lm_head'}
    assert parsed.activation_enabled is False


def test_adapter_args_carry_the_resolved_algorithms():
    """Calibration algorithms run on the block's quantizers online, like the CLI."""
    args = LayerwiseConfig.parse(WEIGHT_ONLY).adapter_args('/model', 'qwen3')
    assert args.algos == ['minmax']
    assert args.quant_target == []
    assert args.w_bits == 8 and args.a_bits == 16


# ---- model config --------------------------------------------------------


def test_read_model_config_returns_the_raw_mapping(tiny_checkpoint):
    assert read_model_config(tiny_checkpoint)['model_type'] == 'qwen3'


def test_read_model_config_rejects_a_directory_without_config(tmp_path):
    with pytest.raises(ValueError, match='has no config.json'):
        read_model_config(str(tmp_path))


# ---- dispatch ------------------------------------------------------------


def test_pipeline_defaults_to_the_argument_type():
    assert _resolve_pipeline(nn.Linear(2, 2), {}) == 'full'
    assert _resolve_pipeline('/model', {}) == 'layerwise'


def test_an_explicit_layerwise_pipeline_needs_a_directory():
    with pytest.raises(TypeError, match='pass the model directory path'):
        _resolve_pipeline(nn.Linear(2, 2), {'pipeline': 'layerwise'})


def test_an_explicit_full_pipeline_accepts_a_directory():
    """``full`` on a path loads the checkpoint whole; the type no longer decides."""
    assert _resolve_pipeline('/model', {'pipeline': 'full'}) == 'full'


def test_unknown_pipeline_is_rejected():
    with pytest.raises(ValueError, match='config.pipeline must be one of'):
        _resolve_pipeline('/model', {'pipeline': 'streaming'})


def test_quantize_from_a_directory_returns_the_model_it_quantized(
    tiny_checkpoint, tmp_path
):
    """A directory has no other channel back to the caller."""
    result_dir = tmp_path / 'from_dir'
    result_dir.mkdir()
    quantized = quantize(
        tiny_checkpoint,
        dict(_full_config(WEIGHT_ONLY), pipeline='full'),
        str(result_dir),
    )
    assert isinstance(quantized, nn.Module)
    assert type(quantized.model.layers[0].mlp.down_proj).__name__ == 'MinMaxQuant'
    assert load_quant_manifest(str(result_dir))['source_model'] == {
        'model_type': 'qwen3',
        'torch_dtype': 'bfloat16',
    }


def test_quantize_returns_the_module_it_calibrated_in_place(tiny_checkpoint):
    """The full pipeline used to return None; the caller's own object comes back."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    assert quantize(model, dict(_full_config(WEIGHT_ONLY))) is model


def test_layerwise_defaults_the_result_directory(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """Omitting the directory writes to ``./quant_result``, and creates it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        'amct_pytorch.classic.quantize_layerwise.pipeline.quantize_layerwise',
        lambda model, config, directory: directory,
    )

    result = quantize(tiny_checkpoint, dict(WEIGHT_ONLY), None)

    assert result == os.path.join(str(tmp_path), 'quant_result')
    assert os.path.isdir(result)


def test_layerwise_refuses_a_result_path_that_is_a_file(tmp_path):
    target = tmp_path / 'not_a_dir'
    target.write_text('occupied')

    with pytest.raises(ValueError, match='is a file'):
        resolve_quant_result_dir(str(target))


def _fake_calibration_samples(monkeypatch, seed=42):
    """Replace the dataset loader with deterministic token ids."""
    from amct_pytorch.classic.quantize_layerwise import data as _layerwise_data

    def fake(config, tokenizer, seed=None):
        generator = torch.Generator().manual_seed(
            seed if seed is not None else config.seed
        )
        return [
            torch.randint(0, 64, (1, config.seq_len), generator=generator)
            for _ in range(config.num_samples)
        ]

    monkeypatch.setattr(_layerwise_data, 'load_calibration_samples', fake)


ACTIVATION_CONFIG = {
    'quant_cfg': {
        'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
        'inputs': {
            'type': 'int8',
            'symmetric': True,
            'strategy': 'token',
            'dynamic': True,
        },
    },
    'algorithm': {'minmax'},
    'skip_layers': {'lm_head'},
    'device': 'cpu',
    'batch_num': 4,
    'batch_size': 1,
    'num_calibration_samples': 4,
    'max_seq_length': 8,
}


def test_an_activation_recipe_needs_no_work_dir(tiny_checkpoint, tmp_path, monkeypatch):
    """Nothing is cached between layers, so there is nowhere to write."""
    _fake_calibration_samples(monkeypatch)
    result_dir = tmp_path / 'no_work_dir'
    result_dir.mkdir()
    quantize(
        tiny_checkpoint,
        dict(ACTIVATION_CONFIG, work_dir=None),
        str(result_dir),
    )
    assert not (tmp_path / 'ptq_data').exists()


STATIC_ACTIVATION_CONFIG = dict(
    WEIGHT_ONLY,
    quant_cfg={
        'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
        'inputs': {'type': 'int8', 'symmetric': True, 'strategy': 'tensor'},
    },
    batch_num=4,
    batch_size=1,
    num_calibration_samples=4,
    max_seq_length=8,
)


def test_a_static_activation_recipe_writes_scale_d(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """Per-tensor static activations are the path the deploy operator reads."""
    from safetensors.torch import load_file

    _fake_calibration_samples(monkeypatch)
    result_dir = tmp_path / 'static'
    result_dir.mkdir()
    quantize(tiny_checkpoint, dict(STATIC_ACTIVATION_CONFIG), str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    assert manifest['units']
    for entry in manifest['units']:
        unit = load_file(os.path.join(str(result_dir), entry['file']))
        assert 'scale_d' in unit
        assert entry['quant_config']['inputs_cfg']['strategy'] == 'tensor'
        assert entry['quant_config']['inputs_cfg']['dynamic'] is None


def test_each_layer_is_solved_on_the_previous_layers_quantized_output(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """The input a layer is solved on must be the one the deployed model gives it."""
    from amct_pytorch.classic.quantize_layerwise import blocks as _layerwise_extract
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    seen = {}
    original = _layerwise_extract.run_block_batches

    def record(adapter, block, inputs, batch_size, batch_num=None):
        seen[next_counter[0]] = [value.clone() for value in inputs]
        next_counter[0] += 1
        return original(adapter, block, inputs, batch_size, batch_num)

    next_counter = [0]
    monkeypatch.setattr(_layerwise_extract, 'run_block_batches', record)

    result_dir = tmp_path / 'propagate'
    result_dir.mkdir()
    quantize_layerwise(
        tiny_checkpoint,
        dict(ACTIVATION_CONFIG, work_dir=str(tmp_path)),
        str(result_dir),
    )
    assert sorted(seen) == [0, 1]

    # The float model's own layer-1 input, on the same tokens. It goes through
    # the adapter rather than through transformers directly: the block's forward
    # wants the position embeddings the adapter's embedding pass records.
    from amct_pytorch.classic.quantize_layerwise import blocks as _layerwise_extract
    from amct_pytorch.classic.quantize_layerwise.pipeline import _build_adapter
    from amct_pytorch.classic.quantize_layerwise.data import load_calibration_samples
    from amct_pytorch.classic.quantize_layerwise.adapter import (
        read_model_config,
        resolve_model_type,
    )

    config = LayerwiseConfig.parse(dict(ACTIVATION_CONFIG, work_dir=str(tmp_path)))
    adapter = _build_adapter(
        config, tiny_checkpoint, resolve_model_type(read_model_config(tiny_checkpoint))
    )
    samples = load_calibration_samples(config, adapter.tokenizer)
    float_inputs = _layerwise_extract.run_block_samples(
        adapter,
        _layerwise_extract.build_capture_block(adapter, 0),
        adapter.do_embedding_forward(samples),
    )

    for got, want in zip(seen[1], float_inputs):
        assert got.shape == want.shape
        assert not torch.equal(got, want), (
            'layer 1 was solved on the float model\'s input, so the error of '
            'layer 0 never reached it'
        )


def test_activation_recipe_produces_scale_d_for_every_unit(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """A dynamic per-token recipe still needs measured statistics."""
    _fake_calibration_samples(monkeypatch)
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    result_dir = tmp_path / 'result'
    result_dir.mkdir()

    quantize(
        tiny_checkpoint,
        dict(ACTIVATION_CONFIG, work_dir=str(work_dir)),
        str(result_dir),
    )

    manifest = load_quant_manifest(str(result_dir))
    for entry in manifest['units']:
        keys = {tensor['key'] for tensor in entry['tensors']}
        assert keys == {'scale_w', 'scale_d'}, entry['layer_name']
    assert manifest['units'][0]['quant_config']['batch_num'] == 4


# ---- gradient recipes ----------------------------------------------------


@pytest.fixture
def cpu_optimizer(monkeypatch):
    """Keep torch's optimizers off the NPU probe."""
    import torch.optim.optimizer as optimizer_module

    if hasattr(optimizer_module, '_get_foreach_kernels_supported_devices'):
        monkeypatch.setattr(
            optimizer_module,
            '_get_foreach_kernels_supported_devices',
            lambda: ['cuda', 'xpu'],
        )


def test_lwc_trains_per_unit_and_writes_a_reloadable_artifact(
    tiny_checkpoint, tmp_path, monkeypatch, cpu_optimizer
):
    """A gradient recipe: capture unit I/O, train the unit, write per Linear."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    config = dict(
        WEIGHT_ONLY,
        algorithm={'lwc'},
        batch_num=2,
        num_calibration_samples=2,
        max_seq_length=16,
        epochs=1,
        work_dir=str(tmp_path / 'work'),
    )
    (tmp_path / 'work').mkdir()
    result_dir = tmp_path / 'lwc'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    assert len(manifest['units']) == 14
    for entry in manifest['units']:
        assert entry['quant_module_type'] == 'GenericLinearQuant'
        keys = {tensor['key'] for tensor in entry['tensors']}
        assert keys == {'weight', 'scale_w'}, entry['layer_name']

    from safetensors.torch import load_file

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    entry = manifest['units'][0]
    original = model.get_submodule(entry['layer_name']).weight.detach().clone()
    tensors = load_file(os.path.join(str(result_dir), entry['file']))
    reload_quant_params(model, str(result_dir))
    reloaded = model.get_submodule(entry['layer_name'])
    assert type(reloaded).__name__ == 'GenericLinearQuant'
    # The trained clip narrowed the weight; the unit is what was reloaded.
    assert not torch.equal(reloaded.weight.data.cpu(), original)
    assert torch.equal(reloaded.weight.data.cpu(), tensors['weight'])


def test_autoround_trains_per_unit_and_writes_a_reloadable_artifact(
    tiny_checkpoint, tmp_path, monkeypatch, cpu_optimizer
):
    """The second gradient recipe: same unit training, different stored state."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    config = dict(
        WEIGHT_ONLY,
        algorithm={'autoround'},
        batch_num=2,
        num_calibration_samples=2,
        max_seq_length=16,
        epochs=1,
        work_dir=str(tmp_path / 'work'),
    )
    (tmp_path / 'work').mkdir()
    result_dir = tmp_path / 'autoround'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    assert len(manifest['units']) == 14
    for entry in manifest['units']:
        assert entry['quant_module_type'] == 'GenericLinearQuant'
        assert entry['ori_module_type'] == 'Linear'
        keys = {tensor['key'] for tensor in entry['tensors']}
        assert keys == {'weight', 'scale_w'}, entry['layer_name']
        assert entry['quant_config']['algorithm'] == {'autoround': {}}

    from safetensors.torch import load_file

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    entry = manifest['units'][0]
    tensors = load_file(os.path.join(str(result_dir), entry['file']))
    reload_quant_params(model, str(result_dir))
    reloaded = model.get_submodule(entry['layer_name'])
    assert type(reloaded).__name__ == 'GenericLinearQuant'
    assert torch.equal(reloaded.weight.data.cpu(), tensors['weight'])


def test_the_written_weight_is_the_trained_clip_not_the_initial_one(
    tiny_checkpoint, tmp_path, monkeypatch, cpu_optimizer
):
    """Training must move the factors; ``sigmoid(4.0)`` = 0.98 clips almost nothing."""
    from types import SimpleNamespace

    from safetensors.torch import load_file

    from amct_pytorch.classic.quantize_layerwise.algorithms import register_algorithms
    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        WeightAlgoContext,
    )
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        LAYERWISE_ALGO_REGISTRY as ALGO_REGISTRY,
    )
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    # The default learning rate is tuned for real checkpoints; on this 32-wide
    # toy model one epoch at 1e-5 moves the factors by less than bfloat16 can
    # represent, so the measurement below would be indistinguishable from "the
    # optimizer never ran" -- which is the failure it exists to catch.
    config = dict(
        WEIGHT_ONLY,
        algorithm={'lwc'},
        batch_num=2,
        num_calibration_samples=2,
        max_seq_length=16,
        epochs=3,
        base_lr=5e-2,
        work_dir=str(work_dir),
    )
    result_dir = tmp_path / 'lwc'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    entry = manifest['units'][0]
    written = load_file(os.path.join(str(result_dir), entry['file']))['weight']

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    linear = model.get_submodule(entry['layer_name'])
    register_algorithms()
    untrained = ALGO_REGISTRY.get_item('lwc').target(
        SimpleNamespace(
            quant_dtype='int',
            w_bits=4,
            block_size_col=128,
            scale_dtype='fp32',
            w_size=tuple(linear.weight.shape),
        ),
        4,
        context=WeightAlgoContext(
            ori_module=linear,
            layer_name=entry['layer_name'],
            quant_config=entry['quant_config'],
        ),
    )
    initial = untrained.apply_clip(linear.weight.data).float()
    assert not torch.equal(written.float(), initial)


@pytest.mark.parametrize('trains', [True, False])
def test_the_solve_block_is_dispatched_to_the_adapter_device(monkeypatch, trains):
    """The block is run in place, so it has to live where the inputs are."""
    from types import SimpleNamespace

    from torch import nn

    from amct_pytorch.classic.quantize_layerwise import pipeline as quantize_layerwise

    class _Adapter:
        def __init__(self):
            self.args = SimpleNamespace(device='cpu')
            self.dispatched = []
            self.quant_target = []

        def module_prefix(self, layer_idx):
            return 'model.layers.{}.'.format(layer_idx)

        def build_quant_block(self, layer_idx):
            block = nn.Module()
            block.linear = nn.Linear(4, 4, bias=False)
            return block

        def _dispatch_block(self, module):
            self.dispatched.append(module)
            return module

    adapter = _Adapter()
    seen = {}

    def fake_plan(
        adapter, block, layer_idx, expected_names, algorithm_names, skip_layers=None
    ):
        return [SimpleNamespace(relative_name='hint', skip=True)]

    def fake_train(adapter, block, layer_idx, planned, layer_input, config):
        seen['block'] = block
        return {}

    monkeypatch.setattr(quantize_layerwise, 'plan_layer_units', fake_plan)
    monkeypatch.setattr(quantize_layerwise, 'quant_target_scope', _noop_scope)
    monkeypatch.setattr(quantize_layerwise, '_train_layer', fake_train)
    monkeypatch.setattr(quantize_layerwise, '_solve_planned', lambda *a, **k: None)
    monkeypatch.setattr(quantize_layerwise, '_calibrate_layer', lambda *a, **k: None)

    config = SimpleNamespace(
        trains=trains,
        skip_layers=set(),
        algorithm_names=['minmax'],
    )
    quantize_layerwise._solve_layer(adapter, 0, [], config, None)
    assert len(adapter.dispatched) == 1
    if trains:
        assert seen['block'] is adapter.dispatched[0]
    else:
        assert seen == {}


def _noop_scope(adapter, targets):
    import contextlib

    @contextlib.contextmanager
    def scope():
        yield adapter.args

    return scope()


def test_units_outside_the_decoder_layers_cannot_be_trained(
    tiny_checkpoint, tmp_path, monkeypatch, cpu_optimizer
):
    """``lm_head`` has no quant block, so a gradient recipe has no float unit to match."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    config = dict(
        WEIGHT_ONLY,
        algorithm={'lwc'},
        skip_layers=set(),
        batch_num=2,
        num_calibration_samples=2,
        max_seq_length=16,
        epochs=1,
        work_dir=str(work_dir),
    )
    result_dir = tmp_path / 'lwc'
    result_dir.mkdir()
    with pytest.raises(LayerwiseConfigError, match='outside the decoder layers'):
        quantize_layerwise(tiny_checkpoint, config, str(result_dir))
    assert not list(result_dir.iterdir())


# ---- end to end ----------------------------------------------------------


def test_artifact_covers_every_linear_the_full_pipeline_selects(tiny_artifact):
    """Same config, same checkpoint: the unit set must equal the full pipeline's."""
    manifest = load_quant_manifest(tiny_artifact)
    names = [entry['layer_name'] for entry in manifest['units']]
    assert names == [
        'model.layers.0.mlp.down_proj',
        'model.layers.0.mlp.gate_proj',
        'model.layers.0.mlp.up_proj',
        'model.layers.0.self_attn.k_proj',
        'model.layers.0.self_attn.o_proj',
        'model.layers.0.self_attn.q_proj',
        'model.layers.0.self_attn.v_proj',
        'model.layers.1.mlp.down_proj',
        'model.layers.1.mlp.gate_proj',
        'model.layers.1.mlp.up_proj',
        'model.layers.1.self_attn.k_proj',
        'model.layers.1.self_attn.o_proj',
        'model.layers.1.self_attn.q_proj',
        'model.layers.1.self_attn.v_proj',
    ]
    assert os.path.isfile(os.path.join(tiny_artifact, MANIFEST_NAME))


def test_units_outside_the_decoder_layers_capture_their_own_input(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """lm_head reads the final norm's output, which no block capture reaches."""
    _fake_calibration_samples(monkeypatch)
    config = dict(ACTIVATION_CONFIG, work_dir=str(tmp_path), skip_layers=set())
    config['batch_num'] = config['num_calibration_samples'] = 4
    result_dir = tmp_path / 'head_act'
    result_dir.mkdir()
    quantize(tiny_checkpoint, config, str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    head = [entry for entry in manifest['units'] if entry['layer_name'] == 'lm_head']
    assert len(head) == 1
    assert {tensor['key'] for tensor in head[0]['tensors']} == {'scale_w', 'scale_d'}


def test_units_outside_the_decoder_layers_are_quantized_too(tiny_checkpoint, tmp_path):
    """``lm_head`` is not in any block, but the full pipeline quantizes it."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    config = dict(WEIGHT_ONLY, skip_layers=set())
    result_dir = tmp_path / 'head_out'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))
    names = [
        entry['layer_name'] for entry in load_quant_manifest(str(result_dir))['units']
    ]
    assert names[-1] == 'lm_head'
    assert len(names) == 15


def test_artifact_records_the_source_dtype(tiny_artifact):
    manifest = load_quant_manifest(tiny_artifact)
    assert manifest['source_model'] == {
        'model_type': 'qwen3',
        'torch_dtype': 'bfloat16',
    }


def test_source_model_fingerprint_follows_the_loaded_model_config():
    """A multimodal checkpoint's raw model_type can differ from the CausalLM's."""
    from types import SimpleNamespace

    from amct_pytorch.classic.quantize_layerwise.pipeline import (
        _source_model_fingerprint,
    )

    adapter = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(model_type='qwen3_5_text'))
    )
    raw_config = {'model_type': 'qwen3_5', 'torch_dtype': 'bfloat16'}
    assert _source_model_fingerprint(adapter, raw_config) == {
        'model_type': 'qwen3_5_text',
        'torch_dtype': 'bfloat16',
    }
    # Fall back to the raw config when the built model exposes none.
    plain_adapter = SimpleNamespace(model=SimpleNamespace())
    assert _source_model_fingerprint(plain_adapter, raw_config) == {
        'model_type': 'qwen3_5',
        'torch_dtype': 'bfloat16',
    }


def test_multimodal_fingerprint_matches_the_reload_side(tmp_path):
    """A Qwen3.5 wrapper's CausalLM fingerprint equals what layerwise writes."""
    import json

    from transformers import (
        AutoModelForCausalLM,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
    )

    from amct_pytorch.classic.quantize_layerwise.pipeline import (
        _source_model_fingerprint,
    )

    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            tie_word_embeddings=False,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            patch_size=8,
            num_positions=16,
            out_hidden_size=32,
            hidden_act='gelu',
        ),
    )
    directory = tmp_path / 'tiny_qwen3_5'
    Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(
        directory
    )
    with open(directory / 'config.json', encoding='utf-8') as handle:
        raw_config = json.load(handle)
    loaded = AutoModelForCausalLM.from_pretrained(directory, torch_dtype=torch.bfloat16)

    from types import SimpleNamespace

    written = _source_model_fingerprint(SimpleNamespace(model=loaded), raw_config)
    assert written == compute_model_fingerprint(loaded)


def test_artifact_units_describe_a_reloadable_linear(tiny_artifact):
    manifest = load_quant_manifest(tiny_artifact)
    entry = manifest['units'][0]
    assert entry['quant_module_type'] == 'MinMaxQuant'
    assert entry['ori_module_type'] == 'Linear'
    assert entry['quant_config']['algorithm'] == {'minmax': {}}
    assert entry['quant_config']['batch_num'] == 128
    assert sorted(tensor['key'] for tensor in entry['tensors']) == ['scale_w']


def test_artifact_reloads_into_the_float_model(tiny_artifact, tiny_float_model):
    model = tiny_float_model
    reload_quant_params(model, tiny_artifact)
    down = model.model.layers[0].mlp.down_proj
    assert type(down).__name__ == 'MinMaxQuant'
    assert down.scale_w is not None
    assert down.ori_module_type == 'Linear'


def test_layerwise_artifact_is_tied_to_the_source_dtype(
    tiny_checkpoint, tiny_artifact, tiny_float_model
):
    """Reload compares both model_type and the checkpoint's declared dtype."""
    from transformers import AutoModelForCausalLM

    fingerprint = {'model_type': 'qwen3', 'torch_dtype': 'bfloat16'}
    validate_source_model(tiny_float_model, fingerprint)
    with pytest.raises(ValueError, match='model_type'):
        validate_source_model(
            tiny_float_model, {'model_type': 'llama', 'torch_dtype': 'bfloat16'}
        )
    fp16_model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.float16
    )
    with pytest.raises(ValueError, match='torch_dtype'):
        validate_source_model(fp16_model, fingerprint)


def test_layerwise_artifact_records_an_fp16_source_dtype(tiny_checkpoint, tmp_path):
    """A float16 checkpoint records float16 and reloads into a float16 model."""
    from transformers import AutoModelForCausalLM

    from amct_pytorch.classic.quantize_layerwise.pipeline import (
        quantize_layerwise,
    )

    fp16_dir = tmp_path / 'tiny_fp16'
    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.float16
    )
    model.save_pretrained(fp16_dir)
    _write_tokenizer(str(fp16_dir))
    result_dir = tmp_path / 'fp16_layerwise'
    result_dir.mkdir()
    quantize_layerwise(str(fp16_dir), dict(WEIGHT_ONLY), str(result_dir))
    assert load_quant_manifest(str(result_dir))['source_model'] == {
        'model_type': 'qwen3',
        'torch_dtype': 'float16',
    }
    fp16_model = AutoModelForCausalLM.from_pretrained(
        str(fp16_dir), torch_dtype=torch.float16
    )
    reload_quant_params(fp16_model, str(result_dir))


def test_scale_w_matches_the_full_pipeline(tiny_checkpoint, tiny_artifact):
    """Same weights, same algorithm: the layer-by-layer path must not drift."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    from amct_pytorch.classic.quantize import quantize as full_quantize

    float_model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    full_dir = os.path.join(os.path.dirname(tiny_artifact), 'full_result')
    os.makedirs(full_dir, exist_ok=True)
    full_quantize(float_model, dict(_full_config(WEIGHT_ONLY)), full_dir)

    full_manifest = load_quant_manifest(full_dir)
    full_files = {
        entry['layer_name']: entry['file'] for entry in full_manifest['units']
    }
    layerwise_manifest = load_quant_manifest(tiny_artifact)
    for entry in layerwise_manifest['units']:
        actual = load_file(os.path.join(tiny_artifact, entry['file']))['scale_w']
        expected = load_file(os.path.join(full_dir, full_files[entry['layer_name']]))[
            'scale_w'
        ]
        assert torch.equal(actual, expected), entry['layer_name']


def test_a_fully_skipped_layer_is_planned_as_empty_not_fatal(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """skip_layers covering a whole layer is a request, not a broken model."""
    _fake_calibration_samples(monkeypatch)
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    config = dict(
        ACTIVATION_CONFIG,
        work_dir=str(tmp_path),
        skip_layers={'model.layers.0.', 'lm_head'},
    )
    result_dir = tmp_path / 'skip_layer'
    result_dir.mkdir()

    # A skipped layer still has to run forward: layer 1 reads its output.
    from amct_pytorch.classic.quantize_layerwise import pipeline as pipeline_module

    replayed = []
    original = pipeline_module._LayerwiseRunner._advance_skipped_layer

    def spy(solver, layer_idx):
        replayed.append(layer_idx)
        return original(solver, layer_idx)

    monkeypatch.setattr(pipeline_module._LayerwiseRunner, '_advance_skipped_layer', spy)
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))
    assert replayed == [0]
    names = [
        entry['layer_name'] for entry in load_quant_manifest(str(result_dir))['units']
    ]
    assert not any(name.startswith('model.layers.0.') for name in names)
    # Layer 1 is untouched by skip_layers, so every one of its units is written.
    assert len(names) == 7
    assert all(name.startswith('model.layers.1.') for name in names)


def test_skip_layers_narrows_the_written_set(tiny_checkpoint, tmp_path):
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    config = dict(
        WEIGHT_ONLY,
        skip_layers={'lm_head', 'model.layers.0.mlp.down_proj'},
    )
    result_dir = tmp_path / 'skip_out'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))
    names = [
        entry['layer_name'] for entry in load_quant_manifest(str(result_dir))['units']
    ]
    assert 'model.layers.0.mlp.down_proj' not in names
    assert 'lm_head' not in names
    # 15 units in total; two are skipped, and only those two.
    assert len(names) == 13


# ---- the artifact must not depend on which path produced it ---------------


def _manifest_tensors(directory, manifest):
    from safetensors.torch import load_file

    return {
        entry['layer_name']: load_file(os.path.join(directory, entry['file']))
        for entry in manifest['units']
    }


def _run_full_pipeline(tiny_checkpoint, directory, config, samples):
    """Calibrate the whole model in memory and publish its artifact."""
    from transformers import AutoModelForCausalLM

    from amct_pytorch.classic.quantize import quantize as full_quantize

    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    os.makedirs(directory, exist_ok=True)
    full_quantize(model, dict(_full_config(config)), directory)
    with torch.no_grad():
        for _ in range(config.get('batch_num', 1)):
            for sample in samples:
                model(sample)
    return directory


@pytest.mark.parametrize('algorithm, params', [('minmax', {})])
def test_a_weight_decided_recipe_matches_the_full_pipeline(
    tiny_checkpoint, tmp_path, monkeypatch, algorithm, params
):
    """A recipe that measures nothing never runs a forward, so nothing can drift."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    config = dict(
        WEIGHT_ONLY,
        algorithm={algorithm: params},
        batch_num=2,
        num_calibration_samples=2,
        max_seq_length=64,
    )
    layerwise_dir = tmp_path / 'layerwise'
    layerwise_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, dict(config), str(layerwise_dir))

    from amct_pytorch.classic.quantize_layerwise import data as _layerwise_data

    samples = _layerwise_data.load_calibration_samples(
        LayerwiseConfig.parse(dict(config)), tokenizer=None
    )
    full_dir = _run_full_pipeline(
        tiny_checkpoint, str(tmp_path / 'full'), config, samples
    )

    layerwise = _manifest_tensors(
        str(layerwise_dir), load_quant_manifest(str(layerwise_dir))
    )
    full = _manifest_tensors(full_dir, load_quant_manifest(full_dir))
    assert sorted(layerwise) == sorted(full)
    for name in sorted(layerwise):
        assert sorted(layerwise[name]) == sorted(full[name]), name
        for key in layerwise[name]:
            assert torch.equal(layerwise[name][key], full[name][key]), (name, key)


@pytest.mark.parametrize('algorithm, params', [('gptq', {}), ('awq', {'grids_num': 4})])
def test_the_layerwise_path_propagates_error_the_full_pipeline_does_not(
    tiny_checkpoint, tmp_path, monkeypatch, algorithm, params
):
    """The artifact must describe the deployed model, so the two paths differ."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    config = dict(
        WEIGHT_ONLY,
        algorithm={algorithm: params},
        batch_num=2,
        num_calibration_samples=2,
        max_seq_length=64,
    )
    layerwise_dir = tmp_path / 'layerwise'
    layerwise_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, dict(config), str(layerwise_dir))

    from amct_pytorch.classic.quantize_layerwise import data as _layerwise_data

    samples = _layerwise_data.load_calibration_samples(
        LayerwiseConfig.parse(dict(config)), tokenizer=None
    )
    full_dir = _run_full_pipeline(
        tiny_checkpoint, str(tmp_path / 'full'), config, samples
    )
    layerwise = _manifest_tensors(
        str(layerwise_dir), load_quant_manifest(str(layerwise_dir))
    )
    full = _manifest_tensors(full_dir, load_quant_manifest(full_dir))

    diverged = [
        name
        for name in sorted(layerwise)
        if any(
            not torch.equal(layerwise[name][k], full[name].get(k))
            for k in layerwise[name]
        )
    ]
    assert diverged, (
        'the two paths now agree everywhere, which means the layerwise path '
        'stopped solving each layer on the deployed output of the one before it'
    )
    # Both artifacts are still complete and reloadable: the divergence is in the
    # values, not in the unit set or the parameter names.
    assert sorted(layerwise) == sorted(full)


# ---- training settings (a gradient recipe's knobs) ------------------------


def test_training_settings_default_to_the_command_line_values():
    """Same recipe, same meaning: the two entry points share these defaults."""
    config = LayerwiseConfig.parse(dict(WEIGHT_ONLY))
    assert config.training['epochs'] == 15
    assert config.training['base_lr'] == 1e-5
    assert config.training['optimizer'] == 'adamw'


def test_a_calibration_recipe_may_carry_training_settings_it_never_reads():
    """Rejecting them would make one config file unusable for either recipe."""
    config = LayerwiseConfig.parse(dict(WEIGHT_ONLY, epochs=3, base_lr=2e-4))
    assert config.training['epochs'] == 3
    assert config.solver_kind == 'calibrate'


@pytest.mark.parametrize(
    'key, value, message',
    [
        ('epochs', 0, 'positive int'),
        ('epochs', True, 'positive int'),
        ('base_lr', -1e-5, 'positive number'),
        ('optimizer', '', 'non-empty str'),
    ],
)
def test_a_malformed_training_setting_names_itself(key, value, message):
    """The error must say which key, not "bad config"."""
    with pytest.raises(LayerwiseConfigError, match=message):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, **{key: value}))


def test_training_settings_reach_the_adapter_args():
    """The solver factory reads them off `args`, so they must be there."""
    config = LayerwiseConfig.parse(dict(WEIGHT_ONLY, epochs=4, base_lr=3e-4))
    args = config.adapter_args('/model', 'qwen3')
    assert args.epochs == 4
    assert args.base_lr == 3e-4
    assert args.optimizer == 'adamw'
    assert args.lr_scheduler == 'cosine'


def test_a_gradient_recipe_announces_its_training_settings(caplog):
    """The defaults match the CLI, and on some models they are too small."""
    from types import SimpleNamespace

    from amct_pytorch.classic.quantize_layerwise import pipeline as quantize_layerwise

    config = SimpleNamespace(
        trains=True,
        needs_activations=True,
        training={
            'optimizer': 'adamw',
            'base_lr': 1e-5,
            'epochs': 15,
            'lr_scheduler': 'cosine',
        },
    )
    runner = quantize_layerwise._LayerwiseRunner(
        SimpleNamespace(), config, SimpleNamespace()
    )
    with caplog.at_level('INFO'):
        runner._log_training_settings()
    assert 'lr=1e-05' in caplog.text
    assert 'effective optimizer lr=0.0001' in caplog.text
    assert 'epochs=15' in caplog.text
    assert 'measure it rather than assuming' in caplog.text


# ---- LAC (learnable activation clipping) ---------------------------------


def test_lac_trains_the_clip_and_writes_a_reloadable_artifact(
    tiny_checkpoint, tmp_path, monkeypatch, cpu_optimizer
):
    """LAC clips activations; the unit stores clip state plus weight scale."""
    from safetensors.torch import load_file

    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    config = dict(
        ACTIVATION_CONFIG,
        algorithm={'lac'},
        epochs=1,
        base_lr=5e-2,
    )
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    config['work_dir'] = str(work_dir)
    result_dir = tmp_path / 'lac'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    assert len(manifest['units']) == 14
    for entry in manifest['units']:
        assert entry['quant_module_type'] == 'GenericLinearQuant'
        keys = {tensor['key'] for tensor in entry['tensors']}
        assert keys == {
            'scale_w',
            'clip_factor_min',
            'clip_factor_max',
            'maxval',
            'minval',
        }, entry['layer_name']

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    entry = manifest['units'][0]
    tensors = load_file(os.path.join(str(result_dir), entry['file']))
    # Training moved at least one clip factor away from the 4.0 init.
    assert not torch.allclose(
        tensors['clip_factor_max'], torch.full_like(tensors['clip_factor_max'], 4.0)
    ) or not torch.allclose(
        tensors['clip_factor_min'], torch.full_like(tensors['clip_factor_min'], 4.0)
    )
    reload_quant_params(model, str(result_dir))
    reloaded = model.get_submodule(entry['layer_name'])
    assert type(reloaded).__name__ == 'GenericLinearQuant'
    assert torch.equal(reloaded.clip_factor_max, tensors['clip_factor_max'])
    inputs = torch.randn(2, reloaded.weight.shape[1], dtype=torch.bfloat16)
    assert reloaded(inputs).shape == (2, reloaded.weight.shape[0])


def test_lac_per_token_dynamic_omits_scale_d_and_reloads(
    tiny_checkpoint, tmp_path, monkeypatch, cpu_optimizer
):
    """A dynamic per-token recipe computes its token scale at inference."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    config = dict(ACTIVATION_CONFIG, algorithm={'lac'}, epochs=1, base_lr=5e-2)
    config['work_dir'] = str(work_dir)
    result_dir = tmp_path / 'lac_dyn'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    for entry in manifest['units']:
        keys = {tensor['key'] for tensor in entry['tensors']}
        assert keys == {
            'scale_w',
            'clip_factor_min',
            'clip_factor_max',
            'maxval',
            'minval',
        }, entry['layer_name']

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        tiny_checkpoint, torch_dtype=torch.bfloat16
    )
    reload_quant_params(model, str(result_dir))
    entry = manifest['units'][0]
    reloaded = model.get_submodule(entry['layer_name'])
    assert type(reloaded).__name__ == 'GenericLinearQuant'
    x = torch.randn(2, reloaded.weight.shape[1], dtype=reloaded.weight.dtype)
    assert reloaded(x).shape == (2, reloaded.weight.shape[0])


# ---- artifact purity and recipe logging -----------------------------------


def test_layerwise_artifact_has_no_training_state(
    tiny_checkpoint, tmp_path, monkeypatch, cpu_optimizer
):
    """FR001-025: a training recipe publishes deployable state only."""
    from safetensors.torch import load_file

    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    config = dict(
        WEIGHT_ONLY,
        algorithm={'lwc'},
        batch_num=2,
        num_calibration_samples=2,
        max_seq_length=16,
        epochs=1,
        work_dir=str(work_dir),
    )
    result_dir = tmp_path / 'lwc_pure'
    result_dir.mkdir()
    quantize_layerwise(tiny_checkpoint, config, str(result_dir))

    manifest = load_quant_manifest(str(result_dir))
    entry = manifest['units'][0]
    assert entry['quant_config']['algorithm'] == {'lwc': {}}
    assert set(entry['quant_config']) == {
        'algorithm',
        'batch_num',
        'inputs_cfg',
        'kvcache_cfg',
        'source_algorithm',
        'weights_cfg',
    }
    assert set(manifest) >= {'units'}
    for file_name in os.listdir(str(result_dir)):
        assert file_name in {MANIFEST_NAME} or file_name.endswith('.safetensors')
    for name in os.listdir(str(result_dir)):
        if name.endswith('.safetensors'):
            for key in load_file(os.path.join(str(result_dir), name)):
                assert key in {'weight', 'scale_w', 'offset_w'}


def test_the_resolved_recipe_is_logged_at_startup(
    tiny_checkpoint, tmp_path, monkeypatch, caplog
):
    """FR001-029: the translated recipe is printed once so a run is inspectable."""
    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    _fake_calibration_samples(monkeypatch)
    result_dir = tmp_path / 'recipe_log'
    result_dir.mkdir()
    with caplog.at_level('INFO'):
        quantize_layerwise(
            tiny_checkpoint,
            dict(STATIC_ACTIVATION_CONFIG, work_dir=str(tmp_path)),
            str(result_dir),
        )
    assert 'quantization recipe: algorithm=minmax' in caplog.text
    assert 'weights=int8 (strategy=channel, symmetric=True)' in caplog.text
    assert 'inputs=int8 (strategy=tensor, symmetric=True)' in caplog.text
    assert 'quant_dtype=int, w_bits=8, a_bits=8' in caplog.text


def test_overwrite_refusal_names_the_remedy(tiny_checkpoint, tmp_path):
    """FR001-026: the refusal tells the caller to provide a new output directory."""
    result_dir = tmp_path / 'out'
    result_dir.mkdir()
    (result_dir / MANIFEST_NAME).write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='refusing to overwrite or resume') as error:
        quantize(str(tiny_checkpoint), dict(WEIGHT_ONLY), str(result_dir))
    assert 'already contains AMCT quant result' in str(error.value)


def test_w4a8_fp16_checkpoint_is_accepted_by_the_source_dtype_gate(
    tiny_checkpoint, tmp_path, monkeypatch
):
    """W4A8 on a checkpoint declaring float16 selects layers like the full path."""
    model_config = {'model_type': 'qwen3', 'torch_dtype': 'float16'}
    config = {
        'quant_cfg': {
            'weights': {'type': 'int4', 'symmetric': True, 'strategy': 'channel'},
            'inputs': {'type': 'int8', 'symmetric': True, 'strategy': 'tensor'},
        },
        'algorithm': {'minmax'},
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config, model_config=model_config)
    assert parsed.model_dtype == torch.float16
    args = parsed.adapter_args('/model', 'qwen3')
    assert (args.quant_dtype, args.w_bits, args.a_bits) == ('int', 4, 8)
    # A bf16 checkpoint is still refused for W4A8, mirroring the
    # classic parser's fp16-only gate.
    with pytest.raises(
        LayerwiseConfigError, match='only supports original weight dtypes'
    ):
        LayerwiseConfig.parse(
            config, model_config={'model_type': 'qwen3', 'torch_dtype': 'bfloat16'}
        )


def test_deepcopying_layerwise_args_drops_the_adapter():
    """A deep copy must not clone the live adapter (model, tokenizer, stores)."""
    import copy

    from amct_pytorch.classic.quantize_layerwise.pipeline import _LayerwiseArgs

    class _UncopyableAdapter:
        def __deepcopy__(self, memo):
            raise AssertionError('the adapter must not be deep-copied')

        def __copy__(self):
            raise AssertionError('the adapter must not be shallow-copied')

    args = _LayerwiseArgs(algos=['lwc'], w_bits=4, _adapter=_UncopyableAdapter())
    args.quant_target = ['mlp']
    cloned = copy.deepcopy(args)
    assert cloned._adapter is None
    assert cloned.algos == ['lwc']
    assert cloned.w_bits == 4
    assert cloned.quant_target == ['mlp']


def test_deepcopying_shared_expert_args_does_not_clone_the_adapter():
    """build_no_algo_args deep-copies args on the CLI path, through this hook."""
    import copy

    from amct_pytorch.classic.quantize_layerwise.pipeline import _LayerwiseArgs

    class _UncopyableAdapter:
        def __deepcopy__(self, memo):
            raise AssertionError('the adapter must not be deep-copied')

    args = _LayerwiseArgs(algos=['lwc'], w_bits=4, _adapter=_UncopyableAdapter())
    cloned = copy.deepcopy(args)
    cloned.algos = []
    assert args.algos == ['lwc']
    assert cloned._adapter is None


# ---- review fixes: dtype gate, default algorithm, fuzzy inputs ------------


def test_fp32_checkpoint_is_refused_as_source_dtype():
    """fp32 would be silently cast to bf16; refuse it at parse time."""
    with pytest.raises(LayerwiseConfigError, match='only bfloat16 and float16'):
        LayerwiseConfig.parse(
            dict(WEIGHT_ONLY),
            model_config={'model_type': 'qwen3', 'torch_dtype': 'float32'},
        )


def test_unknown_checkpoint_dtype_is_refused_as_source_dtype():
    with pytest.raises(LayerwiseConfigError, match='only bfloat16 and float16'):
        LayerwiseConfig.parse(
            dict(WEIGHT_ONLY),
            model_config={'model_type': 'qwen3', 'torch_dtype': 'float64'},
        )


def test_weight_only_recipe_is_gated_by_the_source_dtype_table(monkeypatch):
    """Weight-only recipes also pass through ALLOWED_WEIGHT_DTYPES."""
    import amct_pytorch.common.utils.vars as vars_module

    monkeypatch.setitem(
        vars_module.ALLOWED_WEIGHT_DTYPES,
        'NOT_QUANTIZE int8',
        [torch.float16],
    )
    with pytest.raises(
        LayerwiseConfigError, match='only supports original weight dtypes'
    ):
        LayerwiseConfig.parse(
            dict(WEIGHT_ONLY),
            model_config={'model_type': 'qwen3', 'torch_dtype': 'bfloat16'},
        )


def test_missing_algorithm_resolves_to_explicit_minmax_and_is_validated():
    """Omitting ``algorithm`` must not bypass the parser and dtype rules."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int4', 'symmetric': True, 'strategy': 'channel'},
            'inputs': {'type': 'int8', 'symmetric': True, 'strategy': 'tensor'},
        },
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config)
    assert parsed.algorithm_names == ['minmax']
    assert parsed.adapter_args('/model', 'qwen3').algos == ['minmax']
    with pytest.raises(
        LayerwiseConfigError, match='only supports original weight dtypes'
    ):
        LayerwiseConfig.parse(
            config, model_config={'model_type': 'qwen3', 'torch_dtype': 'bfloat16'}
        )


def test_fuzzy_inputs_make_the_combination_an_activation_combination():
    """Fuzzy inputs must count when validating the dtype combination."""
    config = {
        'quant_cfg': {
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            '*attn*.inputs': {
                'type': 'int8',
                'symmetric': True,
                'strategy': 'tensor',
            },
        },
        'algorithm': {'smoothquant': {'smooth_strength': 0.5}},
        'device': 'cpu',
    }
    parsed = LayerwiseConfig.parse(config)
    assert parsed.algorithm_names == ['smoothquant']
    args = parsed.adapter_args('/model', 'qwen3')
    assert args.a_bits == 8
    assert args.input_strategy == 'tensor'


def test_deployment_only_model_types_are_named_in_the_error():
    from amct_pytorch.classic.quantize_layerwise.adapter import resolve_model_type

    with pytest.raises(ValueError, match='tensorwise deployment adapter'):
        resolve_model_type({'model_type': 'deepseek_v4_1'})


def test_quantize_from_an_fp16_directory_keeps_the_declared_dtype(tmp_path):
    """pipeline='full' on a path must honour config.json's dtype, not force bf16."""
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    directory = tmp_path / 'tiny_fp16'
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    Qwen3ForCausalLM(config).to(torch.float16).save_pretrained(directory)
    result_dir = tmp_path / 'fp16_full'
    result_dir.mkdir()
    quantized = quantize(
        str(directory),
        dict(_full_config(WEIGHT_ONLY), pipeline='full'),
        str(result_dir),
    )
    assert isinstance(quantized, nn.Module)
    assert next(quantized.parameters()).dtype == torch.float16
    assert load_quant_manifest(str(result_dir))['source_model'] == {
        'model_type': 'qwen3',
        'torch_dtype': 'float16',
    }


def test_full_pipeline_rejects_layerwise_only_calibration_algorithms():
    """minmax/smoothquant/awq would silently no-op on the full path."""
    from types import SimpleNamespace

    from amct_pytorch.quantization.modules.quant_base import WeightQuantizer

    for name in ('minmax', 'smoothquant', 'awq'):
        args = SimpleNamespace(
            quant_dtype='int',
            w_bits=8,
            block_size_col=128,
            scale_dtype='fp32',
            algos=[name],
            w_size=(16, 32),
        )
        with pytest.raises((KeyError, ValueError)):
            WeightQuantizer(args, w_bits=8)


def test_checkpoint_without_a_declared_dtype_is_refused():
    with pytest.raises(LayerwiseConfigError, match='declares neither'):
        LayerwiseConfig.parse(
            dict(WEIGHT_ONLY),
            model_config={'model_type': 'qwen3'},
        )


# ---- review follow-ups: canonical names, pipeline validation, multi-algo ----


def test_canonical_calibration_keys_and_aliases_map_once():
    """Canonical names are recommended; classic spellings remain aliases."""
    parsed = LayerwiseConfig.parse(
        dict(
            WEIGHT_ONLY,
            batch_num=4,
            batch_size=2,
            num_samples=8,
            seq_len=16,
        )
    )
    assert (
        parsed.batch_num,
        parsed.batch_size,
        parsed.num_samples,
        parsed.seq_len,
    ) == (
        4,
        2,
        8,
        16,
    )
    aliased = LayerwiseConfig.parse(
        dict(WEIGHT_ONLY, num_calibration_samples=8, max_seq_length=16)
    )
    assert (aliased.num_samples, aliased.seq_len) == (8, 16)
    args = aliased.adapter_args('/model', 'qwen3')
    assert (args.nsamples, args.seq_len, args.max_seq_length) == (8, 16, 16)


def test_canonical_key_and_alias_together_are_rejected():
    with pytest.raises(LayerwiseConfigError, match='name the same setting'):
        LayerwiseConfig.parse(
            dict(WEIGHT_ONLY, num_samples=8, num_calibration_samples=8)
        )
    with pytest.raises(LayerwiseConfigError, match='name the same setting'):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, seq_len=16, max_seq_length=16))


def test_layerwise_parse_rejects_a_non_layerwise_pipeline():
    with pytest.raises(
        LayerwiseConfigError, match="config.pipeline must be 'layerwise'"
    ):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, pipeline='full'))
    with pytest.raises(LayerwiseConfigError, match='config.pipeline must be one of'):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, pipeline='streaming'))


def test_full_pipeline_config_keeps_public_parser_behavior():
    """The full pipeline uses the public parser, which rejects unknown keys."""
    from amct_pytorch.algorithms import AlgorithmRegistry
    from amct_pytorch.common.config.parser import parse_config

    with pytest.raises(ValueError, match='does not support 1 field'):
        parse_config(
            nn.Linear(4, 4).to(torch.bfloat16),
            dict(_full_config(WEIGHT_ONLY), learing_rate=1e-5),
            AlgorithmRegistry,
        )


def test_fuzzy_kvcache_entry_is_rejected_like_the_global_one():
    config = {
        'quant_cfg': {
            'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
            '*.kvcache': {
                'enable_quant': True,
                'type': 'hifloat8',
                'symmetric': True,
                'strategy': 'tensor',
            },
        },
        'algorithm': {'minmax'},
        'device': 'cpu',
    }
    with pytest.raises(LayerwiseConfigError, match='fuzzy entry'):
        LayerwiseConfig.parse(config)


def test_adapter_args_use_the_fixed_recipe_constants():
    args = LayerwiseConfig.parse(WEIGHT_ONLY).adapter_args('/model', 'qwen3')
    assert args.k_size == 128
    assert args.block_size_col == 128
    assert args.granularity == 'block'
    assert args.start_block_idx == 0
    assert args.end_block_idx == 0
    assert args.layerwise is True


def test_multi_algorithm_map_follows_the_classic_src_op_rules():
    """Classic allows several algorithms only when their src_ops do not clash."""
    with pytest.raises(ValueError, match='One src_op only support one algorithm'):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, algorithm={'minmax', 'gptq'}))


def test_multi_algorithm_recipe_builds_a_combined_quant_config():
    from amct_pytorch.classic.quantize_layerwise.artifact_export import (
        normalize_layer_quant_config,
    )

    config = normalize_layer_quant_config(
        {
            'weights_cfg': {
                'quant_type': 'int8',
                'symmetric': True,
                'strategy': 'channel',
            },
            'inputs_cfg': {'enable_quant': False},
            'kvcache_cfg': {'enable_quant': False},
        },
        batch_num=2,
        source_algorithm=['minmax', 'gptq'],
        algorithm_params={'minmax': {}, 'gptq': {}},
    )
    assert set(config['algorithm']) == {'minmax', 'gptq'}
    assert config['source_algorithm'] == ['minmax', 'gptq']


def test_packed_moe_experts_stay_float_while_attention_is_quantized(
    tmp_path,
):
    """A layer with packed routed experts still quantizes its attention."""
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig

    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    directory = tmp_path / 'tiny_qwen3_moe'
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        num_experts=2,
        num_experts_per_tok=1,
    )
    AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(
        directory
    )
    _write_tokenizer(str(directory))
    result_dir = tmp_path / 'moe_out'
    result_dir.mkdir()
    quantize_layerwise(str(directory), dict(WEIGHT_ONLY), str(result_dir))
    names = [
        entry['layer_name'] for entry in load_quant_manifest(str(result_dir))['units']
    ]
    assert names == [
        'model.layers.0.self_attn.k_proj',
        'model.layers.0.self_attn.o_proj',
        'model.layers.0.self_attn.q_proj',
        'model.layers.0.self_attn.v_proj',
    ]


def test_gptq_reads_group_size_and_dtype_from_the_layer_recipe():
    """The layer recipe is injected after construction; GPTQ must not cache it."""
    from types import SimpleNamespace

    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        WeightAlgoContext,
    )
    from amct_pytorch.classic.quantize_layerwise.algorithms.gptq import GPTQ

    linear = nn.Linear(64, 4)
    args = SimpleNamespace(quant_dtype='int', w_size=(4, 64))
    context = WeightAlgoContext(ori_module=linear, layer_name='l')
    gptq = GPTQ(args, 8, context=context)
    assert (gptq.wts_type, gptq.group_size) == ('int8', None)
    context.quant_config = {
        'weights_cfg': {
            'quant_type': 'int4',
            'group_size': 32,
            'symmetric': True,
            'strategy': 'group',
        },
        'inputs_cfg': {'enable_quant': False},
        'batch_num': 1,
        'algorithm': {'gptq': {}},
    }
    assert (gptq.wts_type, gptq.group_size) == ('int4', 32)
    gptq.is_observe = True
    gptq.observe_input(torch.randn(1, 10, 64))
    out = gptq.quantize(linear.weight.data, None)
    assert out.shape == linear.weight.shape


def test_qwen3_5_moe_text_only_layerwise_keeps_routed_experts_float(tmp_path):
    """Packed routed experts stay float; attention and shared experts quantize."""
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeTextConfig,
    )

    from amct_pytorch.classic.quantize_layerwise import quantize_layerwise

    directory = tmp_path / 'tiny_qwen3_5_moe'
    config = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        num_experts=2,
        moe_intermediate_size=16,
        n_shared_experts=1,
        layer_types=['full_attention'],
    )
    AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(
        directory
    )
    _write_tokenizer(str(directory))
    result_dir = tmp_path / 'qwen3_5_moe_out'
    result_dir.mkdir()
    quantize_layerwise(str(directory), dict(WEIGHT_ONLY), str(result_dir))
    names = [
        entry['layer_name'] for entry in load_quant_manifest(str(result_dir))['units']
    ]
    assert names == [
        'model.layers.0.mlp.shared_expert.down_proj',
        'model.layers.0.mlp.shared_expert.gate_proj',
        'model.layers.0.mlp.shared_expert.up_proj',
        'model.layers.0.mlp.shared_expert_gate',
        'model.layers.0.self_attn.k_proj',
        'model.layers.0.self_attn.o_proj',
        'model.layers.0.self_attn.q_proj',
        'model.layers.0.self_attn.v_proj',
    ]
    assert not any('mlp.experts' in name for name in names)
