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

from amct_pytorch.algorithms import AlgorithmRegistry
from amct_pytorch.common.utils.vars import ALGORITHM_SUPPORTED_QUANT_TYPE_COMB

__all__ = [
    'build_calibration_module',
    'ensure_classic_registrations',
    'normalize_layer_quant_config',
    'resolve_artifact_algorithm_name',
    'resolve_artifact_algorithm_names',
    'unsupported_algorithm_reason',
]

# Algorithms with no deploy-side artifact entry point.
_UNSUPPORTED_SOURCE_ALGORITHMS = {
    'auto_smooth': (
        "its smoothing strength is searched block by block and has no per-Linear "
        "artifact form; use the command-line pipeline"
    ),
    'flatquant': (
        "structure-transform algorithms keep their parameters outside the Linear "
        "modules, so they cannot be split into per-Linear artifacts"
    ),
    'learnable_had': (
        "structure-transform algorithms keep their parameters outside the Linear "
        "modules, so they cannot be split into per-Linear artifacts"
    ),
}


def unsupported_algorithm_reason(name):
    """Return why this pipeline cannot store ``name``, or ``None`` if it can."""
    return _UNSUPPORTED_SOURCE_ALGORITHMS.get(name)


def resolve_artifact_algorithm_name(source_algorithm):
    """Return the classic algorithm name an artifact records for a recipe."""
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        classic_algorithm_name,
        register_algorithms,
    )

    reason = unsupported_algorithm_reason(source_algorithm)
    if reason is not None:
        raise ValueError(
            "algorithm '{}' is out of scope: {}.".format(source_algorithm, reason)
        )
    if source_algorithm is not None and not isinstance(source_algorithm, str):
        raise TypeError(
            "source_algorithm must be a str or None, got {}.".format(
                type(source_algorithm).__name__
            )
        )
    if source_algorithm is None:
        return 'minmax'

    register_algorithms()
    try:
        return classic_algorithm_name(source_algorithm)
    except KeyError as error:
        raise ValueError(
            "algorithm '{}' is not registered in ALGO_REGISTRY, so it has no "
            'classic artifact equivalent.'.format(source_algorithm)
        ) from error


def resolve_artifact_algorithm_names(source_algorithm):
    """Resolve a recipe's algorithm names (single or list) to artifact names."""
    if source_algorithm is None:
        return ['minmax']
    if isinstance(source_algorithm, str):
        return [resolve_artifact_algorithm_name(source_algorithm)]
    if not isinstance(source_algorithm, (list, tuple)):
        raise TypeError(
            "source_algorithm must be a str, list of str, or None, got {}.".format(
                type(source_algorithm).__name__
            )
        )
    if not source_algorithm:
        raise ValueError('source_algorithm must not be an empty list.')
    names = []
    for name in source_algorithm:
        if not isinstance(name, str):
            raise TypeError(
                "source_algorithm entries must be str, got {}.".format(
                    type(name).__name__
                )
            )
        names.append(resolve_artifact_algorithm_name(name))
    if len(set(names)) != len(names):
        raise ValueError(
            'source_algorithm resolves to duplicate artifact algorithm(s): {}.'.format(
                names
            )
        )
    return names


def _quant_type_combo(weights_cfg, inputs_cfg):
    """Reuse the full-pipeline combination table so both entry points agree."""
    weight_type = weights_cfg['quant_type']
    if inputs_cfg is None:
        return 'NOT_QUANTIZE ' + weight_type
    return '{} {}'.format(inputs_cfg['quant_type'], weight_type)


def _check_algorithm_combination(weights_cfg, inputs_cfg, artifact_algorithm):
    combo = _quant_type_combo(weights_cfg, inputs_cfg)
    supported = ALGORITHM_SUPPORTED_QUANT_TYPE_COMB.get(combo)
    if supported is None:
        raise ValueError(
            "quantization type combination '{}' is not supported; supported "
            "combinations: {}.".format(
                combo, ', '.join(sorted(ALGORITHM_SUPPORTED_QUANT_TYPE_COMB))
            )
        )
    if artifact_algorithm not in supported:
        raise ValueError(
            "algorithm '{}' is not supported for quantization type combination "
            "'{}'; supported algorithms for this combination: {}.".format(
                artifact_algorithm, combo, ', '.join(supported)
            )
        )


def normalize_layer_quant_config(
    layer_config, batch_num, source_algorithm=None, algorithm_params=None
):
    """Build the artifact ``quant_config`` for one quantized Linear."""
    if not isinstance(layer_config, dict):
        raise TypeError(
            "layer_config must be a dict produced by the classic config parser, "
            "got {}.".format(type(layer_config).__name__)
        )
    if not isinstance(batch_num, int) or isinstance(batch_num, bool) or batch_num <= 0:
        raise ValueError(
            "batch_num must be a positive int, got {!r}.".format(batch_num)
        )

    weights_cfg = layer_config.get('weights_cfg')
    if not isinstance(weights_cfg, dict) or not weights_cfg:
        raise ValueError(
            "layer_config has no weight quantization settings; a layer without "
            "'weights_cfg' is not quantized and must be skipped before this point."
        )

    inputs_cfg = layer_config.get('inputs_cfg')
    if inputs_cfg is None:
        inputs_cfg = {'enable_quant': False}
    elif not isinstance(inputs_cfg, dict):
        raise TypeError(
            "layer_config['inputs_cfg'] must be a dict or None, got {}.".format(
                type(inputs_cfg).__name__
            )
        )

    multi = isinstance(source_algorithm, (list, tuple))
    if multi:
        names = list(source_algorithm)
        if not names:
            raise ValueError('source_algorithm must not be an empty list.')
        artifact_names = resolve_artifact_algorithm_names(names)
        algorithm_entries = {}
        for name, artifact_algorithm in zip(names, artifact_names):
            if isinstance(algorithm_params, dict) and name in algorithm_params:
                params = algorithm_params[name]
            elif (
                isinstance(algorithm_params, dict)
                and artifact_algorithm in algorithm_params
            ):
                params = algorithm_params[artifact_algorithm]
            else:
                params = {}
            algorithm_entries[artifact_algorithm] = _artifact_algorithm_params(
                artifact_algorithm, params
            )
        inputs = None if inputs_cfg.get('enable_quant') is False else inputs_cfg
        for artifact_algorithm in artifact_names:
            _check_algorithm_combination(weights_cfg, inputs, artifact_algorithm)
    else:
        artifact_algorithm = resolve_artifact_algorithm_name(source_algorithm)
        _check_algorithm_combination(
            weights_cfg,
            None if inputs_cfg.get('enable_quant') is False else inputs_cfg,
            artifact_algorithm,
        )
        algorithm_entries = {
            artifact_algorithm: _artifact_algorithm_params(
                artifact_algorithm, algorithm_params
            )
        }

    quant_config = {
        'batch_num': batch_num,
        'weights_cfg': dict(weights_cfg),
        'inputs_cfg': dict(inputs_cfg),
        'kvcache_cfg': {'enable_quant': False},
        'algorithm': algorithm_entries,
    }
    if source_algorithm is not None:
        # Traceability only; reload reads 'algorithm'.
        quant_config['source_algorithm'] = (
            list(source_algorithm) if multi else source_algorithm
        )
    return quant_config


# Settings the reloaded module reads back from its algorithm entry.
_REQUIRED_ALGORITHM_PARAMS = {
    'awq': ('grids_num',),
    'smoothquant': ('smooth_strength',),
}


def _artifact_algorithm_params(artifact_algorithm, algorithm_params):
    """Return the settings the artifact must carry for ``artifact_algorithm``."""
    if algorithm_params is None:
        algorithm_params = {}
    if not isinstance(algorithm_params, dict):
        raise TypeError(
            'algorithm_params must be a dict or None, got {}.'.format(
                type(algorithm_params).__name__
            )
        )
    required = _REQUIRED_ALGORITHM_PARAMS.get(artifact_algorithm, ())
    missing = sorted(key for key in required if key not in algorithm_params)
    if missing:
        raise ValueError(
            "algorithm '{}' stores settings the reloaded module reads back, but "
            "{} are missing; the artifact could not be calibrated from "
            'again.'.format(artifact_algorithm, missing)
        )
    return dict(algorithm_params)


def artifact_algorithms():
    """Every classic algorithm name this pipeline can store, sorted."""
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        register_algorithms,
        resolvable_artifact_algorithms,
    )

    register_algorithms()
    return resolvable_artifact_algorithms()


def ensure_classic_registrations():
    """Assert every artifact algorithm resolves to a reloadable classic module."""
    problems = []
    for artifact_algorithm in artifact_algorithms():
        sources = AlgorithmRegistry.algo.get(artifact_algorithm)
        if not sources:
            problems.append(
                "algorithm '{}' is not registered in the classic registry".format(
                    artifact_algorithm
                )
            )
            continue
        quant_cls = sources.get('Linear')
        if quant_cls is None:
            problems.append(
                "algorithm '{}' has no quantize module for source type 'Linear'".format(
                    artifact_algorithm
                )
            )
            continue
        for attribute in ('supports_quant_result', 'load_quant_params'):
            if not getattr(quant_cls, attribute, None):
                problems.append(
                    "{} declares no {}; its artifacts could not be reloaded".format(
                        quant_cls.__name__, attribute
                    )
                )
        deploy_ops = AlgorithmRegistry.quant_to_deploy.get(quant_cls)
        if not deploy_ops:
            problems.append(
                "{} has no deploy module registered, so convert() could not "
                "replace the layer".format(quant_cls.__name__)
            )
    if problems:
        raise RuntimeError(
            'layerwise quantization cannot persist its results: '
            + '; '.join(problems)
            + '.'
        )


def build_calibration_module(linear, layer_name, quant_config):
    """Instantiate the classic calibration module for one Linear of an artifact."""
    algorithms = list(quant_config['algorithm'])
    if not algorithms:
        raise ValueError(
            "quant_config of layer '{}' must name at least one algorithm, "
            "got {}.".format(layer_name, algorithms)
        )
    resolved_classes = []
    for algorithm in algorithms:
        sources = AlgorithmRegistry.algo.get(algorithm)
        if not sources:
            raise ValueError(
                "algorithm '{}' is not registered in the classic registry; run "
                "ensure_classic_registrations() first.".format(algorithm)
            )
        quant_cls = sources.get('Linear')
        if quant_cls is None:
            raise ValueError(
                "algorithm '{}' has no quantize module for source type 'Linear' "
                "(layer '{}').".format(algorithm, layer_name)
            )
        resolved_classes.append(quant_cls)
    if len({cls for cls in resolved_classes}) != 1:
        raise ValueError(
            "quant_config of layer '{}' names algorithms {} that resolve to "
            "different classes; it must name exactly one algorithm or algorithms "
            "that share one reload class.".format(layer_name, algorithms)
        )
    return resolved_classes[0](linear, layer_name, quant_config)
