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

import os
from types import SimpleNamespace

import torch

from amct_pytorch.algorithms import AlgorithmRegistry
from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY
from amct_pytorch.common.config.fields import QuantConfig
from amct_pytorch.common.utils.vars import ALGORITHM_SUPPORTED_QUANT_TYPE_COMB
from amct_pytorch.quantization.bit_policy import BitPolicy

__all__ = [
    'LayerwiseConfig',
    'LayerwiseConfigError',
    'effective_inputs_value',
    'resolve_calibration_shape',
    'resolve_device',
    'resolve_model_dtype',
    'resolve_quant_result_dir',
]

# Classic quant type -> (CLI dtype name, bit width).
_QUANT_DTYPE_MAP = {
    'int4': ('int', 4),
    'int8': ('int', 8),
    'mxfp4_e2m1': ('mxfp', 4),
    'mxfp8_e4m3fn': ('mxfp', 8),
    'hifloat8': ('hifp', 8),
    'float8_e4m3fn': ('fp', 8),
    'float4_e2m1': ('fp', 4),
}

# Config keys accepted by the layerwise pipeline; anything else is rejected.
# ``batch_num``, ``batch_size``, ``num_samples`` and ``seq_len`` are the
# canonical names (the same ones ``LayerwiseConfig`` exposes); the classic
# spellings ``num_calibration_samples`` and ``max_seq_length`` are kept as
# explicit compatibility aliases and mapped once at the parse boundary.
_ALLOWED_KEYS = frozenset(
    {
        'pipeline',
        'batch_num',
        'batch_size',
        'num_samples',
        'seq_len',
        'num_calibration_samples',
        'max_seq_length',
        'work_dir',
        'dataset',
        'device',
        'trust_remote_code',
        'skip_layers',
        'algorithm',
        'quant_cfg',
        'seed',
    }
)

#: Compatibility aliases accepted in user config; mapped to canonical keys.
_CONFIG_KEY_ALIASES = {
    'num_calibration_samples': 'num_samples',
    'max_seq_length': 'seq_len',
}

_DEFAULT_BATCH_NUM = 128
_DEFAULT_BATCH_SIZE = 1
_DEFAULT_SEQ_LEN = 4096
#: Default device when the config names none.
_DEFAULT_DEVICE = 'npu:0'
#: Output directory of a layerwise run when the caller names none.
_DEFAULT_QUANT_RESULT_DIR = './quant_result'

#: Default sampling seed, matching the CLI's --seed default.
_DEFAULT_SEED = 42

# Fixed recipe handed to the CLI adapters. These values are not user settings:
# the layerwise runner owns block iteration (start/end block idx are ignored by
# it), granularity is always block, and k_size / block_size_col are the block
# sizes the quantized dtype modules and structure transforms are built with.
_FIXED_ADAPTER_ARGS = {
    'k_size': 128,
    'block_size_col': 128,
    'granularity': 'block',
    'start_block_idx': 0,
    'end_block_idx': 0,
}


def resolve_model_dtype(model_config, *, allow_float32=False):
    """Source dtype the checkpoint declares; reject unsupported declarations."""
    if model_config is None:
        return torch.bfloat16
    if not isinstance(model_config, dict):
        raise LayerwiseConfigError(
            'model_config must be a dict or None, got {}.'.format(
                type(model_config).__name__
            )
        )
    raw = model_config.get('torch_dtype') or model_config.get('dtype')
    if raw is None:
        raise LayerwiseConfigError(
            "the checkpoint config.json declares neither 'torch_dtype' nor "
            "'dtype'; layerwise quantization cannot infer the source dtype."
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
    raise LayerwiseConfigError(
        "the checkpoint config.json declares torch_dtype {!r}; layerwise "
        'quantization supports only bfloat16 and float16 source checkpoints.'.format(
            raw
        )
    )


class LayerwiseConfigError(ValueError):
    """Raised for a config the layerwise pipeline cannot honour."""


def _enabled_input_value(value):
    """Return an enabled activation settings dict, or ``None`` when disabled."""
    if not isinstance(value, dict) or value.get('enable_quant') is False:
        return None
    return value


def _effective_inputs_field(quant_cfg):
    """Return the activation field that applies, falling back to fuzzy inputs."""
    from amct_pytorch.common.config.fields import InputsCfgField

    inputs_field = quant_cfg.inputs_cfg
    if _enabled_input_value(inputs_field.get_value()) is not None:
        return inputs_field
    for entry in quant_cfg.fuzzy_configs.get('inputs') or ():
        candidate = InputsCfgField(entry['config'])
        if _enabled_input_value(candidate.get_value()) is not None:
            return candidate
    return InputsCfgField({'enable_quant': False})


def effective_inputs_value(quant_cfg):
    """Return the enabled activation settings dict, fuzzy inputs included."""
    return _enabled_input_value(_effective_inputs_field(quant_cfg).get_value())


def _effective_weights_field(quant_cfg):
    """Return the weight field that applies, falling back to fuzzy weights."""
    from amct_pytorch.common.config.fields import WeightsCfgField

    weights_field = quant_cfg.weights_cfg
    if weights_field.get_value() is not None:
        return weights_field
    for entry in quant_cfg.fuzzy_configs.get('weights') or ():
        candidate = WeightsCfgField(entry['config'])
        if candidate.get_value() is not None:
            return candidate
    return weights_field


def _effective_recipe_fields(quant_cfg):
    """Return ``(weights_field, inputs_field, combo)`` for the effective recipe."""
    weights_field = _effective_weights_field(quant_cfg)
    inputs_field = _effective_inputs_field(quant_cfg)
    weights_value = weights_field.get_value()
    inputs_value = _enabled_input_value(inputs_field.get_value())
    if weights_value is None:
        combo = 'NOT_QUANTIZE None'
    elif inputs_value is None:
        combo = 'NOT_QUANTIZE ' + weights_value['quant_type']
    else:
        combo = '{} {}'.format(inputs_value['quant_type'], weights_value['quant_type'])
    return weights_field, inputs_field, combo


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LayerwiseConfigError(
            'config.{} must be a positive int, got {!r}.'.format(name, value)
        )
    return value


def resolve_device(device):
    """Return the device a layerwise run computes on."""
    if device is not None:
        if not isinstance(device, str) or not device.strip():
            raise LayerwiseConfigError(
                'config.device must be a non-empty str or None, got {!r}.'.format(
                    device
                )
            )
        return device
    try:
        import torch  # noqa: F401  the npu namespace lives on torch
        import torch_npu  # noqa: F401  registers the npu backend

        available = bool(torch.npu.is_available())
    except Exception:  # torch_npu absent, or a driver that cannot answer
        available = False
    if not available:
        raise LayerwiseConfigError(
            'layerwise quantization probes for an NPU because it loads and '
            'frees one layer at a time, and this machine reports no usable one. '
            "Set config.device explicitly to run anyway; 'cpu' is accepted but "
            'far slower.'
        )
    return _DEFAULT_DEVICE


def resolve_quant_result_dir(quant_result_dir):
    """Return the directory a layerwise run writes its quant result into."""
    directory = (
        _DEFAULT_QUANT_RESULT_DIR if quant_result_dir is None else quant_result_dir
    )
    if not isinstance(directory, str) or not directory.strip():
        raise LayerwiseConfigError(
            'quant_result_dir must be a non-empty str or None, got {!r}.'.format(
                quant_result_dir
            )
        )
    directory = os.path.abspath(os.path.expanduser(directory))
    if not os.path.isdir(directory) and os.path.lexists(directory):
        raise LayerwiseConfigError(
            "quant_result_dir '{}' is a file, not a directory.".format(directory)
        )
    return directory


def _canonical_calibration_keys(config):
    """Map compatibility aliases onto the canonical calibration keys."""
    canonical = {}
    for key in (
        'batch_num',
        'batch_size',
        'num_samples',
        'num_calibration_samples',
    ):
        if key not in config:
            continue
        target = _CONFIG_KEY_ALIASES.get(key, key)
        if target in canonical:
            raise LayerwiseConfigError(
                'config.{} and config.{} name the same setting; keep '
                'config.{} only.'.format(key, target, target)
            )
        canonical[target] = config[key]
    return canonical


def resolve_calibration_shape(config):
    """Resolve ``(batch_num, batch_size, num_samples)`` from the shape keys.

    ``num_samples == batch_size * batch_num``; giving two derives the third.
    The classic aliases ``num_calibration_samples`` and ``max_seq_length`` are
    accepted and mapped to ``num_samples`` / ``seq_len`` respectively.
    """
    provided = {
        name: _positive_int(value, name)
        for name, value in _canonical_calibration_keys(config).items()
    }
    if not provided:
        return (
            _DEFAULT_BATCH_NUM,
            _DEFAULT_BATCH_SIZE,
            (_DEFAULT_BATCH_NUM * _DEFAULT_BATCH_SIZE),
        )
    if len(provided) == 3:
        batch_num = provided['batch_num']
        batch_size = provided['batch_size']
        samples = provided['num_samples']
        if samples != batch_num * batch_size:
            raise LayerwiseConfigError(
                'config.num_samples must equal batch_size * batch_num, '
                'got {} != {} * {}.'.format(samples, batch_size, batch_num)
            )
        return batch_num, batch_size, samples
    if len(provided) == 1:
        name, value = next(iter(provided.items()))
        if name == 'batch_size':
            if _DEFAULT_BATCH_NUM % value:
                raise LayerwiseConfigError(
                    'the default batch_num {} must be divisible by '
                    'batch_size {}.'.format(_DEFAULT_BATCH_NUM, value)
                )
            return _DEFAULT_BATCH_NUM, value, _DEFAULT_BATCH_NUM * value
        return value, _DEFAULT_BATCH_SIZE, value
    # Two keys: the third is derived from ``samples == batch_size * batch_num``.
    batch_num = provided.get('batch_num')
    batch_size = provided.get('batch_size')
    samples = provided.get('num_samples')
    if samples is None:
        return batch_num, batch_size, batch_num * batch_size
    if batch_num is None:
        if samples % batch_size:
            raise LayerwiseConfigError(
                'config.num_samples {} must be divisible by batch_size {}.'.format(
                    samples, batch_size
                )
            )
        return samples // batch_size, batch_size, samples
    if samples % batch_num:
        raise LayerwiseConfigError(
            'config.num_samples {} must be divisible by batch_num {}.'.format(
                samples, batch_num
            )
        )
    return batch_num, samples // batch_num, samples


def quant_dtype_and_bits(quant_type, role):
    """Map a classic quant type to ``(CLI dtype name, bit width)``."""
    try:
        return _QUANT_DTYPE_MAP[quant_type]
    except KeyError:
        raise LayerwiseConfigError(
            "quant_cfg.{}.type '{}' is not supported by layerwise "
            'quantization; supported types: {}.'.format(
                role, quant_type, ', '.join(sorted(_QUANT_DTYPE_MAP))
            )
        ) from None


class LayerwiseConfig:
    """A validated layerwise config: everything downstream needs, nothing else."""

    def __init__(
        self,
        parsed,
        batch_num,
        batch_size,
        num_samples,
        algorithm_names,
        device,
        seq_len,
        trust_remote_code,
        dataset,
        data_dir,
        work_dir,
        seed=None,
        model_dtype=None,
    ):
        self.parsed = parsed
        self.batch_num = batch_num
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.algorithm_names = algorithm_names
        self.device = device
        self.seq_len = seq_len
        self.trust_remote_code = trust_remote_code
        self.dataset = dataset
        self.data_dir = data_dir
        self.work_dir = work_dir
        # Drives calibration sampling and the global RNG.
        self.seed = _DEFAULT_SEED if seed is None else seed
        self.model_dtype = model_dtype or torch.bfloat16

    @property
    def quant_cfg(self):
        return self.parsed.quant_cfg

    @property
    def skip_layers(self):
        return set(self.parsed.skip_layers.skip_layers)

    @property
    def activation_enabled(self):
        return effective_inputs_value(self.quant_cfg) is not None

    @property
    def artifact_algorithm(self):
        """The classic name an artifact records for a single-algorithm recipe."""
        from amct_pytorch.classic.quantize_layerwise.artifact_export import (
            resolve_artifact_algorithm_name,
        )

        if len(self.algorithm_names) > 1:
            raise LayerwiseConfigError(
                'a recipe with several algorithms ({}) has no single artifact '
                'algorithm; use artifact_algorithms.'.format(list(self.algorithm_names))
            )
        return resolve_artifact_algorithm_name(self.source_algorithm)

    @property
    def artifact_algorithms(self):
        """The classic names this recipe's units record, in recipe order."""
        from amct_pytorch.classic.quantize_layerwise.artifact_export import (
            resolve_artifact_algorithm_names,
        )

        if len(self.algorithm_names) <= 1:
            return [self.artifact_algorithm]
        return resolve_artifact_algorithm_names(list(self.algorithm_names))

    @property
    def source_algorithm(self):
        """The first classic algorithm name, or ``None`` for plain min/max."""
        return self.algorithm_names[0] if self.algorithm_names else None

    @property
    def algorithm_params(self):
        """The first recipe algorithm's settings, as the classic parser resolved them."""
        if not self.algorithm_names:
            return {}
        value = self.parsed.algorithm.get_value()['algorithm']
        return dict(value.get(self.source_algorithm) or {})

    @property
    def algorithm_params_by_name(self):
        """Every recipe algorithm's settings, keyed by recipe name."""
        value = self.parsed.algorithm.get_value()['algorithm']
        return {name: dict(value.get(name) or {}) for name in self.algorithm_names}

    def layer_config(self, layer_name):
        """Resolve the quant config of one layer, honouring fuzzy overrides."""
        return self.parsed.get_layer_config(layer_name)

    def artifact_quant_config(self, layer_config):
        """Build the artifact ``quant_config`` for one layer."""
        from amct_pytorch.classic.quantize_layerwise.artifact_export import (
            normalize_layer_quant_config,
        )

        if len(self.algorithm_names) > 1:
            return normalize_layer_quant_config(
                layer_config,
                self.batch_num,
                list(self.algorithm_names),
                self.algorithm_params_by_name,
            )
        return normalize_layer_quant_config(
            layer_config,
            self.batch_num,
            self.source_algorithm,
            self.algorithm_params,
        )

    @classmethod
    def parse(cls, config, model_config=None):
        """Validate ``config`` and return the resolved recipe."""
        if config is None:
            raise TypeError('layerwise config must be a dict, got None.')
        if not isinstance(config, dict):
            raise TypeError(
                'layerwise config must be a dict, got {}.'.format(type(config).__name__)
            )
        from amct_pytorch.common.config.parser import (
            find_unknown_config_keys,
            resolve_pipeline,
        )

        unknown = find_unknown_config_keys(config, _ALLOWED_KEYS)
        if unknown:
            raise LayerwiseConfigError(
                'layerwise config does not support {} field(s): {}; supported '
                'fields: {}.'.format(
                    len(unknown),
                    ', '.join(repr(key) for key in unknown),
                    ', '.join(sorted(_ALLOWED_KEYS)),
                )
            )
        requested_pipeline = config.get('pipeline')
        if requested_pipeline is None:
            pipeline = 'layerwise'
        else:
            try:
                pipeline = resolve_pipeline(None, config)
            except ValueError as error:
                raise LayerwiseConfigError(str(error)) from None
        if pipeline != 'layerwise':
            raise LayerwiseConfigError(
                "config.pipeline must be 'layerwise' for layerwise quantization, "
                'got {!r}; dispatch through quantize() to run the full '
                'pipeline.'.format(config.get('pipeline'))
            )
        config = cls._canonical_config(config)

        if 'algorithm' not in config or config['algorithm'] in (None, {}, set(), ()):
            # Resolve the implicit default to an explicit minmax so it goes
            # through the same validation as a user-written algorithm.
            config = dict(config, algorithm={'minmax'})
        parsed = QuantConfig(config, AlgorithmRegistry)
        cls._validate_quant_cfg(parsed)
        algorithm_names = cls._resolve_algorithm_names(parsed)
        cls._validate_parser_rules(parsed, algorithm_names)
        cls._validate_against_source_dtype(parsed, model_config)

        batch_num, batch_size, num_samples = resolve_calibration_shape(config)
        device = resolve_device(config.get('device'))
        seq_len = _positive_int(config.get('seq_len', _DEFAULT_SEQ_LEN), 'seq_len')
        trust_remote_code = config.get('trust_remote_code', False)
        if not isinstance(trust_remote_code, bool):
            raise TypeError(
                'config.trust_remote_code must be bool, got {}.'.format(
                    type(trust_remote_code).__name__
                )
            )

        work_dir = config.get('work_dir')
        if work_dir is not None and (
            not isinstance(work_dir, str) or not work_dir.strip()
        ):
            raise LayerwiseConfigError(
                'config.work_dir must be a non-empty str or None, got {!r}.'.format(
                    work_dir
                )
            )
        data_dir = os.path.join(work_dir, 'ptq_data') if work_dir else None

        seed = config.get('seed', _DEFAULT_SEED)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise LayerwiseConfigError(
                'config.seed must be a non-negative int, got {!r}.'.format(seed)
            )

        return cls(
            parsed=parsed,
            batch_num=batch_num,
            batch_size=batch_size,
            num_samples=num_samples,
            algorithm_names=algorithm_names,
            device=device,
            seq_len=seq_len,
            trust_remote_code=trust_remote_code,
            dataset=config.get('dataset'),
            data_dir=data_dir,
            work_dir=work_dir,
            seed=seed,
            model_dtype=resolve_model_dtype(model_config),
        )

    @staticmethod
    def _canonical_config(config):
        """Map compatibility aliases onto canonical keys, rejecting conflicts."""
        canonical = {}
        for key, value in config.items():
            target = _CONFIG_KEY_ALIASES.get(key, key)
            if target in canonical:
                alias = next(
                    source
                    for source, mapped in _CONFIG_KEY_ALIASES.items()
                    if mapped == target and source in config
                )
                raise LayerwiseConfigError(
                    'config.{} and config.{} name the same setting; keep '
                    'config.{} only.'.format(alias, target, target)
                )
            canonical[target] = value
        return canonical

    @staticmethod
    def _activation_configured(quant_cfg):
        from amct_pytorch.common.config.fields import InputsCfgField

        inputs = quant_cfg.inputs_cfg
        if bool(inputs.quant_input) and inputs.get_value() is not None:
            return True
        for entry in quant_cfg.fuzzy_configs.get('inputs', ()):
            parsed = InputsCfgField(entry['config'])
            if parsed.quant_input and parsed.get_value() is not None:
                return True
        return False

    @staticmethod
    def _validate_against_source_dtype(parsed, model_config):
        """Reject a recipe whose selected layers the source dtype forbids."""
        if model_config is None:
            return
        raw_dtype = (
            model_config.get('torch_dtype') or model_config.get('dtype')
            if isinstance(model_config, dict)
            else None
        )
        from amct_pytorch.common.utils.vars import ALLOWED_WEIGHT_DTYPES

        dtype = resolve_model_dtype(model_config)
        quant_cfg = parsed.quant_cfg
        weights_field, _, combo = _effective_recipe_fields(quant_cfg)
        if weights_field.get_value() is None:
            return
        allowed = ALLOWED_WEIGHT_DTYPES.get(combo)
        if not allowed:
            return
        # W4A8 (``int8 int4``) stays fp16-only for every algorithm.
        allowed_for_algo = allowed[:1] if combo == 'int8 int4' else allowed
        for name in parsed.algorithm.names:
            if dtype not in allowed_for_algo:
                raise LayerwiseConfigError(
                    "quantization type combination '{}' with algorithm '{}' only "
                    'supports original weight dtypes {}, but the checkpoint '
                    "config.json declares torch_dtype '{}'.".format(
                        combo,
                        name,
                        [str(item).split('.')[-1] for item in allowed_for_algo],
                        raw_dtype,
                    )
                )

    @staticmethod
    def _validate_parser_rules(parsed, algorithm_names):
        """Run the classic parser's config rules for every recipe algorithm."""
        from types import SimpleNamespace

        from amct_pytorch.common.config.parser import check_config

        if not algorithm_names:
            return
        quant_cfg = parsed.quant_cfg
        weights_field, inputs_field, combo = _effective_recipe_fields(quant_cfg)
        weights_value = weights_field.get_value()
        if weights_value is None:
            return
        check_cfg = SimpleNamespace(
            quant_cfg=SimpleNamespace(
                weights_cfg=weights_field, inputs_cfg=inputs_field
            )
        )
        for name in algorithm_names:
            try:
                check_config(combo, check_cfg, name)
            except ValueError as error:
                raise LayerwiseConfigError(str(error)) from None

        quant_dtype, w_bits = quant_dtype_and_bits(
            weights_value['quant_type'], 'weights'
        )
        for name in algorithm_names:
            item = ALGO_REGISTRY.get_item(name)
            supported = item.metadata.get('supported_quant_dtypes')
            if not supported:
                continue
            allowed_bits = supported.get(quant_dtype)
            if allowed_bits is None or w_bits not in allowed_bits:
                raise LayerwiseConfigError(
                    "algorithm '{}' does not support quantization type '{}' "
                    'with w_bits={}; supported: {}.'.format(
                        name,
                        weights_value['quant_type'],
                        w_bits,
                        ', '.join(
                            '{} with w_bits={}'.format(dtype, sorted(bits))
                            for dtype, bits in sorted(supported.items())
                        ),
                    )
                )

    @staticmethod
    def _validate_quant_cfg(parsed):
        """Validate the recipe with the same rules the full pipeline applies."""
        from amct_pytorch.common.config.fields import (
            InputsCfgField,
            KvcacheCfgField,
            WeightsCfgField,
        )

        quant_cfg = parsed.quant_cfg
        if quant_cfg.kvcache_cfg.quant_kv:
            raise LayerwiseConfigError(
                'layerwise quantization does not support KV-cache quantization: '
                'the cache scales are computed at inference time and have no '
                'reloadable parameters. Remove quant_cfg.kvcache, or quantize '
                'through the command-line deployment flow.'
            )
        for entry in quant_cfg.fuzzy_configs.get('kvcache', ()):
            kvcache_field = KvcacheCfgField(entry['config'])
            if kvcache_field.quant_kv:
                raise LayerwiseConfigError(
                    'layerwise quantization does not support KV-cache quantization '
                    '(fuzzy entry {!r}): the cache scales are computed at inference '
                    'time and have no reloadable parameters. Remove it, or quantize '
                    'through the command-line deployment flow.'.format(entry['pattern'])
                )
        fuzzy = {
            name: entries
            for name, entries in quant_cfg.fuzzy_configs.items()
            if entries
        }
        for entry in fuzzy.get('weights', ()):
            WeightsCfgField(entry['config'])
        for entry in fuzzy.get('inputs', ()):
            InputsCfgField(entry['config'])

        weights_field = _effective_weights_field(quant_cfg)
        weights_value = weights_field.get_value()
        if weights_value is None:
            if not fuzzy.get('weights'):
                raise LayerwiseConfigError(
                    'layerwise quantization requires quant_cfg.weights; there is '
                    'nothing to quantize otherwise.'
                )
            weights_value = WeightsCfgField(fuzzy['weights'][0]['config']).get_value()

        quant_dtype_and_bits(weights_value['quant_type'], 'weights')

        inputs_value = effective_inputs_value(quant_cfg)
        if inputs_value is not None:
            quant_dtype_and_bits(inputs_value['quant_type'], 'inputs')
            weight_family, _ = quant_dtype_and_bits(
                weights_value['quant_type'], 'weights'
            )
            input_family, _ = quant_dtype_and_bits(inputs_value['quant_type'], 'inputs')
            if input_family != weight_family:
                raise LayerwiseConfigError(
                    'quant_cfg.inputs.type {!r} and quant_cfg.weights.type {!r} '
                    'must belong to the same dtype family ({!r} vs {!r}): the '
                    'command-line adapter drives both with one quant_dtype.'.format(
                        inputs_value['quant_type'],
                        weights_value['quant_type'],
                        input_family,
                        weight_family,
                    )
                )
            combo = '{} {}'.format(
                inputs_value['quant_type'], weights_value['quant_type']
            )
            if combo not in ALGORITHM_SUPPORTED_QUANT_TYPE_COMB:
                raise LayerwiseConfigError(
                    "quantization type combination '{}' is not supported; "
                    'supported combinations: {}.'.format(
                        combo,
                        ', '.join(sorted(ALGORITHM_SUPPORTED_QUANT_TYPE_COMB)),
                    )
                )

    @staticmethod
    def _resolve_algorithm_names(parsed):
        """Return the classic algorithm names, validating the recipe supports them."""
        from amct_pytorch.algorithms.quant import (
            classic_algorithm_name,
            register_algorithms,
        )
        from amct_pytorch.classic.quantize_layerwise.artifact_export import (
            unsupported_algorithm_reason,
        )

        register_algorithms()
        names = list(parsed.algorithm.names)
        if not names:
            return []

        # Report unsupported algorithms before the dtype combination table.
        unusable = [name for name in names if unsupported_algorithm_reason(name)]
        if unusable:
            raise LayerwiseConfigError(
                'algorithm(s) {} cannot be stored by layerwise quantization: {}'.format(
                    ', '.join(repr(name) for name in unusable),
                    '; '.join(unsupported_algorithm_reason(name) for name in unusable),
                )
            )

        missing = [name for name in names if name not in ALGO_REGISTRY.items()]
        if missing:
            raise LayerwiseConfigError(
                'algorithm(s) {} are not available to layerwise quantization: '
                'they are registered in the classic quantization table but '
                'declare no algorithm for this pipeline to drive. Supported: '
                '{}. Use the command-line pipeline, or one of the supported '
                'algorithms.'.format(
                    ', '.join(repr(name) for name in missing),
                    ', '.join(sorted(ALGO_REGISTRY.list_all())),
                )
            )

        # Several algorithms are validated by the classic parser's map rules
        # (each src_op is owned by exactly one algorithm); every name still has
        # to pass this pipeline's dtype-combination table.
        combo, supported = LayerwiseConfig._supported_combination(parsed)
        unsupported = [
            name for name in names if classic_algorithm_name(name) not in supported
        ]
        if unsupported:
            raise LayerwiseConfigError(
                "algorithm(s) {} are not supported for quantization type "
                "combination '{}'; supported for that combination: {}.".format(
                    ', '.join(repr(name) for name in unsupported),
                    combo,
                    ', '.join(supported) if supported else '<none>',
                )
            )
        return names

    @staticmethod
    def _supported_combination(parsed):
        """Return ``(combo, supported_algorithms)`` for the configured recipe."""
        _, _, combo = _effective_recipe_fields(parsed.quant_cfg)
        return combo, ALGORITHM_SUPPORTED_QUANT_TYPE_COMB.get(combo, [])

    def adapter_args(self, model_path, model_name):
        """Build the flat namespace the command-line adapters read.

        This is the single boundary that translates the canonical config names
        (``batch_num`` / ``batch_size`` / ``num_samples`` / ``seq_len``) into
        the CLI spellings (``cali_bsz`` / ``nsamples`` / ``seq_len`` /
        ``max_seq_length``) and fills the fixed adapter recipe constants.
        """
        weights_value = _effective_weights_field(self.quant_cfg).get_value()
        quant_dtype, w_bits = quant_dtype_and_bits(
            weights_value['quant_type'], 'weights'
        )
        a_bits = 16
        inputs_value = effective_inputs_value(self.quant_cfg)
        if self.activation_enabled and inputs_value is not None:
            _, a_bits = quant_dtype_and_bits(inputs_value['quant_type'], 'inputs')
        # 4-bit fp weights use an e8m0 scale.
        scale_dtype = 'e8m0' if (quant_dtype == 'fp' and w_bits == 4) else 'fp32'

        return SimpleNamespace(
            model=model_path,
            model_name=model_name,
            device=self.device,
            quant_dtype=quant_dtype,
            w_bits=w_bits,
            a_bits=a_bits,
            bit_policy=BitPolicy({'w_bits': w_bits, 'a_bits': a_bits}),
            group_size=(
                weights_value.get('group_size') if weights_value is not None else None
            ),
            algos=list(self.algorithm_names) or ['minmax'],
            scale_dtype=scale_dtype,
            input_strategy=(
                inputs_value.get('strategy') if inputs_value is not None else None
            ),
            input_dynamic=(
                inputs_value.get('dynamic') if inputs_value is not None else None
            ),
            model_dtype=self.model_dtype,
            batch_num=self.batch_num,
            cali_bsz=self.batch_size,
            nsamples=self.num_samples,
            seq_len=self.seq_len,
            max_seq_length=self.seq_len,
            trust_remote_code=self.trust_remote_code,
            dataset=self.dataset,
            work_dir=self.work_dir,
            data_dir=self.data_dir,
            quant_target=[],
            layerwise=True,
            **_FIXED_ADAPTER_ARGS,
        )
