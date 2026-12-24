# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

from amct_pytorch.common.utils.log import LOGGER
from amct_pytorch.common.config.fields import QuantConfig
from amct_pytorch.common.config.config import INT8_MINMAX_WEIGHT_QUANT_CFG
from amct_pytorch.common.utils.vars import (
    ALGORITHM_SUPPORTED_QUANT_TYPE_COMB,
    ALLOWED_WEIGHT_DTYPES,
)
from amct_pytorch.common.utils.vars import (
    WTS_GRANULARITY_SUPPORT_MAP,
    ACT_GRANULARITY_SUPPORT_MAP,
    FLATQUANT_ACT_PER_TOKEN_EXTRA_COMBINATION,
)
from amct_pytorch.common.utils.vars import (
    ALGORITHM_SUPPORTED_QUANT_TYPE_KV_CACHE,
    KVCACHE_OPS,
)
from amct_pytorch.algorithms import BUILT_IN_ALGORITHM


def _act_token_combinations(algo):
    """Per-token activation combos the algorithm accepts.

    flatquant additionally accepts W4A8/W4A4 per-token activations; other
    algorithms keep the shared table (master behaviour)."""
    combos = list(ACT_GRANULARITY_SUPPORT_MAP.get('token') or [])
    if algo == 'flatquant':
        combos += FLATQUANT_ACT_PER_TOKEN_EXTRA_COMBINATION
    return combos


#: Top-level keys the full (classic) pipeline consumes.
FULL_CONFIG_KEYS = frozenset(
    {
        'algorithm',
        'batch_num',
        'pipeline',
        'quant_cfg',
        'skip_layers',
        'trust_remote_code',
    }
)
_PIPELINES = ('full', 'layerwise')


def resolve_pipeline(model, config):
    """Return the calibration pipeline ``config`` asks for, validating the value."""
    pipeline = config.get('pipeline')
    if pipeline is None:
        return 'layerwise' if isinstance(model, str) else 'full'
    if pipeline not in _PIPELINES:
        raise ValueError(
            "config.pipeline must be one of {}, got {!r}.".format(
                ', '.join(repr(name) for name in _PIPELINES), pipeline
            )
        )
    if pipeline == 'layerwise' and model is not None and not isinstance(model, str):
        raise TypeError(
            'layerwise calibration loads the model one layer at a time from '
            'disk, so pass the model directory path (str), not a {}.'.format(
                type(model).__name__
            )
        )
    return pipeline


def find_unknown_config_keys(config, allowed_keys):
    """Return the sorted top-level keys of ``config`` not in ``allowed_keys``."""
    return sorted(set(config) - set(allowed_keys))


def set_default_config():
    '''default quant config'''
    LOGGER.logd('Using INT8_MINMAX_WEIGHT_QUANT_CFG as default config')
    return INT8_MINMAX_WEIGHT_QUANT_CFG


def check_skip_layer(layer_name, skip_layers):
    """
    Check whether the current layer is a effective layers
    Params:
    skip_layers: list, Contains layers that need to skip quantization
    layer_name: string, Specifies whether to skip the quantized layer name
    Return: bool, Indicates whether to skip quantization at the current layer
    """
    # If Skip_layers is not defined, the default value is None.
    if not skip_layers:
        return False

    for skip_layer in skip_layers:
        if skip_layer in layer_name:
            LOGGER.logd('The {} quantifiable module is skipped'.format(layer_name))
            return True

    return False


def _is_built_in_algorithm(algo, extra_algorithms=None):
    """Whether ``algo`` is validated by the built-in parser tables."""
    return algo in BUILT_IN_ALGORITHM or (
        extra_algorithms is not None and algo in extra_algorithms
    )


def check_config(quant_data_comb, quant_config, algo, extra_algorithms=None):
    """
    Check whether the config is valid
    Params:
    quant_data_comb: quantize data type combination str
    quant_config: quant parameters
    algo: quantization algorithm
    Return: bool, Indicates whether config is supported to quantization
    """
    if quant_data_comb not in ALGORITHM_SUPPORTED_QUANT_TYPE_COMB.keys():
        raise ValueError(
            f"Do not support combination {quant_data_comb} of act and weight quant dtype."
        )
    if algo not in ALGORITHM_SUPPORTED_QUANT_TYPE_COMB[quant_data_comb]:
        raise ValueError(
            f"Algorithm {algo} do not support act and weight quant dtype {quant_data_comb}"
        )
    _check_quant_dtype_comb_rules(quant_data_comb, quant_config, algo=algo)

    weight_strategy = quant_config.quant_cfg.weights_cfg.strategy
    if quant_data_comb not in WTS_GRANULARITY_SUPPORT_MAP.get(weight_strategy):
        raise ValueError(
            f"act_dtype and wts_dtype {quant_data_comb} do not support weight "
            f"quant strategy {weight_strategy}"
        )

    if quant_config.quant_cfg.inputs_cfg.quant_input:
        act_strategy = quant_config.quant_cfg.inputs_cfg.strategy
        act_dtype = quant_config.quant_cfg.inputs_cfg.quant_type
        # a fresh copy: '+=' on the dict lookup result would append to the
        # shared table and grow it on every call
        supported = list(ACT_GRANULARITY_SUPPORT_MAP.get(act_strategy) or [])
        if act_strategy == 'token':
            supported += _act_token_combinations(algo)
        if act_dtype not in ["mxfp8_e4m3fn"] and quant_data_comb not in supported:
            raise ValueError(
                f"act_dtype and wts_dtype {quant_data_comb} do not support "
                f"activation quant strategy {act_strategy}"
            )
        if act_dtype in ['mxfp8_e4m3fn'] and act_strategy != 'group':
            raise ValueError(
                f"act_dtype and wts_dtype {quant_data_comb} only support activation quant strategy group"
            )

    if quant_config.quant_cfg.weights_cfg.group_size is not None:
        group_size = quant_config.quant_cfg.weights_cfg.group_size
        if group_size < 32 or group_size % 32 != 0:
            raise ValueError(
                f"act_type and wts_type {quant_data_comb} only support group_size larger than 32 and "
                f"integer multiple of 32, current is {group_size}"
            )


def _check_layer_quant_dtype_comb_rules(
    quant_data_comb, weights_cfg, inputs_cfg, prefix='', algo=None
):
    """
    Per layer counterpart of _check_quant_dtype_comb_rules(), working on the
    resolved layer config dicts produced by QuantConfig.get_layer_config().
    prefix: error message prefix carrying the layer name, see check_layer_config
    """
    if (
        quant_data_comb in ACT_GRANULARITY_SUPPORT_MAP["tensor"]
        and weights_cfg.get('symmetric') is False
    ):
        raise ValueError(
            f"{prefix}{quant_data_comb} only support symmetric weight quantization"
        )

    if quant_data_comb != 'int8 int4':
        return

    if weights_cfg.get('strategy') not in ['tensor', 'channel']:
        raise ValueError(
            f"{prefix}{quant_data_comb} only support weight quant strategy "
            f"tensor or channel"
        )
    # per-token activations on W4A8 are flatquant-only; every other algorithm
    # keeps the master 'tensor'-only rule.
    act_strategies = ['tensor', 'token'] if algo == 'flatquant' else ['tensor']
    if inputs_cfg.get('strategy') not in act_strategies:
        raise ValueError(
            f"{prefix}{quant_data_comb} only support activation quant "
            f"strategy {' or '.join(act_strategies)}"
        )


def _resolve_layer_quant_type_comb(layer_quant_cfg, global_comb):
    """
    Resolve the act/wts dtype combination that applies to a single layer.

    Fuzzy patterns such as '*down_proj.weights' may override the weight or the
    activation dtype per layer, so the combination driving layer level checks
    has to come from the resolved layer config instead of the global one.
    Params:
    layer_quant_cfg: dict or None, merged quant config of one layer
    global_comb: str or None, combination computed from the global config
    Return: str or None, combination of the layer, falls back to global_comb
    """
    if not layer_quant_cfg:
        return global_comb
    weights_cfg = layer_quant_cfg.get('weights_cfg')
    if not weights_cfg or weights_cfg.get('quant_type') is None:
        return global_comb
    inputs_cfg = layer_quant_cfg.get('inputs_cfg') or {}
    act_type = inputs_cfg.get('quant_type') or "NOT_QUANTIZE"
    return '{} {}'.format(act_type, weights_cfg.get('quant_type'))


def check_layer_config(
    quant_data_comb,
    layer_quant_cfg,
    algo,
    layer_name=None,
    extra_algorithms=None,
):
    """
    Check whether the resolved config of a single layer is valid.

    Mirrors check_config() for per layer values, so that a fuzzy override which
    changes the dtype or the granularity fails fast during quantize() instead of
    being validated against the global config only.
    Params:
    quant_data_comb: quantize data type combination str of the layer
    layer_quant_cfg: dict or None, merged quant config of one layer
    algo: quantization algorithm
    layer_name: str or None, name of the layer being checked, tells the user
    which layer (and thus which fuzzy pattern) produced the error
    """
    if quant_data_comb is None or not _is_built_in_algorithm(algo, extra_algorithms):
        return
    # Layer level checks run per layer, so several fuzzy patterns of one model
    # can raise the same error. Naming the layer tells which pattern is wrong;
    # the prefix is empty when the caller has no layer name.
    prefix = f"layer:{layer_name} " if layer_name else ''
    if quant_data_comb not in ALGORITHM_SUPPORTED_QUANT_TYPE_COMB.keys():
        raise ValueError(
            f"{prefix}Do not support combination {quant_data_comb} of act and "
            f"weight quant dtype."
        )
    if algo not in ALGORITHM_SUPPORTED_QUANT_TYPE_COMB[quant_data_comb]:
        raise ValueError(
            f"{prefix}Algorithm {algo} do not support act and weight quant dtype "
            f"{quant_data_comb}"
        )

    layer_quant_cfg = layer_quant_cfg or {}
    weights_cfg = layer_quant_cfg.get('weights_cfg') or {}
    inputs_cfg = layer_quant_cfg.get('inputs_cfg') or {}
    _check_layer_quant_dtype_comb_rules(
        quant_data_comb, weights_cfg, inputs_cfg, prefix, algo=algo
    )

    weight_strategy = weights_cfg.get('strategy')
    if quant_data_comb not in (WTS_GRANULARITY_SUPPORT_MAP.get(weight_strategy) or []):
        raise ValueError(
            f"{prefix}act_dtype and wts_dtype {quant_data_comb} do not support "
            f"weight quant strategy {weight_strategy}"
        )

    act_dtype = inputs_cfg.get('quant_type')
    if act_dtype is not None:
        act_strategy = inputs_cfg.get('strategy')
        # a fresh copy: '+=' on the dict lookup result would append to the
        # shared table and grow it on every call
        supported = list(ACT_GRANULARITY_SUPPORT_MAP.get(act_strategy) or [])
        if act_strategy == 'token':
            supported += _act_token_combinations(algo)
        if act_dtype not in ["mxfp8_e4m3fn"] and quant_data_comb not in supported:
            raise ValueError(
                f"{prefix}act_dtype and wts_dtype {quant_data_comb} do not support "
                f"activation quant strategy {act_strategy}"
            )
        if act_dtype in ['mxfp8_e4m3fn'] and act_strategy != 'group':
            raise ValueError(
                f"{prefix}act_dtype and wts_dtype {quant_data_comb} only support "
                f"activation quant strategy group"
            )

    group_size = weights_cfg.get('group_size')
    if group_size is not None and (group_size < 32 or group_size % 32 != 0):
        raise ValueError(
            f"{prefix}act_type and wts_type {quant_data_comb} only support group_size "
            f"larger than 32 and integer multiple of 32, current is {group_size}"
        )


def _check_quant_dtype_comb_rules(quant_data_comb, quant_config, algo=None):
    """
    Check combination-specific constraints that should fail during config parsing.
    """
    weight_cfg = quant_config.quant_cfg.weights_cfg
    inputs_cfg = quant_config.quant_cfg.inputs_cfg

    if (
        quant_data_comb in ACT_GRANULARITY_SUPPORT_MAP["tensor"]
        and weight_cfg.symmetric is False
    ):
        raise ValueError(
            f"{quant_data_comb} only support symmetric weight quantization"
        )

    if quant_data_comb != 'int8 int4':
        return

    if weight_cfg.strategy not in ['tensor', 'channel']:
        raise ValueError(
            f"{quant_data_comb} only support weight quant strategy tensor or channel"
        )
    # per-token activations on W4A8 are flatquant-only; every other algorithm
    # keeps the master 'tensor'-only rule.
    act_strategies = ['tensor', 'token'] if algo == 'flatquant' else ['tensor']
    if inputs_cfg.strategy not in act_strategies:
        raise ValueError(
            f"{quant_data_comb} only support activation quant strategy "
            f"{' or '.join(act_strategies)}"
        )


def _check_fuzzy_config_warnings(all_layer_names, quant_config):
    """
    Check for warnings related to fuzzy matching configuration
    Params:
        all_layer_names: list, all layer names in the model
        quant_config: QuantConfig object
    """
    from amct_pytorch.common.config.utils import match_fuzzy_pattern

    fuzzy_weights = quant_config.quant_cfg.fuzzy_configs['weights']
    fuzzy_inputs = quant_config.quant_cfg.fuzzy_configs['inputs']
    fuzzy_kvcache = quant_config.quant_cfg.fuzzy_configs['kvcache']
    skip_layers = quant_config.skip_layers.skip_layers

    if not fuzzy_weights and not fuzzy_inputs and not fuzzy_kvcache:
        return

    skip_layers_set = set(skip_layers or [])

    all_fuzzy_patterns = fuzzy_weights + fuzzy_inputs + fuzzy_kvcache
    pattern_match_count = {cfg['pattern']: 0 for cfg in all_fuzzy_patterns}

    for fuzzy_cfg in all_fuzzy_patterns:
        pattern = fuzzy_cfg['pattern']
        for layer_name in all_layer_names:
            if not match_fuzzy_pattern(layer_name, pattern):
                continue
            pattern_match_count[pattern] += 1
            if layer_name in skip_layers_set:
                LOGGER.logw(
                    f"Fuzzy matched layer {layer_name} is also in skip_layers, "
                    f"quantization will be skipped",
                    "ConfigParser",
                )

    for pattern, match_count in pattern_match_count.items():
        if match_count == 0:
            LOGGER.logw(
                f"Fuzzy pattern {pattern} does not match any layer in the model",
                "ConfigParser",
            )


def _resolve_layer_group_size(layer_quant_cfg, quant_config):
    """
    Resolve the weight group_size which is effective for one layer.

    A fuzzy override replaces the whole weights config of the matched layers, so
    the global group_size must not be reused when the layer resolved its own
    weights config.
    Params:
    layer_quant_cfg: dict or None, merged quant config of one layer
    quant_config: QuantConfig, global quant parameters
    Return: int or None, group_size of the layer, falls back to the global one
    """
    if layer_quant_cfg:
        weights_cfg = layer_quant_cfg.get('weights_cfg') or {}
        return weights_cfg.get('group_size')
    weights_cfg = getattr(getattr(quant_config, 'quant_cfg', None), 'weights_cfg', None)
    return getattr(weights_cfg, 'group_size', None)


def check_quant_op_constraint(
    mod, layer_name, quant_data_comb, quant_config, layer_quant_cfg=None
):
    """
    Check whether the current layer fits requirements of deploy op
    Params:
    layer_name: string, Specifies whether to skip the quantized layer name
    quant_data_comb: quantize data type combination str
    quant_config: quant parameters
    layer_quant_cfg: dict or None, merged quant config of the current layer
    Return: bool, Indicates whether the current layer is supported to quantization
    """
    mod_type = type(mod).__name__
    if mod_type != 'Linear':
        return True

    # NPU op aclnnWeightQuantBatchMatmulV2 has a dimension limit of 65535
    # for both k (input features) and n (output features). Layers like lm_head
    # in large-vocabulary models (e.g. Qwen2 with vocab_size ~152K) will exceed
    # this limit and cause runtime failures during PPL evaluation.
    # This constraint only applies to weight-only quantization scenarios
    # (where activation is NOT_QUANTIZE), not to full quantization combos.
    npu_weight_quant_dim_limit = 65535
    weight_only_combs = [
        c for c in ALGORITHM_SUPPORTED_QUANT_TYPE_COMB if c.startswith('NOT_QUANTIZE')
    ]
    if quant_data_comb in weight_only_combs:
        if (
            mod.weight.shape[0] > npu_weight_quant_dim_limit
            or mod.weight.shape[1] > npu_weight_quant_dim_limit
        ):
            LOGGER.logw(
                "layer:{} cannot be quantized, weight shape [{}, {}] exceeds NPU "
                "weight-quant operator dimension limit (max {})".format(
                    layer_name,
                    mod.weight.shape[0],
                    mod.weight.shape[1],
                    npu_weight_quant_dim_limit,
                )
            )
            return False

    # npu op check cin length be integer multiple of 64
    support_quant_dtype_comb = ['float8_e4m3fn float4_e2m1']
    if quant_data_comb in support_quant_dtype_comb and mod.weight.shape[1] % 64 != 0:
        LOGGER.logw(
            "layer:{} cannot be quantized, the act_dtype and wts dtype combination {} has a shape "
            "requirement: the cin length {} is not an integer multiple of 64".format(
                layer_name, quant_data_comb, mod.weight.shape[1]
            )
        )
        return False
    # npu op check no bias
    if quant_data_comb in support_quant_dtype_comb and mod.bias is not None:
        LOGGER.logw(
            "layer:{} cannot be quantized, the act_dtype and wts dtype combination {} has a shape "
            "requirement: bias is not supported".format(layer_name, quant_data_comb)
        )
        return False

    # npu op check cin length ceildiv(cin, 32) must be even number
    if (
        quant_data_comb == "mxfp8_e4m3fn mxfp8_e4m3fn"
        and ((mod.weight.shape[1] + 31) // 32) % 2 != 0
    ):
        LOGGER.logw(
            "layer:{} cannot be quantized, the act_dtype and wts dtype combination {} has a shape "
            "requirement: ceildiv(cin={}, 32)={} is not an even number".format(
                layer_name,
                quant_data_comb,
                mod.weight.shape[1],
                (mod.weight.shape[1] + 31) // 32,
            )
        )
        return False

    # npu op check cin length be integer multiple of 32b
    if quant_data_comb in ['NOT_QUANTIZE mxfp4_e2m1', 'NOT_QUANTIZE float4_e2m1']:
        if mod.weight.shape[1] % 64 != 0 or mod.weight.shape[0] % 64 != 0:
            LOGGER.logw(
                "layer:{} cannot be quantized, the act_dtype and wts dtype combination {} has a shape "
                "requirement: cin {} and cout {} are not integer multiples of 64".format(
                    layer_name,
                    quant_data_comb,
                    mod.weight.shape[1],
                    mod.weight.shape[0],
                )
            )
            return False

    if quant_data_comb in ['NOT_QUANTIZE int4', 'int8 int4']:
        if mod.weight.shape[0] % 8 != 0 or mod.weight.shape[1] % 8 != 0:
            LOGGER.logw(
                "layer:{} cannot be quantized, the act_dtype and wts dtype combination {} has a "
                "shape requirement: cin {} and cout {} are not integer multiples of 8".format(
                    layer_name,
                    quant_data_comb,
                    mod.weight.shape[1],
                    mod.weight.shape[0],
                )
            )
            return False

    group_size = _resolve_layer_group_size(layer_quant_cfg, quant_config)
    if group_size is None:
        return True

    if group_size >= mod.weight.shape[1]:
        LOGGER.logw(
            f"Group size should be less than cin. Current group_size is {group_size}, "
            f"cin is {mod.weight.shape[1]}. Skip quantization of current layer {layer_name}."
        )
        return False
    return True


def check_kv_config(quant_config, algo):
    quant_type = quant_config.quant_cfg.kvcache_cfg.quant_type
    if quant_type not in ALGORITHM_SUPPORTED_QUANT_TYPE_KV_CACHE.keys():
        raise ValueError(f'Do not support {quant_type} of kvcache quant dtype.')
    if algo not in ALGORITHM_SUPPORTED_QUANT_TYPE_KV_CACHE[quant_type]:
        raise ValueError(
            f"Algorithm {algo} do not support kvcache quant dtype {quant_type}"
        )


def _build_layer_types_and_quant_type(
    quant_config, registed_alg, extra_algorithms=None
):
    '''Build layer types mapping and get quant type combination'''
    algos = quant_config.algorithm.names
    layer_types = dict()
    quant_type_comb = None
    for algo in algos:
        src_ops = registed_alg.algo.get(algo).keys()
        for src_op in src_ops:
            layer_types[src_op] = algo
        if not _is_built_in_algorithm(algo, extra_algorithms):
            LOGGER.logd("Customized Algorithm {} is used for quant".format(algo))
        else:
            act_type = (
                quant_config.quant_cfg.inputs_cfg.quant_type
                if quant_config.quant_cfg.inputs_cfg.quant_input
                else "NOT_QUANTIZE"
            )
            wts_type = quant_config.quant_cfg.weights_cfg.quant_type
            if quant_config.quant_cfg.kvcache_cfg.quant_kv:
                check_kv_config(quant_config, algo)
            if wts_type is None:
                quant_type_comb = None
            else:
                quant_type_comb = act_type + ' ' + wts_type
                check_config(quant_type_comb, quant_config, algo, extra_algorithms)
    return layer_types, quant_type_comb


def _is_layer_supported(mod, name, layer_types, quant_type_comb, quant_config):
    '''Check if layer is supported for quantization'''
    if type(mod).__name__ == 'FP8Linear':
        LOGGER.logw(
            "layer:{} is already quantized and does not need to be quantized again.".format(
                name
            )
        )
        return False
    if (
        type(mod) not in layer_types.keys()
        and type(mod).__name__ not in layer_types.keys()
    ):
        return False
    if (
        quant_config.quant_cfg.kvcache_cfg.quant_kv
        and type(mod).__name__ not in KVCACHE_OPS
    ):
        return False
    if type(mod).__name__ == 'Conv2d' and mod.padding_mode != 'zeros':
        LOGGER.logd(
            "layer:{} cannot be quantized, the act_dtype and wts dtype combination {} has a "
            "requirement on padding_mode of conv2d, padding_mode is {}, but should be zeros.".format(
                name, quant_type_comb, mod.padding_mode
            )
        )
        return False
    if check_skip_layer(name, quant_config.skip_layers.skip_layers):
        LOGGER.logd('layer:{} is skipped'.format(name))
        return False
    return True


def _check_layer_constraints(
    mod,
    name,
    algo,
    quant_type_comb,
    quant_config,
    layer_quant_cfg=None,
    extra_algorithms=None,
):
    '''Check layer constraints for built-in algorithms'''
    if not _is_built_in_algorithm(algo, extra_algorithms):
        return True
    if quant_type_comb is not None and hasattr(mod, "weight"):
        allowed_dtypes = ALLOWED_WEIGHT_DTYPES.get(quant_type_comb)
        # bf16/fp32 on 'int8 int4' are a flatquant-only relaxation; other
        # algorithms keep the master behaviour (fp16-only: logw + skip)
        if (
            quant_type_comb == 'int8 int4'
            and algo != 'flatquant'
            and mod.weight.dtype not in allowed_dtypes[:1]
        ):
            LOGGER.logw(
                "Layer {} cannot be quantized. The act_dtype and wts dtype combination {} only supports "
                "original dtypes {} for algorithm {}, but the weight dtype is {}.".format(
                    name,
                    quant_type_comb,
                    allowed_dtypes[:1],
                    algo,
                    mod.weight.dtype,
                )
            )
            return False
        if mod.weight.dtype not in allowed_dtypes:
            LOGGER.logw(
                "Layer {} cannot be quantized. The act_dtype and wts dtype combination {} only supports "
                "original dtypes {}, but the weight dtype is {}.".format(
                    name,
                    quant_type_comb,
                    allowed_dtypes,
                    mod.weight.dtype,
                )
            )
            return False
    if quant_type_comb is not None and not check_quant_op_constraint(
        mod, name, quant_type_comb, quant_config, layer_quant_cfg
    ):
        return False
    return True


def get_supported_layers(model, quant_config, registed_alg, extra_algorithms=None):
    '''get supported layers based on quant config and registered algorithm'''
    layer_types, quant_type_comb = _build_layer_types_and_quant_type(
        quant_config, registed_alg, extra_algorithms
    )

    detail_config = dict()
    all_layer_names = [
        name
        for name, mod in model.named_modules()
        if type(mod) in layer_types.keys() or type(mod).__name__ in layer_types.keys()
    ]

    _check_fuzzy_config_warnings(all_layer_names, quant_config)

    for name, mod in model.named_modules():
        if not _is_layer_supported(
            mod, name, layer_types, quant_type_comb, quant_config
        ):
            continue

        algo = layer_types[type(mod).__name__]
        layer_quant_cfg = quant_config.get_layer_config(name)
        if layer_quant_cfg is None:
            continue

        # A fuzzy override may change the dtype or the granularity of this layer,
        # so every layer level check has to run on the resolved layer config.
        layer_quant_type_comb = _resolve_layer_quant_type_comb(
            layer_quant_cfg, quant_type_comb
        )
        check_layer_config(
            layer_quant_type_comb,
            layer_quant_cfg,
            algo,
            name,
            extra_algorithms=extra_algorithms,
        )

        if not _check_layer_constraints(
            mod,
            name,
            algo,
            layer_quant_type_comb,
            quant_config,
            layer_quant_cfg,
            extra_algorithms=extra_algorithms,
        ):
            continue

        detail_config_algo = {
            "algorithm": {algo: quant_config.algorithm.get_value()["algorithm"][algo]}
        }
        detail_config[name] = (
            quant_config.batch_num.get_value() | layer_quant_cfg | detail_config_algo
        )
    return detail_config


def parse_config(model, config, registed_alg):
    '''parse quant config, get quant config for each layer'''
    unknown = find_unknown_config_keys(config, FULL_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            'full pipeline config does not support {} field(s): {}; supported '
            'fields: {}.'.format(
                len(unknown),
                ', '.join(repr(key) for key in unknown),
                ', '.join(sorted(FULL_CONFIG_KEYS)),
            )
        )
    quant_config = QuantConfig(config, registed_alg)
    detail_config = get_supported_layers(model, quant_config, registed_alg)

    return detail_config
