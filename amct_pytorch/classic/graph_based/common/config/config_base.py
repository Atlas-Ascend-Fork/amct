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

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import json
import copy
from collections import namedtuple
from collections import OrderedDict

from ..utils.util import find_repeated_items
from ..utils.util import check_no_repeated
from ..utils.vars_util import WINOGRAD_NUM_BITS, DEFAULT_NUM_BITS
from .proto_config import ProtoConfig
from .field import VersionField
from .field import BatchNumField
from .field import ActOffsetField
from .field import JointQuantField
from .field import WtsOffsetField
from .field import DoFusionField
from .field import SkipFusionLayersField
from .field import ContainerField
from .field import LayerPlhField
from .field import QuantEnableField
from .field import ActQuantParamsField
from .field import MaxPercentileField
from .field import MinPercentileField
from .field import SearchRangeField
from .field import SearchStepField
from .field import WgtQuantParamsField
from .field import WtsAlgoField
from .field import ActAlgoField
from .field import ChannelWiseField
from .field import WeightQuantStrategyField
from .field import GroupSizeField
from .field import WeightCompressOnlyField
from .field import NumOfBinsField
from .field import TensorQuantizeField
from .field import LayerNameField
from .field import InputIndexField
from .field import ActNumBitsField
from .field import WtsNumBitsField
from .field import PARAM_POOL
from .field import ApproximateAlgoField
from .field import LayerActOffsetField
from .field import DMQBalancerParamField
from .field import FakequantPrecisionModeField
from .field import EnableShiftValueField
from .field import RegParamField
from .field import NumIterationField
from .field import WarmStartField
from .field import BetaRangeField
from ...utils.log import LOGGER  # pylint: disable=relative-beyond-top-level
from ..utils.files import create_empty_file
from ...proto import calibration_config_pb2  # pylint: disable=import-error, relative-beyond-top-level

try:
    from ...proto import calibration_config_ascend_pb2  # pylint: disable=import-error, relative-beyond-top-level
except ImportError:
    pass
from ..capacity.query_capacity import ASCEND_CAPACITY_TYPE


_MODULE_NAME = 'Config'
GraphObjects = namedtuple('GraphObjects', ['graph_querier', 'graph_checker'])
ACTIVATION_QUANT_PARAMS = 'activation_quant_params'
WEIGHT_QUANT_PARAMS = 'weight_quant_params'
SEARCH_RANGE = 'search_range'
BATCH_NUM = 'batch_num'
ASYMMETRIC = 'asymmetric'
BETA_RANGE = 'beta_range'
FAKEQUANT_PRECISION_MODE = 'fakequant_precision_mode'
ENABLE_SHIFT_VALUE = 'enable_shift_value'


def _collect_weight_only_layers(config):
    """Layers whose calibration_config carries a wts algo but NO act
    algo: the activation is carried unquantized (weight-only), aligned
    with the LLM config system where an unconfigured inputs means
    enable_quant=false. fill_default must not inject the default ifmr
    activation params for them."""
    return [
        layer
        for layer, layer_config in config.items()
        if isinstance(layer_config, dict)
        and (layer_config.get(WEIGHT_QUANT_PARAMS) or {}).get('wts_algo')
        and not (layer_config.get(ACTIVATION_QUANT_PARAMS) or {}).get('act_algo')
    ]


def _collect_weight_compress_only_layers(config):
    """Layers explicitly marked as weight_compress_only (A16W4 style).

    These layers keep the activation unquantized even if an activation
    algorithm is present in common_config, so they must be treated as
    weight-only for default filling and deploy dispatch."""
    return [
        layer
        for layer, layer_config in config.items()
        if isinstance(layer_config, dict) and layer_config.get('weight_compress_only')
    ]


def _apply_weight_compress_only(config, weight_compress_only_layers):
    """Drop the activation section of weight_compress_only layers so the
    activation stays float through calibration and deploy."""
    for layer in weight_compress_only_layers:
        if layer in config:
            config[layer][ACTIVATION_QUANT_PARAMS] = OrderedDict()


def _check_weight_only_layer_types(graph, config, weight_only_layers):
    """Reject weight-only when the layer cannot reach the fp16fixed
    weight-only deploy path. Two guards:

    1. enable_shift_value must be 'auto' or 'all': without the fp16fixed
       shift value search the layer never gets a fixed_shift_value, and
       the int8 weight would feed the raw operator, silently producing a
       structurally valid but numerically wrong deploy graph.
    2. the layer type must be inside FIXED_SHIFT_VALUE_TYPES: those are
       the only modules the shift value calibration wraps. The module
       type comes from GraphQuerier.get_name_type_dict(graph) -- with a
       torch model attached it returns the real torch module class names
       (Conv1d stays Conv1d and is correctly rejected), the same source
       config_base already uses for the fixed_shift_value_types checks.

    The DMQ balancer flow is weight-only by design but deploys through
    the tensor balance factor path, not the fp16fixed path -- its
    layers (carrying dmq_balancer_param) are exempt from both guards.
    Weightless modules (AvgPool2d / Upsample etc.) are exempt as well:
    fill_default may give them a default wts_algo but they carry no
    weight to quantize and are not weight-only targets."""
    from ...utils.vars import FIXED_SHIFT_VALUE_TYPES
    from ...utils.vars import QUANTIZABLE_TYPES
    from ...configuration.check import GraphQuerier

    if not weight_only_layers:
        return
    module_dict = (
        dict(graph.model.named_modules())
        if getattr(graph, 'model', None) is not None
        else {}
    )
    sv_weight_only_layers = []
    for layer in weight_only_layers:
        if (config.get(layer) or {}).get('dmq_balancer_param'):
            continue
        if (config.get(layer) or {}).get('weight_compress_only'):
            # A16W4 per-group deploys through AscendAntiQuantV2, not the
            # fp16fixed shift value path; it needs neither the shift value
            # search nor FIXED_SHIFT_VALUE_TYPES membership.
            continue
        module = module_dict.get(layer)
        if module is not None and not hasattr(module, 'weight'):
            continue
        sv_weight_only_layers.append(layer)
    if not sv_weight_only_layers:
        return
    if config.get(ENABLE_SHIFT_VALUE) not in ('auto', 'all'):
        raise ValueError(
            "weight-only layers {} require enable_shift_value 'auto' or "
            "'all': without the fp16fixed shift value search the deploy "
            "graph would feed the int8 weight to the raw operator and be "
            "numerically wrong (current enable_shift_value is {!r})".format(
                sv_weight_only_layers, config.get(ENABLE_SHIFT_VALUE)
            )
        )
    supported = set(FIXED_SHIFT_VALUE_TYPES or [])
    quant_types = set(QUANTIZABLE_TYPES or [])
    layer_type = GraphQuerier.get_name_type_dict(graph)
    for layer in sv_weight_only_layers:
        module_type = layer_type.get(layer)
        # only check quantizable layers
        if module_type not in quant_types:
            continue
        if module_type not in supported:
            raise ValueError(
                'weight-only (no act algo) on layer {} of type {} is '
                'not supported: the type is outside '
                'FIXED_SHIFT_VALUE_TYPES {}'.format(
                    layer, module_type, sorted(supported)
                )
            )


def _clear_weight_only_act_defaults(config, weight_only_layers):
    """Restore the absent activation section of the weight-only layers
    after fill_default injected its defaults."""
    for layer in weight_only_layers:
        if layer in config:
            # keep the activation section absent: the activation is
            # carried unquantized on this layer
            config[layer][ACTIVATION_QUANT_PARAMS] = OrderedDict()


class ConfigBase:
    """
    Function:
    APIs:
    """

    def __init__(
        self, graph_objects, capacity, enable_quant=True, enable_approximate=False
    ):
        self.enable_quant = enable_quant
        self.enable_approximate = enable_approximate
        if self.enable_quant and self.enable_approximate:
            raise RuntimeError(
                "Do not support activation of quantization and"
                "approximation at the same time"
            )
        self.root = ContainerField(capacity)
        root = self.root
        root.add_child('version', VersionField(capacity))
        if capacity.is_enable('BATCH_NUM'):
            root.add_child(BATCH_NUM, BatchNumField(capacity))
        if self.enable_quant:
            self._init_quant_tree(root, capacity)
        elif self.enable_approximate:
            self._init_approximate_tree(capacity)
        self.capacity = capacity
        self.quantizable_type = capacity.get_value('QUANTIZABLE_TYPES')
        self.approximate_type = capacity.get_value('OP_APPROXIMATION_TYPES')
        self.fixed_shift_value_types = capacity.get_value('FIXED_SHIFT_VALUE_TYPES')
        self.graph_querier = graph_objects.graph_querier
        self.graph_checker = graph_objects.graph_checker

    @staticmethod
    def get_common_activation_quant_config(common_config):
        '''get activation quantize type and asymmetric'''
        act_quantize = None
        act_asymmetric = None
        if not common_config:
            return [act_quantize, act_asymmetric]
        act_quantize = common_config.get(ACTIVATION_QUANT_PARAMS).get('act_algo')
        act_asymmetric = common_config.get(ACTIVATION_QUANT_PARAMS).get(ASYMMETRIC)

        return [act_quantize, act_asymmetric]

    @staticmethod
    def set_global_asymmetric(config, act_common_config, activation_offset):
        '''set current global asymmetric for config'''
        act_algo, asymmetric = act_common_config
        if config.get('act_algo') is act_algo and asymmetric is not None:
            config[ASYMMETRIC] = asymmetric
        else:
            config[ASYMMETRIC] = activation_offset

    @staticmethod
    def add_global_to_layer(quant_config, num_bits=None, wts_algo=None):
        """add global quantize parameter to each layer"""
        for item in quant_config:
            if isinstance(quant_config.get(item), dict):
                # weight-only (no act algo configured): the activation is
                # carried unquantized, no global act params to inject.
                # Still propagate weight_offset so A16W4 per-group can use
                # an asymmetric weight quantizer when requested.
                if (quant_config.get(item).get(ACTIVATION_QUANT_PARAMS) or {}).get(
                    'act_algo'
                ) is None:
                    weight_config = quant_config.get(item).get("weight_quant_params")
                    if weight_config is not None:
                        weight_config["with_offset"] = quant_config.get(
                            "weight_offset", False
                        )
                    continue
                # 1. adjust act_quant_params
                # 1.1 split search_range
                act_config = quant_config.get(item).get(ACTIVATION_QUANT_PARAMS)
                # default act calibration algo is ifmr
                act_algo = act_config.get('act_algo', 'ifmr')
                if act_algo == 'ifmr':
                    act_config["search_range_start"] = act_config.get(SEARCH_RANGE)[0]
                    act_config["search_range_end"] = act_config.get(SEARCH_RANGE)[1]
                    del act_config[SEARCH_RANGE]
                # 1.2 add activation_offset
                if (
                    quant_config.get(item).get(ACTIVATION_QUANT_PARAMS).get(ASYMMETRIC)
                    is None
                ):
                    with_offset = quant_config.get('activation_offset')
                else:
                    with_offset = (
                        quant_config.get(item)
                        .get(ACTIVATION_QUANT_PARAMS)
                        .get(ASYMMETRIC)
                    )
                act_config['with_offset'] = with_offset
                if quant_config.get(BATCH_NUM) is not None:
                    act_config[BATCH_NUM] = quant_config.get(BATCH_NUM)
                if quant_config.get(FAKEQUANT_PRECISION_MODE) is not None:
                    act_config[FAKEQUANT_PRECISION_MODE] = quant_config.get(
                        FAKEQUANT_PRECISION_MODE
                    )

                # 2. adjust weight_quant_params
                weight_config = quant_config.get(item).get("weight_quant_params")
                weight_config["with_offset"] = quant_config.get("weight_offset", False)
                if weight_config.get('quant_strategy') == 'PER_GROUP' and not (
                    quant_config.get(item).get('weight_compress_only')
                ):
                    # A8W8/A8W4 per-group only supports symmetric activation
                    # and weight quantization (same as the ONNX implementation).
                    weight_config['with_offset'] = False
                    act_config['with_offset'] = False
                    act_config[ASYMMETRIC] = False
                if num_bits is not None:
                    weight_config["num_bits"] = num_bits
                if wts_algo is not None:
                    weight_config["wts_algo"] = wts_algo

    @staticmethod
    def _add_act_param(container, capacity):
        act_param = container.add_child(
            ACTIVATION_QUANT_PARAMS, ActQuantParamsField(capacity)
        )
        act_param.add_child('num_bits', ActNumBitsField(capacity))
        act_param.add_child('max_percentile', MaxPercentileField(capacity))
        act_param.add_child('min_percentile', MinPercentileField(capacity))
        act_param.add_child(SEARCH_RANGE, SearchRangeField(capacity))
        act_param.add_child('search_step', SearchStepField(capacity))
        act_param.add_child('act_algo', ActAlgoField(capacity))
        act_param.add_child(ASYMMETRIC, LayerActOffsetField(capacity))
        if capacity.is_enable('HFMG'):
            act_param.add_child('num_of_bins', NumOfBinsField(capacity))

    @staticmethod
    def _add_wts_param(wts_param, capacity):
        wts_param.add_child('reg_param', RegParamField(capacity))
        wts_param.add_child('warm_start', WarmStartField(capacity))
        wts_param.add_child('num_iteration', NumIterationField(capacity))
        wts_param.add_child(BETA_RANGE, BetaRangeField(capacity))

    def create_config_from_proto(self, config_file, graph, config_defination):
        '''
        create json config file from proto config.
        Inputs:
            config_file: json config file path
            graph: a graph
            config_defination: proto config path
        Returns:
            None
        '''
        proto_config = ProtoConfig(
            os.path.realpath(config_defination),
            self.capacity,
            self.graph_querier,
            graph,
            self._get_proto_config(),
        )
        global_config, common_config, type_config, layer_config = (
            proto_config.get_proto_config(self.enable_quant, self.enable_approximate)
        )

        if self.enable_approximate:
            return self._create_approx_config_from_proto(global_config, graph)

        supported_layers, layer_type = self._find_quant_layers(global_config, graph)
        config = OrderedDict()
        for item in self.root.get_keys():
            if item in global_config and global_config.get(item) is not None:
                config[item] = global_config.get(item)

        for item in supported_layers:
            if item in layer_config:
                config[item] = layer_config.get(item)
            elif layer_type.get(item) in type_config:
                config[item] = copy.deepcopy(type_config.get(layer_type.get(item)))
            else:
                config[item] = copy.deepcopy(common_config)
        weight_only_layers = _collect_weight_only_layers(config)
        self.root.fill_default(config)
        weight_compress_only_layers = _collect_weight_compress_only_layers(config)
        _apply_weight_compress_only(config, weight_compress_only_layers)
        weight_only_layers = list(
            dict.fromkeys(weight_only_layers + weight_compress_only_layers)
        )
        _clear_weight_only_act_defaults(config, weight_only_layers)
        _check_weight_only_layer_types(graph, config, weight_only_layers)
        self.check_per_group_quant_layers(graph, config, supported_layers)

        if common_config.get('dmq_balancer_param'):
            self.check_common_config_dmq_layers(graph)
        self.remove_config_not_support_dmq_balancer(graph, config, supported_layers)
        if (
            common_config.get(ACTIVATION_QUANT_PARAMS)
            and common_config.get(ACTIVATION_QUANT_PARAMS).get('num_bits', 8) == 16
        ):
            self.check_int16_quantize_layers(graph, config, supported_layers)

        self.check_and_down_grade_winograd_num_bits(graph, config, supported_layers)
        quant_layers = self.check_int4_weight_quant_axis(
            graph, config, list(PARAM_POOL.get_quant_layers())
        )
        PARAM_POOL.set_quant_layers(quant_layers)
        act_common_config = self.get_common_activation_quant_config(common_config)
        self._fill_default_activation_asymmetric(
            graph, config, supported_layers, act_common_config
        )
        self.root.check(None, config)
        if config.get(FAKEQUANT_PRECISION_MODE) == 'DEFAULT':
            del config[FAKEQUANT_PRECISION_MODE]
        if (
            common_config.get(WEIGHT_QUANT_PARAMS)
            and common_config.get(WEIGHT_QUANT_PARAMS).get('wts_algo') == 'ada_quantize'
        ):
            self.check_ada_quantize_layers(graph, config, supported_layers)
        ordered_config = self.root.sort(config)
        config_file = create_empty_file(config_file, check_exist=True)
        with open(config_file, 'w') as fid:
            json.dump(ordered_config, fid, indent=4, separators=(',', ':'))

        LOGGER.logi(
            'Generate config file:{} from proto success!'.format(config_file),
            module_name=_MODULE_NAME,
        )

    def check_ada_quantize_layers(self, graph, config, supported_layers):
        for layer in supported_layers:
            if (
                config.get(layer).get(WEIGHT_QUANT_PARAMS).get('wts_algo')
                == 'ada_quantize'
                and layer not in self.graph_querier.get_ada_quant_layers(graph)
            ):
                del config[layer][WEIGHT_QUANT_PARAMS]

    def check_common_config_dmq_layers(self, graph):
        '''check common_config layer support dmq_balancer'''
        quant_layers = PARAM_POOL.get_quant_layers()
        if not [
            layer
            for layer in quant_layers
            if layer in self.graph_querier.get_support_dmq_balancer_layers(graph)
        ]:
            LOGGER.logw(
                "Except for skip_layers or skip_types, no layer in the graph supports dmq_balancer. "
                "Please remove dmq_balancer from the config file."
            )

    def check_int16_quantize_layers(self, graph, config, supported_layers):
        '''check layer support int 16 ptq quantize'''
        for layer in supported_layers:
            if (
                config.get(layer).get(ACTIVATION_QUANT_PARAMS).get('num_bits') == 16
                and layer
                not in self.graph_querier.get_support_int16_quantizable_layers(graph)
            ):
                config.get(layer).get(ACTIVATION_QUANT_PARAMS)['num_bits'] = 8
                LOGGER.logw(
                    "Layer {} does not support int16_quantizable, set int8".format(
                        layer
                    )
                )

    def check_int4_weight_quant_axis(self, graph, config, quant_layers):
        '''Skip INT4 layers whose final Deploy pack axis is odd.'''
        skipped_layers = []
        for layer in quant_layers:
            layer_cfg = config.get(layer)
            wts_ptq = layer_cfg.get(WEIGHT_QUANT_PARAMS)
            wts_retrain = layer_cfg.get('retrain_weight_config')
            is_int4 = (wts_ptq is not None and wts_ptq.get('num_bits') == 4) or (
                wts_retrain is not None and wts_retrain.get('dst_type') == 'INT4'
            )
            if not is_int4:
                continue
            if self.graph_querier.is_int4_weight_pack_axis_even(graph, layer):
                continue
            layer_cfg['quant_enable'] = False
            if wts_retrain is not None:
                layer_cfg['retrain_enable'] = False
            skipped_layers.append(layer)
            LOGGER.logw(
                "Cannot quantize layer '{}' with INT4 weights in the PTQ config check: its final Deploy "
                "weight pack axis is invalid or odd; the layer remains in floating point.".format(
                    layer
                ),
                module_name=_MODULE_NAME,
            )

        return [layer for layer in quant_layers if layer not in skipped_layers]

    def check_per_group_quant_layers(self, graph, config, supported_layers):
        '''PER_GROUP is only supported on Linear (deploy Gemm/MatMul).

        Per the design, applying PER_GROUP to other quantizable layer types
        must fail loudly with the offending layer names instead of silently
        falling back to per-channel/per-tensor.
        '''
        per_group_supported = ('Linear', 'Gemm', 'MatMul')
        layer_type = self.graph_querier.get_name_type_dict(graph)
        invalid_layers = []
        missing_group_size = []
        for layer in supported_layers:
            layer_cfg = config.get(layer) or {}
            wts_param = layer_cfg.get(WEIGHT_QUANT_PARAMS) or {}
            if wts_param.get('quant_strategy') != 'PER_GROUP':
                continue
            if wts_param.get('group_size') is None:
                missing_group_size.append(layer)
            if layer_type.get(layer) not in per_group_supported:
                invalid_layers.append('{}[{}]'.format(layer, layer_type.get(layer)))
        if missing_group_size:
            raise ValueError(
                'PER_GROUP quantization requires group_size, but it is not '
                'configured for layers: {}.'.format(', '.join(missing_group_size))
            )
        if invalid_layers:
            raise ValueError(
                'PER_GROUP quantization only supports Linear/Gemm/MatMul, '
                'but got unsupported layers: {}.'.format(', '.join(invalid_layers))
            )

    def check_and_down_grade_winograd_num_bits(self, graph, config, supported_layers):
        '''check quant num bits and turn it into 8 if it not support int6 int7 quant'''
        for layer in supported_layers:
            wts_quant_bits = (
                config.get(layer).get('weight_quant_params').get('num_bits')
            )
            if (
                wts_quant_bits in WINOGRAD_NUM_BITS
                and layer
                not in self.graph_querier.get_support_winograd_quant_layers(graph)
            ):
                config.get(layer).get('weight_quant_params')['num_bits'] = (
                    DEFAULT_NUM_BITS
                )
                LOGGER.logi(
                    "Layer {} does not support weight num bits {}, set int8".format(
                        layer, wts_quant_bits
                    )
                )

    def remove_config_not_support_dmq_balancer(self, graph, config, supported_layers):
        '''remove not support dmq_balancer layer in config'''
        for layer in supported_layers:
            if config.get(layer).get(
                'dmq_balancer_param'
            ) and layer not in self.graph_querier.get_support_dmq_balancer_layers(
                graph
            ):
                config.get(layer).pop('dmq_balancer_param')
                LOGGER.logw(
                    "Layer {} does not support dmq_balancer, "
                    "remove dmq_balancer in config file".format(layer)
                )

    def check_skip_layers(self, graph, skip_layers):
        '''check skip layers'''
        repeated_items = find_repeated_items(skip_layers)
        check_no_repeated(repeated_items, 'skip_layers')
        layer_type = self.graph_querier.get_name_type_dict(graph)
        for layer in skip_layers:
            if layer not in layer_type:
                raise ValueError("Layer {} does not exist in the graph.".format(layer))
        if self.enable_quant:
            target_type = self.quantizable_type
            feature = "quantization"
        elif self.enable_approximate:
            target_type = self.approximate_type
            feature = "approximation"
        for layer in skip_layers:
            if layer_type.get(layer) not in target_type:
                raise ValueError("Layer {} does not support {}.".format(layer, feature))

    def check_skip_types(self, skip_types):
        '''check skip types'''
        repeated_items = find_repeated_items(skip_types)
        check_no_repeated(repeated_items, 'skip_types')

        for item in skip_types:
            if item not in self.quantizable_type:
                raise ValueError(
                    "Layer type {} does not support quantize.".format(item)
                )

        quant_type = set(self.quantizable_type) - set(skip_types)
        if not quant_type:
            raise ValueError('Except skip_types, no type need to quantize.')

    def get_supported_layers(self, graph, tensor_quant_valid=False):
        '''get supported layers'''
        if self.enable_quant:
            supported_layers = self.graph_querier.get_support_quant_layers(graph)
            feature = 'quantization'
        elif self.enable_approximate:
            supported_layers = self.graph_querier.get_support_approximate_layers(graph)
            feature = 'approximation'
        if not supported_layers and not tensor_quant_valid:
            raise ValueError('No layer support {} in the graph.'.format(feature))
        for item in self.root.get_keys():
            if item in supported_layers:
                raise ValueError(
                    '{} is a global parameter, can not be a layer name'.format(item)
                )
        return supported_layers

    def check_quant_tensor_valid(self, graph, quant_tensors):
        '''
        Function: check quant tensor's validation by the graph, note that
        tensor quantization is only valid for tensorflow network
        '''
        if hasattr(self.graph_checker, 'check_tensor_quant'):
            self.graph_checker.check_tensor_quant(graph, quant_tensors)

    def set_param_pool(self, quant_layers, graph):
        '''set params used by field'''
        if self.enable_quant:
            supported_layers = self.graph_querier.get_support_quant_layers(graph)
        elif self.enable_approximate:
            supported_layers = self.graph_querier.get_support_approximate_layers(graph)
        layer_type = self.graph_querier.get_name_type_dict(graph)
        PARAM_POOL.clear()
        PARAM_POOL.set_quant_layers(quant_layers)
        PARAM_POOL.set_supported_layers(supported_layers)
        PARAM_POOL.set_layer_type(layer_type)

    def set_skip_layers(self, graph):
        """set the skip layers for onnx"""
        skip_layers = self.graph_querier.get_skip_quant_layers(graph)
        PARAM_POOL.set_skip_layers(skip_layers)

    def create_quant_config(
        self,  # pylint: disable=too-many-arguments
        config_file,
        graph,
        skip_layers=None,
        batch_num=1,
        activation_offset=True,
    ):
        '''
        create json config file from parameters.
        Inputs:
            config_file: json config file path
            graph: a graph
            skip_layers: layers to skip quantize
            batch_num: the batch number used for calibration
            activation_offset: whether use offset for activation quant
        Returns:
            None
        '''
        self.check_skip_layers(graph, skip_layers)
        supported_layers = self.get_supported_layers(graph)
        quant_layers = set(supported_layers) - set(skip_layers)
        if not quant_layers:
            if self.enable_quant:
                raise ValueError('Except skip_layers, no layer needs to quantize.')
            elif self.enable_approximate:
                raise ValueError('Except skip_layers, no layer needs to approximate.')

        quant_config = {}
        # fill global parameters
        if self.capacity.is_enable('BATCH_NUM'):
            quant_config[BATCH_NUM] = batch_num

        self.set_param_pool(quant_layers, graph)

        if self.enable_quant:
            quant_config['activation_offset'] = activation_offset
            # set parameter
            self.root.check(None, quant_config)
            weight_only_layers = _collect_weight_only_layers(quant_config)
            self.root.fill_default(quant_config)
            self._fill_default_activation_asymmetric(
                graph, quant_config, supported_layers, ['any', activation_offset]
            )
            _clear_weight_only_act_defaults(quant_config, weight_only_layers)
            _check_weight_only_layer_types(graph, quant_config, weight_only_layers)
            if quant_config.get(FAKEQUANT_PRECISION_MODE, None) == 'DEFAULT':
                del quant_config[FAKEQUANT_PRECISION_MODE]
            ordered_config = self.root.sort(quant_config)

            config_file = create_empty_file(config_file, check_exist=True)
            with open(config_file, 'w') as fid:
                json.dump(ordered_config, fid, indent=4, separators=(',', ':'))
            LOGGER.logi(
                'Generate quant config file:{} success!'.format(config_file),
                module_name=_MODULE_NAME,
            )
        elif self.enable_approximate:
            # set parameter
            self.root.check(None, quant_config)
            self.root.fill_default(quant_config)
            if quant_config.get(FAKEQUANT_PRECISION_MODE, None) == 'DEFAULT':
                del quant_config[FAKEQUANT_PRECISION_MODE]
            ordered_config = self.root.sort(quant_config)
            return ordered_config

        return None

    def check_activation_symmetric_valid(self, graph, config, layer_name):
        '''check current layer if support symmetric'''
        symmetric_limit_layers = self.graph_querier.get_act_symmetric_limit_layers(
            graph
        )
        if (
            layer_name in symmetric_limit_layers
            and config.get(ACTIVATION_QUANT_PARAMS).get(ASYMMETRIC) is True
        ):
            raise ValueError(
                'current layer {} only support act symmetric quant.'.format(layer_name)
            )

    def check_int16_quantize_valid(self, graph, layer_name):
        '''check current layer if support int16 quantize'''
        int16_quantizable_layers = (
            self.graph_querier.get_support_int16_quantizable_layers(graph)
        )
        if layer_name not in int16_quantizable_layers:
            raise ValueError(
                'current layer {} does not support int16 quant.'.format(layer_name)
            )

    def parse_config_file(self, config_file, graph):
        '''
        parse config file, check incorrect value, and fill default value.
        Inputs:
            config_file: calibration json config file path
            graph: a graph
        Returns:
            quant_config: calibration quant config dict
        '''

        def _detect_repetitive_key_hook(lst):
            '''a hook function for detect repeated key in config file.'''
            keys = [key for key, value in lst]
            repeat_keys = find_repeated_items(keys)
            check_no_repeated(repeat_keys, config_file)
            result = {}
            for key, value in lst:
                result[key] = value
            return result

        with open(config_file, 'r') as fid:
            quant_config = json.load(fid, object_pairs_hook=_detect_repetitive_key_hook)

        quant_layers = []
        layer_type = self.graph_querier.get_name_type_dict(graph)
        for item in quant_config:
            if item in self.root.get_keys():
                continue
            if (
                item in layer_type
                and isinstance(quant_config.get(item), dict)
                and quant_config.get(item)
                .get(ACTIVATION_QUANT_PARAMS)
                .get('num_bits', 8)
                == 16
            ):
                self.check_int16_quantize_valid(graph, item)
            if (
                item in layer_type
                and isinstance(quant_config.get(item), dict)
                and quant_config.get(item).get('quant_enable', False)
            ):
                self.check_activation_symmetric_valid(
                    graph, quant_config.get(item), item
                )
                quant_layers.append(item)

        # check quant layer's validation by the graph
        if quant_config.get('tensor_quantize'):
            self.check_quant_tensor_valid(graph, quant_config.get('tensor_quantize'))
        quant_layers = self.check_int4_weight_quant_axis(
            graph, quant_config, quant_layers
        )
        self.set_param_pool(quant_layers, graph)
        self.root.check(None, quant_config)
        weight_only_layers = _collect_weight_only_layers(quant_config)
        self.root.fill_default(quant_config)
        weight_compress_only_layers = _collect_weight_compress_only_layers(quant_config)
        _apply_weight_compress_only(quant_config, weight_compress_only_layers)
        weight_only_layers = list(
            dict.fromkeys(weight_only_layers + weight_compress_only_layers)
        )
        _clear_weight_only_act_defaults(quant_config, weight_only_layers)
        _check_weight_only_layer_types(graph, quant_config, weight_only_layers)
        self.check_per_group_quant_layers(graph, quant_config, quant_layers)

        # With enable_shift_value set to 'all', the FIXED_SHIFT_VALUE_TYPES
        # layers are forced onto the FP16 path: they are dropped from the
        # quant layers so the quantization passes skip them and only
        # fixed_shift_value is calibrated.
        if quant_config.get(ENABLE_SHIFT_VALUE) == 'all':
            shift_type_layers = [
                item
                for item in quant_layers
                if layer_type.get(item) in self.fixed_shift_value_types
            ]
            if shift_type_layers:
                LOGGER.logi(
                    "enable_shift_value is 'all', layers {} are forced to the "
                    "FP16 shift value calibration path.".format(shift_type_layers),
                    module_name=_MODULE_NAME,
                )
                quant_layers = [
                    item for item in quant_layers if item not in shift_type_layers
                ]
            self.set_param_pool(quant_layers, graph)

        for item in list(quant_config):
            if item in self.root.get_keys():
                continue
            if item not in quant_layers:
                quant_config.pop(item)
        LOGGER.logd('quant_config:', module_name=_MODULE_NAME)
        for item in quant_config.items():
            LOGGER.logd(item, module_name=_MODULE_NAME)
        return quant_config

    def _init_quant_tree(self, root, capacity):
        '''init config tree for post training quantization'''
        root.add_child('activation_offset', ActOffsetField(capacity))
        if capacity.is_enable('JOINT_QUANT'):
            root.add_child('joint_quant', JointQuantField(capacity))
        if capacity.is_enable('WEIGHT_OFFSET'):
            root.add_child('weight_offset', WtsOffsetField(capacity))

        root.add_child('do_fusion', DoFusionField(capacity))
        root.add_child(
            'fakequant_precision_mode', FakequantPrecisionModeField(capacity)
        )
        root.add_child('enable_shift_value', EnableShiftValueField(capacity))
        root.add_child('skip_fusion_layers', SkipFusionLayersField(capacity))

        layer_plh = root.add_placeholder(LayerPlhField(capacity))
        layer_plh.add_child('quant_enable', QuantEnableField(capacity))
        layer_plh.add_child('dmq_balancer_param', DMQBalancerParamField(capacity))
        layer_plh.add_child('weight_compress_only', WeightCompressOnlyField(capacity))
        self._add_act_param(layer_plh, capacity)

        wgt_param = layer_plh.add_child(
            'weight_quant_params', WgtQuantParamsField(capacity)
        )

        wgt_param.add_child('num_bits', WtsNumBitsField(capacity))
        self._add_wts_param(wgt_param, capacity)
        wgt_param.add_child('channel_wise', ChannelWiseField(capacity))
        wgt_param.add_child('quant_strategy', WeightQuantStrategyField(capacity))
        wgt_param.add_child('group_size', GroupSizeField(capacity))
        wgt_param.add_child('wts_algo', WtsAlgoField(capacity))

        if capacity.is_enable('TENSOR_QUANTIZE'):
            tensor_container = root.add_child(
                'tensor_quantize', TensorQuantizeField(capacity)
            )
            tensor_container.add_child('layer_name', LayerNameField(capacity))
            tensor_container.add_child('input_index', InputIndexField(capacity))
            self._add_act_param(tensor_container, capacity)

    def _init_approximate_tree(self, capacity):
        '''init config tree for post training op approximation'''
        layer_plh = self.root.add_placeholder(LayerPlhField(capacity))
        layer_plh.add_child('approximate_enable', QuantEnableField(capacity))
        layer_plh.add_child('approximate_algo', ApproximateAlgoField(capacity))

    def _get_proto_config(self):
        if self.capacity.get_capacity_type() == ASCEND_CAPACITY_TYPE:
            return calibration_config_ascend_pb2.AMCTConfig()
        return calibration_config_pb2.AMCTConfig()

    def _find_quant_layers(self, global_config, graph):
        '''find and check quantable layers in the graph'''
        skip_layers = global_config.get('skip_layers')
        self.check_skip_layers(graph, skip_layers)
        skip_types = global_config.get('skip_layer_types')
        self.check_skip_types(skip_types)
        quant_layers = []
        # step1: check tensor quant is valid, or raise Error in check
        tensor_quant_valid = False
        if global_config.get('tensor_quantize'):
            self.check_quant_tensor_valid(graph, global_config.get('tensor_quantize'))
            tensor_quant_valid = True
            LOGGER.logi("Check quant tensor success!")
        # step2: check layers in QUANTIZABLE_TYPES
        supported_layers = self.get_supported_layers(graph, tensor_quant_valid)
        # step3: remove skipped type and layer
        layer_type = self.graph_querier.get_name_type_dict(graph)
        for item in supported_layers:
            if layer_type.get(item) in skip_types:
                continue
            if item in skip_layers:
                continue
            quant_layers.append(item)
        # step4: check quant_layers empty and tensor quant invalid
        if not quant_layers and not tensor_quant_valid:
            enable_shift_value = global_config.get(ENABLE_SHIFT_VALUE)
            if enable_shift_value == 'all':
                shift_layers = self._shift_value_layers(supported_layers, layer_type)
            elif enable_shift_value == 'auto':
                # the skipped shift value targets are not quantized, they run
                # the FP16 shift value calibration path instead
                skipped_layers = [
                    item
                    for item in supported_layers
                    if item in skip_layers or layer_type.get(item) in skip_types
                ]
                shift_layers = self._shift_value_layers(skipped_layers, layer_type)
            else:
                shift_layers = []
            if not shift_layers:
                raise ValueError(
                    'Except skip_layers or skip_types, no layer need to quantize.'
                )
            LOGGER.logi(
                "enable_shift_value is '{}', {} shift value target layers run "
                "the FP16 shift value calibration path.".format(
                    enable_shift_value, len(shift_layers)
                ),
                module_name=_MODULE_NAME,
            )
            self.set_param_pool(quant_layers, graph)
            return supported_layers, layer_type

        self.set_param_pool(quant_layers, graph)
        return supported_layers, layer_type

    def _shift_value_layers(self, layers, layer_type):
        '''get the layers among ``layers`` whose type is a shift value target'''
        return [
            item
            for item in layers
            if layer_type.get(item) in self.fixed_shift_value_types
        ]

    def get_skipped_shift_value_layers(self, graph, quant_config):
        '''get the shift value target layers skipped by a parsed quant config:
        the quantizable FIXED_SHIFT_VALUE_TYPES layers that are not quantized
        (absent from the config or quant_enable=False). They run the FP16
        shift value search in enable_shift_value='auto' mode, so this is the
        parse path counterpart of the _find_quant_layers check (the config
        file carries no skip_layers / skip_layer_types, the graph decides).
        Returns [] unless the mode is 'auto'.'''
        if quant_config.get(ENABLE_SHIFT_VALUE) != 'auto':
            return []
        layer_type = self.graph_querier.get_name_type_dict(graph)
        skipped_layers = [
            item
            for item in self.graph_querier.get_support_quant_layers(graph)
            if not (quant_config.get(item) or {}).get('quant_enable')
        ]
        return self._shift_value_layers(skipped_layers, layer_type)

    def _find_approx_layers(self, global_config, graph):
        '''find and check approximatable ops in the graph'''
        skip_approx_layers = global_config.get('skip_approximation_layers')
        self.check_skip_layers(graph, skip_approx_layers)
        approx_layers = []
        supported_layers = self.get_supported_layers(graph)
        layer_type = self.graph_querier.get_name_type_dict(graph)
        for item in supported_layers:
            if item in skip_approx_layers:
                continue
            approx_layers.append(item)
        if not approx_layers:
            raise ValueError(
                'Except skip_layers or skip_types, no layer needs to be approximated.'
            )
        self.set_param_pool(approx_layers, graph)
        return supported_layers, layer_type

    def _create_approx_config_from_proto(self, global_config, graph):
        '''create config from proto for op approximation'''
        self._find_approx_layers(global_config, graph)
        config = OrderedDict()
        for item in self.root.get_keys():
            if item in global_config and global_config.get(item) is not None:
                config[item] = global_config.get(item)
        self.root.fill_default(config)
        self.root.check(None, config)
        ordered_config = self.root.sort(config)
        return ordered_config

    def _fill_default_activation_asymmetric(
        self, graph, config, supported_layers, act_common_config
    ):
        '''fill default asymmetric value for activation_quant_params.'''
        symmetric_limit_layers = self.graph_querier.get_act_symmetric_limit_layers(
            graph
        )
        for item in supported_layers:
            if not config.get(item).get(ACTIVATION_QUANT_PARAMS):
                # weight-only layer: activation stays unquantized, do not
                # re-inject activation defaults here.
                continue
            if item in symmetric_limit_layers:
                config.get(item).get(ACTIVATION_QUANT_PARAMS)[ASYMMETRIC] = False
                LOGGER.logi(
                    "Layer {} does not support asymmetric quant, set symmetric".format(
                        item
                    )
                )
            if config.get(item).get(ACTIVATION_QUANT_PARAMS).get(ASYMMETRIC) is None:
                self.set_global_asymmetric(
                    config.get(item).get(ACTIVATION_QUANT_PARAMS),
                    act_common_config,
                    config.get('activation_offset'),
                )
        # fill asymmetric value for tensor_quantize
        for item in config.get('tensor_quantize', []):
            if item.get(ACTIVATION_QUANT_PARAMS).get(ASYMMETRIC) is None:
                self.set_global_asymmetric(
                    item.get(ACTIVATION_QUANT_PARAMS),
                    act_common_config,
                    config.get('activation_offset'),
                )


def check_config_quant_enable(quant_config, skipped_shift_value_layers=None):
    """check whether no quant enable layer"""
    quant_enable_layers = []
    for key, _ in quant_config.items():
        if not isinstance(quant_config[key], dict):
            continue
        if quant_config.get(key).get("quant_enable"):
            quant_enable_layers.append(key)
    if quant_config.get('tensor_quantize'):
        quant_enable_layers.append('tensor_quantize')
    if quant_enable_layers == [] and quant_config.get(ENABLE_SHIFT_VALUE) != 'all':
        # 'auto': no layer is quantized, but the shift value targets skipped
        # by the user still run the sv search -- the caller confirms them
        # against the graph (ConfigBase.get_skipped_shift_value_layers)
        if (
            quant_config.get(ENABLE_SHIFT_VALUE) == 'auto'
            and skipped_shift_value_layers
        ):
            LOGGER.logw(
                "No layer is quantized and enable_shift_value is 'auto': only "
                "the fixed_shift_value of the skipped shift value target layers "
                "{} is calibrated.".format(skipped_shift_value_layers),
                module_name=_MODULE_NAME,
            )
            return
        LOGGER.loge(
            "No quant enable layer in quant config file, "
            "please check the quant config file.",
            module_name=_MODULE_NAME,
        )
        raise RuntimeError(
            "No quant enable layer in quant config file, "
            "please check the quant config file."
        )


def check_config_dmq_balancer(quant_config):
    """check whether no dmq_balancer layer"""
    for key, _ in quant_config.items():
        if not isinstance(quant_config[key], dict):
            continue
        if quant_config[key].get("dmq_balancer_param"):
            return
    LOGGER.loge(
        "No dmq_balancer layer exists in the quant config file. Please check whether the quant config file "
        "matches the graph or whether the graph contains a layer that supports dmq_balancer.",
        module_name=_MODULE_NAME,
    )
    raise RuntimeError(
        "No dmq_balancer layer in quant config file, "
        "please check whether the quant config file matches or whether a layer in graph that supports dmq_balancer."
    )
