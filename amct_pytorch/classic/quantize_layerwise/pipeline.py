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

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import contextlib
import copy
import gc

import torch

from amct_pytorch.classic.quantize_layerwise.artifact_export import (
    ensure_classic_registrations,
)
from amct_pytorch.classic.quantize_layerwise.adapter import (
    read_model_config,
    resolve_model_type,
)
from amct_pytorch.classic.quantize_layerwise.config import (
    _FIXED_ADAPTER_ARGS,
    LayerwiseConfig,
    LayerwiseConfigError,
    effective_inputs_value,
    resolve_model_dtype,
)
from amct_pytorch.classic.quant_result import (
    QuantResultWriter,
    is_quant_result_supported,
)
from amct_pytorch.common.config.parser import check_skip_layer
from amct_pytorch.common.models.llm.common.quant_apply import set_model_to_observe
from amct_pytorch.common.utils.log import LOGGER
from amct_pytorch.common.utils.seed_utils import seed_everything
from amct_pytorch.common.utils.serialization import dtype_name

__all__ = [
    'LayerwiseConfig',
    'LayerwiseConfigError',
    'PlannedUnit',
    'artifact_source',
    'layerwise_target_args',
    'plan_layer_units',
    'plan_units',
    'quant_target_scope',
    'quantize_layerwise',
    'requires_calibration_input',
    'SolvedUnit',
    'solve_linear',
    'solve_unit',
    'targets_for_units',
    'unit_markers',
]

# Map a unit's module path to its CLI quant target; checked in order.
_TARGET_MARKERS = (
    ('expert', 'moe'),
    ('self_attn', 'attn-linear'),
    ('linear_attn', 'attn-linear'),
)

#: Targets in the order a block should be built with.
_TARGET_ORDER = ('attn-linear', 'moe', 'mlp')


@dataclass(frozen=True)
class PlannedUnit:
    """One artifact unit of one layer, ready to be solved and written."""

    layer_idx: int
    relative_name: str
    layer_name: str
    module: Any
    source_type: str
    source_module: Any
    block_relative_name: str = None
    block: Any = None
    skip: bool = False


def plan_layer_units(
    adapter, block, layer_idx, expected_names, algorithm_names, skip_layers=None
):
    """Plan the ``Linear`` units one layer contributes."""
    planned = []
    prefix = adapter.module_prefix(layer_idx)
    unit_filter = getattr(adapter, 'layerwise_unit_filter', None)
    block_path = getattr(adapter, 'layerwise_block_path', None)
    for layer_name in expected_names:
        relative_name = layer_name[len(prefix) :]
        if callable(unit_filter) and not unit_filter(layer_idx, relative_name):
            continue
        block_relative_name = (
            block_path(relative_name, layer_idx)
            if callable(block_path)
            else relative_name
        )
        try:
            module = block.get_submodule(block_relative_name)
        except AttributeError:
            raise RuntimeError(
                'layer {} was expected to hold a quantizable unit at {} '
                '(block path {}), but the rebuilt block has no such module; the '
                'config selection and the block disagree about the layer '
                'structure.'.format(layer_idx, relative_name, block_relative_name)
            ) from None
        source_type, source_module = artifact_source(
            algorithm_names, module, layer_name
        )
        planned.append(
            PlannedUnit(
                layer_idx=layer_idx,
                relative_name=relative_name,
                layer_name=layer_name,
                module=module,
                source_type=source_type,
                source_module=source_module,
                block_relative_name=block_relative_name,
                block=block,
                skip=check_skip_layer(layer_name, skip_layers),
            )
        )
    planned.sort(key=lambda item: item.layer_name)
    return planned


def artifact_source(algorithm_names, module, layer_name):
    """Return ``(source_type, source_module)`` the artifact will record."""
    from amct_pytorch.algorithms import AlgorithmRegistry
    from amct_pytorch.classic.quantize_layerwise.artifact_export import (
        resolve_artifact_algorithm_names,
    )

    # Artifact names, not the recipe names: convert() resolves reload by them.
    algorithms = resolve_artifact_algorithm_names(
        list(algorithm_names) if algorithm_names else None
    )
    sources = {}
    for algorithm in algorithms:
        registered = AlgorithmRegistry.algo.get(algorithm) or {}
        if not registered:
            raise LayerwiseConfigError(
                "algorithm '{}' is not registered in the classic registry, so no "
                'module can reload its units.'.format(algorithm)
            )
        for source_type, quant_cls in registered.items():
            # Several algorithms may share a source type only when they resolve
            # to the same classic reload class.
            expected = sources.get(source_type)
            if expected is not None and expected is not quant_cls:
                raise LayerwiseConfigError(
                    "algorithms {} resolve source type '{}' to different classic "
                    'reload classes; one unit must reload as one class.'.format(
                        algorithms, source_type
                    )
                )
            sources[source_type] = quant_cls
    algorithm = algorithms[0]

    for candidate, candidate_module in (
        (type(module).__name__, module),
        (
            type(getattr(module, 'linear', None)).__name__,
            getattr(module, 'linear', None),
        ),
    ):
        quant_cls = sources.get(candidate)
        if quant_cls is None:
            continue
        if not is_quant_result_supported(quant_cls):
            raise LayerwiseConfigError(
                "algorithm '{}' resolves the unit '{}' of type '{}' to {}, which "
                'does not declare the artifact contract (``supports_quant_result`` '
                'plus ``quant_param_keys``). The unit could be written but never '
                'reloaded, so it cannot be quantized by this pipeline.'.format(
                    algorithm, layer_name, candidate, quant_cls
                )
            )
        return candidate, candidate_module

    raise LayerwiseConfigError(
        "algorithm '{}' has no artifact contract for the unit '{}' of type '{}'; "
        'it registers {}. A per-Linear recipe needs the projection it wraps to '
        'declare one (``supports_quant_result`` plus ``quant_param_keys``).'.format(
            algorithm,
            layer_name,
            type(module).__name__,
            ', '.join(sorted(str(source) for source in sources)),
        )
    )


def unit_markers(adapter):
    """The ``(marker, quant_target)`` pairs this adapter's unit paths follow."""
    resolver = getattr(adapter, 'unit_target_markers', None)
    return resolver() if callable(resolver) else None


def targets_for_units(unit_names, markers=None):
    """Return the CLI quant targets that cover ``unit_names``, in a fixed order."""
    if markers is None:
        markers = _TARGET_MARKERS
    targets = set()
    for name in unit_names:
        for marker, target in markers:
            if marker in name:
                targets.add(target)
                break
        else:
            targets.add('mlp')
    return [target for target in _TARGET_ORDER if target in targets]


class _LayerwiseArgs(SimpleNamespace):
    """Namespace whose ``quant_target`` stays two-way synchronized with an adapter."""

    @property
    def quant_target(self):
        return self._quant_target

    @quant_target.setter
    def quant_target(self, value):
        self._quant_target = value
        adapter = getattr(self, '_adapter', None)
        if adapter is not None:
            adapter.quant_target = value

    def __deepcopy__(self, memo):
        """Copy the namespace without deep-copying the adapter it points at."""
        cloned = _LayerwiseArgs.__new__(_LayerwiseArgs)
        memo[id(self)] = cloned
        for key, value in vars(self).items():
            if key == '_adapter':
                continue
            setattr(cloned, key, copy.deepcopy(value, memo))
        cloned._adapter = None
        return cloned


def layerwise_target_args(adapter):
    """Return ``adapter.args`` with ``quant_target`` synchronized to the adapter."""
    args = adapter.args
    if not isinstance(args, _LayerwiseArgs):
        fields = vars(args)
        # quant_target is a property; keep it out of the instance dict.
        fields.pop('quant_target', None)
        args = _LayerwiseArgs(**fields)
        adapter.args = args

    args._adapter = adapter
    args.quant_target = adapter.quant_target
    return args


@contextlib.contextmanager
def quant_target_scope(adapter, targets):
    """Temporarily pin ``adapter`` and its ``args`` to a set of quant targets."""
    pinned = [targets] if isinstance(targets, str) else list(targets)
    if not pinned:
        raise ValueError('quant_target_scope needs at least one quant target.')
    args = layerwise_target_args(adapter)
    original_adapter = adapter.quant_target
    original_args = args.quant_target
    adapter.quant_target = list(pinned)
    args.quant_target = list(pinned)
    try:
        yield args
    finally:
        args.quant_target = original_args
        adapter.quant_target = original_adapter


def module_has_trainable_params(module):
    """Return whether ``module`` exposes trainable parameters.

    Mirrors the mainline ``block_calibrator`` gradient matcher: a quantized
    module that reports non-empty ``trainable_params()`` is trained by the
    gradient solver, while one that reports none is solved by forward-only
    calibration. Solver choice therefore follows the module's parameters, not
    an algorithm-name declaration.
    """
    params_fn = getattr(module, 'trainable_params', None)
    if callable(params_fn) and any(param is not None for param in params_fn()):
        return True
    for child in module.modules():
        if child is module:
            continue
        child_fn = getattr(child, 'trainable_params', None)
        if callable(child_fn) and any(param is not None for param in child_fn()):
            return True
    return False


def solve_linear(
    linear,
    layer_name,
    quant_config,
    blocks,
    algorithm_name=None,
    args=None,
):
    """Solve one Linear and return ``(quant_module_type, tensors, non_tensor)``."""
    solved = solve_unit(
        linear,
        layer_name,
        quant_config,
        blocks,
        algorithm_name=algorithm_name,
        args=args,
    )
    return solved.module_type, solved.tensors, solved.non_tensor


def _build_algorithm_for_unit(algorithm_cls, args, context, module, layer_name):
    """Construct a calibration algorithm with the signature it declares."""
    import inspect

    parameters = list(inspect.signature(algorithm_cls.__init__).parameters.values())[1:]
    names = {parameter.name for parameter in parameters}
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kwargs = {}
    if 'context' in names or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters
    ):
        kwargs['context'] = context
    solve_args = args
    if not hasattr(args, 'w_size'):
        weight = getattr(module, 'weight', None)
        if weight is not None:
            solve_args = copy.copy(args)
            solve_args.w_size = tuple(weight.shape)
    if len(positional) >= 2 and positional[1].name == 'w_bits':
        return algorithm_cls(solve_args, getattr(solve_args, 'w_bits', None), **kwargs)
    for parameter in positional[1:]:
        if (
            parameter.name == 'context'
            and parameter.default is not inspect.Parameter.empty
        ):
            continue
        if parameter.default is inspect.Parameter.empty:
            raise ValueError(
                "algorithm '{}' cannot be built for a per-Linear calibration "
                "solve: its constructor needs '{}', which a per-Linear solve "
                'does not supply. Use a gradient recipe solved on the block, '
                'or remove the algorithm.'.format(
                    algorithm_cls.__name__, parameter.name
                )
            )
    return algorithm_cls(solve_args, **kwargs)


@dataclass(frozen=True)
class SolvedUnit:
    """One solved artifact unit: what to store, and the module that computes it."""

    module_type: str
    tensors: dict
    non_tensor: dict
    module: Any


def solve_unit(
    module,
    layer_name,
    quant_config,
    blocks,
    algorithm_name=None,
    args=None,
    source_type='Linear',
):
    """Solve one artifact unit through its ``ALGO_REGISTRY`` algorithm."""
    from amct_pytorch.algorithms.quant import register_algorithms
    from amct_pytorch.algorithms.quant.base import WeightAlgoContext
    from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY
    from amct_pytorch.common.optimization import SOLVER_REGISTRY, register_solvers

    register_algorithms()
    if args is None:
        raise ValueError(
            'solving a layer needs the adapter args the algorithm was built '
            'against (dtype, bit width, block size).'
        )
    registered = list(quant_config['algorithm'])
    if not registered:
        raise ValueError(
            "quant_config of layer '{}' must name at least one algorithm, "
            'got {}.'.format(layer_name, registered)
        )
    artifact_algorithm = registered[0] if len(registered) == 1 else registered
    algorithm_name = algorithm_name or registered[0]

    context = WeightAlgoContext(
        ori_module=module, layer_name=layer_name, quant_config=quant_config
    )
    algorithm_cls = ALGO_REGISTRY.get_item(algorithm_name).target
    algorithm = _build_algorithm_for_unit(
        algorithm_cls, args, context, module, layer_name
    )
    # Same rule as mainline block_calibrator: trainable parameters mean the
    # gradient solver owns the unit; none means forward-only calibration.
    solver_name = 'block' if module_has_trainable_params(algorithm) else 'calibrate'
    register_solvers()
    if not SOLVER_REGISTRY.has(solver_name):
        raise ValueError(
            "layerwise quantization solves layer '{}' with the '{}' solver, "
            'which this pipeline does not drive; supported solvers are '
            '{}.'.format(layer_name, solver_name, ', '.join(SOLVER_REGISTRY.list_all()))
        )
    if solver_name != 'calibrate':
        raise ValueError(
            "algorithm '{}' of layer '{}' exposes trainable parameters; "
            'gradient recipes are trained on the block, not solved per Linear '
            'by the calibration pipeline.'.format(algorithm_name, layer_name)
        )

    solver = SOLVER_REGISTRY.get(solver_name)(
        _solver_args(quant_config, module), 0, algorithm, max_iters=len(blocks)
    )
    solver.solve(blocks or ())
    exported = solver.finalize()

    return _reload_solved_unit(
        exported,
        artifact_algorithm,
        module,
        layer_name,
        quant_config,
        source_type=source_type,
    )


def _reload_solved_unit(
    exported, artifact_algorithm, module, layer_name, quant_config, source_type
):
    """Check one algorithm export against its reload class and load it back."""
    from amct_pytorch.classic.quantize_layerwise.artifact_convert import (
        checked_export,
        load_reload_module,
    )

    tensors, non_tensor, quant_cls, reference = checked_export(
        exported,
        artifact_algorithm,
        module,
        layer_name,
        quant_config,
        source_type=source_type,
    )
    reloaded = load_reload_module(reference, tensors, non_tensor)
    return SolvedUnit(quant_cls.__name__, tensors, non_tensor, reloaded)


def _freeze_algorithm(algorithm):
    """Stop an exported algorithm from changing in later observe forwards."""
    if algorithm is not None and hasattr(algorithm, '_observe_frozen'):
        algorithm._observe_frozen = True


def _freeze_module_algorithms(module):
    """Freeze every algorithm instance living anywhere under ``module``."""
    for child in module.modules():
        _freeze_algorithm(child)


def _solver_args(quant_config, linear):
    """Minimal namespace a solver reads; it never trains for calibration."""
    device = next((p.device for p in linear.parameters()), torch.device('cpu'))
    return SimpleNamespace(
        device=device,
        quant_target=[],
        batch_num=quant_config.get('batch_num'),
    )


def requires_calibration_input(layerwise_config):
    """Return whether solving this recipe needs captured activations."""
    if layerwise_config.activation_enabled:
        return True
    from amct_pytorch.algorithms.quant import (
        register_algorithms,
        requires_activations,
    )

    register_algorithms()
    return any(requires_activations(name) for name in layerwise_config.algorithm_names)


def _register_pipeline_components():
    """Register the dtype and algorithm modules the quant blocks expect."""
    from amct_pytorch.algorithms.quant import register_algorithms
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    register_algorithms()


def _build_adapter(layerwise_config, model_path, model_name):
    """Instantiate the checkpoint's adapter with the translated args."""
    from amct_pytorch.classic.quantize_layerwise.adapter import build_model_adapter

    _register_pipeline_components()
    args = layerwise_config.adapter_args(model_path, model_name or 'generic')
    adapter = build_model_adapter(model_path, args, model_name=model_name)
    validator = getattr(adapter, 'validate_layerwise_recipe', None)
    if callable(validator):
        validator(layerwise_config.algorithm_names)
    return adapter


def _log_resolved_recipe(layerwise_config, adapter_args):
    """Print the translated recipe once, so the run log shows what was resolved."""
    quant_cfg = layerwise_config.quant_cfg
    weights = quant_cfg.weights_cfg
    weights_desc = (
        '{} (strategy={}, symmetric={})'.format(
            weights.quant_type, weights.strategy, weights.symmetric
        )
        if weights.get_value() is not None
        else 'disabled'
    )
    fuzzy_weights = quant_cfg.fuzzy_configs.get('weights') or []
    if weights.get_value() is None and fuzzy_weights:
        weights_desc = 'fuzzy ({} pattern(s))'.format(len(fuzzy_weights))
    inputs_value = effective_inputs_value(quant_cfg)
    if inputs_value is not None:
        inputs_desc = '{} (strategy={}, symmetric={})'.format(
            inputs_value.get('quant_type'),
            inputs_value.get('strategy'),
            inputs_value.get('symmetric'),
        )
    else:
        inputs_desc = 'disabled'
    fixed = ', '.join(
        '{}={}'.format(key, value) for key, value in sorted(_FIXED_ADAPTER_ARGS.items())
    )
    LOGGER.logi(
        'quantization recipe: algorithm={}, weights={}, inputs={}, '
        'quant_dtype={}, w_bits={}, a_bits={}, batch_num={}, batch_size={}, '
        'num_samples={}, seq_len={}, fixed_adapter_args=[{}]'.format(
            '/'.join(layerwise_config.algorithm_names)
            if len(layerwise_config.algorithm_names) > 1
            else (layerwise_config.source_algorithm or 'minmax(default)'),
            weights_desc,
            inputs_desc,
            getattr(adapter_args, 'quant_dtype', None),
            getattr(adapter_args, 'w_bits', None),
            getattr(adapter_args, 'a_bits', None),
            layerwise_config.batch_num,
            layerwise_config.batch_size,
            layerwise_config.num_samples,
            layerwise_config.seq_len,
            fixed,
        ),
        'layerwise',
    )


def _source_model_fingerprint(adapter, model_config):
    """The artifact's source-model identity for a layerwise run."""
    resolver = getattr(adapter, 'source_model_type', None)
    if callable(resolver):
        model_type = resolver(model_config)
    else:
        adapter_config = getattr(getattr(adapter, 'model', None), 'config', None)
        model_type = getattr(adapter_config, 'model_type', None)
        if not isinstance(model_type, str) or not model_type.strip():
            model_type = model_config.get('model_type')
    if not isinstance(model_type, str) or not model_type.strip():
        raise ValueError(
            "the checkpoint's config.json has no usable 'model_type' and the "
            'built model exposes none; the quant result could not be matched '
            'to a model on reload.'
        )
    # LayerwiseConfig.parse already validated that the checkpoint declares a
    # supported source dtype (bfloat16 or float16), so record the real dtype:
    # convert() compares it against the model it is given, exactly like the
    # full pipeline artifact does.
    source_dtype = dtype_name(resolve_model_dtype(model_config))
    return {'model_type': model_type, 'torch_dtype': source_dtype}


def _names_by_layer(selected, prefixes, unit_filter):
    """Group ``selected`` module names by decoder layer, applying ``unit_filter``."""
    per_layer = []
    for layer_idx, prefix in enumerate(prefixes):
        names = []
        for name in selected:
            if not name.startswith(prefix):
                continue
            relative_name = name[len(prefix) :]
            if callable(unit_filter) and not unit_filter(layer_idx, relative_name):
                continue
            names.append(name)
        per_layer.append(sorted(names))
    return per_layer


def _layers_covered_by_skip_layers(adapter, layerwise_config, layer_indexes):
    """Return the subset of ``layer_indexes`` that ``skip_layers`` emptied."""
    from amct_pytorch.algorithms import AlgorithmRegistry
    from amct_pytorch.common.config.fields import SkipLayersField
    from amct_pytorch.common.config.parser import get_supported_layers

    if not layer_indexes or not layerwise_config.skip_layers:
        return []
    parsed_without_skip = copy.copy(layerwise_config.parsed)
    parsed_without_skip.skip_layers = SkipLayersField([])
    unskipped = get_supported_layers(
        adapter.model, parsed_without_skip, AlgorithmRegistry
    )
    prefixes = [adapter.module_prefix(index) for index in range(adapter.num_layers)]
    unit_filter = getattr(adapter, 'layerwise_unit_filter', None)
    unskipped_per_layer = _names_by_layer(unskipped, prefixes, unit_filter)
    return [index for index in layer_indexes if unskipped_per_layer[index]]


def plan_units(adapter, layerwise_config):
    """Return the artifact units the full pipeline would quantize, per layer."""
    from amct_pytorch.algorithms import AlgorithmRegistry
    from amct_pytorch.common.config.parser import get_supported_layers

    selected = get_supported_layers(
        adapter.model,
        layerwise_config.parsed,
        AlgorithmRegistry,
    )
    prefixes = [adapter.module_prefix(index) for index in range(adapter.num_layers)]
    unit_filter = getattr(adapter, 'layerwise_unit_filter', None)
    per_layer = _names_by_layer(selected, prefixes, unit_filter)
    outside = sorted(
        name
        for name in selected
        if not any(name.startswith(prefix) for prefix in prefixes)
    )
    if any(not names for names in per_layer):
        empty = [index for index, names in enumerate(per_layer) if not names]
        covered = _layers_covered_by_skip_layers(adapter, layerwise_config, empty)
        uncovered = [index for index in empty if index not in covered]
        if uncovered:
            raise ValueError(
                'the config selects no quantizable module in layer(s) {} of this '
                'model, and skip_layers does not cover them. Packed 3D routed '
                'experts are not per-Linear modules and stay in float; cover '
                'such layers with skip_layers or select a quantizable module '
                'in them.'.format(uncovered[:10])
            )
        LOGGER.logw(
            'no quantizable module was selected in layer(s) {}; they are '
            'covered by skip_layers and will stay in float.'.format(covered[:10]),
            'layerwise',
        )
    if not any(per_layer) and not outside:
        raise ValueError(
            'the config selects no quantizable module anywhere in this model, so '
            'there is no quant result to write. Check quant_cfg and skip_layers.'
        )
    return per_layer, outside


def _load_outside_modules(adapter, outside):
    """Materialize the checkpoint modules that hold ``outside`` units."""
    spec_names = {}
    for module, _ in adapter.get_embed_load_specs():
        for name, candidate in adapter.model.named_modules():
            if candidate is module:
                spec_names[name] = True
                break
    unknown = [name for name in outside if name not in spec_names]
    if unknown:
        raise ValueError(
            'quant result unit(s) {} live outside every decoder block, but the '
            'adapter declares no checkpoint prefix for them, so they cannot be '
            'loaded and calibrated.'.format(unknown)
        )
    adapter.load_embed_state_dict()
    return {name: adapter.model.get_submodule(name) for name in outside}


def _solve_layer(
    adapter,
    layer_idx,
    expected_names,
    layerwise_config,
    writer,
    layer_input=None,
):
    """Rebuild one layer, solve its units, and return its quantized output."""
    from amct_pytorch.classic.quantize_layerwise.blocks import build_solve_block

    targets = targets_for_units(
        (name[len(adapter.module_prefix(layer_idx)) :] for name in expected_names),
        unit_markers(adapter),
    )
    with quant_target_scope(adapter, targets):
        block = build_solve_block(adapter, layer_idx)
    try:
        planned = plan_layer_units(
            adapter,
            block,
            layer_idx,
            expected_names,
            layerwise_config.algorithm_names,
            layerwise_config.skip_layers,
        )
        _calibrate_layer(
            adapter,
            block,
            layer_idx,
            planned,
            layer_input,
            layerwise_config,
            writer,
        )
        if layer_input is None:
            return None
        return _forward_solved(adapter, block, layer_input)
    finally:
        del block
        gc.collect()


def _freeze_unplanned_algorithms(block, planned):
    """Freeze weight quantizers not attached to a planned unit.

    A block can hold wrappers that the plan filters out (for example a
    shape-excluded gate or a projection the adapter keeps in float). Their
    algorithms must not observe calibration inputs: an unplanned unit is never
    exported, so accumulating statistics or a Hessian for it is wasted work.
    """
    from amct_pytorch.quantization.modules.quant_base import WeightQuantizer

    planned_ids = {
        id(child)
        for item in planned
        if not item.skip and getattr(item, 'module', None) is not None
        for child in item.module.modules()
    }
    for child in block.modules():
        if id(child) in planned_ids:
            continue
        if isinstance(child, WeightQuantizer):
            _freeze_module_algorithms(child)


def _calibrate_layer(
    adapter,
    block,
    layer_idx,
    planned,
    layer_input,
    layerwise_config,
    writer,
):
    """Observe the built block online, then export and install its units."""
    from amct_pytorch.classic.quantize_layerwise.blocks import run_block_batches

    _freeze_unplanned_algorithms(block, planned)
    for item in planned:
        if item.skip:
            module = getattr(item, 'module', None)
            if module is not None:
                _freeze_module_algorithms(module)
            continue
        quantizer = getattr(item.module, 'weight_quantizer', None)
        if quantizer is None:
            raise LayerwiseConfigError(
                "calibration unit '{}' of layer {} is a '{}', not a per-projection "
                'module; calibration algorithms are attached to the weight '
                'quantizer of a Linear.'.format(
                    item.layer_name, layer_idx, item.source_type
                )
            )
        quant_config = _artifact_quant_config(item.layer_name, layerwise_config)
        context = getattr(item.module, 'algo_context', None)
        if context is None:
            context = getattr(quantizer, 'context', None)
        if context is not None:
            context.ori_module = item.source_module
            context.layer_name = item.layer_name
            context.quant_config = quant_config

    if layer_input is not None:
        LOGGER.logi(
            'calibrating layer {} of {}'.format(layer_idx + 1, adapter.num_layers),
            'layerwise',
        )
        set_model_to_observe(block, True)
        try:
            run_block_batches(
                adapter,
                block,
                layer_input,
                layerwise_config.batch_size,
                layerwise_config.batch_num,
            )
        finally:
            set_model_to_observe(block, False)

    try:
        for item in planned:
            if item.skip:
                continue
            solved, quant_config = _export_calibrated_unit(item, layerwise_config)
            _persist_unit(
                item.layer_name, solved, quant_config, writer, item.source_type
            )
            _install(item, solved)
    finally:
        _freeze_module_algorithms(block)


def _export_calibrated_unit(item, layerwise_config):
    """Finalize one observed Linear and load its exported unit back."""
    quantizer = item.module.weight_quantizer
    algorithm_names = list(layerwise_config.algorithm_names) or ['minmax']
    instances = [
        quantizer.algorithms[name]
        for name in algorithm_names
        if name in quantizer.algorithms
    ]
    if not instances:
        raise LayerwiseConfigError(
            "Linear '{}' was built without any of the calibration algorithm(s) "
            '{}; the block and the recipe disagree.'.format(
                item.layer_name, algorithm_names
            )
        )
    artifact_algorithms = layerwise_config.artifact_algorithms
    artifact_algorithm = (
        artifact_algorithms if len(artifact_algorithms) > 1 else artifact_algorithms[0]
    )
    for algorithm in instances:
        context = getattr(algorithm, 'context', None)
        if context is None:
            raise RuntimeError(
                "algorithm(s) of layer '{}' were built without the layer context "
                'needed to export their deploy parameters.'.format(item.layer_name)
            )
    merged_tensors = {}
    merged_non_tensor = {}
    for algorithm in instances:
        exported = algorithm.export_deploy_params()
        if exported is None:
            raise RuntimeError(
                "algorithm '{}' of layer '{}' has no deploy form and cannot be "
                'written to a per-Linear artifact.'.format(
                    type(algorithm).__name__, item.layer_name
                )
            )
        tensors, non_tensor = exported
        overlap = sorted(set(tensors) & set(merged_tensors))
        if overlap:
            raise RuntimeError(
                "algorithms {} of layer '{}' both export {}; their payloads "
                'would overwrite each other.'.format(
                    algorithm_names, item.layer_name, overlap
                )
            )
        merged_tensors.update(tensors)
        merged_non_tensor.update(non_tensor)
    quant_config = _artifact_quant_config(item.layer_name, layerwise_config)
    solved = _reload_solved_unit(
        (merged_tensors, merged_non_tensor),
        artifact_algorithm,
        item.source_module,
        item.layer_name,
        quant_config,
        source_type=item.source_type,
    )
    return solved, quant_config


def _forward_solved(adapter, block, layer_input):
    """Run ``block`` with every solved Linear replaced by its deployed numerics."""
    from amct_pytorch.classic.quantize_layerwise.blocks import run_block_samples

    set_model_to_observe(block, True)
    try:
        return run_block_samples(adapter, block, layer_input)
    finally:
        set_model_to_observe(block, False)


def _install(item, solved):
    """Replace the planned unit's quant module with its deploy-time counterpart."""
    block_relative_name = getattr(item, 'block_relative_name', None)
    if not block_relative_name:
        block_relative_name = item.relative_name
    parent_name, _, attribute = block_relative_name.rpartition('.')
    parent = item.block.get_submodule(parent_name) if parent_name else item.block
    current = getattr(parent, attribute, None)
    if current is not item.module:
        raise RuntimeError(
            "cannot install the solved unit of '{}': its wrapper is no longer "
            'the module the plan recorded, so replacing it would drop work '
            'nobody accounted for.'.format(item.layer_name)
        )
    setattr(parent, attribute, solved.module)


def _solved_unit(
    module,
    layer_name,
    blocks,
    layerwise_config,
    solver_args,
    source_type='Linear',
):
    """Solve one module and return ``(solved_unit, quant_config)``."""
    quant_config = _artifact_quant_config(layer_name, layerwise_config)
    solved = solve_unit(
        module,
        layer_name,
        quant_config,
        blocks or (),
        args=solver_args,
        source_type=source_type,
    )
    return solved, quant_config


def _artifact_quant_config(layer_name, layerwise_config):
    """Build the ``quant_config`` the unit of ``layer_name`` is written with."""
    layer_config = layerwise_config.layer_config(layer_name)
    if layer_config is None:
        raise RuntimeError(
            "layer '{}' was selected for quantization but the config parser "
            'skipped it; the expected unit set and the written set would '
            'disagree.'.format(layer_name)
        )
    return layerwise_config.artifact_quant_config(layer_config)


def _persist_unit(layer_name, solved, quant_config, writer, source_type):
    """Write one solved unit into the artifact."""
    writer.write_unit(
        layer_name=layer_name,
        tensors=solved.tensors,
        non_tensor_params=solved.non_tensor,
        quant_config=quant_config,
        quant_module_type=solved.module_type,
        ori_module_type=source_type,
    )


def _write_outside_unit(
    module,
    layer_name,
    blocks,
    layerwise_config,
    writer,
    solver_args,
    source_type='Linear',
):
    """Solve one module and persist the unit it exports."""
    solved, quant_config = _solved_unit(
        module,
        layer_name,
        blocks,
        layerwise_config,
        solver_args,
        source_type=source_type,
    )
    _persist_unit(layer_name, solved, quant_config, writer, source_type)
    return solved


def quantize_layerwise(model, config, quant_result_dir):
    """Quantize a checkpoint layer by layer into ``quant_result_dir``."""
    if not isinstance(model, str):
        raise TypeError(
            'layerwise quantization calibrates a checkpoint directory, so model '
            'must be a str path, got {}.'.format(type(model).__name__)
        )
    model_config = read_model_config(model)
    layerwise_config = LayerwiseConfig.parse(config, model_config=model_config)
    model_name = resolve_model_type(model_config, required=False)

    ensure_classic_registrations()
    adapter = _build_adapter(layerwise_config, model, model_name)
    LOGGER.logi(
        'resolved the model structure through the registered adapter {!r}'.format(
            model_name
        ),
        'layerwise',
    )
    _log_resolved_recipe(layerwise_config, adapter.args)
    try:
        per_layer, outside = plan_units(adapter, layerwise_config)
        writer = QuantResultWriter.create(
            quant_result_dir,
            tuple(name for names in per_layer for name in names) + tuple(outside),
            _source_model_fingerprint(adapter, model_config),
        )
        runner = _LayerwiseRunner(adapter, layerwise_config, writer)
        try:
            runner.run(per_layer, outside)
        finally:
            runner.close()
        if not writer.publish_if_complete():
            pending = writer.pending_units
            raise RuntimeError(
                'quant result of {} unit(s) was not written (e.g. {}); the '
                'artifact is unusable without its manifest.'.format(
                    len(pending), pending[:5]
                )
            )
        return writer.result_dir
    finally:
        del adapter
        gc.collect()


class _LayerwiseRunner:
    """Drive the per-layer solve pass over the deployed dataflow."""

    def __init__(self, adapter, layerwise_config, writer):
        self.adapter = adapter
        self.config = layerwise_config
        self.writer = writer
        self.needs_activations = requires_calibration_input(layerwise_config)
        self._hidden = None

    @property
    def runs_forward(self):
        """Whether solving needs the model's activations at all."""
        return self.needs_activations

    def run(self, per_layer, outside):
        """Solve every layer, then the units that live outside every block."""
        seed_everything(self.config.seed)
        if self.runs_forward:
            self._hidden = self._embedding_output()
        for layer_idx, expected_names in enumerate(per_layer):
            if not expected_names:
                # Skipped layer still runs forward for the next layer's input.
                self._advance_skipped_layer(layer_idx)
                LOGGER.logi(
                    'layer {} of {} is fully skipped by skip_layers'.format(
                        layer_idx + 1, len(per_layer)
                    ),
                    'layerwise',
                )
                continue
            outputs = _solve_layer(
                self.adapter,
                layer_idx,
                expected_names,
                self.config,
                self.writer,
                layer_input=self._hidden,
            )
            if outputs is not None:
                self._hidden = outputs
            LOGGER.logi(
                'quantized layer {} of {} ({} unit(s))'.format(
                    layer_idx + 1, len(per_layer), len(expected_names)
                ),
                'layerwise',
            )
        self._solve_outside(outside)

    def _embedding_output(self):
        """Tokenize the calibration set and run the embedding pass over it."""
        from amct_pytorch.classic.quantize_layerwise.data import (
            load_calibration_samples,
        )

        samples = load_calibration_samples(
            self.config, self.adapter.tokenizer, seed=self.config.seed
        )
        return self.adapter.do_embedding_forward(samples)

    def _advance_skipped_layer(self, layer_idx):
        """Run a fully skipped layer's forward so the next layer sees its output."""
        if not self.runs_forward or self._hidden is None:
            return
        from amct_pytorch.classic.quantize_layerwise.blocks import (
            build_capture_block,
            run_block_samples,
        )

        block = build_capture_block(self.adapter, layer_idx)
        try:
            self._hidden = run_block_samples(self.adapter, block, self._hidden)
        finally:
            del block
            gc.collect()

    def close(self):
        self._hidden = None

    def _solve_outside(self, outside):
        """Solve the units outside every decoder block."""
        if not outside:
            return
        from amct_pytorch.classic.quantize_layerwise.blocks import (
            capture_head_units,
            split_calibration_batches,
        )

        # Head modules are still on the meta device; load before capturing.
        modules = _load_outside_modules(self.adapter, outside)
        captured = {}
        if self.needs_activations:
            captured = capture_head_units(self.adapter, self._hidden, outside)

        for name in outside:
            blocks = None
            if self.needs_activations:
                blocks = split_calibration_batches(
                    captured[name], self.config.batch_size, self.config.batch_num
                )
            _write_outside_unit(
                modules.pop(name),
                name,
                blocks,
                self.config,
                self.writer,
                self.adapter.args,
            )
            LOGGER.logi(
                'quantized unit {} (outside the decoder layers)'.format(name),
                'layerwise',
            )
