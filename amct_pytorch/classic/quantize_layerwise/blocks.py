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
import torch

__all__ = [
    'build_capture_block',
    'build_solve_block',
    'capture_head_units',
    'capture_linear_inputs',
    'run_block_batches',
    'run_block_samples',
    'split_calibration_batches',
]


def build_capture_block(adapter, layer_idx):
    """Build layer ``layer_idx`` exactly as the adapter's own PTQ stage does."""
    return adapter._dispatch_block(adapter._build_block_for_forward(layer_idx)).eval()


def build_solve_block(adapter, layer_idx):
    """Build the quant block layer ``layer_idx`` is solved on."""
    builder = getattr(adapter, '_build_block_for_forward', None)
    if callable(builder):
        try:
            block = builder(layer_idx, use_quant_block=True)
        except TypeError:
            block = builder(layer_idx)
    else:
        block = adapter.build_quant_block(layer_idx)
    return adapter._dispatch_block(block).eval()


def _begin_block_forward_pass(adapter):
    """Notify an adapter that a fresh pass over the samples starts."""
    begin = getattr(adapter, 'begin_block_forward_pass', None)
    if callable(begin):
        begin()


def run_block_samples(adapter, block, inputs):
    """Push each sample of ``inputs`` through ``block``, as the adapter expects."""
    _begin_block_forward_pass(adapter)
    block_kwargs = adapter.get_block_forward_kwargs()
    per_sample_ids = getattr(adapter, 'input_ids', None)
    if per_sample_ids is not None and len(per_sample_ids) != len(inputs):
        raise ValueError(
            "the adapter recorded {} input_ids for {} sample(s); the model's "
            'embedding pass and this capture disagree about the batch, so the '
            'block would be fed the wrong tokens.'.format(
                len(per_sample_ids), len(inputs)
            )
        )
    outputs = []
    with torch.no_grad():
        for index, sample in enumerate(inputs):
            sample = sample.to(adapter.args.device)
            call_kwargs = dict(block_kwargs)
            if per_sample_ids is not None:
                ids = per_sample_ids[index]
                call_kwargs['input_ids'] = ids.to(adapter.args.device)
            out = block(sample, **call_kwargs)
            out = out[0] if isinstance(out, (tuple, list)) else out
            outputs.append(out.detach().cpu())
    return outputs


def run_block_batches(adapter, block, inputs, batch_size, batch_num=None):
    """Run ``inputs`` through ``block`` in batches of ``batch_size`` samples."""
    from amct_pytorch.common.block_calibrator import _expand_kwargs_for_batch

    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(
            'batch_size must be a positive int, got {!r}.'.format(batch_size)
        )
    if len(inputs) % batch_size:
        raise ValueError(
            'the layer was handed {} sample(s), which does not divide into '
            'batches of {}; the config shape and the input disagree.'.format(
                len(inputs), batch_size
            )
        )
    number_of_batches = len(inputs) // batch_size
    if batch_num is not None and number_of_batches != batch_num:
        raise ValueError(
            'the layer input holds {} sample(s), i.e. {} batch(es) of {}, but '
            'the recipe asks for {} pass(es); the algorithm would finalize on '
            'the wrong count.'.format(
                len(inputs), number_of_batches, batch_size, batch_num
            )
        )
    block_kwargs = adapter.get_block_forward_kwargs()
    _begin_block_forward_pass(adapter)
    per_sample_ids = getattr(adapter, 'input_ids', None)
    if per_sample_ids is not None and len(per_sample_ids) != len(inputs):
        raise ValueError(
            "the adapter recorded {} input_ids for {} sample(s); the model's "
            'embedding pass and this observation pass disagree about the '
            'batch.'.format(len(per_sample_ids), len(inputs))
        )
    device = adapter.args.device
    with torch.no_grad():
        for batch_index in range(number_of_batches):
            start = batch_index * batch_size
            end = start + batch_size
            chunk = inputs[start:end]
            sample = chunk[0] if batch_size == 1 else torch.cat(list(chunk), dim=0)
            sample = sample.to(device)
            call_kwargs = _expand_kwargs_for_batch(block_kwargs, batch_size)
            if per_sample_ids is not None:
                ids = per_sample_ids[start:end]
                if batch_size == 1:
                    ids_tensor = ids[0]
                elif all(
                    isinstance(item, torch.Tensor) and item.dim() >= 2 for item in ids
                ):
                    ids_tensor = torch.cat(list(ids), dim=0)
                else:
                    ids_tensor = torch.stack(list(ids), dim=0)
                call_kwargs['input_ids'] = ids_tensor.to(device)
            block(sample, **call_kwargs)
    return None


def capture_linear_inputs(adapter, block, layer_idx, inputs, planned):
    """Capture the input each planned Linear of ``block`` consumes."""
    by_tensor = {}
    by_name = {}

    def _make_hook(layer_name):
        def _hook(module, args, kwargs):
            value = _first_tensor_input(args, kwargs)
            if value is None:
                raise RuntimeError(
                    "activation capture of layer '{}' was called without a "
                    'tensor input, so it cannot be captured.'.format(layer_name)
                )
            key = id(value)
            if key not in by_tensor:
                by_tensor[key] = (value, value.detach().cpu())
            by_name.setdefault(layer_name, []).append(key)

        return _hook

    handles = []
    try:
        for item in planned:
            if item.skip:
                continue
            handles.append(
                item.module.register_forward_pre_hook(
                    _make_hook(item.layer_name), with_kwargs=True
                )
            )
        outputs = run_block_samples(adapter, block, inputs)
    finally:
        for handle in handles:
            handle.remove()

    captured = {}
    merged = {}
    for item in planned:
        if item.skip:
            continue
        keys = by_name.get(item.layer_name)
        if not keys:
            raise RuntimeError(
                'capturing layer {} reached no input for module(s) {}; the block '
                'forward does not consume them, so they cannot be calibrated from '
                'this data.'.format(layer_idx, item.layer_name)
            )
        # Share one stored copy among Linears that read the same tensor.
        signature = tuple(keys)
        if signature not in merged:
            merged[signature] = (
                by_tensor[keys[0]][1]
                if len(keys) == 1
                else torch.cat([by_tensor[key][1] for key in keys], dim=0)
            )
        captured[item.layer_name] = merged[signature]
    return captured, outputs


def _first_tensor_input(args, kwargs):
    """The first positional tensor, or ``hidden_states`` from the keywords."""
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    for key in ('hidden_states', 'x'):
        value = kwargs.get(key) if isinstance(kwargs, dict) else None
        if isinstance(value, torch.Tensor):
            return value
    for value in (kwargs or {}).values():
        if isinstance(value, torch.Tensor):
            return value
    return None


def split_calibration_batches(activation, cali_bsz, batch_num):
    """Split a capture into the ``batch_num`` passes a calibration module waits for."""
    if not isinstance(activation, torch.Tensor) or activation.dim() != 3:
        raise ValueError(
            'captured activation must be a (samples, tokens, channels) tensor, '
            'got {}.'.format(
                tuple(activation.shape)
                if isinstance(activation, torch.Tensor)
                else type(activation).__name__
            )
        )
    samples = activation.shape[0]
    expected = cali_bsz * batch_num
    if samples != expected:
        raise ValueError(
            'captured {} sample(s) but the config asks for {} ({} x {}); the '
            'module would finalize on the wrong number of passes.'.format(
                samples, expected, cali_bsz, batch_num
            )
        )
    return [
        activation[index * cali_bsz : (index + 1) * cali_bsz]
        for index in range(batch_num)
    ]


def capture_head_units(adapter, hidden_states, unit_names):
    """Capture the input of units that live outside the decoder blocks."""
    if not hidden_states:
        raise ValueError(
            'capturing {} needs the decoder output, but no hidden states were '
            'produced.'.format(unit_names)
        )
    path_to_unit = {}
    for unit_name in unit_names:
        try:
            module = adapter.model.get_submodule(unit_name)
        except AttributeError as error:
            raise ValueError(
                "unit '{}' is not a submodule of the adapter's model.".format(unit_name)
            ) from error
        path_to_unit[id(module)] = unit_name

    captured = {}
    handles = []

    def _hook(module, args):
        unit_name = path_to_unit.get(id(module))
        if unit_name is None:
            return
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError(
                "activation capture of unit '{}' expected a tensor input.".format(
                    unit_name
                )
            )
        captured.setdefault(unit_name, []).append(args[0].detach().cpu())

    for module in adapter.model.modules():
        if id(module) in path_to_unit:
            handles.append(module.register_forward_pre_hook(_hook))
    try:
        with torch.no_grad():
            for _ in adapter.do_head_forward(hidden_states):
                pass
    finally:
        for handle in handles:
            handle.remove()

    missing = [name for name in unit_names if name not in captured]
    if missing:
        raise RuntimeError(
            'capturing the units outside the decoder layers reached no input '
            'for {}; the head pass does not consume them.'.format(missing)
        )
    return {name: torch.cat(chunks, dim=0) for name, chunks in captured.items()}
