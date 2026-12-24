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
import pytest
import torch
from torch import nn

from amct_pytorch.classic.quantize_layerwise.blocks import (
    capture_linear_inputs,
    split_calibration_batches,
)

HIDDEN = 8


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.self_attn.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(HIDDEN, HIDDEN * 2, bias=False)
        self.mlp.down_proj = nn.Linear(HIDDEN * 2, HIDDEN, bias=False)

    def forward(self, hidden, **kwargs):
        # o_proj reads the attention output, not the norm output: the exact
        # situation a per-block hook would get wrong.
        head = self.self_attn.q_proj(hidden)
        out = self.self_attn.o_proj(head)
        up = self.mlp.up_proj(hidden)
        return self.mlp.down_proj(up) + out


class _Adapter:
    def __init__(self, block, input_ids=None):
        self.block_module = block
        self.args = type('Args', (), {'device': 'cpu'})()
        self.input_ids = input_ids
        self.built_through = []

    def module_prefix(self, layer_idx):
        return 'model.layers.{}.'.format(layer_idx)

    def block(self, layer_idx):
        raise AssertionError(
            'capture must build through _build_block_for_forward, not block(): '
            'adapters wrap the block there (glm5_2 installs a forward wrapper '
            'that carries DSA indexer state between layers).'
        )

    def _build_block_for_forward(self, layer_idx):
        self.built_through.append(layer_idx)
        return self.block_module

    def _dispatch_block(self, module):
        # Real adapters move the block to their device here; this one is CPU.
        return module.to(self.args.device)

    def get_block_forward_kwargs(self):
        return {}


def _units():
    return [
        'model.layers.0.self_attn.q_proj',
        'model.layers.0.self_attn.o_proj',
        'model.layers.0.mlp.up_proj',
        'model.layers.0.mlp.down_proj',
    ]


def _capture(adapter=None, samples=2, tokens=4):
    from amct_pytorch.classic.quantize_layerwise.blocks import capture_layer_units

    adapter = adapter or _Adapter(_Block())
    inputs = [torch.randn(1, tokens, HIDDEN) for _ in range(samples)]
    return capture_layer_units(adapter, 0, inputs, _units())


# ---- capture -------------------------------------------------------------


class _Planned:
    """What ``capture_linear_inputs`` reads off a plan entry."""

    def __init__(self, block, relative_name, skip=False):
        self.relative_name = relative_name
        self.layer_name = 'model.layers.0.' + relative_name
        self.module = block.get_submodule(relative_name)
        self.skip = skip


def _capture(adapter=None, samples=2, tokens=4, names=None):
    adapter = adapter or _Adapter(_Block())
    block = adapter.block_module
    plan = [
        _Planned(block, relative)
        for relative in (
            names
            or ('self_attn.q_proj', 'self_attn.o_proj', 'mlp.up_proj', 'mlp.down_proj')
        )
    ]
    inputs = [torch.randn(1, tokens, HIDDEN) for _ in range(samples)]
    return capture_linear_inputs(adapter, block, 0, inputs, plan)


def test_capture_records_each_modules_own_input():
    captured, _ = _capture()
    assert set(captured) == {
        'model.layers.0.self_attn.q_proj',
        'model.layers.0.self_attn.o_proj',
        'model.layers.0.mlp.up_proj',
        'model.layers.0.mlp.down_proj',
    }
    assert tuple(captured['model.layers.0.self_attn.q_proj'].shape) == (2, 4, HIDDEN)
    assert tuple(captured['model.layers.0.mlp.down_proj'].shape) == (2, 4, HIDDEN * 2)


def test_capture_distinguishes_o_proj_from_the_block_input():
    """A block-level hook would hand o_proj the norm output -- the wrong tensor."""
    captured, _ = _capture()
    block_input = captured['model.layers.0.self_attn.q_proj']
    o_proj_input = captured['model.layers.0.self_attn.o_proj']
    assert not torch.equal(block_input, o_proj_input)


def test_capture_returns_the_layer_output_for_the_next_layer():
    _, outputs = _capture()
    assert len(outputs) == 2
    assert tuple(outputs[0].shape) == (1, 4, HIDDEN)


def test_capture_shares_one_copy_between_projections_reading_the_same_tensor():
    """q/k/v read one tensor object; three copies of it would triple a layer's memory."""
    adapter = _Adapter(_SharedInputBlock())
    captured, _ = _capture(adapter, names=('q_proj', 'k_proj', 'v_proj'))
    names = sorted(captured)
    assert len(names) == 3
    for name in names[1:]:
        assert torch.equal(captured[name], captured[names[0]]), name
    # The three entries denote one stored tensor, not three: the module keeps
    # a single copy and hands the same name every caller that read it.
    assert captured[names[0]].data_ptr() == captured[names[1]].data_ptr()


class _SharedInputBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.k_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden, **kwargs):
        return self.q_proj(hidden) + self.k_proj(hidden) + self.v_proj(hidden)


class _InputIdsBlock(nn.Module):
    """Stands in for modeling_deepseek_v4.Block: the FFN gate needs the tokens."""

    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.self_attn.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.mlp.down_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.seen = []

    def forward(self, hidden, start_pos=0, input_ids=None):
        if input_ids is None:
            raise TypeError('MoE gate requires input_ids')
        self.seen.append(input_ids)
        head = self.self_attn.q_proj(hidden)
        out = self.self_attn.o_proj(head)
        return self.mlp.down_proj(self.mlp.up_proj(hidden)) + out


def test_capture_passes_input_ids_the_adapter_recorded():
    """deepseek_v4 hash-routes on input_ids; the embedding pass records them."""
    block = _InputIdsBlock()
    ids = [torch.arange(4).reshape(1, 4), torch.arange(4, 8).reshape(1, 4)]
    captured, _ = _capture(_Adapter(block, input_ids=ids))
    assert len(captured) == 4
    assert len(block.seen) == 2
    assert torch.equal(block.seen[0], ids[0])
    assert torch.equal(block.seen[1], ids[1])


def test_capture_reports_a_sample_count_that_desyncs_from_input_ids():
    block = _InputIdsBlock()
    adapter = _Adapter(block, input_ids=[torch.arange(4).reshape(1, 4)])
    with pytest.raises(ValueError, match='1 input_ids for 2 sample'):
        _capture(adapter)


def test_capture_rejects_a_module_the_forward_never_reaches():
    """A planned Linear with no hook fire means the forward skips it."""

    class _Skipping(_Block):
        def forward(self, hidden, **kwargs):
            return hidden

    with pytest.raises(RuntimeError, match='reached no input'):
        _capture(_Adapter(_Skipping()), samples=1, names=('mlp.up_proj',))


def test_capture_skips_linears_the_plan_marks_skipped():
    """``skip_layers`` may name one projection; it must not be captured or solved."""
    adapter = _Adapter(_Block())
    block = adapter.block_module
    plan = [
        _Planned(block, 'self_attn.q_proj'),
        _Planned(block, 'mlp.up_proj', skip=True),
    ]
    inputs = [torch.randn(1, 4, HIDDEN) for _ in range(2)]
    captured, _ = capture_linear_inputs(adapter, block, 0, inputs, plan)
    assert list(captured) == ['model.layers.0.self_attn.q_proj']


# ---- batch split ---------------------------------------------------------


def test_split_matches_the_command_line_data_loader():
    """Same passes as LlmPtqDataProvider.build_unit_batch, which drives the CLI."""
    from amct_pytorch.common.datasets.ptq_provider import LlmPtqDataProvider
    from amct_pytorch.common.models.llm.common.ptq_units import make_ptq_unit

    activation = torch.randn(4, 6, HIDDEN)
    args = type('Args', (), {'device': 'cpu', 'cali_bsz': 2})()
    provider = LlmPtqDataProvider(args, pipeline=None)
    unit = make_ptq_unit('attn', 'attn', 0, module=None)
    batch = provider.build_unit_batch(unit, activation, kwargs={})
    expected = [block for (block,) in batch.data_loader]

    actual = split_calibration_batches(activation, cali_bsz=2, batch_num=2)
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


def test_split_produces_the_requested_number_of_passes():
    activation = torch.randn(4, 6, HIDDEN)
    batches = split_calibration_batches(activation, cali_bsz=1, batch_num=4)
    assert [tuple(batch.shape) for batch in batches] == [(1, 6, HIDDEN)] * 4


def test_split_respects_a_batch_size_above_one():
    batches = split_calibration_batches(
        torch.randn(4, 6, HIDDEN), cali_bsz=2, batch_num=2
    )
    assert [tuple(batch.shape) for batch in batches] == [(2, 6, HIDDEN)] * 2


def test_split_rejects_a_sample_count_that_does_not_match_the_config():
    with pytest.raises(ValueError, match='the config asks for 4'):
        split_calibration_batches(torch.randn(3, 6, HIDDEN), cali_bsz=1, batch_num=4)


def test_split_rejects_a_non_3d_capture():
    with pytest.raises(ValueError, match='samples, tokens, channels'):
        split_calibration_batches(torch.randn(4, HIDDEN), cali_bsz=1, batch_num=4)


# ---- pass notification ---------------------------------------------------


# ---- gradient capture: unit input plus the float unit's output -----------


class _UnitBlock(nn.Module):
    """A block whose units are the modules a gradient recipe trains."""

    def __init__(self, mix=1.0):
        super().__init__()
        self.self_attn = nn.Sequential(nn.Linear(HIDDEN, HIDDEN, bias=False), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(HIDDEN, HIDDEN, bias=False), nn.ReLU())
        self.mix = mix

    def forward(self, hidden, **kwargs):
        return self.self_attn(hidden) + self.mix * self.mlp(hidden)


def _unit_io(block=None, samples=2, tokens=4):
    from amct_pytorch.classic.quantize_layerwise.blocks import capture_layer_unit_io

    block = block or _UnitBlock()
    adapter = _Adapter(nn.Identity())
    unit_names = ('self_attn', 'mlp')
    units = {name: block.get_submodule(name) for name in unit_names}
    inputs = [torch.randn(1, tokens, HIDDEN) for _ in range(samples)]
    return capture_layer_unit_io(adapter, block, 0, inputs, units)


def test_unit_capture_records_input_and_output_for_each_unit():
    pairs, outputs = _unit_io()
    assert set(pairs) == {'self_attn', 'mlp'}
    for unit_input, unit_output in pairs.values():
        assert tuple(unit_input.shape) == (2, 4, HIDDEN)
        assert tuple(unit_output.shape) == (2, 4, HIDDEN)
    assert len(outputs) == 2


def test_unit_capture_target_is_the_unit_output_not_the_block_output():
    """The loss compares a unit with itself; the block output would be wrong."""
    block = _UnitBlock()
    pairs, outputs = _unit_io(block)
    block_output = torch.cat(outputs, dim=0)
    assert not torch.equal(pairs['self_attn'][1], block_output)
    assert not torch.equal(pairs['mlp'][1], block_output)


def test_unit_capture_reproduces_the_block_output():
    """Guards the capture: those two unit outputs are what the block sums."""
    pairs, outputs = _unit_io()
    summed = pairs['self_attn'][1] + pairs['mlp'][1]
    assert torch.allclose(summed, torch.cat(outputs, dim=0))


def test_unit_capture_uses_the_input_the_unit_receives():
    block = _UnitBlock()
    pairs, _ = _unit_io(block)
    with torch.no_grad():
        expected = block.self_attn(pairs['self_attn'][0])
    assert torch.allclose(expected, pairs['self_attn'][1])


def test_unit_capture_rejects_a_unit_that_sees_part_of_the_tokens():
    """A routed expert is fed only its selected tokens; its target would not cover the batch."""

    class _Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, hidden, **kwargs):
            return self.proj(hidden[:, :2])

    class _ExpertBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.expert = _Expert()

        def forward(self, hidden, **kwargs):
            return self.expert(hidden)

    block = _ExpertBlock()
    from amct_pytorch.classic.quantize_layerwise.blocks import capture_layer_unit_io

    with pytest.raises(
        RuntimeError, match='subset of the tokens|sample and token axes'
    ):
        capture_layer_unit_io(
            _Adapter(nn.Identity()),
            block,
            0,
            [torch.randn(1, 4, HIDDEN)],
            {'expert': block.expert.proj},
        )


def test_unit_capture_rejects_a_unit_the_forward_never_reaches():
    """A unit no call reaches has no target, and calibrating it silently would be worse."""

    class _Detached(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, hidden):
            return self.proj(hidden)

    block = _UnitBlock()
    from amct_pytorch.classic.quantize_layerwise.blocks import capture_layer_unit_io

    with pytest.raises(RuntimeError, match='reached no input/output'):
        capture_layer_unit_io(
            _Adapter(nn.Identity()),
            block,
            0,
            [torch.randn(1, 4, HIDDEN)],
            {'self_attn': block.self_attn, 'mlp': block.mlp, 'unused': _Detached()},
        )


def test_unit_capture_accepts_a_unit_called_with_keyword_hidden_states():
    """Adapters call attention as ``self_attn(hidden_states=...)``."""

    class _KeywordUnit(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, hidden_states):
            return self.proj(hidden_states)

    class _KeywordBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _KeywordUnit()

        def forward(self, hidden, **kwargs):
            return self.self_attn(hidden_states=hidden)

    block = _KeywordBlock()
    from amct_pytorch.classic.quantize_layerwise.blocks import capture_layer_unit_io

    pairs, _ = capture_layer_unit_io(
        _Adapter(nn.Identity()),
        block,
        0,
        [torch.randn(1, 4, HIDDEN)],
        {'self_attn': block.self_attn},
    )
    assert tuple(pairs['self_attn'][0].shape) == (1, 4, HIDDEN)


# ---- pair split ----------------------------------------------------------


def test_pair_split_yields_the_two_tuples_the_block_solver_requires():
    from amct_pytorch.classic.quantize_layerwise.blocks import pair_calibration_batches

    unit_input = torch.randn(4, 6, HIDDEN)
    unit_output = torch.randn(4, 6, HIDDEN * 2)
    pairs = pair_calibration_batches(unit_input, unit_output, cali_bsz=2, batch_num=2)
    assert len(pairs) == 2
    for got_input, got_target in pairs:
        assert tuple(got_input.shape) == (2, 6, HIDDEN)
        assert tuple(got_target.shape) == (2, 6, HIDDEN * 2)
    assert torch.equal(pairs[0][0], unit_input[:2])
    assert torch.equal(pairs[1][1], unit_output[2:])


def test_pair_split_follows_the_calibration_batch_shape():
    """Trained units see the same passes a calibrated one would."""
    from amct_pytorch.classic.quantize_layerwise.blocks import pair_calibration_batches

    unit_input = torch.randn(4, 6, HIDDEN)
    pairs = pair_calibration_batches(unit_input, unit_input, cali_bsz=1, batch_num=4)
    assert [tuple(x.shape) for x, _ in pairs] == [
        tuple(batch.shape) for batch in split_calibration_batches(unit_input, 1, 4)
    ]


def test_pair_split_rejects_axes_that_do_not_line_up():
    from amct_pytorch.classic.quantize_layerwise.blocks import pair_calibration_batches

    with pytest.raises(ValueError, match='sample and token axes must agree'):
        pair_calibration_batches(
            torch.randn(2, 6, HIDDEN),
            torch.randn(2, 4, HIDDEN),
            cali_bsz=1,
            batch_num=2,
        )


# ---- unit forward kwargs -------------------------------------------------


def test_unit_forward_kwargs_are_filtered_to_what_the_unit_declares():
    """A dense FFN takes one tensor; attention takes ``position_embeddings``."""

    class _AdapterWithKwargs(_Adapter):
        def get_block_forward_kwargs(self):
            return {'position_embeddings': (torch.zeros(1), torch.zeros(1))}

    from amct_pytorch.classic.quantize_layerwise.blocks import unit_forward_kwargs

    class _Attn(nn.Module):
        def forward(self, hidden_states, position_embeddings):
            return hidden_states

    class _Mlp(nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    adapter = _AdapterWithKwargs(None)
    assert 'position_embeddings' in unit_forward_kwargs(adapter, _Attn())
    assert unit_forward_kwargs(adapter, _Mlp()) == {}


def test_unit_capture_restores_sample_and_token_axes_for_flattened_moe():
    """A MoE block flattens [b, s, d] to [b*s, d] before shared experts."""
    from amct_pytorch.classic.quantize_layerwise.blocks import (
        capture_layer_unit_io_with_linear_inputs,
    )

    class _FlatteningUnit(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, hidden, **kwargs):
            flat = hidden.reshape(-1, hidden.shape[-1])
            return self.proj(flat).reshape(hidden.shape)

    class _FlatteningBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = _FlatteningUnit()
            self.gate = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, hidden, **kwargs):
            return self.shared(hidden) + self.gate(
                hidden.reshape(-1, hidden.shape[-1])
            ).reshape(hidden.shape)

    block = _FlatteningBlock()
    adapter = _Adapter(nn.Identity())
    inputs = [torch.randn(1, 4, HIDDEN) for _ in range(2)]
    units = {'shared': block.shared}
    linear_paths = {'model.layers.0.gate': block.gate}
    pairs, outputs, linear_inputs = capture_layer_unit_io_with_linear_inputs(
        adapter, block, 0, inputs, units, linear_paths=linear_paths
    )
    assert tuple(pairs['shared'][0].shape) == (2, 4, HIDDEN)
    assert tuple(pairs['shared'][1].shape) == (2, 4, HIDDEN)
    assert tuple(linear_inputs['model.layers.0.gate'].shape) == (2, 4, HIDDEN)


def test_unit_capture_reads_a_4d_hyper_connection_input():
    """DeepSeek-V4 feeds [b, s, hc, d] to the block while units read [b, s, d]."""
    from amct_pytorch.classic.quantize_layerwise.blocks import capture_layer_unit_io

    class _HCUnit(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, hidden, **kwargs):
            return self.proj(hidden)

    class _HCBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _HCUnit()

        def forward(self, hidden, **kwargs):
            return self.mlp(hidden[:, :, 0, :])

    block = _HCBlock()
    adapter = _Adapter(nn.Identity())
    inputs = [torch.randn(1, 4, 2, HIDDEN) for _ in range(2)]
    units = {'mlp': block.mlp}
    pairs, outputs = capture_layer_unit_io(adapter, block, 0, inputs, units)
    assert tuple(pairs['mlp'][0].shape) == (2, 4, HIDDEN)
    assert tuple(pairs['mlp'][1].shape) == (2, 4, HIDDEN)
    assert len(outputs) == 2


def test_run_block_samples_notifies_the_adapter_of_a_new_pass():
    from amct_pytorch.classic.quantize_layerwise.blocks import run_block_samples

    class _PassAwareAdapter(_Adapter):
        def __init__(self, block):
            super().__init__(block)
            self.passes = 0

        def begin_block_forward_pass(self):
            self.passes += 1

    block = _UnitBlock()
    adapter = _PassAwareAdapter(block)
    inputs = [torch.randn(1, 4, HIDDEN) for _ in range(2)]
    run_block_samples(adapter, block, inputs)
    assert adapter.passes == 1
    run_block_samples(adapter, block, inputs)
    assert adapter.passes == 2
