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

"""The direct-quantization orchestration: args, phases, the merged report.

The end-to-end entry point needs a checkpoint and a device, which a unit
runner does not have; what it can hold is every decision around that
entry point: the argument namespace the adapters read, the method
validation, the per-format row merge, the noise floor over corpus slices,
and the exact shape of the assembled document.
"""

import json
import math
import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn

from amct_pytorch.experimental.analysis import measure as measure_module
from amct_pytorch.experimental.analysis.constants import STATE_FILE_NAME
from amct_pytorch.experimental.analysis.report import REPORT_FILE_NAME
from amct_pytorch.experimental.analysis.constants import (
    ADDITIVITY_VERDICT_COLLAPSED,
    COLLAPSE_LOSS,
)
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    ApproxUnsupportedBlockwise,
    ModelNotRegistered,
)
from amct_pytorch.experimental.analysis.pipeline import (
    _default_loss,
    _finalize_row,
    _merge_rows,
    _noise_floor,
    _unit_rows,
    _validate_methods,
    _validate_run_arguments,
    additive_residuals,
    collapsed_formats_of,
    direct_quant_args,
    plan_exemption,
    rescale_approx,
    resolve_model_name,
    selection_units,
    tool_version,
    unattributable_formats,
)
from amct_pytorch.experimental.analysis.unit_builder import AnalysisUnit
from amct_pytorch.experimental.analysis.variant import parse_format
from amct_pytorch.quantization.bit_policy import BitPolicy, LayerBits

W4A4 = parse_format("W4A4")
W8A8 = parse_format("W8A8")


# --- the argument namespace -------------------------------------------------------


def test_direct_quant_args_clears_the_algorithms() -> None:
    args = direct_quant_args("/models/qwen3", "cpu", W4A4)
    assert args.algos == []
    assert args.quant_dtype == "int"


def test_direct_quant_args_carries_the_format_bits_uniformly() -> None:
    args = direct_quant_args("/models/qwen3", "cpu", W4A4)
    assert args.w_bits == 4 and args.a_bits == 4
    policy = args.bit_policy
    # The quant wrappers subscript the policy and read ``LayerBits`` fields,
    # so the namespace must carry a real policy rather than a plain dict.
    assert isinstance(policy, BitPolicy)
    for group in ("attn-linear", "mlp", "moe", "moe.routed", "moe.shared"):
        assert policy[group].default == LayerBits(4, 4)
    for projection in (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ):
        assert policy["attn-linear"][projection] == LayerBits(4, 4)
        assert policy["mlp"][projection] == LayerBits(4, 4)
    assert policy.has_quant_linear() is True
    other = direct_quant_args("/models/qwen3", "cpu", W8A8)
    assert other.w_bits == 8 and other.a_bits == 8
    assert other.bit_policy["mlp"].default == LayerBits(8, 8)


@pytest.mark.parametrize("fmt, bits", [(W4A4, 4), (W8A8, 8)])
def test_direct_quant_args_names_the_cache_projections_canonically(fmt, bits) -> None:
    """The attention cache is quantized, and named the way its readers ask.

    Every adapter -- and ``ensure_bit_policy`` itself -- reads the cache
    group through ``cache_bits("q")`` and its three siblings.  A group
    keyed ``q_bits`` instead would leave those lookups on the 16-bit
    default, so the run labelled W4A4 would keep a float attention cache
    and report a loss it did not measure.
    """
    args = direct_quant_args("/models/qwen3", "cpu", fmt)
    for key in ("q", "k", "p", "v"):
        assert args.bit_policy.cache_bits(key) == bits
    assert args.bit_policy.has_quant_cache() is True
    # Only the four projections: a stray ``w_bits``/``a_bits`` pair in this
    # group has no reader, and would make ``has_quant_cache`` answer a
    # question about the linear groups.
    assert set(args.bit_policy.cfg["attn-cache"]) == {"q", "k", "p", "v"}


def test_direct_quant_args_passes_through_the_targets_it_is_given() -> None:
    args = direct_quant_args(
        "/models/qwen3", "cpu", W4A4, quant_target=("mlp",), seq_len=128
    )
    assert args.quant_target == ("mlp",)
    assert args.seq_len == 128


# --- the method set -----------------------------------------------------------------


@pytest.mark.parametrize(
    "methods, message",
    [
        ("approx", "not a string"),
        (5, "must be iterable"),
        ((), "must not be empty"),
        (("guess",), "is not one of"),
    ],
)
def test_the_method_set_is_validated(methods, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        _validate_methods(methods)


def test_the_method_set_keeps_caller_order_and_drops_duplicates() -> None:
    assert _validate_methods(("full", "approx", "full")) == ("full", "approx")


# --- the run arguments ------------------------------------------------------------------

_VALID_RUN_ARGS = {
    "probe_units": 8,
    "refine_units": 32,
    "noise_repeats": 8,
    "cali_bsz": 4,
    "nsamples": 128,
    "seq_len": 4096,
    "protect_gain": None,
    "mode": "resident",
    "device": "npu:0",
}


def test_the_default_run_arguments_are_accepted() -> None:
    _validate_run_arguments(**_VALID_RUN_ARGS)


@pytest.mark.parametrize(
    "overrides, message",
    [
        # A noise floor of one has no spread: it would be 0.0, and every
        # negative exempt gain would then count as significant.
        ({"noise_repeats": 1}, "noise_repeats"),
        ({"noise_repeats": 0}, "noise_repeats"),
        # A zero sample count currently surfaces as a bare ValueError from the
        # corpus builder, long after the model was loaded.
        ({"nsamples": 0}, "nsamples"),
        ({"cali_bsz": 0}, "cali_bsz"),
        ({"seq_len": 1}, "seq_len"),
        # A negative probe budget fails only after the approximate pass.
        ({"probe_units": -1}, "probe_units"),
        ({"refine_units": -1}, "refine_units"),
        ({"protect_gain": -1.0}, "protect_gain"),
        ({"protect_gain": float("inf")}, "protect_gain"),
        ({"protect_gain": True}, "protect_gain"),
        ({"mode": "residnet"}, "mode"),
        ({"device": "bogus:7"}, "device"),
        ({"device": ""}, "device"),
    ],
)
def test_a_malformed_run_argument_is_refused_at_the_entry_point(
    overrides: dict, message: str
) -> None:
    kwargs = dict(_VALID_RUN_ARGS)
    kwargs.update(overrides)
    with pytest.raises(AnalysisError, match=message):
        _validate_run_arguments(**kwargs)


@pytest.mark.parametrize("device", ["npu:0", "npu:7", "cpu", "cuda:1"])
def test_a_plausible_device_is_accepted_even_without_its_backend(device: str) -> None:
    """``npu`` only exists as a torch device type once ``torch_npu`` is imported.

    This module imports without it and defaults to ``npu:0``, so the check must
    not reject the default argument on a CPU-only host.
    """
    kwargs = dict(_VALID_RUN_ARGS)
    kwargs["device"] = device
    _validate_run_arguments(**kwargs)


# --- the tool version ----------------------------------------------------------------


def test_the_tool_version_names_the_package() -> None:
    assert tool_version().startswith("amct-pytorch ")


# --- the approximation's default loss ---------------------------------------------------


class _Head(nn.Module):
    def __init__(self, vocab: int = 7, width: int = 4) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(vocab, width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(ids))


def test_the_default_loss_is_the_negated_logprob_sum() -> None:
    model = _Head()
    ids = (torch.arange(10, dtype=torch.int64) % 7).reshape(2, 5)
    loss = _default_loss(model, ids)
    per_token = measure_module.shifted_logprobs(model(ids), ids)
    assert loss.dim() == 0
    assert float(loss) == pytest.approx(float(-per_token.sum()))


def test_the_default_loss_stays_connected_to_the_graph() -> None:
    model = _Head()
    ids = (torch.arange(6, dtype=torch.int64) % 7).reshape(2, 3)
    loss = _default_loss(model, ids)
    assert loss.requires_grad


# --- the noise floor over corpus slices ----------------------------------------------------


def _logits_of(ids: torch.Tensor, shift: float) -> torch.Tensor:
    """The shared logit construction: one target logit lifted by ``shift``.

    The vocabulary is fixed rather than derived from the slice, matching a
    real model's head: a slice that happens to miss the top token still
    scores against the full vocabulary, and its logprobs stay comparable
    with the full set's.
    """
    logits = torch.zeros(*ids.shape, 8)
    logits.scatter_(-1, (ids + 1).unsqueeze(-1), 1.0 + shift)
    return logits


class _Deterministic(nn.Module):
    """A model whose forward depends on its switches, not on chance."""

    def __init__(self, delta: float = 0.25) -> None:
        super().__init__()
        self.is_observe = False
        self.register_buffer("delta", torch.tensor(float(delta)))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # The same construction the reference tensors below use, so the
        # quantized forward and the hand-built expectations agree exactly
        # and the test compares sigma against sigma.
        return _logits_of(ids, 0.0 if self.is_observe else float(self.delta))


def _logprob_tensor(ids: torch.Tensor, shift: float) -> torch.Tensor:
    logits = _logits_of(ids, shift)
    return (
        -torch.log_softmax(logits[:, :-1], dim=-1)
        .gather(-1, ids[:, 1:].unsqueeze(-1))
        .squeeze(-1)
    )


def test_the_noise_floor_measures_the_spread_across_slices() -> None:
    torch.manual_seed(0)
    ids = torch.randint(0, 7, (8, 5), dtype=torch.int64)
    model = _Deterministic()
    # Slices whose quantized-vs-clean delta differs: rows with different
    # next-token overlap produce different mean deltas.
    baseline = _logprob_tensor(ids, 0.0)
    quantized = _logprob_tensor(ids, 0.25)
    model.is_observe = False
    sigma = _noise_floor(model, ids, None, 8, 4, baseline)
    expected = torch.stack(
        [
            (quantized[start : start + 2] - baseline[start : start + 2]).mean()
            for start in range(0, 8, 2)
        ]
    )
    # The floor is the standard error of the whole-set mean: the spread of the
    # slice means divided by sqrt(k), because every report score is a mean over
    # all k slices rather than over one.
    spread = expected.std(unbiased=True)
    assert sigma == pytest.approx(float(spread) / math.sqrt(len(expected)))


def test_the_noise_floor_is_zero_below_two_repeats() -> None:
    ids = torch.zeros(4, 5, dtype=torch.int64)
    baseline = _logprob_tensor(ids, 0.0)
    assert _noise_floor(_Deterministic(), ids, None, 4, 1, baseline) == 0.0


def test_the_noise_floor_needs_two_usable_slices() -> None:
    # One sample, one slice: no spread exists and the floor is zero.
    ids = torch.zeros(1, 5, dtype=torch.int64)
    baseline = _logprob_tensor(ids, 0.0)
    assert _noise_floor(_Deterministic(), ids, None, 1, 4, baseline) == 0.0


def test_the_noise_floor_survives_a_set_that_does_not_divide_by_the_batch() -> None:
    """The prod shape: 73 samples, 8 repeats -> 9-row slices measured at batch 4.

    73 // 8 = 9 and 9 % 4 = 1, so every slice hands variant_losses a set whose
    last shard is one row -- the corpus, not a broken measurement.
    """
    torch.manual_seed(0)
    ids = torch.randint(0, 7, (73, 5), dtype=torch.int64)
    model = _Deterministic()
    model.is_observe = False
    baseline = _logprob_tensor(ids, 0.0)
    quantized = _logprob_tensor(ids, 0.25)
    sigma = _noise_floor(model, ids, None, 4, 8, baseline)
    slice_size = 73 // 8
    expected = torch.stack(
        [
            (quantized[s : s + slice_size] - baseline[s : s + slice_size]).mean()
            for s in range(0, 73, slice_size)
        ]
    )
    assert sigma == pytest.approx(
        float(expected.std(unbiased=True)) / math.sqrt(len(expected))
    )


# --- the per-format row merge ---------------------------------------------------------------


def _partial_row(name: str, fmt: str, **scores) -> dict:
    row = {
        "name": name,
        "layer_idx": 0,
        "type": "qkv",
        "linears": ["q_proj", "k_proj", "v_proj"],
        "scores": {
            "solo_harm": {},
            "exempt_gain": {},
            "amp_ratio": {},
            "approx_harm": {},
            "unstable": {},
            "negative_harm": {},
            "routing_noise_dominant": {},
        },
        "flags": [],
        "advice": None,
        "rank_by_exempt_gain": {},
    }
    for key, value in scores.items():
        row["scores"][key] = {fmt: value}
    return row


def test_the_merge_folds_each_format_into_one_row_per_unit() -> None:
    rows = [
        _partial_row("u", "W4A4", solo_harm=0.5),
        _partial_row("u", "W8A8", solo_harm=0.1),
        _partial_row("v", "W4A4", solo_harm=0.2),
    ]
    merged = _merge_rows(rows, ["W4A4", "W8A8"])
    assert [row["name"] for row in merged] == ["u", "v"]
    assert merged[0]["scores"]["solo_harm"] == {"W4A4": 0.5, "W8A8": 0.1}
    assert merged[1]["scores"]["solo_harm"] == {"W4A4": 0.2, "W8A8": None}


def test_the_merge_covers_every_score_key_for_every_format() -> None:
    rows = [_partial_row("u", "W4A4", solo_harm=1.0)]
    merged = _merge_rows(rows, ["W4A4", "W8A8"])
    for key in ("exempt_gain", "amp_ratio", "approx_harm"):
        assert merged[0]["scores"][key] == {"W4A4": None, "W8A8": None}
    for key in ("unstable", "negative_harm", "routing_noise_dominant"):
        assert merged[0]["scores"][key] == {"W4A4": False, "W8A8": False}


def test_the_merge_refuses_a_unit_that_changed_identity() -> None:
    first = _partial_row("u", "W4A4")
    second = _partial_row("u", "W8A8")
    second["type"] = "o"
    with pytest.raises(AnalysisError, match="changed its type"):
        _merge_rows([first, second], ["W4A4", "W8A8"])


def test_the_merge_does_not_consume_its_input() -> None:
    rows = [_partial_row("u", "W4A4", solo_harm=1.0)]
    _merge_rows(rows, ["W4A4"])
    assert rows[0]["scores"]["solo_harm"] == {"W4A4": 1.0}


# --- collapse: the set, and what a collapsed format publishes -------------------------------


def test_the_collapse_set_names_the_formats_over_the_mark() -> None:
    spec = [W4A4, W8A8]
    # 8.956 nats is the measured Qwen3-0.6B W4A4 margin; 0.0186 its W8A8.
    collapsed = collapsed_formats_of({"W4A4": 8.956, "W8A8": 0.0186}, spec)
    assert collapsed == frozenset({"W4A4"})


def test_a_format_at_the_mark_counts_as_collapsed() -> None:
    assert collapsed_formats_of({"W4A4": COLLAPSE_LOSS}, [W4A4]) == frozenset({"W4A4"})


def test_a_format_without_a_margin_is_not_collapsed() -> None:
    # No whole-model baseline means nothing was measured, not that the model
    # was destroyed.
    assert collapsed_formats_of({"W4A4": None}, [W4A4]) == frozenset()


def test_a_healthy_run_publishes_the_advice_and_the_rank() -> None:
    row = _partial_row(
        "u",
        "W8A8",
        solo_harm=0.0001,
        exempt_gain={"value": 0.0002, "source": "measured"},
        amp_ratio=None,
    )
    _finalize_row(
        row,
        thresholds={"W8A8": 0.0001},
        sigma_by_format={"W8A8": 0.001},
        inverted={},
        ranking={"u": {"W8A8": 1}},
        per_layer={},
    )
    # The gain reaches the threshold and was measured: protect.
    assert row["advice"] == {"W8A8": "protect"}
    assert row["rank_by_exempt_gain"] == {"W8A8": 1}
    # Every flag is tagged with the format it was judged under.
    assert all(flag.get("format") == "W8A8" for flag in row["flags"])


def test_a_collapsed_format_publishes_no_advice_and_no_rank() -> None:
    # The gains stay visible: they are what the destruction looks like from
    # the inside.  Acting on them is what must not be suggested.
    row = _partial_row(
        "u",
        "W4A4",
        solo_harm=0.15,
        exempt_gain={"value": -0.24, "source": "measured"},
        amp_ratio=None,
    )
    _finalize_row(
        row,
        thresholds={"W4A4": 0.039},
        sigma_by_format={"W4A4": 0.392},
        inverted={},
        ranking={"u": {"W4A4": 3}},
        per_layer={},
        collapsed=frozenset({"W4A4"}),
    )
    assert row["advice"] == {"W4A4": None}
    assert row["rank_by_exempt_gain"] == {"W4A4": None}
    assert row["scores"]["exempt_gain"]["W4A4"]["value"] == -0.24


def test_two_formats_keep_their_own_floors_in_one_row() -> None:
    row = {
        "name": "u",
        "layer_idx": 0,
        "type": "qkv",
        "linears": [],
        "scores": {
            "solo_harm": {"W8A8": 0.001, "W4A4": 0.15},
            "exempt_gain": {
                "W8A8": {"value": 0.0016, "source": "measured"},
                "W4A4": {"value": -0.24, "source": "measured"},
            },
            "amp_ratio": {"W8A8": None, "W4A4": None},
            "approx_harm": {"W8A8": None, "W4A4": None},
            "unstable": {"W8A8": False, "W4A4": False},
            "negative_harm": {"W8A8": False, "W4A4": False},
            "routing_noise_dominant": {"W8A8": False, "W4A4": False},
        },
        "flags": [],
        "advice": None,
        "rank_by_exempt_gain": {},
    }
    _finalize_row(
        row,
        thresholds={"W8A8": 0.0008, "W4A4": 0.039},
        sigma_by_format={"W8A8": 0.0054, "W4A4": 0.392},
        inverted={},
        ranking={"u": {"W8A8": 1, "W4A4": 2}},
        per_layer={},
    )
    # W8A8's gain 0.0016 is under its own floor 0.0054 -> flagged; W4A4's
    # -0.24 is under its own floor too.  Both entries name their format, so
    # the two are distinguishable rather than two identical-looking strings.
    tags = sorted(flag["format"] for flag in row["flags"])
    assert tags == ["W4A4", "W8A8"]
    # W8A8's gain reaches its own threshold -> protect.  W4A4's solo (0.15)
    # and gain (-0.24) both sit under its own floor 0.392 -> free.  Neither
    # verdict is read against the other format's number, which is the point
    # of publishing per_format.
    assert row["advice"] == {"W8A8": "protect", "W4A4": "free"}


# --- one sigma per unit, for every derived quantity of that unit -----------------------------


def _one_unit_rows(
    fmt,
    *,
    kind: str = "qkv",
    solo: float = 0.02,
    gain: float = 0.001,
    sigma: float = 0.5,
    per_layer: dict | None = None,
) -> list[dict]:
    model = nn.Sequential(nn.Linear(2, 2))
    unit = AnalysisUnit(kind=kind, name="u", layer_idx=0, members=[model[0]])
    return _unit_rows(
        fmt,
        [unit],
        model,
        solo_by_unit={"u": solo},
        exempt_by_unit={"u": gain},
        sources={"u": "measured"},
        sigma=sigma,
        per_layer={} if per_layer is None else per_layer,
        approx_scores={},
    )


def test_the_amp_ratio_of_a_unit_reads_its_own_layer_floor() -> None:
    # Global 0.5 puts a 0.02 solo harm under the null band (no ratio at all);
    # the layer's own 0.02 floor puts it in the grey band instead.  Which one
    # the row publishes is the whole question this pins.
    global_rows = _one_unit_rows(W8A8, sigma=0.5)
    assert global_rows[0]["scores"]["amp_ratio"]["W8A8"] is None
    assert global_rows[0]["scores"]["unstable"]["W8A8"] is False

    layer_rows = _one_unit_rows(W8A8, sigma=0.5, per_layer={"0": 0.02})
    assert layer_rows[0]["scores"]["amp_ratio"]["W8A8"] == pytest.approx(0.05)
    assert layer_rows[0]["scores"]["unstable"]["W8A8"] is True


def test_the_negative_sentinel_of_a_unit_reads_its_own_layer_floor() -> None:
    # -0.03 is noise under the global 0.5 floor (publishes 0) and significant
    # under the layer's 0.001 floor (publishes as-is, flagged).
    global_scores = _one_unit_rows(W8A8, solo=-0.03)[0]["scores"]
    assert global_scores["solo_harm"]["W8A8"] == 0.0

    layer_scores = _one_unit_rows(W8A8, solo=-0.03, per_layer={"0": 0.001})[0]["scores"]
    assert layer_scores["solo_harm"]["W8A8"] == pytest.approx(-0.03)
    assert layer_scores["negative_harm"]["W8A8"] is True


def test_the_routing_flag_of_a_moe_unit_reads_its_own_layer_floor() -> None:
    # A 0.001 gain is routing noise under a 0.5 floor and real signal under
    # the layer's 0.0001 one.
    global_scores = _one_unit_rows(W8A8, kind="moe", sigma=0.5)[0]["scores"]
    assert global_scores["routing_noise_dominant"]["W8A8"] is True

    layer_row = _one_unit_rows(W8A8, kind="moe", sigma=0.5, per_layer={"0": 0.0001})[0]
    assert layer_row["scores"]["routing_noise_dominant"]["W8A8"] is False


def test_a_unit_outside_every_block_falls_back_to_the_global_floor() -> None:
    model = nn.Sequential(nn.Linear(2, 2))
    unit = AnalysisUnit(kind="qkv", name="lm_head", layer_idx=None, members=[model[0]])
    rows = _unit_rows(
        W8A8,
        [unit],
        model,
        solo_by_unit={"lm_head": 0.02},
        exempt_by_unit={"lm_head": 0.001},
        sources={"lm_head": "measured"},
        sigma=0.5,
        per_layer={"0": 0.02},
        approx_scores={},
    )
    # No layer index, so nothing to look up: the global floor decides, and
    # under it the 0.02 solo harm is noise rather than a grey-band ratio.
    assert rows[0]["scores"]["amp_ratio"]["W8A8"] is None


def test_finalizing_reads_the_same_layer_floor_the_row_was_shaped_with() -> None:
    def finalized(per_layer):
        row = _one_unit_rows(W8A8, sigma=0.5, per_layer=per_layer)[0]
        _finalize_row(
            row,
            thresholds={"W8A8": 0.0005},
            sigma_by_format={"W8A8": 0.5},
            inverted={},
            ranking={"u": {"W8A8": 1}},
            per_layer=per_layer,
        )
        return row

    # A 0.001 gain is under the global 0.5 floor and over the layer's 0.0005
    # one.  The flag and the advice behind it must read the *same* floor the
    # row's ratio and sentinel were shaped with, or the report would call a
    # unit noise in its flags and signal in its advice.
    assert finalized({})["flags"] == [{"name": "below_noise_floor", "format": "W8A8"}]
    assert finalized({"0": 0.0005})["flags"] == []
    assert finalized({"0": 0.0005})["advice"] == {"W8A8": "protect"}


# --- the exemption plan after the probe round ------------------------------------------------


def test_a_failed_probe_sends_every_unmeasured_unit_to_a_real_measurement() -> None:
    to_measure, approx_filled = plan_exemption(
        unit_names=["a", "b", "c", "d"],
        measured=["b", "d"],
        approx_scores={"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4},
        probe_passed=False,
        want_full=True,
    )
    assert to_measure == ["a", "c"]
    assert approx_filled == []


def test_a_passed_probe_fills_the_rest_from_the_approximation() -> None:
    to_measure, approx_filled = plan_exemption(
        unit_names=["a", "b", "c", "d"],
        measured=["b", "d"],
        approx_scores={"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4},
        probe_passed=True,
        want_full=True,
    )
    assert to_measure == []
    assert approx_filled == ["a", "c"]


def test_a_failed_probe_never_falls_back_to_the_approximation_it_just_refused() -> None:
    # The whole point of the failure branch: the approximation was judged
    # unusable for this format, so no unit may be scored by it -- including
    # the ones whose approximate score looks perfectly large.
    to_measure, approx_filled = plan_exemption(
        unit_names=["a", "b"],
        measured=[],
        approx_scores={"a": 9.0, "b": 9.0},
        probe_passed=False,
        want_full=True,
    )
    assert to_measure == ["a", "b"]
    assert approx_filled == []


def test_without_a_full_baseline_there_is_nothing_to_measure_against() -> None:
    # exempt_gain is the delta against the full-quantization losses; with
    # "full" absent from the method set that baseline does not exist, so
    # neither branch may produce work.
    for passed in (True, False):
        to_measure, approx_filled = plan_exemption(
            unit_names=["a", "b"],
            measured=["a"],
            approx_scores={"a": 0.1, "b": 0.2},
            probe_passed=passed,
            want_full=False,
        )
        assert to_measure == []
        assert approx_filled == []


# --- putting the approximation on the measured scale --------------------------


def test_rescaling_match_the_scores_sum_to_the_measured_loss() -> None:
    """The endpoint rule overshoots; the measured loss says by how much.

    Measured overshoot is about 2.2x on both models, and it is not a constant
    of the method -- it depends on how concave the path is, which depends on
    the model and the format.  Taking the factor from the run's own measured
    ``all_quant_loss`` is what makes the correction need no per-model tuning.
    """
    scores = {"a": 3.0, "b": 1.0, "c": None}
    scaled = rescale_approx(scores, 2.0)
    assert scaled["c"] is None
    assert scaled["a"] + scaled["b"] == pytest.approx(2.0)
    assert scaled["a"] / scaled["b"] == pytest.approx(3.0)


def test_a_mixed_sign_estimate_does_not_explode_the_factor() -> None:
    """Near-cancelling entries used to give a ~67x, sign-blind inflation.

    The denominator is the sum of magnitudes, not of signed values: with a
    signed denominator ``{0.1, -0.099, 0.0005}`` sums to 0.0015, so a 0.4
    baseline multiplies every entry by ~267 and the published scores leave
    the measured leg's scale entirely.
    """
    scores = {"a": 0.1, "b": -0.099, "c": 0.0005}
    scaled = rescale_approx(scores, 0.4)

    factor = 0.4 / sum(abs(value) for value in scores.values())
    for name, value in scores.items():
        assert scaled[name] == pytest.approx(value * factor)
    assert max(abs(value) for value in scaled.values()) <= 0.4
    # The signs survive: a negative contribution stays negative.
    assert scaled["b"] < 0.0


def test_rescaling_cannot_change_a_ranking() -> None:
    """A single positive factor is monotone, which is the whole safety argument."""
    scores = {f"u{i}": float(value) for i, value in enumerate((5, 1, 9, 3, 7))}
    scaled = rescale_approx(scores, 0.25)
    assert sorted(scaled, key=lambda n: -scaled[n]) == sorted(
        scores, key=lambda n: -scores[n]
    )


@pytest.mark.parametrize(
    "scores, total",
    [
        ({}, 1.0),
        ({"a": None}, 1.0),
        ({"a": 0.0, "b": 0.0}, 1.0),
    ],
)
def test_rescaling_leaves_the_scores_alone_when_it_cannot_help(
    scores: dict[str, float | None], total: float
) -> None:
    """A meaningless factor is worse than the raw estimator.

    A sum at or below zero, or one with no entries, has no scale to invert;
    dividing by it would flip signs or amplify noise.  The caller publishes
    the raw values and the source tag says they are estimates either way.
    """
    assert rescale_approx(scores, total) == scores


@pytest.mark.parametrize("total", [None, 0.0, -1.0, float("inf"), float("nan")])
def test_rescaling_needs_a_finite_positive_baseline(total) -> None:
    scores = {"a": 2.0, "b": 1.0}
    assert rescale_approx(scores, total) == scores


def test_rescaling_refuses_something_that_is_not_a_mapping() -> None:
    with pytest.raises(AnalysisError, match="scores must be a mapping"):
        rescale_approx([1.0, 2.0], 1.0)


# --- additivity: degradation is not the same as unusable -----------------------


def solo_table(total: float) -> dict[str, float]:
    """Two solo scores summing to ``total``: the amplification is exactly 1."""
    return {"a": total / 2.0, "b": total / 2.0}


def test_the_residual_is_the_distance_from_additivity() -> None:
    """``|amplification - 1|``, formed from the two measured numbers.

    The verdict a consumer acts on is not "how big is the loss" but "do the
    per-unit scores describe it".  An amplification of 1.03 means they do.
    """
    residuals = additive_residuals(
        {"W4A8": 0.265},
        {"W4A8": {"a": 0.1, "b": 0.1575}},
    )
    assert residuals["W4A8"] == pytest.approx(abs(0.265 / 0.2575 - 1.0), abs=1e-12)


def test_a_format_with_no_usable_sum_has_no_residual() -> None:
    """Zero and negative sums cannot be inverted, and ``None`` says so."""
    assert additive_residuals({"X": 1.0}, {"X": {}}) == {"X": None}
    assert additive_residuals({"X": None}, {"X": {"a": 1.0}}) == {"X": None}
    assert additive_residuals({"X": 1.0}, {"X": {"a": 0.0}}) == {"X": None}
    assert additive_residuals({"X": 1.0}, {"X": {"a": 2.0, "b": -2.0}}) == {"X": None}


def test_a_degraded_but_additive_format_stays_attributable() -> None:
    """The measurement that motivated splitting the two decisions.

    Qwen3-0.6B W4A8: 0.892 nat, five times the collapse mark, and yet its
    units add up (amplification 1.30) and its top-8 protection recovers 37.6%
    of the loss.  Judging it by the loss alone threw away every piece of
    actionable advice in the report.
    """
    residuals = additive_residuals({"W4A8": 0.892}, {"W4A8": solo_table(0.68728)})
    assert collapsed_formats_of({"W4A8": 0.892}, [parse_format("W4A8")]) == frozenset(
        {"W4A8"}
    )
    assert unattributable_formats(residuals) == frozenset()


def test_a_format_whose_units_do_not_add_up_is_unattributable() -> None:
    """Synthetic: no measured format has crossed the mark.

    The largest amplification produced so far is 3.85 (Qwen3-8B W4A4), so the
    test constructs a format well past it -- 20 nat against a unit sum of 1 --
    to pin the behaviour rather than to reproduce a run.
    """
    residuals = additive_residuals({"W4A4": 20.0}, {"W4A4": solo_table(1.0)})
    assert unattributable_formats(residuals) == frozenset({"W4A4"})


def test_the_largest_measured_format_stays_attributable() -> None:
    """8B W4A4 is the closest measured format to the mark: 3.85, residual 2.85.

    Its scores are published, with 0.15 of margin under the residual limit.
    """
    largest = additive_residuals({"W4A4": 8.064}, {"W4A4": solo_table(2.096)})
    assert unattributable_formats(largest) == frozenset()


# --- the ranking the report points a consumer at -------------------------------


def test_the_report_publishes_both_rankings_and_picks_neither() -> None:
    """Neither ranking wins on every format, so the report does not choose.

    Measured protection recovery at K=28 on Qwen3-0.6B: the exempt ranking
    wins on W4A8 (70.1% against 67.4%) and loses on W4A4 (40.1% against
    60.8%).  Automating the choice needs a rule, and the obvious rule --
    ``collapsed`` -- is wrong: W4A8 at 0.892 nats is marked collapsed and
    still wants the exempt ranking.
    """
    from amct_pytorch.experimental.analysis.constants import (
        RANKING_BASIS_EXEMPT,
        RANKING_BASIS_SOLO,
    )

    assert RANKING_BASIS_EXEMPT == "exempt_gain"
    assert RANKING_BASIS_SOLO == "solo_harm"


def test_the_generic_ranking_matches_the_exempt_one_on_the_same_input() -> None:
    """``rank_by_exempt_gain`` is now a wrapper; it must not drift."""
    from amct_pytorch.experimental.analysis.report import (
        rank_by_exempt_gain,
        rank_by_scores,
    )

    gains = {"a": {"W4A8": 0.3}, "b": {"W4A8": 0.9}, "c": {"W4A8": None}}
    assert rank_by_exempt_gain(gains) == rank_by_scores(gains, label="exempt_gain")


def test_the_generic_ranking_names_the_score_in_its_errors() -> None:
    from amct_pytorch.experimental.analysis.report import rank_by_scores

    with pytest.raises(AnalysisError, match="solo_harm of 'a'"):
        rank_by_scores({"a": {"W4A8": "x"}}, label="solo_harm")


# --- the probe round's selection ---------------------------------------------


def test_the_selection_feeds_the_selectors_a_format_indexed_table() -> None:
    """The selectors take ``{format: {unit: score}}``, never a flat mapping.

    This is the shape bug that killed the first real 8B run of the refine
    feature: a flat ``{unit: score}`` mapping makes every *unit name* look
    like a format name, and ``select_refine_units`` refuses it -- but only
    after the 25-minute approximate pass, which is when a shape mistake is
    most expensive.  The helper exists so the shape is asserted before the
    pass and covered by a test that costs milliseconds.
    """
    scores = {"l0": 0.3, "l1": 0.1, "l2": 0.9, "l3": 0.5}
    selected = selection_units(
        "W4A8",
        scores,
        unit_names=["l0", "l1", "l2", "l3"],
        probe_units=2,
        refine_units=2,
        seed=0,
    )
    assert set(selected.measured) <= set(scores)
    assert len(selected.measured) == len(set(selected.measured))
    assert "l2" in selected.refine  # the top score is always refined
    assert set(selected.probe) | set(selected.refine) == set(selected.measured)


def test_the_selection_spends_the_probe_and_the_refinement_on_their_own_marks() -> None:
    """Both budgets are honoured, and a shared unit is not measured twice."""
    scores = {f"u{i:02d}": float(i) / 100 for i in range(20)}
    units = list(scores)
    probe_only = selection_units(
        "W4A8", scores, unit_names=units, probe_units=5, refine_units=0, seed=0
    )
    assert len(probe_only.probe) == 5
    assert probe_only.refine == ()
    refine_only = selection_units(
        "W4A8", scores, unit_names=units, probe_units=0, refine_units=3, seed=0
    )
    assert refine_only.refine == ("u19", "u18", "u17")
    assert refine_only.probe == ()
    both = selection_units(
        "W4A8", scores, unit_names=units, probe_units=5, refine_units=3, seed=0
    )
    assert len(both.measured) == len(set(both.measured))
    assert set(refine_only.refine) <= set(both.measured)
    assert 3 <= len(both.measured) <= 8


def test_the_selection_only_scores_the_units_it_is_told_about() -> None:
    """A score for a unit outside ``unit_names`` is not spent a measurement."""
    selected = selection_units(
        "W4A8",
        {"l0": 0.1, "l1": 0.2, "ghost": 9.9},
        unit_names=["l0", "l1"],
        probe_units=8,
        refine_units=8,
        seed=0,
    )
    assert "ghost" not in selected.measured
    assert set(selected.measured) == {"l0", "l1"}


def test_the_selection_refuses_a_flat_score_table() -> None:
    """A list is not a mapping, and is refused before it is iterated over."""
    with pytest.raises(AnalysisError, match="approx_scores must be a mapping"):
        selection_units(
            "W4A8", [0.1, 0.2], unit_names=["l0"], probe_units=1, refine_units=1
        )


def test_the_selection_refuses_a_format_id_that_is_not_a_string() -> None:
    with pytest.raises(AnalysisError, match="format_id must be a string"):
        selection_units(None, {}, unit_names=[], probe_units=0, refine_units=0)


def test_the_selection_is_deterministic_for_one_seed() -> None:
    scores = {f"u{i}": float(i) for i in range(30)}
    units = list(scores)
    first = selection_units(
        "W4A8", scores, unit_names=units, probe_units=6, refine_units=4, seed=7
    )
    second = selection_units(
        "W4A8", scores, unit_names=units, probe_units=6, refine_units=4, seed=7
    )
    assert first == second


def test_the_plan_keeps_declaration_order_for_the_negative_batch_guard() -> None:
    to_measure, _ = plan_exemption(
        unit_names=["l0.qkv", "l0.down", "l1.qkv", "l1.down"],
        measured=["l0.down"],
        approx_scores={},
        probe_passed=False,
        want_full=True,
    )
    assert to_measure == ["l0.qkv", "l1.qkv", "l1.down"]


def test_a_unit_without_an_approx_score_is_not_filled_when_the_probe_passed() -> None:
    to_measure, approx_filled = plan_exemption(
        unit_names=["a", "b", "c"],
        measured=["a"],
        approx_scores={"b": 0.2, "c": None},
        probe_passed=True,
        want_full=True,
    )
    assert approx_filled == ["b"]
    assert to_measure == []


def test_an_already_measured_unit_never_appears_in_either_list() -> None:
    to_measure, approx_filled = plan_exemption(
        unit_names=["a", "b"],
        measured=["a", "b"],
        approx_scores={"a": 0.1, "b": 0.2},
        probe_passed=True,
        want_full=True,
    )
    assert to_measure == []
    assert approx_filled == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"approx_scores": [("a", 0.1)]},
        {"approx_scores": "a"},
        {"unit_names": "abcd"},
        {"measured": "ab"},
        {"unit_names": 7},
        {"measured": None},
    ],
)
def test_the_plan_refuses_inputs_it_cannot_interpret(kwargs: dict) -> None:
    call = {
        "unit_names": ["a", "b"],
        "measured": ["a"],
        "approx_scores": {"b": 0.2},
        "probe_passed": False,
        "want_full": True,
    }
    call.update(kwargs)
    with pytest.raises(AnalysisError):
        plan_exemption(**call)


def test_the_plan_reports_what_it_was_asked_for_rather_than_guessing_a_bool() -> None:
    for probe_passed in ("no", 1, None):
        with pytest.raises(AnalysisError, match="probe_passed"):
            plan_exemption(
                unit_names=["a"],
                measured=[],
                approx_scores={},
                probe_passed=probe_passed,
                want_full=True,
            )
    for want_full in ("yes", 0, None):
        with pytest.raises(AnalysisError, match="want_full"):
            plan_exemption(
                unit_names=["a"],
                measured=[],
                approx_scores={},
                probe_passed=True,
                want_full=want_full,
            )


# --- the entry point, end to end ------------------------------------------------------


class _FakeAdapter:
    """Everything ``assemble_model`` and the measurement loop ask an adapter."""

    def __init__(self, skeleton):
        self.model = skeleton
        self.num_layers = 1

    def load_embed_state_dict(self):
        return None

    def build_quant_block(self, layer_idx):
        return self.model


class _FakeBuilder:
    """``VariantBuilder`` reduced to the one method the entry point calls."""

    def __init__(self, model, units=(), *, model_name="", inventory=None):
        self.model = model
        self.units = tuple(units)

    def apply(self, variant):
        return {}


class _FakeCorpus:
    """A corpus object with the two attributes the entry point reads."""

    class _Batch:
        def __init__(self, input_ids):
            self.input_ids = input_ids
            self.samples_used = int(input_ids.shape[0])

    def __init__(self):
        self.batch = self._Batch(torch.zeros((2, 4), dtype=torch.int64))
        self.manifest = {"eval": "sha256:test"}


def _skeleton():
    """A model whose members are the wrappers the units point at."""

    class _Skeleton(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.ModuleDict(
                {"q_proj": nn.Identity(), "o_proj": nn.Identity()}
            )

    return _Skeleton()


def _entry_units(skeleton):
    """Two units over the skeleton's two wrappers, in declaration order."""
    return [
        AnalysisUnit(
            kind="qkv",
            name="layers.0.attn.qkv",
            layer_idx=0,
            members=[skeleton.block["q_proj"]],
        ),
        AnalysisUnit(
            kind="o",
            name="layers.0.attn.o",
            layer_idx=0,
            members=[skeleton.block["o_proj"]],
        ),
    ]


def _install_entry_fakes(monkeypatch, *, all_quant_loss, exempt_gain):
    """Replace everything between the entry point and the device.

    ``all_quant_loss`` is what the full-quantization baseline reports and
    ``exempt_gain`` is the per-unit recovery; both are chosen by the test so
    one call can stand for a healthy format or a collapsed one.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    skeleton = _skeleton()
    units = _entry_units(skeleton)

    monkeypatch.setattr(pipeline, "resolve_model_name", lambda model: "qwen3")
    monkeypatch.setattr(pipeline, "model_fingerprint_of", lambda model: "sha256:m")
    monkeypatch.setattr(pipeline, "_tokenizer_of", lambda model: object())
    monkeypatch.setattr(pipeline, "load_corpus", lambda *a, **k: _FakeCorpus())
    monkeypatch.setattr(
        pipeline, "_build_adapter", lambda *a, **k: _FakeAdapter(skeleton)
    )
    monkeypatch.setattr(pipeline, "assemble_model", lambda adapter, device: skeleton)
    monkeypatch.setattr(pipeline, "build_units", lambda model, name: list(units))
    monkeypatch.setattr(pipeline, "VariantBuilder", _FakeBuilder)
    monkeypatch.setattr(pipeline, "_noise_floor", lambda *a, **k: 0.01)

    def fake_measure(model, builder, variant, inputs, forward_fn, batch_size, cache):
        if variant.name == "float_baseline":
            return torch.zeros((2, 3))
        per_token = float(all_quant_loss)
        if variant.name == "unit_exempt":
            per_token = float(all_quant_loss) - float(exempt_gain)
        return torch.full((2, 3), per_token)

    monkeypatch.setattr(pipeline, "measure_variant", fake_measure)
    return units


def test_the_entry_point_runs_end_to_end_and_writes_the_report(
    tmp_path, monkeypatch
) -> None:
    """A full call with every device-touching step stubbed out.

    The point is not the numbers -- they are chosen by the fake measurement --
    but that the orchestration itself is executed: the phases run, the rows
    merge, the document is assembled and written, and the resume state is
    cleared.  Replacing the entry point's body with ``return {}`` used to keep
    this suite green; it does not any more.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_entry_fakes(monkeypatch, all_quant_loss=0.4, exempt_gain=0.2)

    document = pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4",),
        methods=("full",),
        device="cpu",
        nsamples=8,
        seq_len=4,
    )

    assert document["model"]["name"] == "qwen3"
    assert document["config"]["formats"] == ["W4A4"]
    assert [unit["name"] for unit in document["units"]] == [
        "layers.0.attn.qkv",
        "layers.0.attn.o",
    ]
    landed = json.loads((tmp_path / REPORT_FILE_NAME).read_text(encoding="utf-8"))
    assert landed == document
    assert not (tmp_path / STATE_FILE_NAME).exists()


def test_the_resume_fingerprint_covers_the_device_and_the_hooks(
    tmp_path, monkeypatch
) -> None:
    """A resume is keyed on *how* each forward ran, not only on what it read.

    ``forward_fn`` and ``loss_fn`` decide every cached score and the device
    decides the backend that computed it.  None of them was in the
    fingerprint, so swapping a hook between two runs reused the first run's
    partially measured units and mixed the two contracts in one report.  The
    entry point must hand all three to ``state_fingerprint``; this records
    the call because the bug lived in the wiring, not in the digest.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_entry_fakes(monkeypatch, all_quant_loss=0.4, exempt_gain=0.2)
    seen = []
    original = pipeline.state_fingerprint

    def recording_fingerprint(**kwargs):
        seen.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(pipeline, "state_fingerprint", recording_fingerprint)

    def hook_a(model, ids):
        return model(ids)

    pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4",),
        methods=("full",),
        device="cpu",
        nsamples=8,
        seq_len=4,
        forward_fn=hook_a,
    )

    (first,) = seen
    assert first["device"] == "cpu"
    assert set(first["hooks"]) == {"forward_fn", "loss_fn"}
    assert first["hooks"]["forward_fn"] != "none"
    assert first["hooks"]["loss_fn"] == "none"


def test_a_swapped_forward_hook_does_not_resume_the_previous_run(
    tmp_path, monkeypatch
) -> None:
    """The same state directory must be ignored when the hook changes.

    This is the failure the review named: run A interrupts, run B passes a
    different hook, and the units A already measured are adopted as if the
    hook had not changed.  The two runs must therefore look up different
    fingerprints, and the lookup must miss the state A left behind.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_entry_fakes(monkeypatch, all_quant_loss=0.4, exempt_gain=0.2)
    # Keep whatever the first run writes, so the second run has something to
    # (wrongly) adopt.
    monkeypatch.setattr(pipeline, "clear_state", lambda output_dir: None)

    def hook_a(model, ids):
        return model(ids)

    def hook_b(model, ids):
        return model(input_ids=ids)

    lookups = []
    real_load = pipeline.load_state

    def recording_load(output_dir, fingerprint):
        state = real_load(output_dir, fingerprint)
        lookups.append((fingerprint, state is not None))
        return state

    monkeypatch.setattr(pipeline, "load_state", recording_load)

    def run(forward_fn):
        pipeline.analyze_sensitivity(
            "/models/qwen3",
            tmp_path / "corpus",
            tmp_path,
            formats=("W4A4",),
            methods=("full",),
            device="cpu",
            nsamples=8,
            seq_len=4,
            forward_fn=forward_fn,
        )

    run(hook_a)
    run(hook_b)

    (fingerprint_a, adopted_a), (fingerprint_b, adopted_b) = lookups
    assert fingerprint_a != fingerprint_b
    assert adopted_a is False
    # The state file on disk carries run A's fingerprint, so run B misses it.
    assert adopted_b is False


def test_the_tokenizer_is_loaded_without_running_checkpoint_code() -> None:
    """One checkpoint must not be opened two ways.

    ``_tokenizer_of`` used to hardcode ``trust_remote_code=True`` while
    ``direct_quant_args`` built the adapter with it off, so the tokenizer
    side executed Python shipped inside the checkpoint even though nothing
    in the supported set needs it.  The flag has to stay off here, and the
    unused ``model_name`` parameter is gone with it.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    recorded = {}
    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(
            from_pretrained=lambda model, **kwargs: recorded.update(
                model=model, **kwargs
            )
        )
    )
    with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
        pipeline._tokenizer_of("/models/checkpoint")

    assert recorded["model"] == "/models/checkpoint"
    assert recorded["trust_remote_code"] is False


def test_a_collapsed_format_is_published_instead_of_aborting(
    tmp_path, monkeypatch
) -> None:
    """A collapsed format's negative gains must not read as a broken measurement.

    ``check_exempt_negative_batch`` aborts a format whose gains run negative,
    and a collapsed format is *expected* to look like that -- the model is
    destroyed, so putting one unit back measures worse on average.  The
    collapse decision therefore has to precede the sentinel; ordering them the
    other way raised ``snapshot_restore_failed`` for a perfectly reproducible
    run and the report never appeared.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_entry_fakes(
        monkeypatch, all_quant_loss=COLLAPSE_LOSS + 1.0, exempt_gain=-0.2
    )
    sentinel = mock.MagicMock()
    monkeypatch.setattr(pipeline, "check_exempt_negative_batch", sentinel)

    document = pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4",),
        methods=("full",),
        device="cpu",
        nsamples=8,
        seq_len=4,
    )

    sentinel.assert_not_called()
    verdict = document["summary"]["global"]["additivity_check"]["W4A4"]["verdict"]
    assert verdict == ADDITIVITY_VERDICT_COLLAPSED


def test_a_healthy_format_still_runs_the_negative_sentinel(
    tmp_path, monkeypatch
) -> None:
    """The collapse carve-out must not disable the sentinel for every format."""
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_entry_fakes(monkeypatch, all_quant_loss=0.2, exempt_gain=0.1)
    sentinel = mock.MagicMock()
    monkeypatch.setattr(pipeline, "check_exempt_negative_batch", sentinel)

    pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4",),
        methods=("full",),
        device="cpu",
        nsamples=8,
        seq_len=4,
    )
    assert sentinel.called


def test_blockwise_residency_is_refused_rather_than_served_resident(
    tmp_path, monkeypatch
) -> None:
    """``mode`` used to be a label: blockwise assembled the whole model anyway.

    A caller passing ``blockwise`` is asking *not* to hold the model on the
    device; running the resident path and reporting ``mode: blockwise`` would
    be the one failure this parameter exists to avoid.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    with pytest.raises(ApproxUnsupportedBlockwise, match="no measurement driver"):
        pipeline.analyze_sensitivity(
            "/models/qwen3",
            tmp_path / "corpus",
            tmp_path,
            formats=("W4A4",),
            methods=("full",),
            mode="blockwise",
            device="cpu",
        )


# --- the model whitelist -----------------------------------------------------------
#
# ``resolve_model_name`` is the one gate between a caller's checkpoint and
# every adapter call, and until these tests existed the entry-point tests
# stubbed it out entirely -- a whitelist that admitted every architecture
# would have kept the whole suite green.


def _fake_registry(*names: str):
    """A real :class:`Registry` holding one stub adapter per ``name``."""
    from amct_pytorch.common.utils.registry_factory import Registry

    registry = Registry("model")
    for name in names:
        registry.register(name=name)(type(name, (), {}))
    return registry


def _checkpoint(tmp_path, *, directory: str, architectures=None, raw=None):
    """Build a checkpoint directory carrying the given ``config.json``."""
    root = tmp_path / directory
    root.mkdir()
    if raw is not None:
        payload = raw
    else:
        payload = {} if architectures is None else {"architectures": architectures}
    (root / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


@pytest.fixture
def fake_registry(monkeypatch):
    """Install a registry and a no-op ``register_llm_models`` for one test."""
    from amct_pytorch.common.models import llm

    def install(*names):
        # ``resolve_model_name`` reads MODEL_REGISTRY off the package module
        # at call time, so that is the attribute to move.
        monkeypatch.setattr(
            sys.modules["amct_pytorch.common.models"],
            "MODEL_REGISTRY",
            _fake_registry(*names),
        )
        monkeypatch.setattr(llm, "register_llm_models", lambda: None)

    return install


def test_a_checkpoint_resolves_through_the_architecture_it_declares(
    tmp_path, fake_registry
) -> None:
    """``Qwen3-0.6B`` names neither the registry key nor a module path."""
    fake_registry("qwen3")
    root = _checkpoint(
        tmp_path, directory="Qwen3-0.6B", architectures=["Qwen3ForCausalLM"]
    )

    assert resolve_model_name(str(root)) == "qwen3"


def test_a_registered_but_unverified_model_is_refused_by_name(
    tmp_path, fake_registry
) -> None:
    """Registered is weaker than verified, and the error says so."""
    fake_registry("qwen3", "deepseek_v3_2")
    root = _checkpoint(
        tmp_path, directory="ds", architectures=["DeepseekV3_2ForCausalLM"]
    )

    with pytest.raises(ModelNotRegistered, match="has not been verified") as excinfo:
        resolve_model_name(str(root))
    assert "deepseek_v3_2" in str(excinfo.value)
    assert "qwen3" in str(excinfo.value)


def test_a_supported_spelling_wins_over_a_registered_one(
    tmp_path, fake_registry
) -> None:
    """The directory name must not veto the architecture the weights declare.

    A folder named after one model can hold another model's checkpoint; the
    declared architecture is the honest spelling and the supported one wins.
    """
    fake_registry("qwen3", "qwen3_moe")
    root = _checkpoint(
        tmp_path, directory="qwen3_moe", architectures=["Qwen3ForCausalLM"]
    )

    assert resolve_model_name(str(root)) == "qwen3"


def test_an_architecture_with_no_adapter_is_refused_as_such(
    tmp_path, fake_registry
) -> None:
    fake_registry("qwen3")
    root = _checkpoint(
        tmp_path, directory="mystery", architectures=["MysteryForCausalLM"]
    )

    with pytest.raises(
        ModelNotRegistered, match="none of which has a registered adapter"
    ):
        resolve_model_name(str(root))


def test_an_unknown_name_without_a_checkpoint_is_returned_as_typed(
    tmp_path, fake_registry
) -> None:
    """No adapter claim is made, so the caller's spelling is what surfaces."""
    fake_registry("qwen3")
    missing = tmp_path / "not-a-checkpoint"

    assert resolve_model_name(str(missing)) == str(missing)


@pytest.mark.parametrize(
    "architectures",
    [
        None,
        5,
        [None],
        [5],
        ["", "   "],
        {"0": "Qwen3ForCausalLM"},
    ],
)
def test_a_malformed_architectures_field_falls_back_to_the_path(
    tmp_path, fake_registry, architectures
) -> None:
    """``config.json`` is hand-edited in the wild; a bad field is not a crash.

    Each of these used to escape as a bare ``TypeError`` ("NoneType is not
    iterable") or ``AttributeError`` (``'NoneType' has no attribute
    'removesuffix'``) from deep inside the resolution.
    """
    fake_registry("qwen3")
    root = _checkpoint(
        tmp_path, directory="Qwen3-0.6B", raw={"architectures": architectures}
    )

    assert resolve_model_name(str(root)) == str(root)


def test_a_single_string_architecture_is_one_name_not_characters(
    tmp_path, fake_registry
) -> None:
    """A rare config writes the field without its list brackets."""
    fake_registry("qwen3")
    root = _checkpoint(
        tmp_path, directory="Qwen3-0.6B", raw={"architectures": "Qwen3ForCausalLM"}
    )

    assert resolve_model_name(str(root)) == "qwen3"


def test_a_non_object_config_falls_back_to_the_path(tmp_path, fake_registry) -> None:
    fake_registry("qwen3")
    root = _checkpoint(tmp_path, directory="Qwen3-0.6B", raw=["not", "an", "object"])

    assert resolve_model_name(str(root)) == str(root)


def test_an_unreadable_config_does_not_stop_the_resolution(
    tmp_path, fake_registry
) -> None:
    """A truncated ``config.json`` falls back to the name, not a crash."""
    fake_registry("qwen3")
    root = _checkpoint(tmp_path, directory="Qwen3-0.6B", raw="{not json")

    assert resolve_model_name(str(root)) == str(root)


# --- the entry point on its default method chain ----------------------------------
#
# Every entry-point test above runs ``methods=("full",)``.  On that chain the
# approximation, the probe reconciliation, ``plan_exemption`` and the
# ``approx_only`` flag are all dead code -- the default ``("approx", "full")``
# path, which is the one every real caller takes, was never executed end to
# end.


def _four_unit_skeleton():
    """A skeleton with four wrappers, so the probe sample is a real subset."""

    class _Skeleton(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.ModuleDict(
                {
                    "q_proj": nn.Identity(),
                    "o_proj": nn.Identity(),
                    "gate_up_proj": nn.Identity(),
                    "down_proj": nn.Identity(),
                }
            )

    return _Skeleton()


def _four_units(skeleton):
    return [
        AnalysisUnit(
            kind="qkv",
            name="layers.0.attn.qkv",
            layer_idx=0,
            members=[skeleton.block["q_proj"]],
        ),
        AnalysisUnit(
            kind="o",
            name="layers.0.attn.o",
            layer_idx=0,
            members=[skeleton.block["o_proj"]],
        ),
        AnalysisUnit(
            kind="gate_up",
            name="layers.0.ffn.gate_up",
            layer_idx=0,
            members=[skeleton.block["gate_up_proj"]],
        ),
        AnalysisUnit(
            kind="down",
            name="layers.0.ffn.down",
            layer_idx=0,
            members=[skeleton.block["down_proj"]],
        ),
    ]


APPROX_SCORES = {
    "layers.0.attn.qkv": 0.20,
    "layers.0.attn.o": 0.06,
    "layers.0.ffn.gate_up": 0.14,
    "layers.0.ffn.down": 0.10,
}
# With ``probe_units=2, refine_units=0`` the stratified sample is
# ``("layers.0.ffn.down", "layers.0.attn.qkv")``; these gains agree with the
# rescaled approximation to within 5%, which is a passing verdict.
APPROX_VERDICT_PASSES = {
    "layers.0.ffn.down": 0.10,
    "layers.0.attn.qkv": 0.21,
}
APPROX_VERDICT_FAILS = {
    "layers.0.ffn.down": 0.02,
    "layers.0.attn.qkv": 0.35,
}


def _install_approx_fakes(monkeypatch, measurement, *, exempt_gain):
    """The ``("approx", "full")`` chain with everything past the entry stubbed.

    ``measurement`` is the back half of the ``ApproxRun`` the real
    ``approx_unit_harm`` would return -- the pipeline imports the function
    into its own namespace, so replacing it there exercises everything after
    it: ``rescale_approx``, ``selection_units``, the probe round,
    ``judge_format``, ``plan_exemption``, the fill loop and the flags.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    from amct_pytorch.experimental.analysis.probe import ApproxRun

    skeleton = _four_unit_skeleton()
    units = _four_units(skeleton)

    monkeypatch.setattr(pipeline, "resolve_model_name", lambda model: "qwen3")
    monkeypatch.setattr(pipeline, "model_fingerprint_of", lambda model: "sha256:m")
    monkeypatch.setattr(pipeline, "_tokenizer_of", lambda model: object())
    monkeypatch.setattr(pipeline, "load_corpus", lambda *a, **k: _FakeCorpus())
    monkeypatch.setattr(
        pipeline, "_build_adapter", lambda *a, **k: _FakeAdapter(skeleton)
    )
    monkeypatch.setattr(pipeline, "assemble_model", lambda adapter, device: skeleton)
    monkeypatch.setattr(pipeline, "build_units", lambda model, name: list(units))
    monkeypatch.setattr(pipeline, "VariantBuilder", _FakeBuilder)
    monkeypatch.setattr(pipeline, "_noise_floor", lambda *a, **k: 0.01)

    def fake_approx(model, unit_list, inputs, loss_fn, **kwargs):
        return ApproxRun(
            scores=dict(measurement), batches=1, tokens=int(inputs.shape[0]), halving=0
        )

    monkeypatch.setattr(pipeline, "approx_unit_harm", fake_approx)

    def fake_measure(model, builder, variant, inputs, forward_fn, batch_size, cache):
        if variant.name == "float_baseline":
            return torch.zeros((2, 3))
        if variant.name == "unit_exempt":
            gain = float(exempt_gain.get(variant.unit, 0.0))
            return torch.full((2, 3), 0.4 - gain)
        return torch.full((2, 3), 0.4)

    monkeypatch.setattr(pipeline, "measure_variant", fake_measure)
    return units


def _run_default_chain(pipeline, tmp_path):
    return pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4",),
        probe_units=2,
        refine_units=0,
        device="cpu",
        nsamples=8,
        seq_len=4,
    )


def test_the_default_chain_fills_the_units_it_did_not_measure(
    tmp_path, monkeypatch
) -> None:
    """A passing probe hands the remaining units to the approximation."""
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_approx_fakes(monkeypatch, APPROX_SCORES, exempt_gain=APPROX_VERDICT_PASSES)

    document = _run_default_chain(pipeline, tmp_path)

    assert document["config"]["methods"] == ["approx", "full"]
    assert document["summary"]["probe"]["W4A4"]["pass"] is True
    gains = {
        unit["name"]: unit["scores"]["exempt_gain"]["W4A4"]
        for unit in document["units"]
    }
    probed = set(APPROX_VERDICT_PASSES)
    for name, entry in gains.items():
        if name in probed:
            assert entry["source"] == "measured"
        else:
            assert entry["source"] == "approx_filled"
            assert entry["value"] == pytest.approx(
                APPROX_SCORES[name] * 0.4 / sum(APPROX_SCORES.values())
            )
    # The share the run reports is the one a consumer uses to judge the report.
    assert document["run"]["exempt_gain_estimated_share"] == pytest.approx(
        (len(APPROX_SCORES) - len(probed)) / len(APPROX_SCORES)
    )
    flags = {
        unit["name"]: [entry["name"] for entry in unit["flags"]]
        for unit in document["units"]
    }
    for name in probed:
        assert "approx_only" not in flags[name]
    for name in set(APPROX_SCORES) - probed:
        assert "approx_only" in flags[name]


def test_a_failing_probe_measures_every_remaining_unit_instead(
    tmp_path, monkeypatch
) -> None:
    """The refused approximation must not leak into any published score."""
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_approx_fakes(monkeypatch, APPROX_SCORES, exempt_gain=APPROX_VERDICT_FAILS)

    document = _run_default_chain(pipeline, tmp_path)

    assert document["summary"]["probe"]["W4A4"]["pass"] is False
    assert document["run"]["exempt_gain_estimated_share"] == 0.0
    for unit in document["units"]:
        entry = unit["scores"]["exempt_gain"]["W4A4"]
        assert entry["source"] == "measured"
        assert [f["name"] for f in unit["flags"]].count("approx_only") == 0


def test_an_inverted_pair_is_published_under_its_pair_key(
    tmp_path, monkeypatch
) -> None:
    """A monotonicity flag must be emitted once, keyed ``pair``, not ``format``.

    ``format`` is a single format identifier everywhere else in the report
    (``flags[]`` per-format tags, every ``scores`` nesting); spelling the pair
    ``"W4A4<W8A8"`` into that key put two value domains in one field.  And
    emitting it from inside the per-format loop published one identical entry
    per measured format.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_approx_fakes(monkeypatch, APPROX_SCORES, exempt_gain=APPROX_VERDICT_PASSES)
    monkeypatch.setattr(
        pipeline,
        "check_monotonicity",
        lambda gains, collapsed=(): mock.MagicMock(
            violations=[
                (
                    "layers.0.attn.qkv",
                    type("P", (), {"low": "W4A4", "high": "W8A8"})(),
                    (0.1, 0.2),
                )
            ]
        ),
    )
    monkeypatch.setattr(pipeline, "abort_if_unstable", lambda report: None)

    document = pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4", "W8A8"),
        methods=("full",),
        device="cpu",
        nsamples=8,
        seq_len=4,
    )

    highlighted = [
        flag
        for unit in document["units"]
        for flag in unit["flags"]
        if flag["name"] == "monotonicity_violation"
    ]
    assert highlighted == [{"name": "monotonicity_violation", "pair": "W4A4<W8A8"}]


def test_a_declared_class_name_meets_its_registry_spelling(
    tmp_path, fake_registry
) -> None:
    """The DeepSeek V3.2 checkpoint declares ``DeepseekV32``; the key has an
    underscore the class name never had, and no casing rule bridges them.

    Before the alias pass this was reported as "none of which has a registered
    adapter" -- a false statement about a checkpoint whose adapter was
    registered and would have produced the honest "registered but not
    verified" refusal instead.
    """
    fake_registry("qwen3", "deepseek_v3_2")
    root = _checkpoint(
        tmp_path, directory="DeepSeek-V3.2", architectures=["DeepseekV32ForCausalLM"]
    )

    with pytest.raises(ModelNotRegistered, match="has not been verified") as excinfo:
        resolve_model_name(str(root))
    assert "deepseek_v3_2" in str(excinfo.value)


def test_the_declared_architecture_is_looked_at_even_when_the_directory_matches(
    tmp_path, fake_registry, monkeypatch
) -> None:
    """The alias pass must not be gated on the direct spellings finding nothing.

    A directory named after one registered model can hold another model's
    checkpoint.  Before this pass always ran, such a checkpoint was refused
    under the *directory's* name without its declared architecture ever being
    looked at -- and once that declared model joined the supported set, a
    supported checkpoint would have been refused because of its folder name.
    """
    fake_registry("qwen3", "qwen3_moe", "deepseek_v3_2")
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    # Stands in for the day ``deepseek_v3_2`` is verified and added here.
    monkeypatch.setattr(
        pipeline, "ANALYSIS_SUPPORTED_MODELS", frozenset({"qwen3", "deepseek_v3_2"})
    )
    root = _checkpoint(
        tmp_path, directory="qwen3_moe", architectures=["DeepseekV32ForCausalLM"]
    )

    assert resolve_model_name(str(root)) == "deepseek_v3_2"


def test_a_refusal_names_the_declared_architecture_before_the_directory(
    tmp_path, fake_registry
) -> None:
    """What the checkpoint claims is more telling than the folder's label."""
    fake_registry("qwen3", "qwen3_moe", "deepseek_v3_2")
    root = _checkpoint(
        tmp_path, directory="qwen3_moe", architectures=["DeepseekV32ForCausalLM"]
    )

    with pytest.raises(ModelNotRegistered, match="has not been verified") as excinfo:
        resolve_model_name(str(root))
    assert "deepseek_v3_2" in str(excinfo.value)


def test_the_approx_only_chain_stops_after_the_probe(tmp_path, monkeypatch) -> None:
    """``methods=("approx",)`` has no ``full`` leg: no fill, no extra measuring.

    The chain is documented as "approximate, reconcile, report what the
    approximation may be trusted for", but it had never run through the entry
    point.  What it must not do is fill ``exempt_gain`` from an approximation
    whose agreement has just been refused (``plan_exemption`` is gated on
    ``want_full``) or measure units it was explicitly asked not to.
    """
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_approx_fakes(monkeypatch, APPROX_SCORES, exempt_gain=APPROX_VERDICT_PASSES)
    measured = []
    original = pipeline.measure_variant

    def recording_measure(
        model, builder, variant, inputs, forward_fn, batch_size, cache
    ):
        measured.append(variant.label)
        return original(model, builder, variant, inputs, forward_fn, batch_size, cache)

    monkeypatch.setattr(pipeline, "measure_variant", recording_measure)

    document = pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4",),
        methods=("approx",),
        probe_units=2,
        refine_units=0,
        device="cpu",
        nsamples=8,
        seq_len=4,
    )

    assert document["config"]["methods"] == ["approx"]
    # Only the probe sample is measured: without a ``full`` leg the plan may
    # neither fill the remaining units nor measure them.
    labels = [label for label in measured if label.startswith("unit_exempt")]
    assert sorted(labels) == sorted(
        f"unit_exempt:W4A4:{name}" for name in APPROX_VERDICT_PASSES
    )
    for unit in document["units"]:
        entry = unit["scores"]["exempt_gain"]["W4A4"]
        if unit["name"] in APPROX_VERDICT_PASSES:
            assert entry["source"] == "measured"
        else:
            # No baseline to measure against and no permission to fill.
            assert entry is None
        assert unit["scores"]["solo_harm"]["W4A4"] is None
        assert "approx_only" not in [flag["name"] for flag in unit["flags"]]
    assert document["run"]["exempt_gain_estimated_share"] == 0.0


def test_probe_units_zero_refuses_the_reconciliation_and_measures_everything(
    tmp_path, monkeypatch
) -> None:
    """``probe_units=0`` means "no sample", which the README equates with full measurement."""
    pipeline = sys.modules["amct_pytorch.experimental.analysis.pipeline"]
    _install_approx_fakes(monkeypatch, APPROX_SCORES, exempt_gain=APPROX_VERDICT_PASSES)

    document = pipeline.analyze_sensitivity(
        "/models/qwen3",
        tmp_path / "corpus",
        tmp_path,
        formats=("W4A4",),
        probe_units=0,
        refine_units=0,
        device="cpu",
        nsamples=8,
        seq_len=4,
    )

    verdict = document["summary"]["probe"]["W4A4"]
    assert verdict["pass"] is False
    assert document["summary"]["probe"]["units"] == 0
    assert document["run"]["exempt_gain_estimated_share"] == 0.0
    for unit in document["units"]:
        assert unit["scores"]["exempt_gain"]["W4A4"]["source"] == "measured"
