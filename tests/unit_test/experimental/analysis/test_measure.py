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

"""Measured scores and the discipline that makes them comparable.

The tests pin the module against hand-computable numbers wherever the toy
model allows it and against invariants everywhere else. Three conventions
get their own dedicated cases because they are the ones a silent break
would corrupt the report with:

* per-token differencing before averaging (a batch-mean shortcut agrees on
  noiseless data by construction, which is exactly why it is wrong here);
* the sign orientation (``solo_harm`` positive, ``exempt_gain`` positive as
  a loss *drop*, both from one helper);
* the negative sentinel's two halves (zeroing the noise band, keeping the
  significant negatives) and its exempt-leg batch abort.
"""

import collections
import enum
import functools
import json
import math
import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from amct_pytorch.experimental.analysis import measure as measure_module
from amct_pytorch.experimental.analysis.constants import (
    AMP_RATIO_NULL_SIGMA,
    AMP_RATIO_UNSTABLE_SIGMA,
    NEGATIVE_BATCH_LEN,
    ROUTING_DOMINANT_SIGMA,
    STATE_FILE_NAME,
)
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    MeasurementUnstable,
    OutOfMemory,
    SnapshotRestoreFailed,
)
from amct_pytorch.experimental.analysis.measure import (
    AmpRatio,
    BaselineCache,
    FormatPair,
    Sentinel,
    abort_if_unstable,
    amp_ratio_of,
    apply_negative_sentinel,
    callable_fingerprint,
    check_exempt_negative_batch,
    check_monotonicity,
    clear_state,
    comparable_format_pairs,
    estimate_sigma,
    is_routing_dominant,
    layer_noise_envelope,
    load_state,
    logits_of,
    mean_token_delta,
    measure_variant,
    save_state,
    shifted_logprobs,
    state_fingerprint,
    token_losses,
    variant_losses,
)
from amct_pytorch.experimental.analysis.unit_builder import AnalysisUnit
from amct_pytorch.experimental.analysis.variant import (
    VariantBuilder,
    exempt_variant,
    float_variant,
    full_variant,
    parse_format,
    solo_variant,
)

# --- toy stand-ins ------------------------------------------------------------


class ToyQuantizer(nn.Module):
    """The repository switch polarity: ``is_observe = True`` passes through."""

    def __init__(self, delta: float) -> None:
        super().__init__()
        self.is_observe = False
        self.register_buffer("delta", torch.tensor(float(delta)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_observe:
            return x
        return x + self.delta


class ToyLinear(nn.Module):
    """A quantized projection: ``.linear`` plus ``.weight_quantizer``."""

    def __init__(self, in_features: int, out_features: int, delta: float) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.weight_quantizer = ToyQuantizer(delta)
        self.eval_mode = True
        self.cached_eval_weight = None
        self._cached_transform_key = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight_quantizer(self.linear(x))


class HeadModel(nn.Module):
    """Embedding, one quantized projection, and an unquantized head.

    The head is the only path to the logits, so the quantizer's delta moves
    every logprob and the expected per-token loss differences are computable
    by running the model twice -- which is what the reference numbers below
    do, rather than deriving them analytically.
    """

    def __init__(self, delta: float = 0.25, width: int = 4, vocab: int = 7) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(vocab, width)
        self.proj = ToyLinear(width, width, delta)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(input_ids) + self.proj(self.embed(input_ids))
        return self.head(hidden)


def one_unit(model: nn.Module) -> AnalysisUnit:
    """The single unit covering ``model.proj``."""
    return AnalysisUnit(kind="qkv", name="proj", layer_idx=0, members=[model.proj])


def ids_of(rows: int = 2, cols: int = 5, vocab: int = 7) -> torch.Tensor:
    """A deterministic int64 token batch."""
    base = torch.arange(rows * cols, dtype=torch.int64) % vocab
    return base.reshape(rows, cols)


W4A4 = parse_format("W4A4")
W8A8 = parse_format("W8A8")


# --- per-token logprobs ---------------------------------------------------------


def test_shifted_logprobs_score_the_next_token_at_every_position() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 6)
    input_ids = torch.randint(0, 6, (2, 4))
    picked = shifted_logprobs(logits, input_ids)
    assert picked.shape == (2, 3)
    row_probs = torch.log_softmax(logits[0, :-1], dim=-1)
    for position in range(3):
        expected = row_probs[position, input_ids[0, position + 1]]
        assert picked[0, position] == pytest.approx(float(expected))


def test_shifted_logprobs_never_touch_the_first_token_of_a_sample() -> None:
    logits = torch.zeros(1, 3, 5)
    input_ids = torch.tensor([[1, 2, 3]])
    # Everything the helper scores is decided by logits[:, :-1] against
    # input_ids[:, 1:]; corrupting position 0's logits must change nothing.
    perturbed = logits.clone()
    perturbed[0, 0] = 99.0
    assert torch.equal(
        shifted_logprobs(logits, input_ids),
        shifted_logprobs(perturbed, input_ids),
    )


def test_shifted_logprobs_gather_is_cast_to_float32_only_at_the_end() -> None:
    logits = torch.randn(1, 2, 4, dtype=torch.float16)
    input_ids = torch.tensor([[1, 2]])
    picked = shifted_logprobs(logits, input_ids)
    assert picked.dtype == torch.float32


@pytest.mark.parametrize(
    "logits, input_ids, message",
    [
        (
            "not a tensor",
            torch.zeros(1, 2, 3, dtype=torch.long),
            "logits must be a tensor",
        ),
        (
            torch.zeros(2),
            torch.zeros(1, 2, dtype=torch.long),
            r"must be \[batch, seq, vocab\]",
        ),
        (torch.zeros(1, 2, 3), "not a tensor", "input_ids must be a tensor"),
        (
            torch.zeros(1, 2, 3),
            torch.zeros(2, dtype=torch.long),
            r"must be \[batch, seq\]",
        ),
        (
            torch.zeros(1, 2, 3),
            torch.zeros(1, 2, dtype=torch.float32),
            "must hold long indices",
        ),
        (
            torch.zeros(2, 3, 4),
            torch.zeros(1, 3, dtype=torch.long),
            "disagree on batch or sequence length",
        ),
        (
            torch.zeros(1, 1, 4),
            torch.zeros(1, 1, dtype=torch.long),
            "shorter than two positions",
        ),
        (
            torch.zeros(1, 3, 4),
            torch.tensor([[0, 1, 4]]),
            "falls outside the vocabulary",
        ),
    ],
)
def test_shifted_logprobs_refuses_every_malformed_pair(
    logits, input_ids, message
) -> None:
    with pytest.raises(AnalysisError, match=message):
        shifted_logprobs(logits, input_ids)


# --- the vocabulary guard reads the device once per token tensor --------------------


@pytest.fixture()
def readbacks(monkeypatch):
    """Count the *device* readbacks a test triggers, with caching intact.

    The wrapper counts only the calls that reach ``int(labels.max())``, not
    every call to the guard: the point of the fix is that the guard is
    called often and reads the device once.
    """
    original = measure_module._check_labels_fit
    state = {"calls": 0}

    def counting(labels, vocab):
        key = (labels.data_ptr(), labels.numel(), vocab)
        if key not in measure_module._CHECKED_LABELS:
            state["calls"] += 1
        return original(labels, vocab)

    # The cache is module-global and keyed by storage: a previous test may
    # have left an entry whose pointer this test's tensor reuses.
    measure_module._CHECKED_LABELS.clear()
    monkeypatch.setattr(measure_module, "_check_labels_fit", counting)
    return lambda: state["calls"]


def test_the_vocabulary_guard_reads_a_token_tensor_only_once(readbacks) -> None:
    # The readback is a device synchronisation, and on Ascend that
    # synchronisation (LocalScalarDenseNpu) has hung this analysis with
    # "vector core timeout" on four separate runs.  A measurement run calls
    # shifted_logprobs once per shard per variant, on the *same* ids: the
    # guard must not issue the identical readback every time.
    logits = torch.zeros(1, 4, 8)
    ids = torch.tensor([[0, 1, 2, 3]])
    shifted_logprobs(logits, ids)
    for _ in range(5):
        shifted_logprobs(logits, ids)
    assert readbacks() == 1


def test_a_different_token_tensor_is_checked_on_its_own(readbacks) -> None:
    logits = torch.zeros(1, 4, 8)
    shifted_logprobs(logits, torch.tensor([[0, 1, 2, 3]]))
    # Same width, different storage: still checked.
    shifted_logprobs(logits, torch.tensor([[4, 5, 6, 7]]))
    assert readbacks() == 2


def test_an_out_of_vocabulary_label_is_never_cached_as_checked() -> None:
    logits = torch.zeros(1, 4, 8)
    bad = torch.tensor([[0, 1, 9, 3]])
    for _ in range(2):
        with pytest.raises(AnalysisError, match="falls outside the vocabulary"):
            shifted_logprobs(logits, bad)


def test_a_short_sequence_is_refused_before_any_readback(readbacks) -> None:
    with pytest.raises(AnalysisError, match="shorter than two positions"):
        shifted_logprobs(torch.zeros(1, 1, 8), torch.tensor([[0]]))
    assert readbacks() == 0


# --- logits_of and token_losses -------------------------------------------------


def test_logits_of_returns_a_bare_tensor_unchanged() -> None:
    model = HeadModel()
    ids = ids_of()
    assert torch.equal(logits_of(model, ids), model(ids))


def test_logits_of_reads_the_logits_field_of_a_namespace() -> None:
    class Output:
        logits = torch.arange(8.0).reshape(1, 2, 4)

    class Wrapped(nn.Module):
        def forward(self, ids):  # noqa: ARG002
            return Output()

    assert torch.equal(logits_of(Wrapped(), ids_of()), Output.logits)


def test_logits_of_refuses_a_forward_without_logits() -> None:
    class Empty(nn.Module):
        def forward(self, ids):  # noqa: ARG002
            return None

    with pytest.raises(AnalysisError, match="neither logits nor an object"):
        logits_of(Empty(), ids_of())


@pytest.mark.parametrize(
    "forward_fn, message",
    [
        (5, "forward_fn must be callable"),
    ],
)
def test_logits_of_validates_the_forward_hook(forward_fn, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        logits_of(HeadModel(), ids_of(), forward_fn)


def test_logits_of_refuses_a_non_module() -> None:
    with pytest.raises(AnalysisError, match="must be an nn.Module"):
        logits_of("model", ids_of())


def test_token_losses_are_the_negated_per_token_logprobs() -> None:
    model = HeadModel()
    ids = ids_of()
    losses = token_losses(model, ids)
    reference = -shifted_logprobs(model(ids), ids)
    assert torch.equal(losses, reference)


def test_token_losses_never_requires_grad() -> None:
    losses = token_losses(HeadModel(), ids_of())
    assert not losses.requires_grad


def test_token_losses_refuses_a_ragged_input() -> None:
    with pytest.raises(AnalysisError, match="must be \\[batch, seq\\]"):
        token_losses(HeadModel(), torch.zeros(3))


# --- variant_losses: the measurement driver -------------------------------------


def test_variant_losses_returns_one_row_per_sample_and_seq_minus_one() -> None:
    losses = variant_losses(HeadModel(), ids_of(rows=4, cols=5), batch_size=2)
    assert losses.shape == (4, 4)


def test_variant_losses_splits_and_rejoins_the_whole_set() -> None:
    ids = ids_of(rows=4, cols=5)
    sharded = variant_losses(HeadModel(), ids, batch_size=2)
    whole = variant_losses(HeadModel(), ids, batch_size=8)
    assert torch.equal(sharded, whole)


def test_variant_losses_keeps_a_short_tail_shard() -> None:
    """wikitext2 gives 73 blocks; 73 % 4 = 1, so the last shard is one row."""
    losses = variant_losses(HeadModel(), ids_of(rows=5, cols=5), batch_size=4)
    assert losses.shape == (5, 4)


def test_variant_losses_short_tail_shard_matches_the_whole_set_run() -> None:
    ids = ids_of(rows=5, cols=5)
    sharded = variant_losses(HeadModel(), ids, batch_size=4)
    whole = variant_losses(HeadModel(), ids, batch_size=8)
    assert torch.equal(sharded, whole)


def test_variant_losses_keeps_every_row_of_a_ragged_set_in_order() -> None:
    """The concatenation must tile the set exactly: no dropped tail, no average."""
    model = HeadModel()
    ids = ids_of(rows=5, cols=5)
    assert torch.equal(
        variant_losses(model, ids, batch_size=2), token_losses(model, ids)
    )


def test_variant_losses_reads_the_switches_it_is_given() -> None:
    """The driver measures the switches as they stand; two states differ."""
    model = HeadModel(delta=0.25)
    ids = ids_of()
    from amct_pytorch.experimental.analysis.variant import (
        quantizers,
        set_quantizer_enabled,
    )

    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, False)
    quantized = variant_losses(model, ids)
    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, True)
    clean = variant_losses(model, ids)
    assert not torch.equal(quantized, clean)


def test_variant_losses_reports_oom_by_shard() -> None:
    class Oom(nn.Module):
        def forward(self, ids):  # noqa: ARG002
            raise RuntimeError("NPU out of memory.")

    with pytest.raises(OutOfMemory, match="shard 0"):
        variant_losses(Oom(), ids_of(rows=2), batch_size=1)


def test_variant_losses_passes_unrelated_errors_through() -> None:
    class Broken(nn.Module):
        def forward(self, ids):  # noqa: ARG002
            raise ValueError("unrelated")

    with pytest.raises(ValueError, match="unrelated"):
        variant_losses(Broken(), ids_of(rows=2), batch_size=1)


def test_variant_losses_refuses_an_empty_set() -> None:
    with pytest.raises(AnalysisError, match="no shard"):
        variant_losses(HeadModel(), torch.zeros(0, 5, dtype=torch.long))


def test_variant_losses_refuses_non_token_shards() -> None:
    with pytest.raises(AnalysisError, match="not a 2-D long token tensor"):
        variant_losses(HeadModel(), [1, 2, 3])


# --- the baseline cache ----------------------------------------------------------


def test_a_cache_hit_skips_the_measurement_and_the_apply() -> None:
    model = HeadModel()
    builder = VariantBuilder(model, [one_unit(model)])
    cache = BaselineCache()
    inputs = ids_of()

    first = measure_variant(model, builder, float_variant(W4A4), inputs, cache=cache)
    calls = []

    class Recording(VariantBuilder):
        def apply(self, variant):  # noqa: ARG002
            calls.append(variant.label)
            return super().apply(variant)

    second = measure_variant(
        model,
        Recording(model, [one_unit(model)]),
        float_variant(W4A4),
        inputs,
        cache=cache,
    )
    assert calls == []
    assert torch.equal(first, second)
    assert cache.labels == (float_variant(W4A4).label,)


def test_a_cache_miss_measures_and_then_serves_the_hit() -> None:
    model = HeadModel()
    builder = VariantBuilder(model, [one_unit(model)])
    cache = BaselineCache()
    inputs = ids_of()

    assert not cache.contains(full_variant(W4A4).label)
    measured = measure_variant(model, builder, full_variant(W4A4), inputs, cache=cache)
    assert cache.contains(full_variant(W4A4).label)
    assert torch.equal(cache.recall(full_variant(W4A4).label), measured)


def test_measure_variant_leaves_the_model_inside_the_variant() -> None:
    model = HeadModel()
    builder = VariantBuilder(model, [one_unit(model)])
    measure_variant(model, builder, solo_variant(W4A4, "proj"), ids_of())
    state = builder.expected_state(solo_variant(W4A4, "proj"))
    live = {
        path: builder.inventory.by_unit
        and builder.expected_state(solo_variant(W4A4, "proj"))[path]
        for path in state
    }
    # The written state must equal the expected table of the applied variant.
    applied = builder.apply(solo_variant(W4A4, "proj"))
    assert live == applied


def test_the_cache_refuses_a_baseline_over_different_tokens() -> None:
    cache = BaselineCache()
    cache.remember("a", torch.zeros(2, 3))
    with pytest.raises(AnalysisError, match="cannot be differenced token by token"):
        cache.remember("b", torch.zeros(2, 4))


@pytest.mark.parametrize(
    "label, losses, message",
    [
        ("", torch.zeros(1, 1), "non-empty string"),
        ("a", "not a tensor", "must be a tensor"),
        ("a", torch.zeros(3), "must be \\[samples, tokens\\]"),
        ("a", torch.zeros(2, 2, dtype=torch.long), "floating-point losses"),
        ("a", torch.zeros(0, 3), "covers no token"),
    ],
)
def test_remember_validates_label_and_losses(label, losses, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        BaselineCache().remember(label, losses)


def test_recall_names_what_is_cached_on_a_miss() -> None:
    cache = BaselineCache()
    cache.remember("known", torch.zeros(1, 1))
    with pytest.raises(AnalysisError, match="cached: known"):
        cache.recall("unknown")


# --- score deltas: the sign convention -------------------------------------------


def test_mean_token_delta_is_positive_when_quantization_hurts() -> None:
    unquantized = torch.zeros(2, 3)
    quantized = torch.full((2, 3), 0.5)
    assert mean_token_delta(unquantized, quantized) == pytest.approx(0.5)


def test_mean_token_delta_is_the_mean_of_the_per_token_differences() -> None:
    unquantized = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    quantized = torch.tensor([[0.5, 1.5], [2.5, 3.5]])
    assert mean_token_delta(unquantized, quantized) == pytest.approx(0.5)
    # An asymmetric spread keeps the two states apart in every summary
    # statistic, so the assertion cannot pass by symmetry. The helper
    # answers on the *per-token* tensors, never on a pair of scalar losses:
    # the per-token delta is what the noise floor and every later slice are
    # estimated from.
    spread = torch.tensor([[0.0, 0.0], [4.0, 4.0]])
    spread_q = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    per_token = (spread_q - spread).reshape(-1)
    assert mean_token_delta(spread, spread_q) == pytest.approx(float(per_token.mean()))


def test_mean_token_delta_rejects_mismatched_states() -> None:
    with pytest.raises(AnalysisError, match="different tokens"):
        mean_token_delta(torch.zeros(2, 2), torch.zeros(2, 3))


def test_mean_token_delta_rejects_empty_states() -> None:
    with pytest.raises(AnalysisError, match="cover no token"):
        mean_token_delta(torch.zeros(0, 2), torch.zeros(0, 2))


def test_mean_token_delta_rejects_non_tensors() -> None:
    with pytest.raises(AnalysisError, match="both states must be tensors"):
        mean_token_delta(0.0, torch.zeros(1, 1))


def test_solo_harm_of_the_toy_model_matches_the_direct_difference() -> None:
    model = HeadModel(delta=0.25)
    builder = VariantBuilder(model, [one_unit(model)])
    inputs = ids_of()

    float_losses = measure_variant(model, builder, float_variant(W4A4), inputs)
    solo_losses = measure_variant(model, builder, solo_variant(W4A4, "proj"), inputs)
    measured = mean_token_delta(float_losses, solo_losses)

    from amct_pytorch.experimental.analysis.variant import (
        quantizers,
        set_quantizer_enabled,
    )

    # Polarity of the toy switch: enabled (True) quantizes -- the quantizer
    # adds its delta; disabled (False) passes the input through.
    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, False)
    reference_clean = token_losses(model, inputs)
    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, True)
    reference_quant = token_losses(model, inputs)
    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, False)
    assert measured == pytest.approx(mean_token_delta(reference_clean, reference_quant))


def test_exempt_gain_of_the_toy_model_matches_the_direct_difference() -> None:
    model = HeadModel(delta=0.25)
    builder = VariantBuilder(model, [one_unit(model)])
    inputs = ids_of()

    full_losses = measure_variant(model, builder, full_variant(W4A4), inputs)
    exempt_losses = measure_variant(
        model, builder, exempt_variant(W4A4, "proj"), inputs
    )
    # exempt_gain: the exempt state is the one where the unit is put back,
    # so it is the "unquantized" side of the delta; positive means the full
    # quantization was worse, i.e. putting the unit back gained.
    measured = mean_token_delta(exempt_losses, full_losses)

    from amct_pytorch.experimental.analysis.variant import (
        quantizers,
        set_quantizer_enabled,
    )

    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, True)
    reference_full = token_losses(model, inputs)
    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, False)
    reference_exempt = token_losses(model, inputs)
    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, True)
    assert measured == pytest.approx(mean_token_delta(reference_exempt, reference_full))


# --- the negative-value sentinel ---------------------------------------------------


def test_noise_band_negatives_are_zeroed() -> None:
    assert apply_negative_sentinel(-0.001, 0.01) == Sentinel(value=0.0, negative=False)


def test_significant_negatives_are_kept_and_flagged() -> None:
    assert apply_negative_sentinel(-0.5, 0.1) == Sentinel(value=-0.5, negative=True)


def test_zero_and_positive_scores_pass_through() -> None:
    assert apply_negative_sentinel(0.0, 0.1) == Sentinel(value=0.0, negative=False)
    assert apply_negative_sentinel(3.0, 0.1) == Sentinel(value=3.0, negative=False)


def test_the_sentinel_boundary_is_strict_at_minus_sigma() -> None:
    # value == -sigma is *outside* the flagged condition (< -sigma).
    assert apply_negative_sentinel(-0.1, 0.1) == Sentinel(value=-0.1, negative=False)
    # and *inside* the zero band's strict inequality too, so it passes through.
    assert apply_negative_sentinel(-0.1, 0.1).value == -0.1


def test_a_zero_sigma_zeroes_every_negative_and_keeps_nothing() -> None:
    assert apply_negative_sentinel(-1.0, 0.0) == Sentinel(value=-1.0, negative=True)


@pytest.mark.parametrize(
    "value, sigma, message",
    [
        (True, 0.1, "value must be a number"),
        ("x", 0.1, "value must be a number"),
        (math.inf, 0.1, "value must be finite"),
        (0.1, -0.1, "must not be negative"),
        (0.1, "s", "sigma must be a number"),
    ],
)
def test_the_sentinel_validates_its_inputs(value, sigma, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        apply_negative_sentinel(value, sigma)


# --- the exempt negative batch abort ---------------------------------------------


def _triples(items):
    return tuple((name, gain, sigma) for name, gain, sigma in items)


def test_a_long_enough_run_of_negatives_aborts() -> None:
    run = [("u1", -1.0, 0.1)] * NEGATIVE_BATCH_LEN
    with pytest.raises(SnapshotRestoreFailed, match="in a row"):
        check_exempt_negative_batch(_triples(run))


def test_a_short_run_of_negatives_does_not_abort() -> None:
    # Two negatives in a row is below the run length, and 2 of 12 is below
    # the share threshold, so neither condition fires.
    items = (
        [("u1", 1.0, 0.1)]
        + [("u2", -1.0, 0.1), ("u3", -1.0, 0.1)]
        + [(f"u{i}", 1.0, 0.1) for i in range(4, 13)]
    )
    check_exempt_negative_batch(_triples(items))


def test_the_share_condition_aborts_even_without_a_run() -> None:
    # Every other unit is negative, so no run reaches the run length while
    # the share is half the format.
    items = [(f"u{i}", -1.0 if i % 2 == 0 else 1.0, 0.1) for i in range(10)]
    with pytest.raises(SnapshotRestoreFailed, match="inverted rather than noisy"):
        check_exempt_negative_batch(_triples(items))


def test_each_unit_is_judged_against_its_own_layer_sigma() -> None:
    items = [("u1", -0.5, 1.0), ("u2", -0.5, 1.0), ("u3", -0.5, 1.0), ("u4", -0.5, 1.0)]
    # -0.5 is noise against sigma=1.0, so none of these is below -sigma.
    check_exempt_negative_batch(_triples(items))


def test_an_empty_measurement_is_not_a_batch() -> None:
    check_exempt_negative_batch(())


@pytest.mark.parametrize(
    "items, message",
    [
        ("u1", "not a string"),
        (5, "must be iterable"),
        ([("u1", -1.0)], "must be a .name, gain, sigma. triple"),
        ([(5, -1.0, 0.1)], "non-empty string"),
        ([("u1", "x", 0.1)], "must be a number"),
        ([("u1", -1.0, -0.1)], "must not be negative"),
    ],
)
def test_the_batch_check_validates_its_inputs(items, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        check_exempt_negative_batch(items)


# --- the coupling ratio ------------------------------------------------------------


def test_a_solo_harm_below_half_sigma_publishes_null() -> None:
    sigma = 0.1
    assert amp_ratio_of(0.3, AMP_RATIO_NULL_SIGMA * sigma / 2, sigma) == AmpRatio(
        value=None, unstable=False
    )


def test_zero_solo_harm_publishes_null_even_at_zero_sigma() -> None:
    assert amp_ratio_of(1.0, 0.0, 0.0) == AmpRatio(value=None, unstable=False)


def test_the_grey_band_publishes_the_ratio_marked_unstable() -> None:
    sigma = 0.1
    solo = 1.0 * sigma  # inside [0.5, 2) sigma
    result = amp_ratio_of(0.2, solo, sigma)
    assert result == AmpRatio(value=0.2 / solo, unstable=True)
    assert result.value == pytest.approx(0.2 / solo)


def test_a_stable_solo_harm_publishes_an_unmarked_ratio() -> None:
    sigma = 0.1
    solo = AMP_RATIO_UNSTABLE_SIGMA * sigma
    assert amp_ratio_of(0.4, solo, sigma) == AmpRatio(value=0.4 / solo, unstable=False)


def test_the_band_edges_follow_the_flag_wording() -> None:
    sigma = 0.1
    low_edge = AMP_RATIO_NULL_SIGMA * sigma
    high_edge = AMP_RATIO_UNSTABLE_SIGMA * sigma
    # [0.5 sigma, 2 sigma): published and unstable; 2 sigma itself is stable.
    assert amp_ratio_of(1.0, low_edge, sigma).unstable is True
    assert amp_ratio_of(1.0, high_edge, sigma).unstable is False


def test_a_negative_solo_harm_lands_in_the_null_band() -> None:
    assert amp_ratio_of(0.3, -0.4, 0.1) == AmpRatio(value=None, unstable=False)


@pytest.mark.parametrize(
    "gain, solo, sigma, message",
    [
        (True, 0.1, 0.1, "must be a number"),
        (0.1, "x", 0.1, "must be a number"),
        (0.1, 0.1, "x", "must be a number"),
        (math.nan, 0.1, 0.1, "must be finite"),
        (0.1, 0.1, -1.0, "must not be negative"),
    ],
)
def test_the_ratio_validates_its_inputs(gain, solo, sigma, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        amp_ratio_of(gain, solo, sigma)


# --- the noise floor -----------------------------------------------------------------


def test_estimate_sigma_is_the_sample_deviation() -> None:
    values = [1.0, 2.0, 3.0]
    assert estimate_sigma(values) == pytest.approx(1.0)


def test_estimate_sigma_needs_two_repeats() -> None:
    with pytest.raises(AnalysisError, match="at least two"):
        estimate_sigma([1.0])


@pytest.mark.parametrize(
    "values, message",
    [
        ("x", "not a string"),
        (5, "must be iterable"),
        ([1.0, "x"], "must be a number"),
        ([1.0, math.inf], "must be finite"),
    ],
)
def test_estimate_sigma_validates_its_inputs(values, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        estimate_sigma(values)


def test_the_layer_envelope_is_the_maximum() -> None:
    assert layer_noise_envelope([0.1, 0.4, 0.2]) == pytest.approx(0.4)


def test_the_layer_envelope_refuses_an_empty_layer() -> None:
    with pytest.raises(AnalysisError, match="at least one"):
        layer_noise_envelope([])


@pytest.mark.parametrize(
    "values, message",
    [
        ("x", "not a string"),
        ([0.1, "x"], "must be a number"),
        ([0.1, -0.1], "must not be negative"),
    ],
)
def test_the_envelope_validates_its_inputs(values, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        layer_noise_envelope(values)


def test_routing_dominance_is_strict_below_two_sigmas() -> None:
    sigma = 0.005
    assert is_routing_dominant(0.009, sigma) is True
    assert is_routing_dominant(ROUTING_DOMINANT_SIGMA * sigma, sigma) is False


def test_routing_dominance_needs_finite_inputs() -> None:
    with pytest.raises(AnalysisError, match="must be a number"):
        is_routing_dominant("x", 0.1)
    with pytest.raises(AnalysisError, match="must not be negative"):
        is_routing_dominant(0.1, -1.0)


# --- resume state -----------------------------------------------------------------------


MANIFEST = {"eval": "sha256:b"}


HOOKS = {"forward_fn": "sha256:forward", "loss_fn": "none"}


def fingerprint(**overrides) -> str:
    inputs = {
        "data_manifest": MANIFEST,
        "seed": 0,
        "formats": ("W4A4",),
        "methods": ("approx", "full"),
        "tool_version": "amct-pytorch 1.1.0",
        "model_fingerprint": "sha256:model",
        "nsamples": 128,
        "seq_len": 4096,
        "cali_bsz": 4,
        "device": "npu:0",
        "hooks": HOOKS,
    }
    inputs.update(overrides)
    return state_fingerprint(**inputs)


def test_the_fingerprint_is_stable_for_identical_inputs() -> None:
    assert fingerprint() == fingerprint()


def test_the_fingerprint_ignores_the_order_of_formats_and_methods() -> None:
    assert fingerprint(formats=("W8A8", "W4A4")) == fingerprint(
        formats=("W4A4", "W8A8")
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": 1},
        {"data_manifest": {"eval": "sha256:other"}},
        {"formats": ("W8A8",)},
        {"methods": ("full",)},
        {"tool_version": "amct-pytorch 1.2.0"},
        {"model_fingerprint": "sha256:other-model"},
        # The measurement shape decides which token blocks every cached score
        # was measured over, so a resumed run must not carry one set's numbers
        # into another set's baselines.
        {"nsamples": 32},
        {"seq_len": 2048},
        {"cali_bsz": 8},
        # A different device runs the same graph through a different backend,
        # so its scores are not the numbers this state was measured from.
        {"device": "cpu"},
        # The hooks decide how each forward runs; a resume that swapped one
        # would mix two measurement contracts in one report.
        {"hooks": {"forward_fn": "sha256:other", "loss_fn": "none"}},
        {"hooks": {"forward_fn": "sha256:forward", "loss_fn": "sha256:loss"}},
    ],
)
def test_the_fingerprint_moves_with_every_input_it_covers(overrides) -> None:
    assert fingerprint(**overrides) != fingerprint()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"data_manifest": {1: "sha256:x"}},
            "data_manifest keys must be non-empty strings",
        ),
        (
            {"data_manifest": {"eval": 1}},
            r"data_manifest\['eval'\] must be a non-empty string",
        ),
        (
            {"data_manifest": {"eval": ""}},
            r"data_manifest\['eval'\] must be a non-empty string",
        ),
        ({"data_manifest": {}}, "must not be empty"),
        ({"data_manifest": "x"}, "must be a mapping"),
        ({"seed": "0"}, "seed must be an int"),
        ({"seed": True}, "seed must be an int"),
        ({"formats": "W4A4"}, "not a string"),
        ({"formats": ()}, "must not be empty"),
        ({"formats": (1,)}, "format names must be non-empty strings"),
        ({"formats": ("",)}, "format names must be non-empty strings"),
        ({"methods": "full"}, "not a string"),
        ({"methods": ()}, "must not be empty"),
        ({"methods": ("",)}, "method names must be non-empty strings"),
        ({"tool_version": ""}, "non-empty string"),
        ({"model_fingerprint": ""}, "non-empty string"),
        ({"nsamples": 0}, "nsamples must be a positive int"),
        ({"nsamples": True}, "nsamples must be a positive int"),
        ({"seq_len": 0}, "seq_len must be a positive int"),
        ({"cali_bsz": -1}, "cali_bsz must be a positive int"),
        ({"device": ""}, "device must be a non-empty string"),
        ({"device": 5}, "device must be a non-empty string"),
        ({"hooks": "x"}, "hooks must be a mapping"),
        ({"hooks": {}}, "hooks must not be empty"),
        ({"hooks": {"": "sha256:x"}}, "hook names must be non-empty strings"),
        ({"hooks": {"forward_fn": ""}}, "must be a non-empty string"),
    ],
)
def test_the_fingerprint_validates_its_inputs(kwargs, message) -> None:
    # ``kwargs`` is merged, not splatted: a case below keys it with a non-
    # string on purpose, and ``fingerprint(**kwargs)`` would refuse that in
    # the *call* before the validation under test ever runs.
    inputs = {
        "data_manifest": MANIFEST,
        "seed": 0,
        "formats": ("W4A4",),
        "methods": ("approx", "full"),
        "tool_version": "amct-pytorch 1.1.0",
        "model_fingerprint": "sha256:model",
        "nsamples": 128,
        "seq_len": 4096,
        "cali_bsz": 4,
        "device": "npu:0",
        "hooks": HOOKS,
    }
    inputs.update(kwargs)
    with pytest.raises(AnalysisError, match=message):
        state_fingerprint(**inputs)


# --- the hook digests the fingerprint is built from ------------------------------


def test_a_missing_hook_has_a_fixed_digest() -> None:
    assert callable_fingerprint(None) == "none"


def test_one_hook_digests_to_the_same_value_every_call() -> None:
    def hook(model, ids):
        return model(ids)

    assert callable_fingerprint(hook) == callable_fingerprint(hook)


def test_a_renamed_hook_digests_differently() -> None:
    # The qualified name is part of the digest: two hooks that happen to share
    # a body are still two different measurement contracts.
    def hook_a(model, ids):
        return model(ids)

    def hook_b(model, ids):
        return model(ids)

    assert callable_fingerprint(hook_a) != callable_fingerprint(hook_b)


def test_a_hook_whose_closure_differs_digests_differently() -> None:
    # ``lambda m, ids: m(ids, mask)`` and ``lambda m, ids: m(ids, other_mask)``
    # share a source; only the captured mask tells them apart.
    def make_hook(mask):
        def hook(model, ids):
            return model(ids, mask)

        return hook

    assert callable_fingerprint(make_hook(1)) != callable_fingerprint(make_hook(2))


def test_two_hooks_with_different_bodies_digest_differently() -> None:
    # The source is part of the digest, so a hook that was edited between two
    # runs cannot resume the numbers its previous body measured.
    def with_mask(model, ids):
        return model(ids, None)

    def without_mask(model, ids):
        return model(ids)

    assert callable_fingerprint(with_mask) != callable_fingerprint(without_mask)


def test_a_partial_digests_its_bound_arguments() -> None:
    def hook(model, ids, mask=None):
        return model(ids, mask)

    assert callable_fingerprint(
        functools.partial(hook, mask=1)
    ) != callable_fingerprint(functools.partial(hook, mask=2))
    assert callable_fingerprint(
        functools.partial(hook, mask=1)
    ) == callable_fingerprint(functools.partial(hook, mask=1))


def test_a_callable_object_digests_through_its_class() -> None:
    class Hook:
        def __call__(self, model, ids):
            return model(ids)

    class Other:
        def __call__(self, model, ids):
            return model(ids)

    assert callable_fingerprint(Hook()) != callable_fingerprint(Other())


def test_a_captured_object_does_not_make_the_digest_process_specific() -> None:
    """``repr`` of a plain object embeds ``id()``; the digest must not.

    A hook that captures a config object used to digest differently in every
    process, so the resume fingerprint never matched and every run re-measured
    from scratch.  The captured object now contributes its type only.
    """

    class Config:
        pass

    def make_hook():
        config = Config()

        def hook(model, ids):
            return model(ids, config)

        return hook

    assert callable_fingerprint(make_hook()) == callable_fingerprint(make_hook())


def test_the_digest_repeats_across_processes() -> None:
    """The resume check compares a digest written by an earlier process.

    ``repr`` of a captured object embeds its address, so a digest built from
    it changed in every process and a resumed run could never match its own
    state file.  A fresh interpreter is the only way to test that: the same
    hook is built twice in-process above, which would pass even if the digest
    carried an address that happened to repeat within one process.

    The child imports the worktree under test, not whatever copy is installed
    on the machine: both ``cwd`` and ``PYTHONPATH`` point at the repository
    root, or the only cross-process check in this suite would silently digest
    the installed package -- and fail outright where nothing is installed.
    """
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        from amct_pytorch.experimental.analysis.measure import callable_fingerprint


        class Config:
            pass


        def make_hook():
            config = Config()

            def hook(model, ids):
                return model(ids, config)

            return hook


        print(callable_fingerprint(make_hook()))
        """
    )
    # The child must import *this worktree*, not an installed copy that
    # happens to sit in site-packages: without both pins the test passes in
    # the repository root and silently digests the installed package from
    # anywhere else -- or fails outright when nothing is installed.  The
    # repository's other subprocess tests pin ``cwd`` the same way.
    repo_root = Path(__file__).resolve().parents[4]
    env = {
        **os.environ,
        "AMCT_EXPERIMENTAL": "TRUE",
        "PYTHONPATH": os.pathsep.join(
            [str(repo_root), os.environ.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep),
    }
    runs = [
        subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_root,
            env=env,
        ).stdout.strip()
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert runs[0].startswith("sha256:")


def test_a_callable_object_without_source_still_digests_its_bytecode() -> None:
    """``exec``-built classes have no source file; their code must still count.

    The plain-function branch falls back to the marshalled code object, and
    the callable-object branch used to stop at the class name -- so two
    classes compiled from different strings digested alike.
    """

    def compile_class(source: str, filename: str) -> dict:
        """Compile a class with no source file, the way a plugin would."""
        namespace: dict = {}
        # The point of the test is a class ``inspect`` cannot find source for.
        exec(compile(source, filename, "exec"), namespace)  # noqa: S102
        return namespace

    first = compile_class(
        "class Hook:\n    def __call__(self, m, i):\n        return m(i)\n", "<a>"
    )
    second = compile_class(
        "class Hook:\n    def __call__(self, m, i):\n        return m(i, 1)\n", "<b>"
    )
    assert (
        first["Hook"].__call__.__code__.co_code
        != second["Hook"].__call__.__code__.co_code
    )
    assert callable_fingerprint(first["Hook"]()) != callable_fingerprint(
        second["Hook"]()
    )


def test_a_partial_of_a_callable_object_reaches_that_objects_code() -> None:
    """A wrapper is not flattened by ``functools.partial``; unwrap in a loop."""

    class Plain:
        def __call__(self, model, ids):
            return model(ids)

    class Extra:
        def __call__(self, model, ids):
            return model(ids, 1)

    assert callable_fingerprint(functools.partial(Plain())) != callable_fingerprint(
        functools.partial(Extra())
    )


def test_a_cyclic_capture_does_not_crash_the_fingerprint() -> None:
    """A back-reference in a captured config is realistic; it must not raise.

    The fingerprint is taken unconditionally before any model is loaded, so a
    ``RecursionError`` here would abort the run with an error that names
    nothing useful.
    """
    cycle: list = []
    cycle.append(cycle)

    def hook(model, ids):
        return model(ids, cycle)

    assert callable_fingerprint(hook).startswith("sha256:")


def test_a_capture_whose_repr_raises_falls_back_to_its_type() -> None:
    class Hostile(int):
        def __repr__(self):
            raise RuntimeError("boom")

    def hook(model, ids):
        return model(ids, Hostile(3))

    assert callable_fingerprint(hook).startswith("sha256:")


def test_two_enum_members_digest_differently() -> None:
    """A dtype enum is exactly the kind of value a hook captures.

    Enum members subclass their primitive (``IntEnum`` -> ``int``, a
    ``str``-mix-in enum -> ``str``), so an exact-type check on the primitive alone
    dropped them to a type name and ``DType.FP16`` / ``DType.INT8`` digested
    alike -- a resume that changed only the captured member kept the other
    convention's scores.  The member branch names the enum and the member and
    never calls ``repr``.
    """

    class DType(enum.IntEnum):
        FP16 = 1
        INT8 = 2

    # ``enum.StrEnum`` is Python 3.11+, and CI runs 3.10; a ``str``-mix-in
    # enum is the 3.10 spelling of the same thing (a member that is a
    # ``str`` subclass).
    class Flag(str, enum.Enum):
        A = "a"
        B = "b"

    def hook_for(value):
        def hook(model, ids):
            return model(ids, value)

        return hook

    assert callable_fingerprint(hook_for(DType.FP16)) != callable_fingerprint(
        hook_for(DType.INT8)
    )
    assert callable_fingerprint(hook_for(Flag.A)) != callable_fingerprint(
        hook_for(Flag.B)
    )
    assert callable_fingerprint(hook_for(DType.FP16)) == callable_fingerprint(
        hook_for(DType.FP16)
    )


def test_a_namedtuple_still_digests_its_contents() -> None:
    """Containers are matched by ``isinstance``; only primitives are exact.

    A ``namedtuple`` is a tuple subclass and needs no special case once the
    container branch stays permissive -- it never calls the container's own
    ``repr``, so the subclass cannot make it raise.
    """
    Point = collections.namedtuple("Point", "x y")

    def hook_for(value):
        def hook(model, ids):
            return model(ids, value)

        return hook

    assert callable_fingerprint(hook_for(Point(1, 2))) != callable_fingerprint(
        hook_for(Point(3, 4))
    )
    assert callable_fingerprint(hook_for(Point(1, 2))) == callable_fingerprint(
        hook_for(Point(1, 2))
    )


def test_a_container_whose_iteration_raises_falls_back_to_its_type() -> None:
    class HostileList(list):
        def __iter__(self):
            raise RuntimeError("nope")

    def hook(model, ids):
        return model(ids, HostileList([1]))

    assert callable_fingerprint(hook).startswith("sha256:")


def test_a_keyword_only_default_is_part_of_the_digest() -> None:
    """Two hooks can share one source and differ only in ``__kwdefaults__``.

    A keyword-only default used to contribute its key and not its value, so
    ``extra=1`` and ``extra=2`` digested alike: a resume that changed only a
    keyword default kept the scores the other convention had cached.  The
    two hooks here are rebuilt from one code object, which is what makes the
    test about the defaults rather than about the source text.
    """
    import types

    def template(model, ids, *, extra=1):
        return model(ids, extra)

    def rebuilt(extra):
        clone = types.FunctionType(
            template.__code__,
            template.__globals__,
            template.__name__,
            template.__defaults__,
            template.__closure__,
        )
        clone.__kwdefaults__ = {"extra": extra}
        return clone

    assert rebuilt(1).__code__ is rebuilt(2).__code__
    assert callable_fingerprint(rebuilt(1)) != callable_fingerprint(rebuilt(2))
    assert callable_fingerprint(rebuilt(1)) == callable_fingerprint(rebuilt(1))


def test_the_documented_primitive_set_is_the_implemented_one() -> None:
    """Docs list the types whose value reaches the digest; keep them true.

    Both READMEs and ``_stable_repr``'s docstring name the set, so a change
    to one without the other turns a stable digest into a claim nobody
    checked.
    """
    assert set(measure_module._STABLE_CAPTURE_TYPES) == {
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        type(None),
    }


def test_two_different_captured_types_still_digest_differently() -> None:
    # Dropping the content of a captured object must not collapse the types:
    # a hook capturing a list is not the hook capturing a dict.
    def make_hook(value):
        def hook(model, ids):
            return model(ids, value)

        return hook

    assert callable_fingerprint(make_hook([1])) != callable_fingerprint(
        make_hook({"a": 1})
    )


def test_a_captured_primitive_container_still_tells_its_contents_apart() -> None:
    def make_hook(value):
        def hook(model, ids):
            return model(ids, value)

        return hook

    assert callable_fingerprint(make_hook((1, "a"))) != callable_fingerprint(
        make_hook((2, "a"))
    )
    assert callable_fingerprint(make_hook([1, "a"])) != callable_fingerprint(
        make_hook([1, "b"])
    )
    assert callable_fingerprint(make_hook(frozenset({1, 2}))) != callable_fingerprint(
        make_hook(frozenset({1, 3}))
    )


def test_the_hook_digest_validates_its_inputs() -> None:
    with pytest.raises(AnalysisError, match="must be callable"):
        callable_fingerprint(5, "forward_fn")
    with pytest.raises(AnalysisError, match="label must be a non-empty string"):
        callable_fingerprint(lambda model, ids: model(ids), "")


def test_save_and_load_round_trip_the_completed_bookkeeping(tmp_path) -> None:
    completed = {"units": {"proj": {"W4A4": True}}}
    save_state(tmp_path, "fp", completed)
    assert load_state(tmp_path, "fp") == completed


def test_load_discards_every_mismatched_or_broken_state(tmp_path) -> None:
    save_state(tmp_path, "fp", {"units": {}})
    assert load_state(tmp_path, "other") is None
    (tmp_path / STATE_FILE_NAME).write_text("not json", encoding="utf-8")
    assert load_state(tmp_path, "fp") is None
    (tmp_path / STATE_FILE_NAME).write_text('{"fingerprint": 5}', encoding="utf-8")
    assert load_state(tmp_path, "fp") is None
    (tmp_path / STATE_FILE_NAME).write_text(
        json.dumps({"fingerprint": "fp", "completed": "not a mapping"}),
        encoding="utf-8",
    )
    assert load_state(tmp_path, "fp") is None


def test_load_discards_a_state_file_that_is_not_valid_utf8(tmp_path) -> None:
    """A ``UnicodeDecodeError`` is not an ``OSError``; it must read as "no state".

    The stated contract is that every unreadable state file resumes from
    scratch.  Writing the bytes directly (rather than through ``save_state``)
    is exactly the corruption a kill or a full disk can leave behind.
    """
    (tmp_path / STATE_FILE_NAME).write_bytes(b'{"fingerprint": "\xff\xfe"}')
    assert load_state(tmp_path, "fp") is None


def test_load_of_an_absent_state_returns_none(tmp_path) -> None:
    assert load_state(tmp_path / "nowhere", "fp") is None


def test_clear_state_removes_the_file_and_tolerates_absence(tmp_path) -> None:
    save_state(tmp_path, "fp", {})
    clear_state(tmp_path)
    assert not (tmp_path / STATE_FILE_NAME).exists()
    clear_state(tmp_path)
    clear_state(tmp_path / "nowhere")


def test_save_state_writes_under_output_dir_and_is_json(tmp_path) -> None:
    save_state(tmp_path, "fp", {"a": [1, 2]})
    text = (tmp_path / STATE_FILE_NAME).read_text(encoding="utf-8")
    assert json.loads(text)["fingerprint"] == "fp"
    assert json.loads(text)["completed"] == {"a": [1, 2]}


def test_save_state_refuses_unserializable_bookkeeping(tmp_path) -> None:
    with pytest.raises(AnalysisError, match="JSON-serializable"):
        save_state(tmp_path, "fp", {"bad": object()})


def test_save_state_validates_the_fingerprint(tmp_path) -> None:
    with pytest.raises(AnalysisError, match="non-empty string"):
        save_state(tmp_path, "", {})
    with pytest.raises(AnalysisError, match="must be a mapping"):
        save_state(tmp_path, "fp", [1])


def test_a_resume_does_not_delete_the_state(tmp_path) -> None:
    """Mismatch discards, match resumes; neither removes the file."""
    save_state(tmp_path, "fp", {"done": True})
    assert load_state(tmp_path, "fp") == {"done": True}
    assert (tmp_path / STATE_FILE_NAME).exists()


def test_the_state_write_leaves_no_temporary_behind(tmp_path) -> None:
    save_state(tmp_path, "fp", {})
    assert not (tmp_path / (STATE_FILE_NAME + ".tmp")).exists()
    assert [p.name for p in tmp_path.iterdir()] == [STATE_FILE_NAME]


# --- the monotonicity check -----------------------------------------------------


BITS = {"W4A4": (4, 4), "W8A8": (8, 8), "W4A8": (4, 8), "W8A4": (8, 4)}


def _bits(name: str) -> tuple[int, int]:
    return BITS[name]


def test_only_partial_order_pairs_are_comparable() -> None:
    pairs = comparable_format_pairs(["W4A4", "W8A8", "W4A8", "W8A4"], _bits)
    assert pairs == (
        FormatPair(low="W4A4", high="W4A8"),
        FormatPair(low="W4A4", high="W8A4"),
        FormatPair(low="W4A4", high="W8A8"),
        FormatPair(low="W4A8", high="W8A8"),
        FormatPair(low="W8A4", high="W8A8"),
    )


def test_opposite_widths_are_never_comparable() -> None:
    # W4A8 vs W8A4 point in opposite directions on the two widths.
    pairs = comparable_format_pairs(["W4A8", "W8A4"], _bits)
    assert pairs == ()


def test_a_single_format_has_no_pair() -> None:
    assert comparable_format_pairs(["W4A4"], _bits) == ()


def test_a_duplicate_format_yields_one_pair() -> None:
    assert comparable_format_pairs(["W4A4", "W4A4", "W8A8"], _bits) == (
        FormatPair(low="W4A4", high="W8A8"),
    )


def test_cross_dtype_pairs_cannot_arise_because_the_parser_refuses_them() -> None:
    # The pairing rule orders bit widths and nothing else, which is sound
    # only while one dtype family reaches it.  mxfp/hifp are refused at
    # parse time, so neither the same-width (W4A4 vs W4A4-mxfp) nor the
    # different-width (W4A4 vs W8A8-mxfp) cross-family combination reaches
    # the rule.
    for formats in (
        ("W4A4", "W4A4-mxfp"),
        ("W4A4", "W8A8-mxfp"),
        ("W4A4", "W4A8-hifp"),
    ):
        with pytest.raises(AnalysisError, match="does not measure"):
            comparable_format_pairs(formats)


def test_comparable_pairs_default_to_the_format_parser() -> None:
    # The default resolver reads the same partial order the injected one does,
    # so an int-only run pairs exactly as ``_bits`` would have it.
    assert comparable_format_pairs(["W4A4", "W8A8"]) == (
        FormatPair(low="W4A4", high="W8A8"),
    )
    assert comparable_format_pairs(["W4A4", "W4A8"]) == (
        FormatPair(low="W4A4", high="W4A8"),
    )


@pytest.mark.parametrize(
    "formats, message",
    [
        ("W4A4", "not a string"),
        (5, "must be iterable"),
    ],
)
def test_comparable_pairs_validate_the_format_collection(formats, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        comparable_format_pairs(formats, _bits)


def test_comparable_pairs_refuse_an_unknown_format() -> None:
    with pytest.raises(AnalysisError):
        comparable_format_pairs(["W5A5"])


def test_monotonic_harms_produce_no_violation() -> None:
    harms = {
        "u1": {"W4A4": 0.5, "W8A8": 0.1},
        "u2": {"W4A4": 0.3, "W8A8": 0.3},
    }
    report = check_monotonicity(harms, _bits)
    assert report.violations == ()
    assert report.flags == ()
    assert report.violation_ratio == 0.0


def test_an_inverted_unit_is_flagged_with_its_pair() -> None:
    harms = {
        "u1": {"W4A4": 0.1, "W8A8": 0.5},
    }
    report = check_monotonicity(harms, _bits)
    assert report.flags == (("u1", FormatPair(low="W4A4", high="W8A8")),)
    ((unit, pair, (low, high)),) = report.violations
    assert (unit, pair) == ("u1", FormatPair(low="W4A4", high="W8A8"))
    assert (low, high) == (0.1, 0.5)


def test_unmeasured_formats_leave_the_ratio_untouched() -> None:
    # u2 is measured under one format only: no comparison, no denominator.
    harms = {
        "u1": {"W4A4": 0.5, "W8A8": 0.1},
        "u2": {"W4A4": 0.1},
    }
    report = check_monotonicity(harms, _bits)
    assert report.violations == ()
    assert report.violation_ratio == 0.0


def test_none_scores_are_not_comparisons() -> None:
    harms = {"u1": {"W4A4": 0.1, "W8A8": None}}
    report = check_monotonicity(harms, _bits)
    assert report.violation_ratio == 0.0


def test_an_empty_measurement_has_no_instability() -> None:
    report = check_monotonicity({}, _bits)
    assert report.violation_ratio == 0.0
    abort_if_unstable(report)


def test_the_ratio_counts_unit_pair_comparisons() -> None:
    # One pair (W4A4, W8A8) over four units = 4 comparisons; the fourth
    # unit's W4A4 sits below its W8A8, one violation = 25%.
    harms = {
        "u1": {"W4A4": 0.5, "W8A8": 0.1},
        "u2": {"W4A4": 0.5, "W8A8": 0.2},
        "u3": {"W4A4": 0.5, "W8A8": 0.3},
        "u4": {"W4A4": 0.05, "W8A8": 0.1},
    }
    report = check_monotonicity(harms, _bits)
    assert len(report.violations) == 1
    assert report.violation_ratio == pytest.approx(0.25)


def test_abort_fires_at_the_share_threshold() -> None:
    # 4 comparisons, 1 violation = 25% = the threshold: abort.
    harms = {
        "u1": {"W4A4": 0.5, "W8A8": 0.1},
        "u2": {"W4A4": 0.5, "W8A8": 0.2},
        "u3": {"W4A4": 0.5, "W8A8": 0.3},
        "u4": {"W4A4": 0.05, "W8A8": 0.1},
    }
    report = check_monotonicity(harms, _bits)
    assert report.violation_ratio == pytest.approx(0.25)
    with pytest.raises(MeasurementUnstable, match="monotonicity inverted"):
        abort_if_unstable(report)


def test_abort_names_the_offending_units_and_pairs() -> None:
    harms = {"u1": {"W4A4": 0.1, "W8A8": 0.5}}
    report = check_monotonicity(harms, _bits)
    with pytest.raises(MeasurementUnstable, match=r"u1@W4A4<W8A8"):
        abort_if_unstable(report)


def test_below_the_threshold_does_not_abort() -> None:
    # 2 comparisons (one unit, two pairs), 0 violations.
    harms = {"u1": {"W4A4": 0.5, "W8A8": 0.1, "W4A8": 0.3}}
    report = check_monotonicity(harms, _bits)
    abort_if_unstable(report)


# --- collapsed formats are exempt from the monotonicity judgement ------------------


def test_a_collapsed_format_is_not_judged_for_monotonicity() -> None:
    # A collapsed format inverts the order by construction: once the model is
    # destroyed, putting a unit back breaks the low-bit agreement around it,
    # so its gains go negative and it "measures less harm" than the healthy
    # format on almost every unit.  Judging it would report instability for a
    # perfectly reproducible run, so every pair touching it is skipped.
    harms = {
        "u1": {"W4A4": -0.2, "W8A8": 0.001},
        "u2": {"W4A4": -0.15, "W8A8": 0.002},
        "u3": {"W4A4": -0.3, "W8A8": 0.0005},
    }
    report = check_monotonicity(harms, _bits, collapsed=("W4A4",))
    assert report.violations == ()
    assert report.flags == ()
    assert report.violation_ratio == 0.0
    # The same numbers without the exemption would abort the run.
    unguarded = check_monotonicity(harms, _bits)
    assert unguarded.violation_ratio == pytest.approx(1.0)
    with pytest.raises(MeasurementUnstable):
        abort_if_unstable(unguarded)


def test_a_collapsed_format_does_not_speaken_the_healthy_pairs() -> None:
    # Three formats, one collapsed: the healthy pair must keep its own ratio
    # computed over its own comparisons, not be diluted by -- or cancelled
    # through -- the skipped pairs.
    harms = {
        "u1": {"W4A4": -0.2, "W8A8": 0.2, "W4A8": 0.1},
        "u2": {"W4A4": -0.2, "W8A8": 0.3, "W4A8": 0.1},
    }
    report = check_monotonicity(harms, _bits, collapsed=("W4A4",))
    assert report.flags == (
        ("u1", FormatPair(low="W4A8", high="W8A8")),
        ("u2", FormatPair(low="W4A8", high="W8A8")),
    )
    # 2 comparisons (one pair over two units), both violations.
    assert report.violation_ratio == pytest.approx(1.0)


def test_collapsed_validates_its_arguments() -> None:
    with pytest.raises(AnalysisError, match="not a string"):
        check_monotonicity({"u1": {"W4A4": 0.1}}, _bits, collapsed="W4A4")
    with pytest.raises(AnalysisError, match="non-empty strings"):
        check_monotonicity({"u1": {"W4A4": 0.1}}, _bits, collapsed=(5,))


@pytest.mark.parametrize(
    "harms, message",
    [
        ("u1", "not a string"),
        (5, "must be a mapping"),
        ({5: {"W4A4": 0.1}}, "non-empty strings"),
        ({"u1": 5}, "must be a mapping"),
        ({"u1": {"W4A4": "x"}}, "must be a number"),
    ],
)
def test_monotonicity_validates_its_input(harms, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        check_monotonicity(harms, _bits)
