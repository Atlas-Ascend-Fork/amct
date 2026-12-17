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

The approximate pass of :mod:`amct_pytorch.experimental.analysis.probe` scores a unit from
one backward. Everything it promises to stand in for is produced here by
running the model for real: the FP and per-format full-quantization
baselines, the per-unit solo and exempt variants scored against them, the
noise floor that decides which of those numbers carry information, and the
resume state that keeps a long measurement from restarting after a kill.

Four disciplines fix the shape of the module, and each follows from what the
report is asked to publish rather than from preference:

* Per token, never per batch. ``solo_harm`` and ``exempt_gain`` are scored by
  differencing the per-token logprobs of two states and averaging only
  afterwards -- this is *not* the scalar difference of two batch means.
  The two agree on noiseless data by construction, which is exactly why the
  cheap one is wrong here: the per-token difference is what the noise floor
  is estimated from, and a batch mean would have averaged the noise away
  before anyone could measure it.
* Scores are losses, not logprobs. The convention is harm positive = loss up,
  gain positive = loss down, and both hold at once
  only when every published number is a *loss* delta. One helper carries the
  whole convention: :func:`mean_token_delta` takes the unquantized state
  first, the quantized state second, and returns the mean per-token loss the
  quantization added. ``solo_harm``, ``exempt_gain`` and ``all_quant_loss``
  are the same call with different states, which is what keeps the three on
  one scale and lets the report compare them without a sign flip anywhere.
* A negative number is evidence, not a bug, until it arrives in a batch.
  Between ``-sigma`` and 0 the value is noise and publishes as 0; below
  ``-sigma`` it is real -- a unit whose quantization regularizes -- and
  publishes as-is. The *exempt* leg is different: it is a delta between two
  measured states of the same model, so gains going negative in a batch mean
  the exempt measurement itself is broken rather than noisy, and four in a
  row -- or a quarter of a format -- aborts with
  ``snapshot_restore_failed`` instead of publishing inverted gains
  (:func:`check_exempt_negative_batch`).
* The measurement resumes at unit granularity or not at all. The state file
  under ``output_dir`` carries an input fingerprint (corpus digests, seed,
  formats, methods, tool and model identity); a restart continues only
  while the fingerprint matches, and anything else discards the state and
  restarts. The write is atomic, so a kill can leave the file stale but
  never truncated (:func:`save_state`, :func:`load_state`,
  :func:`clear_state`).
"""

from __future__ import annotations

import enum
import functools
import hashlib
import inspect
import json
import marshal
import os
import statistics
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from amct_pytorch.experimental.analysis.constants import (
    AMP_RATIO_NULL_SIGMA,
    AMP_RATIO_UNSTABLE_SIGMA,
    CALI_BSZ,
    MONOTONICITY_VIOLATION_RATIO,
    NEGATIVE_BATCH_LEN,
    NEGATIVE_RATIO,
    ROUTING_DOMINANT_SIGMA,
    STATE_FILE_NAME,
)
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    MeasurementUnstable,
    OutOfMemory,
    SnapshotRestoreFailed,
)
from amct_pytorch.experimental.analysis.probe import is_oom_error, shard_inputs
from amct_pytorch.experimental.analysis.variant import Variant, VariantBuilder

# --- per-token losses --------------------------------------------------------


def shifted_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Return the per-token logprob of ``input_ids[:, 1:]`` under ``logits``.

    The model is judged the way ``wikitext2_ppl`` judges it: position ``t``
    predicts token ``t + 1``, so the prediction at ``logits[:, :-1]`` is scored
    against ``input_ids[:, 1:]`` and the first token of every sample is
    never scored. The result is ``[batch, seq_len - 1]``, the per-token
    quantity every score is differenced over.

    The log-softmax runs in the dtype the model produced, and only the
    gathered ``[batch, seq_len - 1]`` result is cast to float32: casting the
    logits first would double the peak memory of the measurement forward on a
    big vocabulary for no gain, the same memory discipline the approximate
    pass follows.

    Raises:
        AnalysisError: ``logits`` is not a ``[batch, seq, vocab]`` tensor,
            ``input_ids`` is not a 2-D ``long`` tensor of the same batch and
            sequence length, the sequence is shorter than two positions, or a
            label falls outside the vocabulary.
    """
    if not isinstance(logits, torch.Tensor):
        raise AnalysisError(f"logits must be a tensor, got {type(logits).__name__}")
    if logits.dim() != 3:
        raise AnalysisError(
            f"logits must be [batch, seq, vocab], got shape {tuple(logits.shape)}"
        )
    if not isinstance(input_ids, torch.Tensor):
        raise AnalysisError(
            f"input_ids must be a tensor, got {type(input_ids).__name__}"
        )
    if input_ids.dim() != 2:
        raise AnalysisError(
            f"input_ids must be [batch, seq], got shape {tuple(input_ids.shape)}"
        )
    if input_ids.dtype != torch.long:
        raise AnalysisError(f"input_ids must hold long indices, got {input_ids.dtype}")
    if logits.shape[0] != input_ids.shape[0] or logits.shape[1] != input_ids.shape[1]:
        raise AnalysisError(
            f"logits {tuple(logits.shape)} and input_ids "
            f"{tuple(input_ids.shape)} disagree on batch or sequence length"
        )
    if logits.shape[1] < 2:
        raise AnalysisError(
            "cannot score per-token logprobs of a sequence shorter than two "
            f"positions, got seq={logits.shape[1]}"
        )
    labels = input_ids[:, 1:]
    vocab = logits.shape[2]
    # The vocabulary check reads ``labels`` back to the host, and on Ascend a
    # scalar readback is not free: ``int(tensor.max())`` lowers to a
    # ``LocalScalarDenseNpu`` device synchronisation, and that op has been
    # observed to hang this analysis (error 507034, "vector core timeout")
    # on four separate runs of the same model.  The check itself is only a
    # guard against a caller passing token ids the logits cannot score, so it
    # is done once per token tensor instead of once per batch: ``token_losses``
    # calls this function for every shard of every variant, and the shards of
    # one measurement set are slices of one tensor with identical content.
    _check_labels_fit(labels, vocab)
    log_probs = torch.log_softmax(logits[:, :-1], dim=-1)
    picked = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return picked.to(torch.float32)


# Token tensors already checked against a vocabulary, keyed by the identity of
# their storage: ``(data_ptr, numel, vocab)``.  The stored value is the tensor
# itself, which is what makes the key safe -- keeping a view alive keeps its
# storage alive, so that ``data_ptr`` cannot be handed to a different tensor
# while the entry exists.  The cost of that trick is that the device memory of
# the token tensor stays referenced, so the table is small and cleared rather
# than grown: one run holds a handful of shards (a 32x2048 long set is half a
# megabyte per entry), and 256 entries bound the leak at tens of megabytes.
_CHECKED_LABELS: dict[tuple[int, int, int], torch.Tensor] = {}
_CHECKED_LABELS_LIMIT = 256


def _check_labels_fit(labels: torch.Tensor, vocab: int) -> None:
    """Raise when ``labels`` holds an id the logits cannot score.

    The check exists to catch a caller passing token ids outside the logits'
    vocabulary.  It costs a scalar readback to the host, which on Ascend is a
    ``LocalScalarDenseNpu`` synchronisation -- and that op has hung this
    analysis with "vector core timeout" (error 507034) on four separate runs
    of the same model.  The measurement driver calls this once per shard per
    variant, so one run issued the identical readback for the identical ids
    hundreds of times; the first one is all the evidence the check needs.

    The cache therefore keys on the storage identity of ``labels``: repeated
    calls on the same tensor (every variant of a run) are free, while a
    different measurement set is checked exactly once.

    Raises:
        AnalysisError: a label is at or above ``vocab``.  The entry is not
            recorded, so the next call reports again rather than passing
            silently.
    """
    key = (labels.data_ptr(), labels.numel(), vocab)
    if key in _CHECKED_LABELS:
        return
    highest = int(labels.max())
    if highest >= vocab:
        raise AnalysisError(
            f"a label ({highest}) falls outside the vocabulary of "
            f"{vocab} the logits declare"
        )
    if len(_CHECKED_LABELS) >= _CHECKED_LABELS_LIMIT:
        _CHECKED_LABELS.clear()
    _CHECKED_LABELS[key] = labels


def logits_of(
    model: nn.Module,
    input_ids: torch.Tensor,
    forward_fn: Callable[[nn.Module, torch.Tensor], Any] | None = None,
) -> torch.Tensor:
    """Run one forward and return its logits, strictly.

    ``forward_fn`` is the hook through which the orchestration supplies
    whatever the raw model call needs beyond ``input_ids`` (attention masks,
    position ids); the default is the bare ``model(input_ids)``. A return
    value that is a tensor is taken as the logits, and so is an object
    exposing a ``.logits`` tensor -- the shape HuggingFace model outputs use.
    Anything else is refused with the type named, because guessing (first
    tuple element, ``last_hidden_state``) would silently score the wrong
    tensor and publish plausible numbers.

    Raises:
        AnalysisError: ``model`` is not an ``nn.Module``, ``input_ids`` is not
            a tensor, ``forward_fn`` is given but not callable, or the forward
            returns neither a tensor nor an object with a ``.logits`` tensor.
    """
    if not isinstance(model, nn.Module):
        raise AnalysisError(f"model must be an nn.Module, got {type(model).__name__}")
    if not isinstance(input_ids, torch.Tensor):
        raise AnalysisError(
            f"input_ids must be a tensor, got {type(input_ids).__name__}"
        )
    if forward_fn is None:

        def runner(module: nn.Module, ids: torch.Tensor) -> Any:
            return module(ids)

    else:
        if not callable(forward_fn):
            raise AnalysisError(
                f"forward_fn must be callable, got {type(forward_fn).__name__}"
            )
        runner = forward_fn
    output = runner(model, input_ids)
    if isinstance(output, torch.Tensor):
        return output
    candidate = getattr(output, "logits", None)
    if isinstance(candidate, torch.Tensor):
        return candidate
    raise AnalysisError(
        f"the forward returned {type(output).__name__}, which is neither "
        "logits nor an object exposing a '.logits' tensor; wrap the model in "
        "a forward_fn that returns the logits"
    )


def token_losses(
    model: nn.Module,
    input_ids: torch.Tensor,
    forward_fn: Callable[[nn.Module, torch.Tensor], Any] | None = None,
) -> torch.Tensor:
    """Return the per-token loss (negative logprob) of one batch.

    The negation is where the module's orientation is fixed: everything
    downstream works on losses so that a positive delta always means the
    quantized state got worse, which is the sign convention the report
    publishes. No gradient is ever built here -- measurement is inference,
    and the approximate pass owns the differentiable leg.

    Raises:
        AnalysisError: ``input_ids`` is not a 2-D tensor, or anything
            :func:`shifted_logprobs` and :func:`logits_of` refuse.
    """
    if not isinstance(input_ids, torch.Tensor):
        raise AnalysisError(
            f"input_ids must be a tensor, got {type(input_ids).__name__}"
        )
    if input_ids.dim() != 2:
        raise AnalysisError(
            f"input_ids must be [batch, seq], got shape {tuple(input_ids.shape)}"
        )
    with torch.no_grad():
        logits = logits_of(model, input_ids, forward_fn)
        return -shifted_logprobs(logits, input_ids)


# --- the measurement driver ---------------------------------------------------


def variant_losses(
    model: nn.Module,
    inputs: torch.Tensor | Sequence[object],
    forward_fn: Callable[[nn.Module, torch.Tensor], Any] | None = None,
    batch_size: int = CALI_BSZ,
) -> torch.Tensor:
    """Measure the whole set under the switches as they currently stand.

    The set is sharded with the same helper the approximate pass uses, so the
    two legs cut the identical batches and their scores stay comparable. The
    per-shard results are concatenated, not averaged: a shard-average would
    weight a short tail shard as much as a full one, while the concatenation
    keeps every token's vote equal -- the same whole-set discipline the
    per-token normalization above describes.

    Out of memory is reported as :class:`OutOfMemory` with the shard named,
    and deliberately *not* halved here: halve-and-retry belongs to the
    two-forward-plus-backward approximation, while a measurement forward that
    does not fit routes the whole run into blockwise residency, which is the
    orchestrator's decision to make.

    Raises:
        AnalysisError: the measurement set produces no shard, a shard is not
            a 2-D ``long`` tensor, or the shards disagree on the token axis,
            so no per-token difference is defined. The batch axis may differ
            from shard to shard: a set whose size is not a multiple of
            ``batch_size`` ends in a short tail shard, which is a property of
            the corpus and is concatenated as is.
        OutOfMemory: a forward reported an out-of-memory marker.
    """
    shards = tuple(shard_inputs(inputs, batch_size))
    if not shards:
        raise AnalysisError(
            "measurement set produced no shard, so nothing can be scored"
        )
    pieces: list[torch.Tensor] = []
    for index, shard in enumerate(shards):
        if (
            not isinstance(shard, torch.Tensor)
            or shard.dim() != 2
            or shard.dtype != torch.long
        ):
            describe = (
                f"shape {tuple(shard.shape)}, dtype {shard.dtype}"
                if isinstance(shard, torch.Tensor)
                else type(shard).__name__
            )
            raise AnalysisError(
                f"shard {index} of the measurement set is not a 2-D long "
                f"token tensor, got {describe}; the measured corpus must be "
                "one [samples, seq] tensor"
            )
        try:
            piece = token_losses(model, shard, forward_fn)
        except Exception as exc:  # noqa: BLE001 - narrowed by is_oom_error
            if not is_oom_error(exc):
                raise
            raise OutOfMemory(
                f"the forward of shard {index} of {len(shards)} "
                f"({shard.shape[0]} sample(s)) ran out of memory: {exc}"
            ) from exc
        pieces.append(piece)
    shapes = {tuple(piece.shape[1:]) for piece in pieces}
    if len(shapes) > 1:
        raise AnalysisError(
            "the shards of the measurement set produced different token-axis "
            f"shapes {sorted(shapes)}, so no per-token difference is defined"
        )
    return torch.cat(pieces, dim=0)


# --- baselines ----------------------------------------------------------------


class BaselineCache:
    """Per-token loss tensors of the reference states, keyed by variant label.

    The label is the variant's own identity (``float:W4A4``,
    ``full:W8A8``, ...), which encodes the variant name, the format and the
    unit, so no two measurement points can collide on one entry and no
    caller has to invent a second naming scheme.

    Every entry must cover the same tokens: baselines exist to be differenced
    token by token, and a baseline measured over a different set would
    difference against shapes that cannot be aligned. The first entry fixes
    the shape; a later entry that disagrees is refused rather than stored
    next to a number it cannot be compared with.
    """

    def __init__(self) -> None:
        self._entries: dict[str, torch.Tensor] = {}
        self._shape: tuple[int, ...] | None = None

    def contains(self, label: str) -> bool:
        """Return whether ``label`` is already cached."""
        return label in self._entries

    @property
    def labels(self) -> tuple[str, ...]:
        """Return every cached label, sorted so reports stay reproducible."""
        return tuple(sorted(self._entries))

    def remember(self, label: str, losses: torch.Tensor) -> None:
        """Store the per-token losses measured for ``label``.

        Raises:
            AnalysisError: the label is not a non-empty string, ``losses``
                is not a floating-point 2-D tensor covering at least one
                token, or the shape disagrees with what is already cached.
        """
        if not isinstance(label, str) or not label:
            raise AnalysisError(
                f"baseline label must be a non-empty string, got {label!r}"
            )
        if not isinstance(losses, torch.Tensor):
            raise AnalysisError(
                f"baseline of {label!r} must be a tensor, got {type(losses).__name__}"
            )
        if losses.dim() != 2:
            raise AnalysisError(
                f"baseline of {label!r} must be [samples, tokens], got shape "
                f"{tuple(losses.shape)}"
            )
        if not losses.is_floating_point():
            raise AnalysisError(
                f"baseline of {label!r} must hold floating-point losses, got "
                f"{losses.dtype}"
            )
        if losses.numel() == 0:
            raise AnalysisError(
                f"baseline of {label!r} covers no token, so no score can be "
                "differenced against it"
            )
        shape = tuple(losses.shape)
        if self._shape is None:
            self._shape = shape
        elif self._shape != shape:
            raise AnalysisError(
                f"baseline of {label!r} covers {shape} tokens, but the "
                f"baselines already cached cover {self._shape}; two "
                "baselines measured over different sets cannot be "
                "differenced token by token"
            )
        self._entries[label] = losses

    def recall(self, label: str) -> torch.Tensor:
        """Return the losses cached for ``label``.

        Raises:
            AnalysisError: nothing is cached under ``label``. The message
                lists what *is* cached, because a miss almost always means
                the plan and the cache drifted apart.
        """
        if label not in self._entries:
            known = ", ".join(self.labels) or "nothing"
            raise AnalysisError(
                f"no baseline is cached under {label!r}; cached: {known}"
            )
        return self._entries[label]


def measure_variant(
    model: nn.Module,
    builder: VariantBuilder,
    variant: Variant,
    inputs: torch.Tensor | Sequence[object],
    forward_fn: Callable[[nn.Module, torch.Tensor], Any] | None = None,
    batch_size: int = CALI_BSZ,
    cache: BaselineCache | None = None,
) -> torch.Tensor:
    """Put ``model`` in ``variant``, measure the set, and cache by label.

    A cache hit skips both the switch writes and the forwards, which is the
    whole point of the baseline cache: the FP baseline and the per-format
    full-quantization baseline are measured once and then differenced against
    by every unit of the plan, and re-measuring a reference state per unit
    would make a run O(units) forwards more expensive for numbers that are
    already in memory.

    The model is left *in* the variant on return, not restored: the plan
    sequences whole-model settings, every apply rewrites
    every switch anyway, and a restore pass between measurements would double
    the switch traffic to end up in the same state. Leaving the user's model
    in the last measured variant is the orchestrator's call to undo: nothing
    in the weights changed, only the ``is_observe`` switches.

    Raises:
        AnalysisError: ``variant`` is not a :class:`Variant`, ``builder``
            exposes no ``apply``, ``cache`` is not a
            :class:`BaselineCache`, or the measurement itself is refused.
    """
    if not isinstance(variant, Variant):
        raise AnalysisError(f"variant must be a Variant, got {type(variant).__name__}")
    if cache is not None and not isinstance(cache, BaselineCache):
        raise AnalysisError(
            f"cache must be a BaselineCache, got {type(cache).__name__}"
        )
    if cache is not None and cache.contains(variant.label):
        return cache.recall(variant.label)
    apply = getattr(builder, "apply", None)
    if not callable(apply):
        raise AnalysisError(
            f"builder must expose apply(variant), got {type(builder).__name__}"
        )
    apply(variant)
    losses = variant_losses(model, inputs, forward_fn, batch_size)
    if cache is not None:
        cache.remember(variant.label, losses)
    return losses


# --- score deltas -------------------------------------------------------------


def mean_token_delta(unquantized: torch.Tensor, quantized: torch.Tensor) -> float:
    """Return the mean per-token loss the quantized state adds.

    The per-token difference comes first and the average second: differencing
    two batch scalars is not the same number and is not done here. The
    parameter names carry the sign convention -- harm positive means loss up,
    gain positive means loss down -- so that every score reads the same way at
    the call site:

    * ``solo_harm`` = :func:`mean_token_delta` of the FP baseline against the
      solo-variant losses;
    * ``exempt_gain`` = :func:`mean_token_delta` of the exempt-variant losses
      against the full-quantization baseline -- the "unquantized" state of an
      exempt measurement is the one where the unit is put back;
    * ``all_quant_loss`` = :func:`mean_token_delta` of the FP baseline
      against the full-quantization baseline.

    A positive return always means the quantized state is worse, whatever
    the score is called.

    Raises:
        AnalysisError: either side is not a tensor, the shapes differ, or
            the tensors cover no token.
    """
    if not isinstance(unquantized, torch.Tensor) or not isinstance(
        quantized, torch.Tensor
    ):
        raise AnalysisError(
            "both states must be tensors, got "
            f"{type(unquantized).__name__} and {type(quantized).__name__}"
        )
    if unquantized.shape != quantized.shape:
        raise AnalysisError(
            f"the two states cover different tokens: {tuple(unquantized.shape)} "
            f"against {tuple(quantized.shape)}, so no per-token difference "
            "is defined"
        )
    if unquantized.numel() == 0:
        raise AnalysisError("the states cover no token, so nothing is scored")
    delta = quantized.to(torch.float32) - unquantized.to(torch.float32)
    return float(delta.mean())


# --- the negative-value sentinel ----------------------------------------------


@dataclass(frozen=True)
class Sentinel:
    """One score after the negative-value sentinel.

    ``negative`` is the ``negative_harm`` condition on the shaped value: the
    raw score sat below ``-sigma`` and was kept as-is because a
    quantization that *lowers* the loss is real information, not noise. A
    value that was zeroed carries ``negative=False`` -- it was noise, and the
    report's ``below_noise_floor`` rule (score < sigma) covers it without a
    flag of its own.
    """

    value: float
    negative: bool


def _finite_number(value: object, name: str) -> float:
    """Validate one score input and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise AnalysisError(f"{name} must be finite, got {number!r}")
    return number


def _sigma_of(value: object, name: str = "sigma") -> float:
    """Validate one sigma input: a finite number, not negative."""
    number = _finite_number(value, name)
    if number < 0.0:
        raise AnalysisError(f"{name} must not be negative, got {number!r}")
    return number


def apply_negative_sentinel(value: float, sigma: float) -> Sentinel:
    """Shape one score with the negative-value sentinel.

    Boundaries are open, and both edges are deliberate:

    * ``-sigma < value < 0`` publishes 0. A negative this small is
      indistinguishable from noise, and publishing it would rank units by
      their measurement error.
    * ``value <= -sigma`` keeps the value: it is significant and must not be
      zeroed.  The exact edge ``-sigma`` itself stays unflagged because the
      condition is strict (``< -sigma``).
    * ``value == 0`` and positive values pass through untouched.

    Raises:
        AnalysisError: ``value`` or ``sigma`` is not a finite number, or
            ``sigma`` is negative.
    """
    score = _finite_number(value, "value")
    floor = _sigma_of(sigma)
    if score < -floor:
        return Sentinel(value=score, negative=True)
    if -floor < score < 0.0:
        return Sentinel(value=0.0, negative=False)
    return Sentinel(value=score, negative=False)


def check_exempt_negative_batch(
    measured: Sequence[tuple[str, float, float]],
) -> None:
    """Abort when negative exempt gains arrive in a batch.

    ``measured`` holds ``(unit name, exempt_gain, sigma_layer)`` in
    measurement order -- consecutive runs are counted over that order, not
    over the sorted names. Each unit carries its own layer sigma,
    because units of one format span layers with different noise floors.

    Two conditions, either of which aborts the format:

    * ``NEGATIVE_BATCH_LEN`` units in a row measured below ``-sigma`` -- a
      systematic sign error shows up as a run of them;
    * at least ``NEGATIVE_RATIO`` of the format's units below ``-sigma`` --
      the same error spread out instead of clumped.

    An exempt gain is a delta between two measured states of the same model:
    the fully quantized baseline, and that baseline with the unit's own
    quantizers switched off.  Both are measured in the same run from the same
    weights, so a batch that consistently points the wrong way cannot come
    from noise -- something in the variant switch or the baseline measurement
    is systematically wrong.  The error code carries the historical name
    ``snapshot_restore_failed``; the current direct-quantization path keeps no
    weight snapshot, so read it as "the exempt measurement is broken", not as
    "a snapshot was restored incorrectly".

    Raises:
        SnapshotRestoreFailed: one of the two batch conditions holds.
        AnalysisError: ``measured`` is not a sequence of
            ``(name, gain, sigma)`` triples with valid numbers.
    """
    if isinstance(measured, (str, bytes)):
        raise AnalysisError(
            "measured must be a sequence of (name, gain, sigma) triples, not a string"
        )
    try:
        items = tuple(measured)
    except TypeError as exc:
        raise AnalysisError(
            f"measured must be iterable, got {type(measured).__name__}"
        ) from exc
    names: list[str] = []
    below: list[bool] = []
    for index, item in enumerate(items):
        if not isinstance(item, tuple) or len(item) != 3:
            raise AnalysisError(
                f"item {index} must be a (name, gain, sigma) triple, got {item!r}"
            )
        name, gain, sigma = item
        if not isinstance(name, str) or not name:
            raise AnalysisError(
                f"unit name of item {index} must be a non-empty string, got {name!r}"
            )
        names.append(name)
        below.append(
            _finite_number(gain, f"exempt_gain of {name!r}")
            < -_sigma_of(sigma, f"sigma of {name!r}")
        )
    if not items:
        return
    longest = 0
    run = 0
    for flag in below:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    if longest >= NEGATIVE_BATCH_LEN:
        culprit = [name for name, flag in zip(names, below) if flag][
            :NEGATIVE_BATCH_LEN
        ]
        raise SnapshotRestoreFailed(
            f"{longest} exempt gain(s) in a row sit below -sigma "
            f"({', '.join(culprit)}), so the exempt measurement is "
            "systematically inverted rather than noisy"
        )
    share = sum(below) / len(below)
    if share >= NEGATIVE_RATIO:
        raise SnapshotRestoreFailed(
            f"{sum(below)} of {len(below)} exempt gains "
            f"({share:.0%}) sit below -sigma, so the whole format's gains "
            "are inverted rather than noisy"
        )


# --- the coupling ratio -------------------------------------------------------


@dataclass(frozen=True)
class AmpRatio:
    """One unit's ``amp_ratio`` with its grey-zone classification.

    ``value`` is ``exempt_gain / solo_harm`` when the denominator carries a
    signal, and ``None`` below :data:`AMP_RATIO_NULL_SIGMA` sigma. ``unstable``
    marks the published-in-the-grey-band case of
    :data:`AMP_RATIO_UNSTABLE_SIGMA`, which the report turns into the
    ``unstable`` flag; the ``None`` case is *not* unstable, it is absent, and
    the two must not be conflated into one mark.
    """

    value: float | None
    unstable: bool


def amp_ratio_of(exempt_gain: float, solo_harm: float, sigma_layer: float) -> AmpRatio:
    """Classify one unit's coupling ratio against its layer noise floor.

    The bands, with the boundary values resolved the way the flag definitions
    read them:

    * ``solo_harm < 0.5 * sigma_layer`` -- the denominator is
      indistinguishable from zero harm and the ratio would only amplify
      noise, so the value is ``None``. Negative solo harms land here too:
      a harm below zero is certainly below half a sigma.
    * ``0.5 * sigma <= solo_harm < 2 * sigma`` -- the ratio is published but
      marked ``unstable`` -- the grey band.  Both edges are inclusive at the
      lower end and exclusive at the upper, as the flag definition words
      them.
    * a ``solo_harm`` of exactly zero is ``None`` whatever the sigma: the
      ratio is a division by zero, and the band comparison cannot express
      that when ``sigma_layer`` is zero as well.

    Raises:
        AnalysisError: any argument is not a finite number, or
            ``sigma_layer`` is negative.
    """
    gain = _finite_number(exempt_gain, "exempt_gain")
    solo = _finite_number(solo_harm, "solo_harm")
    floor = _sigma_of(sigma_layer, "sigma_layer")
    if solo == 0.0 or solo < AMP_RATIO_NULL_SIGMA * floor:
        return AmpRatio(value=None, unstable=False)
    unstable = solo < AMP_RATIO_UNSTABLE_SIGMA * floor
    return AmpRatio(value=gain / solo, unstable=unstable)


# --- the noise floor ----------------------------------------------------------


def estimate_sigma(deltas: Sequence[float]) -> float:
    """Return the sample standard deviation of repeated delta measurements.

    The repeat spread is estimated by re-running a variant over different
    measurement batches and taking the standard deviation of the per-repeat
    delta scalars. The *sample* deviation (n - 1) is used because
    the repeats are a sample of the batch noise, not the whole population of
    it; the distinction vanishes at the default repeat count but the choice
    has to be stated somewhere, and this is where it lives.

    This function returns the *spread* only.  The pipeline turns it into the
    published ``sigma`` by dividing by ``sqrt(len(deltas))`` -- the scores the
    threshold compares against are means over the whole set, so the floor has
    to be the standard error of such a mean, not the spread of one
    observation.

    Raises:
        AnalysisError: fewer than two repeats, or a repeat value is not a
            finite number.
    """
    if isinstance(deltas, (str, bytes)):
        raise AnalysisError("deltas must be a sequence of repeat deltas, not a string")
    try:
        values = tuple(deltas)
    except TypeError as exc:
        raise AnalysisError(
            f"deltas must be iterable, got {type(deltas).__name__}"
        ) from exc
    if len(values) < 2:
        raise AnalysisError(
            f"a noise floor needs at least two repeat deltas, got {len(values)}"
        )
    numbers = [
        _finite_number(value, f"repeat delta {index}")
        for index, value in enumerate(values)
    ]
    return statistics.stdev(numbers)


def layer_noise_envelope(sigmas: Iterable[float]) -> float:
    """Return the envelope (the maximum) of one layer's repeat deviations.

    Each MoE layer's noise floor is the maximum over the per-unit deviations
    measured in that layer, so that top-k
    routing flips -- which can dwarf the ordinary batch noise of one expert
    -- are contained in the floor the layer's units are judged against. An
    empty collection is refused: a layer whose floor is being published must
    have measured something.

    Raises:
        AnalysisError: the collection is empty, or holds a non-number, a
            non-finite number or a negative deviation.
    """
    if isinstance(sigmas, (str, bytes)):
        raise AnalysisError("sigmas must be a collection of deviations, not a string")
    try:
        values = tuple(sigmas)
    except TypeError as exc:
        raise AnalysisError(
            f"sigmas must be iterable, got {type(sigmas).__name__}"
        ) from exc
    if not values:
        raise AnalysisError("a layer noise envelope needs at least one unit deviation")
    return max(
        _sigma_of(value, f"unit deviation {index}")
        for index, value in enumerate(values)
    )


def is_routing_dominant(exempt_gain: float, sigma_layer: float) -> bool:
    """Return whether an MoE unit's gain is indistinguishable from routing.

    Once the exempt gain stays under :data:`ROUTING_DOMINANT_SIGMA` layer
    sigmas, the number is attributed to
    the top-k boundary flips the layer floor absorbed rather than to the
    quantization, and the report keeps it as a ranking hint only. The
    comparison is strict, so a gain of exactly ``2 * sigma_layer`` still
    counts as signal.

    Raises:
        AnalysisError: either argument is not a finite number, or
            ``sigma_layer`` is negative.
    """
    gain = _finite_number(exempt_gain, "exempt_gain")
    floor = _sigma_of(sigma_layer, "sigma_layer")
    return gain < ROUTING_DOMINANT_SIGMA * floor


# --- the monotonicity check ---------------------------------------------------


@dataclass(frozen=True)
class FormatPair:
    """Two formats that form a partial order in ``(w_bits, a_bits)``.

    ``low`` is the format both of whose bit widths are at or below ``high``'s.
    The pair is what the monotonicity check compares: the lower-precision
    format must not measure *less* harm, because fewer bits cannot quantize
    better under the same granularity. Two formats whose widths point in
    opposite directions (``W4A8`` against ``W8A4``) form no partial order,
    produce no pair, and never reach this class -- they are excluded before
    any comparison, so the flag and the abort ratio are never computed over
    incomparable pairs.

    Comparability is decided on bit widths alone, which is sound only
    because one dtype family reaches this check: the analysis measures
    ``int`` and refuses ``mxfp``/``hifp`` at parse time.  A second family
    would need its dtype compared here as well -- its quantization error
    does not order against ``int``'s at the same width -- so adding one back
    to :data:`~amct_pytorch.experimental.analysis.variant.SUPPORTED_DTYPES`
    is not a table edit alone.
    """

    low: str
    high: str


def comparable_format_pairs(
    formats: Iterable[str],
    bits_of: Callable[[str], tuple[int, int]] | None = None,
) -> tuple[FormatPair, ...]:
    """Return every partial-order pair of ``formats``, lowest bits first.

    ``bits_of`` resolves one format identifier to its ``(w_bits, a_bits)``
    pair; the default is :func:`amct_pytorch.experimental.analysis.variant.parse_format`,
    which is also the only producer of identifiers the analysis measures.
    Passing it in keeps this function free of the format vocabulary and lets
    tests drive it with toy widths.

    Two formats are comparable when one is at or below the other on *both*
    widths. Equal pairs (the same format twice) are not a comparison, and a
    collection holding duplicates yields each distinct pair once. The result
    is sorted by ``(low, high)`` so a report and a log line agree on the
    order the pairs were judged in.

    The default resolver accepts only the ``int`` formats (the analysis
    measures no other dtype), so a cross-family pair cannot arise through it;
    the pairwise rule above deliberately stays a bit-width ordering, and
    :class:`FormatPair` states what adding a dtype family would require.

    Raises:
        AnalysisError: ``formats`` is a bare string, or ``bits_of`` does not
            resolve every format.
    """
    if isinstance(formats, (str, bytes)):
        raise AnalysisError(
            "formats must be a collection of format names, not a string"
        )
    try:
        names = tuple(formats)
    except TypeError as exc:
        raise AnalysisError(
            f"formats must be iterable, got {type(formats).__name__}"
        ) from exc
    if bits_of is None:
        from amct_pytorch.experimental.analysis.variant import parse_format

        def bits_of(name: str) -> tuple[int, int]:  # noqa: F811
            return parse_format(name).bits

    # Every format is resolved up front, not per pair: a lone format has no
    # pair to compare, but an unresolvable identifier is still a caller
    # error, and deferring its discovery to some later run that happens to
    # bring a second format would make the failure depend on the request.
    resolved: dict[str, tuple[int, int]] = {}
    pairs: list[FormatPair] = []
    unique = sorted(set(names))
    for name in unique:
        resolved[name] = bits_of(name)
    for first in unique:
        for second in unique:
            if first == second:
                continue
            first_bits = resolved[first]
            second_bits = resolved[second]
            if first_bits == second_bits:
                # Equal bits mean either one identifier twice (impossible
                # here, duplicates were collapsed) or two dtype families at
                # the same width. Neither is a precision ordering; the second
                # case falls under the cross-format exclusion.
                continue
            if first_bits[0] <= second_bits[0] and first_bits[1] <= second_bits[1]:
                pairs.append(FormatPair(low=first, high=second))
    return tuple(sorted(pairs, key=lambda pair: (pair.low, pair.high)))


@dataclass(frozen=True)
class MonotonicityReport:
    """The outcome of the monotonicity check over comparable pairs.

    ``violations`` maps ``(unit, low_format, high_format)`` to the inverted
    harm pair ``(low, high)``, for every unit whose lower-precision format
    measured strictly less harm. ``flags`` is the per-unit set the report
    publishes as ``monotonicity_violation`` entries: one ``(unit, pair)``
    for each violation, in the same order as ``violations``. The check is
    per format pair *and* per unit -- a pair that inverts on one unit and
    holds on another produces one violation, not a pair-wide verdict.
    """

    violations: tuple[tuple[str, FormatPair, tuple[float, float]], ...]
    flags: tuple[tuple[str, FormatPair], ...]

    @property
    def violation_ratio(self) -> float:
        """Return the violating share of the comparable unit-format pairs.

        The denominator is the number of ``(unit, pair)`` comparisons the
        scores allowed -- a unit scored under only one format of a pair
        contributes no comparison and no violation, which is what keeps a
        partially measured run from aborting on pairs it never judged. With
        no comparison at all the ratio is 0.0, not undefined: an empty
        measurement has nothing unstable about it.
        """
        return self._ratio

    _ratio: float = 0.0


def check_monotonicity(
    harms: Mapping[str, Mapping[str, float | None]],
    bits_of: Callable[[str], tuple[int, int]] | None = None,
    collapsed: Iterable[str] = (),
) -> MonotonicityReport:
    """Flag every unit whose lower-precision format measured less harm.

    ``harms`` maps unit name to ``{format: harm}``, where the harm is any
    score read monotonically with precision (``solo_harm`` or
    ``exempt_gain`` both qualify; the caller decides which leg feeds this)
    and ``None`` means "not measured under this format". Only comparable
    pairs (partial order in both widths; the analysis resolves one dtype
    family only, see :class:`FormatPair`) are judged, and only units scored
    under both formats
    of a pair count toward the ratio -- incomparable and unmeasured
    combinations are excluded from both the flag and the
    ``measurement_unstable`` denominator.

    ``collapsed`` names the formats whose whole-model loss already exceeded
    :data:`~amct_pytorch.experimental.analysis.constants.COLLAPSE_LOSS`.  A collapsed
    format inverts the order by construction, not by measurement error:
    once the model is destroyed, putting a single unit back breaks whatever
    agreement the remaining low-bit units had reached, so the exempt gains
    go negative and a lower precision measures less *gain*.  Monotonicity
    is the wrong test for such a format, and comparing against it would let
    one collapsed format poison the ratio for the healthy one it is paired
    with.  Every pair touching a collapsed format is therefore skipped --
    neither flagged nor counted -- and the format itself is reported
    ``collapsed`` in ``summary.global.additivity_check``: publish it, and
    read it with reduced weight.

    Raises:
        AnalysisError: ``harms`` is not a mapping of mappings, a unit name
            is not a non-empty string, a score is neither a number nor
            ``None``, or ``collapsed`` is not an iterable of format names.
    """
    if isinstance(harms, (str, bytes)):
        raise AnalysisError("harms must be a mapping, not a string")
    if not isinstance(harms, Mapping):
        raise AnalysisError(f"harms must be a mapping, got {type(harms).__name__}")
    table: dict[str, dict[str, float | None]] = {}
    for unit, scores in harms.items():
        if not isinstance(unit, str) or not unit:
            raise AnalysisError(f"unit names must be non-empty strings, got {unit!r}")
        if not isinstance(scores, Mapping):
            raise AnalysisError(
                f"scores of unit {unit!r} must be a mapping, "
                f"got {type(scores).__name__}"
            )
        row: dict[str, float | None] = {}
        for fmt, value in scores.items():
            if value is None:
                row[fmt] = None
            else:
                row[fmt] = _finite_number(value, f"harm of {unit!r} at {fmt!r}")
        table[unit] = row
    if isinstance(collapsed, (str, bytes)):
        raise AnalysisError(
            "collapsed must be a collection of format names, not a string"
        )
    try:
        collapsed_names = frozenset(collapsed)
    except TypeError as exc:
        raise AnalysisError(
            f"collapsed must be iterable, got {type(collapsed).__name__}"
        ) from exc
    for name in collapsed_names:
        if not isinstance(name, str) or not name:
            raise AnalysisError(
                f"collapsed format names must be non-empty strings, got {name!r}"
            )
    formats = sorted({fmt for row in table.values() for fmt in row})
    pairs = tuple(
        pair
        for pair in comparable_format_pairs(formats, bits_of)
        if pair.low not in collapsed_names and pair.high not in collapsed_names
    )
    violations: list[tuple[str, FormatPair, tuple[float, float]]] = []
    comparisons = 0
    for unit in sorted(table):
        row = table[unit]
        for pair in pairs:
            low = row.get(pair.low)
            high = row.get(pair.high)
            if low is None or high is None:
                continue
            comparisons += 1
            if low < high:
                violations.append((unit, pair, (low, high)))
    flags = tuple((unit, pair) for unit, pair, _ in violations)
    ratio = len(violations) / comparisons if comparisons else 0.0
    return MonotonicityReport(violations=tuple(violations), flags=flags, _ratio=ratio)


def abort_if_unstable(report: MonotonicityReport) -> None:
    """Abort the run when violations cover enough of the comparisons.

    The threshold is :data:`MONOTONICITY_VIOLATION_RATIO` of the comparable
    unit-format pairs. An empty report never aborts -- the condition is a
    share, and a share of nothing is nothing.

    Raises:
        MeasurementUnstable: the violation ratio reached the threshold. The
            message names the ratio, the threshold, and the offending
            unit/pair pairs, because "the measurement is unstable" without
            the evidence is not actionable.
    """
    if report.violation_ratio >= MONOTONICITY_VIOLATION_RATIO:
        evidence = ", ".join(
            f"{unit}@{pair.low}<{pair.high}({low:.4g}<{high:.4g})"
            for unit, pair, (low, high) in report.violations
        )
        raise MeasurementUnstable(
            f"monotonicity inverted on {len(report.violations)} of the "
            f"comparable unit-format pairs "
            f"({report.violation_ratio:.0%} >= "
            f"{MONOTONICITY_VIOLATION_RATIO:.0%}): {evidence}"
        )


# --- resume state -------------------------------------------------------------


# Captured values whose ``repr`` is a pure function of the value: the same
# object rebuilds the same text in every process.  Everything else can print
# an address and must not reach the digest that way.
#
# Primitives are matched by exact type, not ``isinstance``: a subclass can
# override ``__repr__`` and raise, and this function has to be total -- the
# fingerprint is taken unconditionally.  Containers are matched by
# ``isinstance`` instead, because their branch never calls the container's
# own ``repr`` (it walks the elements), so a ``namedtuple`` or any other
# tuple subclass keeps telling its contents apart without that risk.
_STABLE_CAPTURE_TYPES = (bool, int, float, complex, str, bytes, type(None))
_STABLE_CONTAINER_TYPES = (tuple, list, set, frozenset)

# Real structures nest deeper than anything a hook legitimately captures; a
# cycle (a list that contains itself, a config graph with a back-reference)
# would otherwise recurse until Python gives up mid-run.
_MAX_CAPTURE_DEPTH = 32


def _stable_repr(value: Any, _depth: int = 0) -> str:
    """Describe ``value`` in a way that repeats across processes and never raises.

    ``repr`` is only used for the primitives whose repr is fixed by the
    value.  A captured object of any other type contributes its qualified
    type name and nothing more: ``repr`` of an object without a custom
    ``__repr__`` embeds ``id()``, so a hook that captures one would digest
    differently in every process, the resume fingerprint would never match,
    and every run would re-measure from scratch.  Tuples, lists, sets and
    frozensets are described element by element, so ``(mask, 1)`` still
    tells two hooks apart.

    Enum members are described by their type and member name and never by
    ``repr``.  An ``IntFlag`` or ``StrEnum`` member is a subclass of a
    primitive, so a type check on the primitive alone would either take its
    value through a ``__repr__`` it may have overridden, or drop the member
    name and make ``DType.FP16`` and ``DType.INT8`` digest alike -- and a
    dtype enum is exactly the kind of value a hook captures.

    The primitive set is :data:`_STABLE_CAPTURE_TYPES` -- ``bool``, ``int``,
    ``float``, ``complex``, ``str``, ``bytes`` and ``None`` -- plus
    :data:`_STABLE_CONTAINER_TYPES` of those, described element by element,
    plus :class:`enum.Enum` members.

    The cost of dropping the content is a coarser digest: swapping one
    captured object for another of the same type does not move it.  That
    case is named in the caller's docstring as a limit -- a caller who
    changes captured state must clear the state directory -- and it is a
    cheaper failure than a digest that never matches.

    Totality matters as much as stability: this runs on every analysis call,
    so a capture it cannot describe must degrade to a type name rather than
    raise.  Nesting stops at :data:`_MAX_CAPTURE_DEPTH`, and an element that
    refuses to be described is replaced by its type name.
    """
    if _depth >= _MAX_CAPTURE_DEPTH:
        return "<too deep>"
    if type(value) in _STABLE_CAPTURE_TYPES:
        return repr(value)
    if isinstance(value, enum.Enum):
        # Name only, no repr: the member name is what distinguishes two
        # members, and ``.name`` cannot be overridden into raising.
        return (
            f"<enum {type(value).__module__}.{type(value).__qualname__}.{value.name}>"
        )
    if isinstance(value, _STABLE_CONTAINER_TYPES):
        try:
            items = list(value)
        except Exception:  # noqa: BLE001 - a hostile __iter__ must not crash the run
            return f"<{type(value).__module__}.{type(value).__qualname__}>"
        described = [_stable_repr(item, _depth + 1) for item in items]
        if isinstance(value, (set, frozenset)):
            # Sets have no order; sort the described items so two runs agree.
            return "{" + ",".join(sorted(described)) + "}"
        if isinstance(value, tuple):
            # A tuple subclass -- a namedtuple -- still reads as a tuple.
            return "(" + ",".join(described) + ")"
        return "[" + ",".join(described) + "]"
    type_name = f"{type(value).__module__}.{type(value).__qualname__}"
    return f"<{type_name}>"


def callable_fingerprint(fn: Callable[..., Any] | None, label: str = "hook") -> str:
    """Return a stable digest of what a measurement hook does.

    The caller may pass a ``forward_fn`` (how to run the model) and a
    ``loss_fn`` (how to score it).  Both decide every cached number, and
    neither is a string, so a resume has to compare them some other way.  The
    digest covers, in this order of preference:

    * the hook's module and qualified name;
    * its source text, when ``inspect`` can find it -- a closure body or a
      lambda that was edited between two runs hashes differently;
    * otherwise the marshalled code object, so a hook whose source lives in a
      ``.pyc`` or is built with ``exec`` still gets a digest that moves with
      its bytecode;
    * the values captured in its closure and bound as defaults, because
      ``lambda m, ids: m(ids, mask)`` and ``lambda m, ids: m(ids, other_mask)``
      share one source.  Those values are described by
      :func:`_stable_repr`, so an object contributes its type rather than its
      address and the digest repeats across processes.

    ``functools.partial`` is digested through its target and its bound
    arguments, and ``None`` is the fixed string ``"none"`` -- "no hook" is an
    input like any other and must not collide with a hook that happens to
    digest to the same thing.

    What this cannot see is anything a hook reads at call time that is not in
    its source, closure or defaults, such as a module-level flag or a mutated
    captured object.  A caller who changes such a state between two runs must
    clear the state directory; the resume state is keyed on what the analysis
    can observe.

    Raises:
        AnalysisError: ``fn`` is neither ``None`` nor callable, or ``label``
            is not a non-empty string.
    """
    if not isinstance(label, str) or not label:
        raise AnalysisError(f"label must be a non-empty string, got {label!r}")
    if fn is None:
        return "none"
    if not callable(fn):
        raise AnalysisError(f"{label} must be callable, got {type(fn).__name__}")
    parts: list[str] = []
    target: Any = fn
    # A ``partial`` binding is part of the behaviour: the same function with a
    # different bound mask is a different measurement.  Unwrapped in a loop
    # rather than once -- CPython flattens ``partial(partial(f, ...), ...)``,
    # but a ``partial`` of a ``partial``-like wrapper is not flattened, and a
    # single unwrap would leave a target with no ``__code__`` at all.
    while isinstance(target, functools.partial):
        parts.append(
            "partial("
            + _stable_repr(target.args)
            + ","
            + _stable_repr(tuple(sorted(target.keywords.items())))
            + ")"
        )
        target = target.func
    parts.append(
        f"{getattr(target, '__module__', '')}.{getattr(target, '__qualname__', '')}"
    )
    code = getattr(target, "__code__", None)
    source: str | None = None
    if code is not None:
        try:
            source = textwrap.dedent(inspect.getsource(target)).strip()
        except (OSError, TypeError):
            source = None
    if source is not None:
        parts.append(source)
    elif code is not None:
        parts.append(marshal.dumps(code).hex())
    else:
        # A callable object: its class decides the behaviour, and the instance
        # state that could change it is not reachable in general.  Its
        # ``__call__`` carries the code and defaults, so they are read from
        # there -- a plain object has no ``__code__`` of its own.
        parts.append(type(target).__qualname__)
        target = target.__class__.__call__
        code = getattr(target, "__code__", None)
        source = None
        if code is not None:
            try:
                source = textwrap.dedent(inspect.getsource(target)).strip()
            except (OSError, TypeError):
                source = None
        if source is not None:
            parts.append(source)
        elif code is not None:
            # The same fallback the plain-function branch has: a ``__call__``
            # compiled by ``exec`` has no source, and without its bytecode two
            # such classes would digest alike.
            parts.append(marshal.dumps(code).hex())
    for cell in getattr(target, "__closure__", None) or ():
        try:
            captured = cell.cell_contents
        except ValueError:  # an empty cell
            parts.append("<empty>")
            continue
        parts.append(f"closure:{_stable_repr(captured)}")
    defaults = getattr(target, "__defaults__", None)
    if defaults:
        parts.append(f"defaults:{_stable_repr(defaults)}")
    kwdefaults = getattr(target, "__kwdefaults__", None)
    if kwdefaults:
        # Keyword-only defaults carry behaviour the same way positional ones
        # do.  Source text alone is not enough to tell two of them apart: a
        # hook rebuilt from one template function -- ``FunctionType`` with a
        # different ``__kwdefaults__``, or a lambda whose default was patched
        # -- has one source and two behaviours.  Keys only was the earlier
        # mistake: ``extra=1`` and ``extra=2`` digested alike, so a resume
        # that changed only a keyword default kept the other convention's
        # cached scores.
        parts.append(f"kwdefaults:{_stable_repr(tuple(sorted(kwdefaults.items())))}")
    payload = "\n".join(parts)
    return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


def state_fingerprint(
    *,
    data_manifest: Mapping[str, str],
    seed: int,
    formats: Iterable[str],
    methods: Iterable[str],
    tool_version: str,
    model_fingerprint: str,
    nsamples: int,
    seq_len: int,
    cali_bsz: int,
    device: str,
    hooks: Mapping[str, str],
) -> str:
    """Return the input fingerprint a resume is only valid for.

    The fingerprint digests everything a completed unit's numbers depend on:
    the corpus manifests (which the caller built with
    :func:`amct_pytorch.experimental.analysis.corpus.corpus_manifest`), the seed that
    decided sampling and batch order, the formats and methods asked for, the
    tool and model identity, and the three inputs that decide *how* each
    forward runs -- ``device`` and the digests of the ``forward_fn`` and
    ``loss_fn`` hooks (see :func:`callable_fingerprint`).  A resumed run that
    swapped a hook or the device would otherwise difference scores measured
    one way against baselines measured another and publish the mix.  Formats
    and methods are sorted before digesting, so a reordered -- but otherwise
    identical -- request still resumes; the analysis is keyed per format, and
    the order of a tuple is not part of what the numbers mean.

    The digest is over canonical JSON with sorted keys, so the same inputs
    produce the same fingerprint on every platform and the file never
    depends on dictionary iteration order.

    Raises:
        AnalysisError: any input is of the wrong type or empty.
    """
    if not isinstance(data_manifest, Mapping):
        raise AnalysisError(
            f"data_manifest must be a mapping, got {type(data_manifest).__name__}"
        )
    if not data_manifest:
        raise AnalysisError("data_manifest must not be empty")
    for key, value in data_manifest.items():
        if not isinstance(key, str) or not key:
            raise AnalysisError(
                f"data_manifest keys must be non-empty strings, got {key!r}"
            )
        if not isinstance(value, str) or not value:
            raise AnalysisError(
                f"data_manifest[{key!r}] must be a non-empty string, got {value!r}"
            )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise AnalysisError(f"seed must be an int, got {type(seed).__name__}")
    if isinstance(formats, (str, bytes)):
        raise AnalysisError(
            "formats must be a collection of format names, not a string"
        )
    try:
        format_list = tuple(formats)
    except TypeError as exc:
        raise AnalysisError(
            f"formats must be iterable, got {type(formats).__name__}"
        ) from exc
    if not format_list:
        raise AnalysisError("formats must not be empty")
    for name in format_list:
        if not isinstance(name, str) or not name:
            raise AnalysisError(f"format names must be non-empty strings, got {name!r}")
    if isinstance(methods, (str, bytes)):
        raise AnalysisError(
            "methods must be a collection of method names, not a string"
        )
    try:
        method_list = tuple(methods)
    except TypeError as exc:
        raise AnalysisError(
            f"methods must be iterable, got {type(methods).__name__}"
        ) from exc
    if not method_list:
        raise AnalysisError("methods must not be empty")
    for name in method_list:
        if not isinstance(name, str) or not name:
            raise AnalysisError(f"method names must be non-empty strings, got {name!r}")
    if not isinstance(tool_version, str) or not tool_version:
        raise AnalysisError(
            f"tool_version must be a non-empty string, got {tool_version!r}"
        )
    if not isinstance(model_fingerprint, str) or not model_fingerprint:
        raise AnalysisError(
            f"model_fingerprint must be a non-empty string, got {model_fingerprint!r}"
        )
    # The three measurement-shape inputs.  They decide which token blocks every
    # cached score was measured over, and the corpus manifest does not move
    # when only the requested sample count does -- so leaving them out would let
    # a resumed run difference scores from one measurement set against
    # baselines from another.
    for name, value in (
        ("nsamples", nsamples),
        ("seq_len", seq_len),
        ("cali_bsz", cali_bsz),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise AnalysisError(f"{name} must be a positive int, got {value!r}")
    if not isinstance(device, str) or not device.strip():
        raise AnalysisError(f"device must be a non-empty string, got {device!r}")
    if not isinstance(hooks, Mapping):
        raise AnalysisError(f"hooks must be a mapping, got {type(hooks).__name__}")
    if not hooks:
        raise AnalysisError("hooks must not be empty")
    for name, digest in hooks.items():
        if not isinstance(name, str) or not name:
            raise AnalysisError(f"hook names must be non-empty strings, got {name!r}")
        if not isinstance(digest, str) or not digest:
            raise AnalysisError(
                f"hook digest for {name!r} must be a non-empty string, got {digest!r}"
            )
    canonical = {
        "cali_bsz": cali_bsz,
        "data_manifest": dict(data_manifest),
        "device": device,
        "formats": sorted(format_list),
        "hooks": dict(hooks),
        "methods": sorted(method_list),
        "model_fingerprint": model_fingerprint,
        "nsamples": nsamples,
        "seed": seed,
        "seq_len": seq_len,
        "tool_version": tool_version,
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _state_path(output_dir: str | Path) -> Path:
    """Return the state file inside ``output_dir``."""
    return Path(output_dir) / STATE_FILE_NAME


def save_state(
    output_dir: str | Path, fingerprint: str, completed: Mapping[str, Any]
) -> None:
    """Write the resume state atomically under ``output_dir``.

    ``completed`` is the orchestrator's own bookkeeping -- the finished
    units per score and format, the stages already measured -- and is stored
    opaquely; this module only guarantees the discipline around it. The
    write goes to a sibling temporary file and is moved into place with
    :func:`os.replace`, so a kill in the middle can leave the previous state
    but never a truncated one.

    Raises:
        AnalysisError: the fingerprint is not a non-empty string,
            ``completed`` is not a mapping, or ``completed`` holds something
            JSON cannot represent.
    """
    if not isinstance(fingerprint, str) or not fingerprint:
        raise AnalysisError(
            f"fingerprint must be a non-empty string, got {fingerprint!r}"
        )
    if not isinstance(completed, Mapping):
        raise AnalysisError(
            f"completed must be a mapping, got {type(completed).__name__}"
        )
    path = _state_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"completed": completed, "fingerprint": fingerprint}
    try:
        text = json.dumps(document, sort_keys=True)
    except TypeError as exc:
        raise AnalysisError(
            f"the resume state must be JSON-serializable: {exc}"
        ) from exc
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def load_state(output_dir: str | Path, fingerprint: str) -> Mapping[str, Any] | None:
    """Return the completed bookkeeping when the state matches, else ``None``.

    Every way a state file can fail to be *this* run's state reads the same:
    absent, unreadable, truncated, not JSON, missing a fingerprint, or a
    fingerprint that disagrees with the request. A mismatch is discarded
    (``None``) and the rerun overwrites the file as it progresses, which is
    also why ``None`` never deletes anything: a *resumed* run writes the same
    file,
    and a *discarded* run replaces it.

    Raises:
        AnalysisError: the fingerprint is not a non-empty string.
    """
    if not isinstance(fingerprint, str) or not fingerprint:
        raise AnalysisError(
            f"fingerprint must be a non-empty string, got {fingerprint!r}"
        )
    try:
        text = _state_path(output_dir).read_text(encoding="utf-8")
    # ``UnicodeDecodeError`` is a ``ValueError``, not an ``OSError``: a state
    # file containing invalid bytes read the same as one that is not JSON, and
    # that is what this function promises for every unreadable state.
    except (OSError, UnicodeDecodeError):
        return None
    try:
        document = json.loads(text)
    except ValueError:
        return None
    if not isinstance(document, dict):
        return None
    if document.get("fingerprint") != fingerprint:
        return None
    completed = document.get("completed")
    if not isinstance(completed, dict):
        return None
    return completed


def clear_state(output_dir: str | Path) -> None:
    """Delete the resume state; a finished run leaves nothing behind.

    A missing file -- or a missing directory -- is success here: a normal
    completion deletes the state, and a second completion of the same request
    must not fail on a file the first one already removed.
    """
    try:
        _state_path(output_dir).unlink()
    except FileNotFoundError:
        return
