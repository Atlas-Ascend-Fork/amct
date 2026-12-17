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

"""Every threshold, vocabulary and default of the sensitivity analysis.

These names are the contract between the measurement code, the JSON report and
the HTML renderer, so they live in one module instead of being scattered across
call sites: a value that appears in the report's ``config.thresholds`` block must
be the same object the scoring code compared against.  The module deliberately
depends on the standard library only, which keeps it loadable by the packaging
and annotation gates without pulling in torch or transformers.

Measured values appear in this module and nowhere else in the package.  They
are one set of numbers, measured once, under one protocol:

    models      Qwen3-0.6B (112 units) and Qwen3-8B (144 units)
    corpus      wikitext-2, 65536 measured tokens
    quantization  direct quant: no PTQ, no calibration pass; int weights
                 per-channel absmax, activations per-token dynamic
    device      Ascend 950PR

Every comment below quotes numbers from that set so a reader can see why a
threshold sits where it does.  A caller-side module restating one of them
would be a second copy to keep in sync -- and the numbers do move when the
protocol moves -- so those modules name the reasoning without the digits.
"""

from __future__ import annotations

# --- decision thresholds (published verbatim in the report) -----------------

# Minimum Spearman rank correlation for the cheap probe to be trusted.
PROBE_RANK_CORR = 0.9

# Maximum relative deviation of the probe score from the measured score.
#
# The denominator is ``max(|measured|, sigma)``, and ``sigma`` is the
# per-format noise floor -- the standard error of the whole-set delta.  The
# two are therefore coupled: a tighter sigma makes this criterion stricter
# for every unit whose measured gain sits near the floor, and can turn a
# format that previously reconciled into one that switches to full
# measurement.  The value is calibrated against the sigma convention as it
# stands; changing that convention (or ``NOISE_REPEATS``) means re-checking
# this mark, and ``test_the_probe_floor_is_the_relative_error_denominator_and_sigma_drives_it``
# in ``tests/unit_test/experimental/analysis/test_probe.py`` pins the coupling.
PROBE_REL_ERR = 0.3

# Loss increase (nats) past which a format is reported as degraded.
# Judged on the per-format ``all_quant_loss``, never on an individual score;
# ``exp(0.5)`` is a perplexity multiplier of ~1.65.  It also drives the
# monotonicity check.  It is a fact about the model, not a verdict on the
# ranking: losses run 0.019 to 8.956 nat with the scores additive throughout,
# so usability is judged by ``UNATTRIBUTABLE_AMPLIFICATION`` instead.
COLLAPSE_LOSS = 0.5

# The block the report publishes as ``config.thresholds``.
THRESHOLDS = {
    "probe_rank_corr": PROBE_RANK_CORR,
    "probe_rel_err": PROBE_REL_ERR,
    "collapse_loss": COLLAPSE_LOSS,
}

# Abscissae of the endpoint-weighted two-node rule on ``[0, 1]``.
# ``approx_harm`` has to stand in for ``exempt_gain``, which is defined at the
# fully quantized end of the path, so the rule must sample that endpoint; a
# rule that samples the middle answers a different question.  Measured
# Spearman against the fully measured reports is 0.841 / 0.842 against
# 0.691 / 0.754 for Gauss-Legendre, at the same two forwards per unit.
T_NODES = (0.3333333333333333, 1.0)

# Weights that pair one-to-one with :data:`T_NODES`; they sum to one.
# The endpoint carries the larger weight because it is also the ranking score.
# The weighted sum still overshoots the whole-model delta by about 2x -- the
# endpoint slope overstates a concave path -- which
# :func:`~amct_pytorch.experimental.analysis.pipeline.rescale_approx` divides
# back out against the measured ``all_quant_loss``; that changes no ranking.
T_WEIGHTS = (1.0 / 3.0, 2.0 / 3.0)

# --- run defaults ------------------------------------------------------------

# Number of spot-checked units the approx/full reconciliation samples.
# Drawn by stratified random sampling over each format's ``approx_harm``
# quantiles so the whole score range is covered, with one shared union across
# formats.  Stratified is right for judging the approximation but wrong for
# the protect set, which sits at the top of the ranking; ``REFINE_UNITS``
# covers that separately.
PROBE_UNITS = 8

# Number of top-ranked units measured so the recommendation rests on facts.
# The approximation ranks well but estimates the amplitude at about half its
# measured value, so a protect list built from it understates what protecting
# buys.  ``0`` disables the refinement.
REFINE_UNITS = 32

# The two rankings the report publishes, per unit and per format.
# ``exempt_gain`` asks "put this unit back in the fully quantized model": the
# right question while the model works, the wrong one once it is destroyed,
# where restoring one layer repairs nothing.  ``solo_harm`` is measured against
# the float model and does not degrade that way.  Measured recovery at K=28:
# W4A8 favours ``exempt_gain`` (70.1% / 67.4%), W4A4 favours ``solo_harm``
# (60.8% / 40.1%).  No rule separates the cases, so both are published.
RANKING_BASIS_EXEMPT = "exempt_gain"
RANKING_BASIS_SOLO = "solo_harm"

# ``all_quant_loss / sum(solo_harm)`` past which per-unit scores stop
# describing the whole.  Near 1 the unit scores account for the measured loss;
# far above 1 the loss is dominated by interactions and no ranking built from
# them describes the deployment.  Measured 0.83 / 1.03 / 1.13 / 1.30 / 3.85 --
# one continuous run, so the mark sits above the largest rather than between
# two clusters.  No format has crossed it; it is a guard, not a fitted value.
UNATTRIBUTABLE_AMPLIFICATION = 4.0

# Residual at and above which ``additivity_check`` publishes ``red``: the same
# mark as ``UNATTRIBUTABLE_AMPLIFICATION`` in the units the report publishes,
# ``|amplification - 1|``.  Measured residuals run 0.03 to 2.85.
ADDITIVITY_RESIDUAL_LIMIT = UNATTRIBUTABLE_AMPLIFICATION - 1.0

# Forward repeats used to estimate the measurement noise floor.
#
# The full-quantization baseline of each format is re-run this many times over
# different measurement batches; the standard error of the per-slice delta
# means (their standard deviation divided by the square root of this count) is
# the noise floor ``sigma``.  The division puts the floor on the same scale as
# the published scores, which are means over the whole measurement set.  It
# bounds the denominator of the probe relative error and decides whether a MoE
# unit is ``routing_noise_dominant`` -- so the repeat count changes both
# flags and the probe verdict through sigma, not only the smoothness of the
# estimate.
NOISE_REPEATS = 8

# Samples per forward batch of the measurement and approximation passes.
#
# The mixed path halves a batch and retries when one forward plus backward does
# not fit, so this is a starting size rather than a hard requirement.
CALI_BSZ = 4

# Measurement samples drawn from the ``eval/`` corpus for one run.
#
# The same count and the same truncation serve the approximation pass and the
# full measurement pass, which is what makes their scores directly comparable.
NSAMPLES = 128

# Token length every measurement sample is truncated or padded to.
SEQ_LEN = 4096

# --- quantization formats ---------------------------------------------------

# Formats measured when the user does not name any.
DEFAULT_FORMATS = ("W4A4",)

# The model families this analysis has been verified end to end.
#
# Being registered in ``MODEL_REGISTRY`` only means an adapter can build the
# model; it does not mean the model survives the four measurement legs this
# analysis runs (float / solo / full / exempt).  Only ``qwen3`` (dense) has
# been measured so far -- the numbers in this module and in the README come
# from Qwen3-0.6B and Qwen3-8B.  A registered-but-unverified architecture is
# refused with ``model_not_registered`` instead of being measured into a
# report that nobody has ever read a plausible number from.
#
# Adding a family is two things: measure it, then name it here and in the
# README's ``model`` row.
ANALYSIS_SUPPORTED_MODELS = frozenset({"qwen3"})

# --- analysis units ---------------------------------------------------------

# Unit kinds, in the order units are emitted per block.
UNIT_KINDS = (
    "qkv",
    "o",
    "gate_up",
    "down",
    "moe",
    "mla",
    "lm_head",
    "linear_attn",
    "other",
)

# --- flags and advice -------------------------------------------------------

# Every flag a unit score can carry, in report order.
FLAG_NAMES = (
    "below_noise_floor",
    "fake_safe",
    "negative_harm",
    "unstable",
    "approx_only",
    "monotonicity_violation",
    "routing_noise_dominant",
)

ADVICE_PROTECT = "protect"
ADVICE_FREE = "free"
ADVICE_CAUTION = "caution"
# Closed advice vocabulary of the report's ``advice`` field.
ADVICE_VALUES = (ADVICE_PROTECT, ADVICE_FREE, ADVICE_CAUTION)

SOURCE_MEASURED = "measured"
# Where a unit's score came from.
SOURCE_APPROX_FILLED = "approx_filled"

ADDITIVITY_VERDICT_GREEN = "green"
ADDITIVITY_VERDICT_RED = "red"
# Global additivity verdicts; ``collapsed`` short-circuits the other two.
ADDITIVITY_VERDICT_COLLAPSED = "collapsed"

# --- measurement discipline ---------------------------------------------------

# Consecutive units whose ``exempt_gain`` may fall below ``-sigma``.
# A run of them means the exempt measurement is systematically inverted, and
# the format aborts with ``snapshot_restore_failed``.  It counts units, not
# samples.
NEGATIVE_BATCH_LEN = 4

# Share of negative ``exempt_gain`` values tolerated within one format.
# The second half of the same sentinel: at or above this fraction the gains
# are systematically inverted and the run aborts rather than publishing them.
NEGATIVE_RATIO = 0.25

# Share of comparable format pairs allowed to invert before the run aborts.
# Compared only between formats that form a partial order in both bit widths;
# each inversion flags that pair, and at or above this share the whole
# measurement is discarded with ``measurement_unstable``.
MONOTONICITY_VIOLATION_RATIO = 0.25

# --- sigma multipliers ------------------------------------------------------

# ``solo_harm`` below this multiple of ``sigma_layer`` makes a ratio ``null``.
# ``amp_ratio`` divides by ``solo_harm``, so below ``0.5 * sigma`` the
# denominator is indistinguishable from zero and the ratio would only amplify
# noise.  With ``AMP_RATIO_UNSTABLE_SIGMA`` this forms one grey band.
AMP_RATIO_NULL_SIGMA = 0.5

# ``solo_harm`` below this multiple of ``sigma_layer`` makes a ratio unstable.
# The ratio is still published but carries ``unstable``; below
# ``AMP_RATIO_NULL_SIGMA`` it becomes ``null``.
AMP_RATIO_UNSTABLE_SIGMA = 2.0

# ``amp_ratio`` at or above which a low ``solo_harm`` makes a unit fake-safe.
# Three gates on three quantities: ``amp_ratio >= 2``,
# ``solo_harm < 2 * sigma_layer``, ``exempt_gain >= 2 * sigma_layer`` -- the
# first two say "harmless alone", the third that the gain is real.  Gating on a
# *large* solo harm instead would contradict the flag and, with ``amp_ratio``
# nulled below ``0.5 * sigma``, make it unreachable.  Never observed: the
# largest measured gain is 0.0307 against a gate of 0.132.
FAKE_SAFE_AMP_RATIO = 2.0

# ``exempt_gain`` below this multiple of ``sigma_layer`` marks an MoE entry.
# An MoE layer's floor is the layer-wise maximum of repeat variance, which also
# absorbs top-k routing flips.  Below it the gain is not attributable to
# quantization: the entry carries ``routing_noise_dominant``, its gain is kept
# as a ranking hint only, and its advice is forced to ``caution``.
ROUTING_DOMINANT_SIGMA = 2.0

# Quantile used to derive the default ``protect_gain`` threshold.
# With ``protect_gain=None`` each format's threshold is this quantile of its
# own measured gains; a scalar passed by the caller overrides every format.
# Whichever took effect is published per format in ``config.protect_gain``.
PROTECT_GAIN_QUANTILE = 0.75

# --- methods and modes ------------------------------------------------------

DEFAULT_METHODS = ("approx", "full")
# The two measurement methods and how each may be satisfied.
# ``approx`` may fill remaining gains when the probe agrees, tagged
# ``approx_filled``; ``full`` always measures, tagged ``measured``, and is
# never filled from the approximation.
VALID_METHODS = frozenset({"approx", "full"})

# Mode marker of the layer-resident run used for oversized models.
# Written to ``run.mode_switched`` when the model cannot stay resident.  In
# this mode ``approx`` cannot run, every gain is measured, and any approximate
# score or probe verdict already computed is voided.
MODE_BLOCKWISE = "blockwise"

# Resume state written under ``output_dir``, kept for any mode.
# Holds the completed entries, the cached baseline positions and the input
# fingerprint.  A resuming call continues only on a matching fingerprint; a
# finished run deletes the file.
STATE_FILE_NAME = ".analysis_state.json"

# --- the corpus -------------------------------------------------------------

# The one subdirectory a corpus directory must hold.  The measurement never
# learns anything from a calibration pass (direct quantization derives every
# scale from the tensor it is handed), so a second role would be a directory
# the user has to create and the analysis never opens.
EVAL_ROLE = "eval"

# Prefix of every digest published in the run manifest.
MANIFEST_PREFIX = "sha256:"
