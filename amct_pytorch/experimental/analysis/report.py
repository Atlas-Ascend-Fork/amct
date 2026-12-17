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

"""The report document: derived quantities, flags, advice, JSON.

This module turns the raw per-unit scores of
:mod:`amct_pytorch.experimental.analysis.measure` and the probe verdicts of
:mod:`amct_pytorch.experimental.analysis.probe` into the document a user reads. It
computes nothing that requires a model or a corpus: every number here is a
function of numbers already measured, which is what makes the report layer
testable on toy data and the derivation rules reviewable in one place.

What lives here, in the order it is derived:

* Derived globals. :func:`completeness_of` is "sum of exempt gains over the
  full-quantization loss"; :func:`additivity_verdict_of` maps a residual to
  green/red and short-circuits to ``collapsed`` first, because a collapsed
  format has no additivity statement worth reading -- the collapse check
  runs before the verdict.
* Flags. :func:`unit_flags` reads the per-format scores of one unit and the
  layer sigma and emits every flag, in report order. The
  sigma resolution rule -- per-layer when the layer is listed, global
  otherwise -- is stated once in :func:`sigma_for` and every flag reads
  through it, so the flags cannot drift apart on which sigma they consulted.
* Advice. :func:`advise_unit` is the ordered three-rule table (protect,
  free, caution) with the guard clauses the same section adds: ``lm_head``
  is never advised, an ``approx_filled`` gain caps at ``caution``, a
  routing-dominated unit is always ``caution``, and a ``negative_harm``
  unit never protects.
* The threshold. :func:`protect_gain_of` derives the per-format upper
  quartile when the caller passed ``None`` and passes an explicit scalar
  through to every format, published per format in ``config.protect_gain``.
* Ranking. :func:`rank_by_exempt_gain` ranks measured and approx-filled
  entries together (an approx-filled rank is an inherited estimate; the
  consumer filters by source when that matters) and leaves the entry null
  where the format holds no score at all.
* Assembly. :func:`build_report` produces the JSON-ready mapping;
  :func:`write_report` lands it under ``output_dir``. The HTML summary page
  is a view over the same JSON and is rendered from what lands there.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from amct_pytorch.experimental.analysis.constants import (
    ADDITIVITY_VERDICT_COLLAPSED,
    ADDITIVITY_VERDICT_GREEN,
    ADDITIVITY_VERDICT_RED,
    ADVICE_CAUTION,
    ADVICE_FREE,
    ADVICE_PROTECT,
    AMP_RATIO_NULL_SIGMA,
    AMP_RATIO_UNSTABLE_SIGMA,
    FAKE_SAFE_AMP_RATIO,
    PROTECT_GAIN_QUANTILE,
    ROUTING_DOMINANT_SIGMA,
    SOURCE_APPROX_FILLED,
    SOURCE_MEASURED,
    THRESHOLDS,
    UNIT_KINDS,
)
from amct_pytorch.experimental.analysis.errors import AnalysisError

# The JSON artifact a finished run leaves under ``output_dir``.
REPORT_FILE_NAME = "sensitivity_report.json"


def _finite(value: object, name: str) -> float:
    """Validate one number and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise AnalysisError(f"{name} must be finite, got {number!r}")
    return number


# --- derived globals -----------------------------------------------------------


def completeness_of(exempt_sum: float, all_quant_loss: float) -> float | None:
    """Return ``exempt_sum / all_quant_loss``, or ``None`` when undefined.

    Completeness is read as a direction, not a precise ratio, and is
    published per format. It is undefined when the format's
    full-quantization loss is zero (nothing was lost, so no share of the
    loss can be attributed) or when no exempt gain exists at all; both
    publish ``None`` rather than a division result, because ``0/0`` is not
    "complete", it is "nothing to be complete about".

    A *negative* ``all_quant_loss`` publishes ``None`` for the same reason:
    the quantized model scored marginally better than the float one, which
    is what a loss below the measurement noise floor looks like, and no
    share of a negative loss can be attributed to the units either.  The
    number itself stays in ``summary.global.all_quant_loss`` for the reader
    to see; refusing to divide by it must not invalidate the rest of a run
    that measured every unit successfully.

    Raises:
        AnalysisError: either argument is not a finite number.
    """
    total = _finite(exempt_sum, "exempt_sum")
    loss = _finite(all_quant_loss, "all_quant_loss")
    if loss <= 0.0:
        return None
    return total / loss


def additivity_verdict(
    *, collapsed: bool, threshold: float, residual: float | None
) -> str | None:
    """Return the additivity verdict from the residual and its threshold.

    ``threshold`` is the residual at and above which the format counts as
    ``red`` -- interactions dominate and the per-unit sums must not be
    added up naively. Below it the format is ``green``: the sums track the
    measured losses well enough that a budget allocated by summing scores
    is allocated by real numbers.

    Raises:
        AnalysisError: ``threshold`` is not a finite non-negative number,
            or ``residual`` is given but is not a finite number.
    """
    if collapsed:
        return ADDITIVITY_VERDICT_COLLAPSED
    limit = _finite(threshold, "threshold")
    if limit < 0.0:
        raise AnalysisError(f"threshold must not be negative, got {limit!r}")
    if residual is None:
        return None
    value = _finite(residual, "residual")
    return ADDITIVITY_VERDICT_RED if value >= limit else ADDITIVITY_VERDICT_GREEN


# --- the layer sigma -------------------------------------------------------------


def sigma_for(
    layer_idx: int | None, per_layer: Mapping[str, float], global_sigma: float
) -> float:
    """Return the sigma a unit of ``layer_idx`` is judged against.

    The rule every flag reads: the layer's own entry when ``per_layer``
    lists one, the global floor otherwise.
    ``per_layer`` keys are the decimal layer index (the report publishes
    them as JSON object keys, hence strings), and a ``layer_idx`` of
    ``None`` -- a unit outside every block, ``lm_head`` -- always falls
    back to the global floor.

    Raises:
        AnalysisError: ``global_sigma`` is not a finite non-negative
            number, or a per-layer entry is not one.
    """
    floor = _finite(global_sigma, "global_sigma")
    if floor < 0.0:
        raise AnalysisError(f"global_sigma must not be negative, got {floor!r}")
    if layer_idx is None:
        return floor
    key = str(layer_idx)
    if key in per_layer:
        value = _finite(per_layer[key], f"per_layer[{key!r}]")
        if value < 0.0:
            raise AnalysisError(
                f"per_layer[{key!r}] must not be negative, got {value!r}"
            )
        return value
    return floor


# --- flags ----------------------------------------------------------------------


def _flags_entry(name: str, fmt: str | None) -> dict[str, str]:
    """Return one report ``flags[]`` entry."""
    if fmt is None:
        return {"name": name}
    return {"name": name, "format": fmt}


def monotonicity_flag(pair: str) -> dict[str, str]:
    """Return the flag entry for one inverted format pair.

    The key is ``pair``, not ``format``: every other entry's ``format`` is a
    single format identifier, and putting ``"W4A4<W8A8"`` under the same key
    would put two value domains in one field -- a reader filtering entries by
    ``format == "W4A4"`` would silently miss the pair and could not compare
    the field's values across entries.
    """
    if not isinstance(pair, str) or not pair:
        raise AnalysisError(f"pair must be a non-empty string, got {pair!r}")
    return {"name": "monotonicity_violation", "pair": pair}


def unit_flags(
    *,
    kind: str,
    solo_harm: float | None,
    exempt_gain: float | None,
    exempt_source: str | None,
    amp_ratio: float | None,
    sigma_layer: float,
    format_name: str | None = None,
) -> list[dict[str, str]]:
    """Return every flag one unit carries under one format.

    The flags in report order, each reading the same
    :func:`sigma_for`-resolved ``sigma_layer``:

    * ``below_noise_floor`` -- the score the consumer reads first
      (``exempt_gain`` when present, ``solo_harm`` otherwise) sits under
      the layer floor;
    * ``fake_safe`` -- the ratio reached
      :data:`~amct_pytorch.experimental.analysis.constants.FAKE_SAFE_AMP_RATIO`
      while the solo harm stayed under ``2 * sigma`` (nothing about the unit
      alone says "protect me") and the exempt gain cleared ``2 * sigma``
      (the harm it carries in the fully quantized model is real);
    * ``negative_harm`` -- the solo harm fell below ``-sigma`` and was kept
      as-is (this function does not zero it; :func:`apply_negative_sentinel`
      already did or did not, and the flag describes what survived);
    * ``unstable`` -- the solo harm sits in the amp-ratio grey band
      ``[0.5 * sigma, 2 * sigma)``;
    * ``approx_only`` -- the exempt gain was filled in by the approximation
      rather than measured;
    * ``routing_noise_dominant`` -- an MoE unit whose exempt gain stays
      under ``2 * sigma``, where the routing flips own the number.

    ``monotonicity_violation`` is deliberately not emitted here.  It is a
    property of a format *pair*, not of the format this call is judging:
    emitting it inside the per-format loop produced the same entry once per
    measured format and tagged it with a sigma that had nothing to do with
    the pair.  The pipeline emits it once per inverted pair, through
    :func:`monotonicity_flag`, under the ``pair`` key -- never under
    ``format``, whose value domain is a single format identifier everywhere
    else in the report.

    ``format_name`` tags every entry with the format it was judged under.
    Flags are per unit per format, and a report that
    measured two formats concatenates their flags into one list: without the
    tag a reader cannot tell which sigma a ``below_noise_floor`` was read
    against, and two formats of one run routinely have very different noise
    floors -- their entries would look identical but mean different things.
    ``None`` keeps the untagged
    shape, which is what the single-format callers and the toy tests use.

    Raises:
        AnalysisError: any score is neither a number nor ``None``,
            ``exempt_source`` is not a known source, ``kind`` is not a unit
            kind, the sigma is invalid, or ``format_name`` is not a
            non-empty string when given.
    """
    if format_name is not None and (
        not isinstance(format_name, str) or not format_name
    ):
        raise AnalysisError(
            f"format_name must be a non-empty string or None, got {format_name!r}"
        )

    def entry(name: str, fmt: str | None = None) -> dict[str, str]:
        """Return one flag entry, tagged with this format unless already so."""
        return _flags_entry(name, fmt if fmt is not None else format_name)

    floor = _finite(sigma_layer, "sigma_layer")
    if floor < 0.0:
        raise AnalysisError(f"sigma_layer must not be negative, got {floor!r}")
    if kind not in UNIT_KINDS:
        raise AnalysisError(
            f"kind must be one of {', '.join(UNIT_KINDS)}, got {kind!r}"
        )
    solo = None if solo_harm is None else _finite(solo_harm, "solo_harm")
    gain = None if exempt_gain is None else _finite(exempt_gain, "exempt_gain")
    ratio = None if amp_ratio is None else _finite(amp_ratio, "amp_ratio")
    if exempt_source is not None and exempt_source not in (
        SOURCE_MEASURED,
        SOURCE_APPROX_FILLED,
    ):
        raise AnalysisError(
            f"exempt_source must be '{SOURCE_MEASURED}' or "
            f"'{SOURCE_APPROX_FILLED}' or None, got {exempt_source!r}"
        )
    flags: list[dict[str, str]] = []
    if gain is not None and gain < floor:
        flags.append(entry("below_noise_floor"))
    elif gain is None and solo is not None and solo < floor:
        flags.append(entry("below_noise_floor"))
    if ratio is not None and solo is not None and gain is not None:
        # ``fake_safe`` is "harmless alone, harmful together", and both halves
        # are gates on a different quantity:
        #
        # * harmless alone -- the unit's own harm sits inside the grey band,
        #   so nothing about it alone says "protect me";
        # * harmful together -- the gain it carries in the fully quantized
        #   model clears the noise floor, so the amplification is real.
        #
        # Gating "harmless alone" on a *large* solo harm would invert the
        # flag's meaning, and since ``amp_ratio`` is already nulled below
        # ``0.5 * sigma`` the two gates could never hold together -- the flag
        # would be unreachable rather than merely rare.
        if (
            ratio >= FAKE_SAFE_AMP_RATIO
            and solo < AMP_RATIO_UNSTABLE_SIGMA * floor
            and gain >= AMP_RATIO_UNSTABLE_SIGMA * floor
        ):
            flags.append(entry("fake_safe"))
    if solo is not None and solo < -floor:
        flags.append(entry("negative_harm"))
    if solo is not None and (
        AMP_RATIO_NULL_SIGMA * floor <= solo < AMP_RATIO_UNSTABLE_SIGMA * floor
    ):
        flags.append(entry("unstable"))
    if exempt_source == SOURCE_APPROX_FILLED:
        flags.append(entry("approx_only"))
    if kind == "moe" and gain is not None:
        if gain < ROUTING_DOMINANT_SIGMA * floor:
            flags.append(entry("routing_noise_dominant"))
    return flags


# --- the protect threshold --------------------------------------------------------


def protect_gain_of(
    gains_by_format: Mapping[str, Sequence[float | None]],
    explicit: float | None = None,
) -> dict[str, float]:
    """Return the per-format protect threshold that took effect.

    ``explicit=None`` derives the threshold per format from the measured
    gains: the upper quartile (PROTECT_GAIN_QUANTILE) of the non-``None``
    values. The quartile is the default because it scales with the format's
    own loss magnitude -- two formats' gains routinely differ by
    an order of magnitude, and one shared threshold would declare the
    low-harm format almost entirely protect and the high-harm format
    almost entirely not. An explicit scalar overrides every format
    identically: per-format defaults, one scalar for all when the caller
    insists.

    A format with no measured gains resolves to ``0.0``: nothing measured
    means nothing can reach any threshold, and publishing ``None`` would
    make ``advice`` undefined for the whole format when it is merely
    unachievable.

    Raises:
        AnalysisError: the mapping is not a mapping of sequences of
            numbers-or-None, or ``explicit`` is not a finite number.
    """
    if explicit is not None:
        value = _finite(explicit, "protect_gain")
        if not isinstance(gains_by_format, Mapping):
            raise AnalysisError(
                "gains_by_format must be a mapping, got "
                f"{type(gains_by_format).__name__}"
            )
        return {fmt: value for fmt in sorted(gains_by_format)}
    if not isinstance(gains_by_format, Mapping):
        raise AnalysisError(
            f"gains_by_format must be a mapping, got {type(gains_by_format).__name__}"
        )
    result: dict[str, float] = {}
    for fmt in sorted(gains_by_format):
        gains = gains_by_format[fmt]
        if isinstance(gains, (str, bytes)):
            raise AnalysisError(
                f"gains of format {fmt!r} must be a sequence, not a string"
            )
        try:
            values = tuple(gains)
        except TypeError as exc:
            raise AnalysisError(
                f"gains of format {fmt!r} must be iterable, got {type(gains).__name__}"
            ) from exc
        numbers = [
            _finite(item, f"gains of format {fmt!r}")
            for item in values
            if item is not None
        ]
        if not numbers:
            result[fmt] = 0.0
            continue
        ordered = sorted(numbers)
        # Linear interpolation on the (n-1) scale: the quartile of a
        # 4-entry list sits between its 3rd and 4th values, and the
        # exclusive "upper quartile" reading of a 2-entry list would jump
        # to the top value and protect half the units by construction.
        position = PROTECT_GAIN_QUANTILE * (len(ordered) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            result[fmt] = ordered[lower]
        else:
            weight = position - lower
            result[fmt] = ordered[lower] * (1.0 - weight) + ordered[upper] * weight
    return result


# --- advice ------------------------------------------------------------------------


def advise_unit(
    *,
    kind: str,
    exempt_gain: float | None,
    exempt_source: str | None,
    solo_harm: float | None,
    protect_gain: float,
    sigma_layer: float,
    routing_dominant: bool,
) -> str | None:
    """Return the advice of one unit under one format.

    The ordered rules, first hit wins, with the guard clauses evaluated
    before any rule fires:

    1. ``lm_head`` publishes ``None`` -- its scores are for cross-checking
       only and its advice column stays empty.
    2. A routing-dominated unit is ``caution`` whatever the numbers say:
       the exempt gain is noise-owned, and any protect conclusion drawn
       from it would be noise-driven.
    3. An ``approx_filled`` gain caps at ``caution``: an estimate is not a
       protection decision.
    4. ``protect`` when the measured gain is positive and reaches the
       format's threshold, and the solo harm is not significantly negative --
       a unit whose quantization helps the loss is not one to keep in high
       precision on the gain's say-so.  The positivity half is not implied by
       the threshold: the default threshold is the format's upper quartile,
       which is *negative* whenever most units recover nothing (a collapsed
       format), and a negative threshold on its own would then call the
       least-bad of a set of harmful units ``protect``.
    5. ``free`` when neither context measures harm above the floor.
    6. Everything else is ``caution``.

    The guard clauses are ordered by how wrong each mistake is: an
    ``approx_filled`` protect (acting on an estimate) is worse than a
    missed protect (the gain was real but under the threshold), which is
    why the source check precedes the threshold comparison.

    Raises:
        AnalysisError: any input is malformed (wrong type, non-finite
            number, unknown source, unknown kind, negative sigma).
    """
    if kind not in UNIT_KINDS:
        raise AnalysisError(
            f"kind must be one of {', '.join(UNIT_KINDS)}, got {kind!r}"
        )
    floor = _finite(sigma_layer, "sigma_layer")
    if floor < 0.0:
        raise AnalysisError(f"sigma_layer must not be negative, got {floor!r}")
    threshold = _finite(protect_gain, "protect_gain")
    gain = None if exempt_gain is None else _finite(exempt_gain, "exempt_gain")
    solo = None if solo_harm is None else _finite(solo_harm, "solo_harm")
    if exempt_source is not None and exempt_source not in (
        SOURCE_MEASURED,
        SOURCE_APPROX_FILLED,
    ):
        raise AnalysisError(
            f"exempt_source must be '{SOURCE_MEASURED}' or "
            f"'{SOURCE_APPROX_FILLED}' or None, got {exempt_source!r}"
        )
    if kind == "lm_head":
        return None
    if routing_dominant:
        return ADVICE_CAUTION
    if exempt_source == SOURCE_APPROX_FILLED:
        return ADVICE_CAUTION
    negative = solo is not None and solo < -floor
    if (
        gain is not None
        and exempt_source == SOURCE_MEASURED
        and gain > 0.0
        and gain >= threshold
        and not negative
    ):
        return ADVICE_PROTECT
    if solo is not None and gain is not None and solo < floor and gain < floor:
        return ADVICE_FREE
    return ADVICE_CAUTION


# --- ranking ------------------------------------------------------------------------


def rank_by_scores(
    scores: Mapping[str, Mapping[str, float | None]],
    *,
    label: str = "score",
) -> dict[str, dict[str, int | None]]:
    """Rank the units by any per-format score inside every format.

    Rank 1 is the largest score.  Measured and approx-filled entries are
    ranked together -- an approx-filled rank inherits the estimate's
    credibility and the consumer filters by source where that matters; the
    report does not pre-filter, because a pre-filtered ranking would silently
    renumber the measured units and break comparability between two reports of
    the same run.  A format holding no score for a unit publishes ``None`` for
    it; ties share the better (numerically smaller) rank, the convention
    competition ranking uses, so two equal top scores both rank 1 and the
    next ranks 3.

    ``label`` only names the quantity in error messages; the ranking itself is
    the same for anything scored "bigger is more important".

    Raises:
        AnalysisError: the structure is not a mapping of mappings of
            numbers-or-None.
    """
    if not isinstance(scores, Mapping):
        raise AnalysisError(f"scores must be a mapping, got {type(scores).__name__}")
    table: dict[str, dict[str, float | None]] = {}
    formats: set[str] = set()
    for unit, row_scores in scores.items():
        if not isinstance(unit, str) or not unit:
            raise AnalysisError(f"unit names must be non-empty strings, got {unit!r}")
        if not isinstance(row_scores, Mapping):
            raise AnalysisError(
                f"scores of unit {unit!r} must be a mapping, "
                f"got {type(row_scores).__name__}"
            )
        row: dict[str, float | None] = {}
        for fmt, value in row_scores.items():
            if value is None:
                row[fmt] = None
            else:
                row[fmt] = _finite(value, f"{label} of {unit!r}")
            formats.add(fmt)
        table[unit] = row
    ranking: dict[str, dict[str, int | None]] = {
        unit: {fmt: None for fmt in sorted(formats)} for unit in table
    }
    for fmt in sorted(formats):
        scored = [
            (value, unit)
            for unit, row in table.items()
            if (value := row.get(fmt)) is not None
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        position = 0
        previous: float | None = None
        for index, (value, unit) in enumerate(scored, start=1):
            if previous is None or value != previous:
                position = index
                previous = value
            ranking[unit][fmt] = position
    return ranking


def rank_by_exempt_gain(
    gains: Mapping[str, Mapping[str, float | None]],
) -> dict[str, dict[str, int | None]]:
    """Rank the units by exempt gain inside every format.

    Kept as its own name because that is what the report publishes and what
    every consumer already reads.  Which score a *consumer* should act on
    depends on the format, and the report deliberately does not decide:
    both rankings ship and the choice is left to the caller.  On the
    measured formats the healthiest one favours `exempt_gain` and the
    collapsed ones favour `solo_harm`, but no rule separates them.
    """
    return rank_by_scores(gains, label="exempt_gain")


# --- assembly ------------------------------------------------------------------------


def build_report(
    *,
    model_name: str,
    model_fingerprint: str,
    formats: Sequence[str],
    methods: Sequence[str],
    protect_gain: Mapping[str, float],
    seed: int,
    run: Mapping[str, Any],
    summary: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble the report document.

    ``config`` holds the call inputs (formats, methods, the per-format
    protect threshold that took effect, the seed, and the thresholds
    block); ``run`` holds the environment of the run (paths, digests,
    versions, device) and is passed through as given; ``summary`` and
    ``units`` carry the measurements and are passed through as given --
    this function is the *shape* of the report, not its statistician, and
    every number in the two blocks was derived by the functions above.

    Raises:
        AnalysisError: any structural input is malformed -- empty formats
            or methods, a missing per-format threshold, a unit entry
            without a name, a duplicate unit name.
    """
    if isinstance(formats, (str, bytes)):
        raise AnalysisError(
            "formats must be a collection of format names, not a string"
        )
    format_list = tuple(formats)
    if not format_list:
        raise AnalysisError("formats must not be empty")
    for name in format_list:
        if not isinstance(name, str) or not name:
            raise AnalysisError(f"format names must be non-empty strings, got {name!r}")
    if isinstance(methods, (str, bytes)):
        raise AnalysisError(
            "methods must be a collection of method names, not a string"
        )
    method_list = tuple(methods)
    if not method_list:
        raise AnalysisError("methods must not be empty")
    for name in method_list:
        if not isinstance(name, str) or not name:
            raise AnalysisError(f"method names must be non-empty strings, got {name!r}")
    if isinstance(protect_gain, Mapping) is False:
        raise AnalysisError(
            f"protect_gain must be a mapping, got {type(protect_gain).__name__}"
        )
    threshold_copy: dict[str, float] = {}
    for fmt in sorted(protect_gain):
        threshold_copy[fmt] = _finite(protect_gain[fmt], f"protect_gain[{fmt!r}]")
    missing = [fmt for fmt in format_list if fmt not in threshold_copy]
    if missing:
        raise AnalysisError(
            "protect_gain is missing the threshold(s) of: " + ", ".join(missing)
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise AnalysisError(f"seed must be an int, got {type(seed).__name__}")
    if not isinstance(model_name, str) or not model_name:
        raise AnalysisError(
            f"model_name must be a non-empty string, got {model_name!r}"
        )
    if not isinstance(model_fingerprint, str) or not model_fingerprint:
        raise AnalysisError(
            f"model_fingerprint must be a non-empty string, got {model_fingerprint!r}"
        )
    seen_units: set[str] = set()
    for index, unit in enumerate(units):
        if not isinstance(unit, Mapping):
            raise AnalysisError(
                f"unit entry {index} must be a mapping, got {type(unit).__name__}"
            )
        name = unit.get("name")
        if not isinstance(name, str) or not name:
            raise AnalysisError(
                f"unit entry {index} must carry a non-empty 'name', got {name!r}"
            )
        if name in seen_units:
            raise AnalysisError(f"duplicate unit name {name!r}")
        seen_units.add(name)
    return {
        "model": {"name": model_name, "fingerprint": model_fingerprint},
        "config": {
            "formats": list(format_list),
            "methods": list(method_list),
            "protect_gain": threshold_copy,
            "seed": seed,
            "thresholds": dict(THRESHOLDS),
        },
        "run": dict(run),
        "summary": dict(summary),
        "units": [dict(unit) for unit in units],
    }


def write_report(output_dir: str | Path, report: Mapping[str, Any]) -> Path:
    """Land ``report`` as JSON under ``output_dir`` and return the path.

    The write is atomic (a sibling temporary file, then
    :func:`os.replace`): a reader -- the HTML renderer, a second tool
    consuming the JSON -- either sees the previous report or the whole new
    one, never a truncated document.

    Raises:
        AnalysisError: ``report`` is not a mapping or is not
            JSON-serializable.
    """
    if not isinstance(report, Mapping):
        raise AnalysisError(f"report must be a mapping, got {type(report).__name__}")
    import os

    path = Path(output_dir) / REPORT_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # ``allow_nan=False`` on purpose.  The default writes bare ``NaN`` /
        # ``Infinity`` tokens, which are not JSON: a strict parser -- the HTML
        # renderer, any second consumer -- refuses the whole document, and a
        # ``probe_summary`` with an infinite ``max_rel_err`` is a real path to
        # one.  Better to fail here, where the offending number is named.
        text = json.dumps(
            report,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AnalysisError(f"the report must be JSON-serializable: {exc}") from exc
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return path
