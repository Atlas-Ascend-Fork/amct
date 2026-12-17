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

"""The report layer: derivation, flags, advice, JSON.

The tests hold every rule against toy numbers, plus the guard clauses the
rules carry (the per-format threshold, the flag order, the advice priority).
The sigma-scope rule gets its own cases because it is the one rule every flag
and every advice read: a per-layer override that only some flags honoured
would shift an entire report's flags without any number changing.
"""

import json
import math

import pytest

from amct_pytorch.experimental.analysis.constants import (
    ADDITIVITY_VERDICT_COLLAPSED,
    ADDITIVITY_VERDICT_GREEN,
    ADDITIVITY_VERDICT_RED,
    ADVICE_CAUTION,
    ADVICE_FREE,
    ADVICE_PROTECT,
    SOURCE_APPROX_FILLED,
    SOURCE_MEASURED,
)
from amct_pytorch.experimental.analysis.errors import AnalysisError
from amct_pytorch.experimental.analysis.report import (
    REPORT_FILE_NAME,
    additivity_verdict,
    advise_unit,
    build_report,
    completeness_of,
    monotonicity_flag,
    protect_gain_of,
    rank_by_exempt_gain,
    sigma_for,
    unit_flags,
    write_report,
)

# --- derived globals -----------------------------------------------------------


def test_completeness_divides_the_gain_sum_by_the_loss() -> None:
    assert completeness_of(0.5, 0.4) == pytest.approx(1.25)


def test_completeness_is_none_when_nothing_was_lost() -> None:
    assert completeness_of(0.5, 0.0) is None
    assert completeness_of(0.0, 0.0) is None


def test_completeness_is_none_when_the_loss_is_negative() -> None:
    # A quantized model that scores marginally better than the float one is
    # what a loss below the noise floor looks like.  The share of a negative
    # loss is undefined, so completeness publishes None -- the number itself
    # stays in summary.global.all_quant_loss, and refusing to divide by it
    # must not invalidate a run whose every unit was measured.
    assert completeness_of(0.5, -0.1) is None
    assert completeness_of(-0.2, -0.1) is None


@pytest.mark.parametrize(
    "total, loss, message",
    [
        ("x", 0.1, "must be a number"),
        (0.1, "x", "must be a number"),
        (math.nan, 0.1, "must be finite"),
        (0.1, math.inf, "must be finite"),
    ],
)
def test_completeness_validates_its_numbers(total, loss, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        completeness_of(total, loss)


def test_a_collapsed_format_verdicts_collapsed_whatever_the_residual() -> None:
    assert (
        additivity_verdict(collapsed=True, threshold=0.1, residual=0.001)
        == ADDITIVITY_VERDICT_COLLAPSED
    )
    assert (
        additivity_verdict(collapsed=True, threshold=0.1, residual=0.9)
        == ADDITIVITY_VERDICT_COLLAPSED
    )


def test_the_residual_decides_green_or_red_at_the_threshold() -> None:
    assert (
        additivity_verdict(collapsed=False, threshold=0.1, residual=0.05)
        == ADDITIVITY_VERDICT_GREEN
    )
    assert (
        additivity_verdict(collapsed=False, threshold=0.1, residual=0.1)
        == ADDITIVITY_VERDICT_RED
    )
    assert (
        additivity_verdict(collapsed=False, threshold=0.1, residual=0.2)
        == ADDITIVITY_VERDICT_RED
    )


def test_a_missing_residual_publishes_no_verdict() -> None:
    assert additivity_verdict(collapsed=False, threshold=0.1, residual=None) is None


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"collapsed": False, "threshold": -0.1, "residual": 0.05},
            "must not be negative",
        ),
        ({"collapsed": False, "threshold": "x", "residual": 0.05}, "must be a number"),
        ({"collapsed": False, "threshold": 0.1, "residual": "x"}, "must be a number"),
        (
            {"collapsed": False, "threshold": 0.1, "residual": math.nan},
            "must be finite",
        ),
    ],
)
def test_the_verdict_validates_its_numbers(kwargs, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        additivity_verdict(**kwargs)


# --- the layer sigma ---------------------------------------------------------------


def test_the_layer_entry_wins_when_the_layer_is_listed() -> None:
    assert sigma_for(17, {"17": 0.009}, 0.0035) == pytest.approx(0.009)


def test_unlisted_layers_fall_back_to_the_global_floor() -> None:
    assert sigma_for(3, {"17": 0.009}, 0.0035) == pytest.approx(0.0035)


def test_a_unit_outside_every_block_uses_the_global_floor() -> None:
    assert sigma_for(None, {"17": 0.009}, 0.0035) == pytest.approx(0.0035)


@pytest.mark.parametrize(
    "layer, per_layer, sigma, message",
    [
        (0, {"0": -0.1}, 0.1, "must not be negative"),
        (0, {"0": "x"}, 0.1, "must be a number"),
        (0, {}, -0.1, "must not be negative"),
        (0, {}, "x", "must be a number"),
    ],
)
def test_sigma_for_validates_its_numbers(layer, per_layer, sigma, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        sigma_for(layer, per_layer, sigma)


# --- flags ------------------------------------------------------------------------


def quiet_flags(**overrides):
    """One dense unit's flags with defaults that trigger nothing."""
    inputs = {
        "kind": "qkv",
        "solo_harm": 0.5,
        "exempt_gain": 0.5,
        "exempt_source": SOURCE_MEASURED,
        "amp_ratio": 1.0,
        "sigma_layer": 0.01,
    }
    inputs.update(overrides)
    return unit_flags(**inputs)


def test_a_clean_unit_carries_no_flag() -> None:
    assert quiet_flags() == []


def test_a_gain_under_the_floor_flags_below_noise_floor() -> None:
    flags = quiet_flags(exempt_gain=0.005)
    assert flags == [{"name": "below_noise_floor"}]


def test_the_below_noise_floor_flag_reads_the_solo_when_no_gain_exists() -> None:
    # solo under half a sigma stays out of the grey band, so the only flag
    # is the noise-floor one.
    flags = quiet_flags(exempt_gain=None, solo_harm=0.001, amp_ratio=None)
    assert flags == [{"name": "below_noise_floor"}]


def test_a_small_solo_with_a_real_gain_flags_fake_safe() -> None:
    # The flag's own story: harmless alone, harmful together.  solo 0.015 is
    # inside the grey band (so nothing alone says "protect me"), the ratio is
    # 2.5, and the gain 0.5 clears 2*sigma = 0.02 with room to spare.
    flags = quiet_flags(
        amp_ratio=2.5, solo_harm=0.015, sigma_layer=0.01, exempt_gain=0.5
    )
    assert {"name": "fake_safe"} in flags


def test_a_large_solo_is_not_fake_safe() -> None:
    # A unit whose own harm already clears 2*sigma is not "harmless alone";
    # it is simply harmful, and ``protect`` is the right advice, not a
    # flag that says the isolation measurement hid something.
    flags = quiet_flags(amp_ratio=2.5, solo_harm=0.5, sigma_layer=0.01, exempt_gain=0.5)
    assert {"name": "fake_safe"} not in flags


def test_a_doubled_ratio_with_a_gain_inside_the_noise_is_not_fake_safe() -> None:
    # The amplification has to be measured against the floor too: a gain of
    # 0.01 is half of 2*sigma, so "harmful together" is not established.
    flags = quiet_flags(
        amp_ratio=2.5, solo_harm=0.015, sigma_layer=0.01, exempt_gain=0.01
    )
    assert {"name": "fake_safe"} not in flags


def test_a_solo_below_minus_sigma_flags_negative_harm() -> None:
    flags = quiet_flags(solo_harm=-0.5, sigma_layer=0.01)
    assert {"name": "negative_harm"} in flags


def test_the_grey_band_solo_flags_unstable() -> None:
    # solo 0.015 in [0.5*sigma, 2*sigma) = [0.005, 0.02): unstable.
    flags = quiet_flags(solo_harm=0.015, sigma_layer=0.01)
    assert {"name": "unstable"} in flags


def test_a_solo_above_the_band_is_not_unstable() -> None:
    flags = quiet_flags(solo_harm=0.5, sigma_layer=0.01)
    assert {"name": "unstable"} not in flags


def test_a_solo_below_half_sigma_is_not_unstable() -> None:
    # 0.004 < 0.5*sigma 0.005: the null band, not the grey band.
    flags = quiet_flags(solo_harm=0.004, sigma_layer=0.01)
    assert {"name": "unstable"} not in flags


def test_an_approx_filled_gain_flags_approx_only() -> None:
    flags = quiet_flags(exempt_source=SOURCE_APPROX_FILLED)
    assert flags == [{"name": "approx_only"}]


def test_a_monotonicity_pair_travels_under_its_own_key() -> None:
    """``format`` holds one identifier everywhere else; the pair gets ``pair``."""
    assert monotonicity_flag("W4A4<W8A8") == {
        "name": "monotonicity_violation",
        "pair": "W4A4<W8A8",
    }
    with pytest.raises(AnalysisError, match="non-empty string"):
        monotonicity_flag("")


def test_unit_flags_never_emits_a_monotonicity_entry() -> None:
    """The pair flag is the pipeline's, emitted once; this call only does formats."""
    names = {flag["name"] for flag in quiet_flags()}
    assert "monotonicity_violation" not in names


def test_a_format_name_tags_every_flag_it_emits() -> None:
    # Two formats of one run concatenate their flags into one list, and a
    # healthy W8A8 (sigma 0.005) and a collapsed W4A4 (sigma 0.39) publish
    # `below_noise_floor` entries that look identical.  The tag is what
    # tells a reader which floor each one was read against.
    flags = quiet_flags(exempt_gain=0.005, format_name="W4A4")
    assert flags == [{"name": "below_noise_floor", "format": "W4A4"}]


def test_every_entry_of_one_call_is_tagged_with_the_format_it_judged() -> None:
    flags = quiet_flags(exempt_gain=0.005, solo_harm=0.015, format_name="W4A4")
    assert flags
    assert all(flag["format"] == "W4A4" for flag in flags)


def test_an_untagged_call_keeps_the_untagged_shape() -> None:
    assert quiet_flags() == []
    assert quiet_flags(exempt_gain=0.005) == [{"name": "below_noise_floor"}]


def test_an_moe_gain_under_two_sigmas_flags_routing_dominant() -> None:
    flags = quiet_flags(kind="moe", exempt_gain=0.015, sigma_layer=0.01)
    assert {"name": "routing_noise_dominant"} in flags


def test_a_dense_gain_under_two_sigmas_is_not_routing_dominant() -> None:
    # The flag is scoped to MoE: a quiet dense unit is quiet, not routed.
    flags = quiet_flags(kind="qkv", exempt_gain=0.015, sigma_layer=0.01)
    assert {"name": "routing_noise_dominant"} not in flags


def test_an_moe_gain_at_two_sigmas_is_not_routing_dominant() -> None:
    flags = quiet_flags(kind="moe", exempt_gain=0.02, sigma_layer=0.01)
    assert {"name": "routing_noise_dominant"} not in flags


def test_flags_come_out_in_report_order() -> None:
    # An entry triggering everything except fake_safe and routing checks
    # the published order: below_noise_floor, unstable, approx_only,
    # monotonicity_violation. negative_harm cannot join this case: the grey
    # band sits above zero and negative_harm below minus sigma.
    flags = quiet_flags(
        exempt_gain=0.005,
        solo_harm=0.015,
        exempt_source=SOURCE_APPROX_FILLED,
        amp_ratio=None,
    )
    assert flags == [
        {"name": "below_noise_floor"},
        {"name": "unstable"},
        {"name": "approx_only"},
    ]


def test_negative_harm_sits_between_the_noise_floor_and_unstable() -> None:
    # Order with a significantly negative solo: below_noise_floor fires on
    # the gain, negative_harm on the solo, and the grey band does not.
    flags = quiet_flags(
        exempt_gain=0.005, solo_harm=-0.5, sigma_layer=0.01, amp_ratio=None
    )
    assert flags == [
        {"name": "below_noise_floor"},
        {"name": "negative_harm"},
    ]


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"kind": "nope"}, "kind must be one of"),
        ({"sigma_layer": -0.1}, "must not be negative"),
        ({"sigma_layer": "x"}, "must be a number"),
        ({"solo_harm": "x"}, "must be a number"),
        ({"exempt_gain": "x"}, "must be a number"),
        ({"amp_ratio": math.inf}, "must be finite"),
        ({"exempt_source": "guess"}, "exempt_source must be"),
    ],
)
def test_unit_flags_validates_its_inputs(overrides, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        quiet_flags(**overrides)


# --- the protect threshold -----------------------------------------------------------


def test_the_default_threshold_is_the_upper_quartile_per_format() -> None:
    # Quartile of [0.1, 0.2, 0.3, 0.4] at 0.75 sits at 0.325.
    gains = {"W4A4": [0.1, 0.2, 0.3, 0.4], "W8A8": [0.01, 0.02, 0.03, 0.04]}
    thresholds = protect_gain_of(gains)
    assert thresholds["W4A4"] == pytest.approx(0.325)
    assert thresholds["W8A8"] == pytest.approx(0.0325)


def test_each_format_gets_its_own_threshold() -> None:
    # Two formats an order of magnitude apart: one shared threshold would
    # not sit at both quartiles.
    gains = {"W4A4": [1.0, 2.0, 3.0, 4.0], "W8A8": [0.1, 0.2, 0.3, 0.4]}
    thresholds = protect_gain_of(gains)
    assert thresholds["W4A4"] == pytest.approx(3.25)
    assert thresholds["W8A8"] == pytest.approx(0.325)


def test_an_explicit_scalar_applies_to_every_format() -> None:
    gains = {"W4A4": [0.1, 0.9], "W8A8": [0.01, 0.09]}
    thresholds = protect_gain_of(gains, explicit=0.05)
    assert thresholds == {"W4A4": 0.05, "W8A8": 0.05}


def test_none_gains_do_not_count_toward_the_quartile() -> None:
    gains = {"W4A4": [None, 0.1, None, 0.2, 0.3, 0.4]}
    thresholds = protect_gain_of(gains)
    assert thresholds["W4A4"] == pytest.approx(0.325)


def test_a_format_without_measured_gains_defaults_to_zero() -> None:
    gains = {"W4A4": [0.1, 0.2], "W8A8": [None, None]}
    thresholds = protect_gain_of(gains)
    assert thresholds["W8A8"] == 0.0


def test_the_quartile_interpolates_between_neighbours() -> None:
    # Three entries: position 0.75 * 2 = 1.5 blends the 2nd and 3rd.
    assert protect_gain_of({"W4A4": [0.1, 0.2, 0.3]})["W4A4"] == pytest.approx(0.25)
    # Two entries: position 0.75 sits three quarters into the pair.
    assert protect_gain_of({"W4A4": [0.1, 0.2]})["W4A4"] == pytest.approx(0.175)


@pytest.mark.parametrize(
    "gains, explicit, message",
    [
        ("x", None, "must be a mapping"),
        ({"W4A4": "x"}, None, "not a string"),
        ({"W4A4": [1, "x"]}, None, "must be a number"),
        ({"W4A4": [0.1]}, "x", "must be a number"),
        ({"W4A4": [0.1]}, math.inf, "must be finite"),
    ],
)
def test_the_threshold_validates_its_inputs(gains, explicit, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        protect_gain_of(gains, explicit=explicit)


# --- advice ------------------------------------------------------------------------


def quiet_advice(**overrides):
    """One dense unit's advice with defaults that reach the last rule."""
    inputs = {
        "kind": "qkv",
        "exempt_gain": 0.1,
        "exempt_source": SOURCE_MEASURED,
        "solo_harm": 0.1,
        "protect_gain": 0.5,
        "sigma_layer": 0.01,
        "routing_dominant": False,
    }
    inputs.update(overrides)
    return advise_unit(**inputs)


def test_a_measured_gain_at_the_threshold_protects() -> None:
    assert quiet_advice(exempt_gain=0.5, protect_gain=0.5) == ADVICE_PROTECT


def test_a_gain_below_the_threshold_does_not_protect() -> None:
    assert quiet_advice(exempt_gain=0.499, protect_gain=0.5) == ADVICE_CAUTION


def test_an_approx_filled_gain_caps_at_caution() -> None:
    assert (
        quiet_advice(
            exempt_gain=0.9, protect_gain=0.5, exempt_source=SOURCE_APPROX_FILLED
        )
        == ADVICE_CAUTION
    )


def test_a_routing_dominant_unit_is_always_caution() -> None:
    assert (
        quiet_advice(exempt_gain=0.9, protect_gain=0.5, routing_dominant=True)
        == ADVICE_CAUTION
    )


def test_a_negative_threshold_never_protects_a_harmful_gain() -> None:
    """The default threshold is a per-format quartile, and it can be negative.

    A collapsed format's gains mostly run negative, so the upper quartile is
    negative too; ``gain >= threshold`` alone would then call the least-bad
    of a set of harmful units ``protect``.  Positivity is the other half of
    the rule and is not implied by the comparison.
    """
    for gain in (-0.003, 0.0):
        assert quiet_advice(exempt_gain=gain, protect_gain=-0.0055) == ADVICE_CAUTION
    # A genuinely positive gain above the same negative threshold still protects.
    assert quiet_advice(exempt_gain=0.01, protect_gain=-0.0055) == ADVICE_PROTECT


def test_a_negative_harm_unit_never_protects() -> None:
    # The gain clears the threshold, but quantizing this unit helps the
    # loss; protecting it would keep a benefit the model cannot use.
    assert (
        quiet_advice(exempt_gain=0.9, protect_gain=0.5, solo_harm=-0.5)
        == ADVICE_CAUTION
    )


def test_both_contexts_quiet_means_free() -> None:
    assert quiet_advice(exempt_gain=0.005, solo_harm=0.005) == ADVICE_FREE


def test_free_needs_both_legs_under_the_floor() -> None:
    # A gain above the floor but below the protect threshold blocks free
    # on its own; so does a solo above the floor.
    assert quiet_advice(exempt_gain=0.1, solo_harm=0.5) == ADVICE_CAUTION
    assert quiet_advice(exempt_gain=0.1, solo_harm=0.005) == ADVICE_CAUTION


def test_the_lm_head_is_never_advised() -> None:
    assert quiet_advice(kind="lm_head", exempt_gain=0.9, protect_gain=0.5) is None


def test_missing_scores_fall_through_to_caution() -> None:
    # No gain, no solo: nothing to protect or free on.
    assert quiet_advice(exempt_gain=None, solo_harm=None) == ADVICE_CAUTION


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"kind": "nope"}, "kind must be one of"),
        ({"protect_gain": "x"}, "must be a number"),
        ({"sigma_layer": -0.1}, "must not be negative"),
        ({"exempt_gain": math.nan}, "must be finite"),
        ({"solo_harm": "x"}, "must be a number"),
        ({"exempt_source": "guess"}, "exempt_source must be"),
    ],
)
def test_advise_unit_validates_its_inputs(overrides, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        quiet_advice(**overrides)


# --- ranking ------------------------------------------------------------------------


def test_rank_1_is_the_largest_gain() -> None:
    gains = {
        "a": {"W4A4": 0.1},
        "b": {"W4A4": 0.5},
        "c": {"W4A4": 0.3},
    }
    ranks = rank_by_exempt_gain(gains)
    assert ranks == {
        "a": {"W4A4": 3},
        "b": {"W4A4": 1},
        "c": {"W4A4": 2},
    }


def test_measured_and_approx_filled_rank_together() -> None:
    # The source is not visible to this function on purpose: an
    # approx-filled rank inherits the estimate's credibility, and the
    # consumer filters by source where that matters.
    gains = {
        "measured": {"W4A4": 0.4},
        "approx_filled": {"W4A4": 0.5},
    }
    ranks = rank_by_exempt_gain(gains)
    assert ranks["approx_filled"]["W4A4"] == 1
    assert ranks["measured"]["W4A4"] == 2


def test_ties_share_the_better_rank() -> None:
    gains = {
        "a": {"W4A4": 0.5},
        "b": {"W4A4": 0.5},
        "c": {"W4A4": 0.1},
    }
    ranks = rank_by_exempt_gain(gains)
    assert ranks["a"]["W4A4"] == 1
    assert ranks["b"]["W4A4"] == 1
    assert ranks["c"]["W4A4"] == 3


def test_a_missing_format_score_ranks_null() -> None:
    gains = {
        "a": {"W4A4": 0.1, "W8A8": None},
        "b": {"W4A4": None, "W8A8": 0.2},
    }
    ranks = rank_by_exempt_gain(gains)
    assert ranks["a"]["W8A8"] is None
    assert ranks["b"]["W4A4"] is None
    assert ranks["a"]["W4A4"] == 1
    assert ranks["b"]["W8A8"] == 1


def test_the_ranking_covers_every_format_for_every_unit() -> None:
    gains = {"a": {"W4A4": 0.1}, "b": {"W8A8": 0.2}}
    ranks = rank_by_exempt_gain(gains)
    assert ranks["a"]["W8A8"] is None
    assert ranks["b"]["W4A4"] is None


@pytest.mark.parametrize(
    "gains, message",
    [
        ("x", "must be a mapping"),
        ({5: {"W4A4": 0.1}}, "non-empty strings"),
        ({"a": 5}, "must be a mapping"),
        ({"a": {"W4A4": "x"}}, "must be a number"),
    ],
)
def test_the_ranking_validates_its_input(gains, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        rank_by_exempt_gain(gains)


# --- assembly ------------------------------------------------------------------------


def minimal_report(**overrides):
    """One dense unit, one format, everything the schema demands."""
    inputs = {
        "model_name": "qwen3",
        "model_fingerprint": "sha256:model",
        "formats": ("W4A4",),
        "methods": ("approx", "full"),
        "protect_gain": {"W4A4": 0.05},
        "seed": 0,
        "run": {"data_dir": "/data", "device": "npu:0"},
        "summary": {"probe": {"units": 1, "W4A4": {"pass": True}}},
        "units": [
            {
                "name": "model.layers.0.attn",
                "layer_idx": 0,
                "type": "qkv",
                "scores": {},
                "flags": [],
                "advice": None,
                "rank_by_exempt_gain": {"W4A4": 1},
            }
        ],
    }
    inputs.update(overrides)
    return build_report(**inputs)


def test_the_document_carries_the_four_blocks_in_order() -> None:
    report = minimal_report()
    assert list(report) == ["model", "config", "run", "summary", "units"]
    assert list(report["config"]) == [
        "formats",
        "methods",
        "protect_gain",
        "seed",
        "thresholds",
    ]


def test_config_publishes_the_thresholds_block_verbatim() -> None:
    report = minimal_report()
    assert report["config"]["thresholds"]["probe_rank_corr"] == 0.9
    assert report["config"]["thresholds"]["probe_rel_err"] == 0.3
    assert report["config"]["thresholds"]["collapse_loss"] == 0.5


def test_config_publishes_the_per_format_threshold() -> None:
    report = minimal_report(protect_gain={"W4A4": 0.079})
    assert report["config"]["protect_gain"] == {"W4A4": 0.079}


def test_a_missing_format_threshold_is_refused() -> None:
    with pytest.raises(AnalysisError, match="missing the threshold"):
        minimal_report(protect_gain={"W8A8": 0.05})


def test_a_duplicate_unit_name_is_refused() -> None:
    unit = {"name": "model.layers.0.attn", "scores": {}}
    with pytest.raises(AnalysisError, match="duplicate unit name"):
        minimal_report(units=[unit, dict(unit)])


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"formats": ()}, "must not be empty"),
        ({"formats": "W4A4"}, "not a string"),
        ({"formats": ("",)}, "non-empty strings"),
        ({"methods": ()}, "must not be empty"),
        ({"methods": ("",)}, "non-empty strings"),
        ({"seed": "0"}, "seed must be an int"),
        ({"seed": True}, "seed must be an int"),
        ({"model_name": ""}, "non-empty string"),
        ({"model_fingerprint": ""}, "non-empty string"),
        ({"protect_gain": {"W4A4": "x"}}, "must be a number"),
        ({"units": [{}]}, "must carry a non-empty 'name'"),
        ({"units": [5]}, "must be a mapping"),
    ],
)
def test_assembly_validates_its_inputs(overrides, message) -> None:
    with pytest.raises(AnalysisError, match=message):
        minimal_report(**overrides)


# --- the write ------------------------------------------------------------------------


def test_write_lands_the_document_under_output_dir(tmp_path) -> None:
    report = minimal_report()
    path = write_report(tmp_path, report)
    assert path == tmp_path / REPORT_FILE_NAME
    landed = json.loads(path.read_text(encoding="utf-8"))
    assert landed == report


def test_the_write_is_atomic_and_leaves_no_temporary(tmp_path) -> None:
    write_report(tmp_path, minimal_report())
    write_report(tmp_path, minimal_report(seed=1))
    assert [p.name for p in tmp_path.iterdir()] == [REPORT_FILE_NAME]


def test_write_refuses_a_non_mapping(tmp_path) -> None:
    with pytest.raises(AnalysisError, match="must be a mapping"):
        write_report(tmp_path, [1, 2])


def test_write_refuses_an_unserializable_document(tmp_path) -> None:
    with pytest.raises(AnalysisError, match="JSON-serializable"):
        write_report(tmp_path, {"units": [object()]})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_write_refuses_a_non_finite_number(tmp_path, bad) -> None:
    """``json.dumps`` writes bare ``NaN``/``Infinity`` by default, which is not JSON.

    A strict consumer (the HTML renderer) fails on the whole document, and an
    infinite ``max_rel_err`` is a reachable value: ``judge_format`` produces
    one when a measured score is zero and the approximation is not.
    """
    with pytest.raises(AnalysisError, match="JSON-serializable"):
        write_report(tmp_path, {"summary": {"probe": {"max_rel_err": bad}}})
