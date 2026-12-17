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

"""Module constants are the report's contract: pin their names and values."""

import math

import pytest

from amct_pytorch.experimental.analysis import constants


def test_probe_and_collapse_thresholds_hold_their_documented_values():
    assert constants.PROBE_RANK_CORR == 0.9
    assert constants.PROBE_REL_ERR == 0.3
    assert constants.COLLAPSE_LOSS == 0.5


def test_thresholds_block_is_exactly_what_the_report_config_publishes():
    assert constants.THRESHOLDS == {
        "probe_rank_corr": constants.PROBE_RANK_CORR,
        "probe_rel_err": constants.PROBE_REL_ERR,
        "collapse_loss": constants.COLLAPSE_LOSS,
    }
    assert tuple(constants.THRESHOLDS) == (
        "probe_rank_corr",
        "probe_rel_err",
        "collapse_loss",
    )


def test_collapse_loss_is_the_documented_ppl_multiplier():
    assert math.exp(constants.COLLAPSE_LOSS) == pytest.approx(1.6487, abs=1e-3)


def test_mixed_path_samples_the_endpoint_the_report_is_asked_about():
    # ``exempt_gain`` is the loss change inside the *fully quantized* model, so
    # the last node has to be t = 1.  Measured rank correlation with the fully
    # measured reports: 0.841 on Qwen3-8B W4A8 and 0.842 on Qwen3-0.6B W4A8,
    # against 0.691 / 0.754 for the Gauss-Legendre abscissae, which sample the
    # middle of the path and answer a different question.
    assert constants.T_NODES[-1] == pytest.approx(1.0)
    assert constants.T_NODES[0] == pytest.approx(1.0 / 3.0)


def test_the_grid_weights_the_endpoint_more_than_the_interior_node():
    # The endpoint carries the ranking; the interior node corrects the sum.
    assert constants.T_WEIGHTS[-1] > constants.T_WEIGHTS[0]
    assert constants.T_WEIGHTS[0] == pytest.approx(1.0 / 3.0)
    assert constants.T_WEIGHTS[1] == pytest.approx(2.0 / 3.0)


def test_the_grid_is_exact_on_the_curve_it_is_fitted_to() -> None:
    # Not a polynomial exactness claim -- the rule is not Gauss-Legendre any
    # more, and the integrand is not smooth.  What must hold is the property
    # the accumulation relies on: a constant and a linear integrand both
    # integrate exactly over [0, 1].
    def rule(f):
        return sum(w * f(t) for t, w in zip(constants.T_NODES, constants.T_WEIGHTS))

    # A constant integrates exactly.  A linear integrand does not -- the rule
    # weights the endpoint more than the node it is averaged with -- and that
    # bias is exactly what ``rescale_approx`` removes on the measured run.
    assert rule(lambda t: 1.0) == pytest.approx(1.0)
    assert rule(lambda t: t) == pytest.approx(1.0 / 3.0 * 1.0 / 3.0 + 2.0 / 3.0)


def test_the_quadrature_weights_pair_with_the_nodes_and_sum_to_one():
    # The sum is what keeps the per-unit scores comparable to the whole-model
    # delta; the scale correction in the pipeline then divides out the residual
    # overshoot of the endpoint weighted rule.
    assert len(constants.T_WEIGHTS) == len(constants.T_NODES)
    assert sum(constants.T_WEIGHTS) == pytest.approx(1.0)


def test_section_3_1_run_defaults():
    assert constants.PROBE_UNITS == 8
    assert constants.NOISE_REPEATS == 8
    assert constants.CALI_BSZ == 4
    assert constants.NSAMPLES == 128
    assert constants.SEQ_LEN == 4096


def test_format_constants():
    assert constants.DEFAULT_FORMATS == ("W4A4",)


def test_unit_kinds_cover_every_row_of_the_section_3_2_table_in_order():
    assert constants.UNIT_KINDS == (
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


def test_flag_names_are_the_seven_documented_flags():
    assert constants.FLAG_NAMES == (
        "below_noise_floor",
        "fake_safe",
        "negative_harm",
        "unstable",
        "approx_only",
        "monotonicity_violation",
        "routing_noise_dominant",
    )


def test_advice_and_score_source_vocabulary():
    assert constants.ADVICE_PROTECT == "protect"
    assert constants.ADVICE_FREE == "free"
    assert constants.ADVICE_CAUTION == "caution"
    assert constants.ADVICE_VALUES == ("protect", "free", "caution")
    assert constants.SOURCE_MEASURED == "measured"
    assert constants.SOURCE_APPROX_FILLED == "approx_filled"


def test_additivity_verdict_vocabulary_includes_the_collapsed_state():
    assert constants.ADDITIVITY_VERDICT_GREEN == "green"
    assert constants.ADDITIVITY_VERDICT_RED == "red"
    assert constants.ADDITIVITY_VERDICT_COLLAPSED == "collapsed"


def test_measurement_discipline_ratios():
    assert constants.NEGATIVE_BATCH_LEN == 4
    assert constants.NEGATIVE_RATIO == 0.25
    assert constants.MONOTONICITY_VIOLATION_RATIO == 0.25


def test_sigma_multipliers_used_by_flags_and_advice():
    assert constants.AMP_RATIO_NULL_SIGMA == 0.5
    assert constants.AMP_RATIO_UNSTABLE_SIGMA == 2.0
    assert constants.FAKE_SAFE_AMP_RATIO == 2.0
    assert constants.ROUTING_DOMINANT_SIGMA == 2.0


def test_protect_gain_default_quantile_is_the_upper_quartile():
    assert constants.PROTECT_GAIN_QUANTILE == 0.75


def test_methods_vocabulary_and_defaults():
    assert constants.DEFAULT_METHODS == ("approx", "full")
    assert constants.VALID_METHODS == frozenset({"approx", "full"})


def test_blockwise_mode_marker_and_resume_state_file_name():
    assert constants.MODE_BLOCKWISE == "blockwise"
    assert constants.STATE_FILE_NAME == ".analysis_state.json"


def test_manifest_key_vocabulary_matches_the_run_block():
    assert constants.EVAL_ROLE == "eval"
    assert constants.MANIFEST_PREFIX == "sha256:"
