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

"""Every engineering error code the analysis distinguishes is a real class."""

import pytest

from amct_pytorch.experimental.analysis import errors

DOCUMENTED_CODES = (
    "model_not_registered",
    "corpus_missing",
    "corpus_invalid",
    "approx_unsupported_blockwise",
    "snapshot_restore_failed",
    "measurement_unstable",
    "oom",
)


def test_error_codes_are_exactly_the_seven_documented_strings_in_order():
    assert errors.ERROR_CODES == DOCUMENTED_CODES


def test_every_code_maps_to_a_distinct_exception_class():
    assert tuple(errors.ANALYSIS_ERROR_CLASSES) == DOCUMENTED_CODES
    classes = list(errors.ANALYSIS_ERROR_CLASSES.values())
    assert len(set(classes)) == len(classes)
    for code, cls in errors.ANALYSIS_ERROR_CLASSES.items():
        assert cls.code == code
        assert issubclass(cls, errors.AnalysisError)


def test_analysis_error_derives_from_runtime_error_like_the_rest_of_the_repo():
    assert issubclass(errors.AnalysisError, RuntimeError)
    for cls in errors.ANALYSIS_ERROR_CLASSES.values():
        assert issubclass(cls, RuntimeError)


@pytest.mark.parametrize("code", DOCUMENTED_CODES)
def test_raised_code_is_catchable_as_analysis_error_and_carries_its_code(code):
    cls = errors.ANALYSIS_ERROR_CLASSES[code]
    with pytest.raises(errors.AnalysisError) as caught:
        raise cls("something went wrong")
    assert isinstance(caught.value, RuntimeError)
    assert code in str(caught.value)
    assert "something went wrong" in str(caught.value)


def test_code_is_a_class_attribute_readable_without_an_instance():
    assert errors.ModelNotRegistered.code == "model_not_registered"
    assert errors.CorpusMissing.code == "corpus_missing"
    assert errors.CorpusInvalid.code == "corpus_invalid"
    assert errors.ApproxUnsupportedBlockwise.code == "approx_unsupported_blockwise"
    assert errors.SnapshotRestoreFailed.code == "snapshot_restore_failed"
    assert errors.MeasurementUnstable.code == "measurement_unstable"
    assert errors.OutOfMemory.code == "oom"


def test_corpus_invalid_names_the_subdirectory_and_the_offending_line():
    err = errors.CorpusInvalid("text field is missing", role="eval", line=7)
    assert err.role == "eval"
    assert err.line == 7
    assert "eval/" in str(err)
    assert "line 7" in str(err)
    assert "text field is missing" in str(err)


def test_corpus_invalid_reports_line_zero_when_there_is_no_single_line_to_blame():
    err = errors.CorpusInvalid("no jsonl file found", role="eval", line=0)
    assert err.line == 0
    assert "eval/" in str(err)
    assert "line 0" in str(err)


def test_corpus_invalid_keeps_the_file_it_read_the_bad_line_from():
    err = errors.CorpusInvalid("not json", role="eval", path="part-2.jsonl", line=3)
    assert err.path == "part-2.jsonl"
    assert "part-2.jsonl" in str(err)
    assert "eval/" in str(err)
    assert "line 3" in str(err)


def test_an_empty_message_still_produces_a_locatable_error():
    assert str(errors.ModelNotRegistered())
    assert "model_not_registered" in str(errors.ModelNotRegistered())
