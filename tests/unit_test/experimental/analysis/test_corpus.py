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

"""The eval/ corpus: discovery, manifest, jsonl records, token blocks."""

import json

import pytest
import torch

from amct_pytorch.experimental.analysis import corpus
from amct_pytorch.experimental.analysis.errors import CorpusInvalid, CorpusMissing


class _StubTokenizer:
    """Whitespace tokenizer: each word -> id = ord(first char)."""

    def __call__(self, text, return_tensors=None):
        ids = self.encode(text)
        return type("Enc", (), {"input_ids": torch.tensor([ids])})()

    @staticmethod
    def encode(text):
        return [ord(t[0]) for t in text.split() if t]


def _words(n, seed_char="a"):
    """n single-character words so that every word is exactly one stub token."""
    base = ord(seed_char)
    return " ".join(chr(base + (i % 26)) for i in range(n))


def _write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line + "\n")


def _write_texts(path, texts):
    _write_lines(path, [json.dumps({"text": t}) for t in texts])


def _make_data_dir(root, eval_texts=None, **extra_roles):
    """Write ``eval/part-0.jsonl``; ``extra_roles`` writes extra subdirectories."""
    data_dir = root / "data"
    if eval_texts is not None:
        _write_texts(data_dir / "eval" / "part-0.jsonl", eval_texts)
    for role, texts in extra_roles.items():
        _write_texts(data_dir / role / "part-0.jsonl", texts)
    return data_dir


# --- discovery -------------------------------------------------------------


def test_discover_returns_the_eval_spec_with_sorted_files_and_a_digest(tmp_path):
    data_dir = tmp_path / "data"
    _write_texts(data_dir / "eval" / "b.jsonl", [_words(4)])
    _write_texts(data_dir / "eval" / "a.jsonl", [_words(4)])
    _write_texts(data_dir / "eval" / "nested" / "c.jsonl", [_words(4)])

    spec = corpus.discover_corpus(data_dir)

    assert spec.role == "eval"
    assert spec.path == data_dir / "eval"
    assert [p.name for p in spec.files] == ["a.jsonl", "b.jsonl", "c.jsonl"]
    assert len(spec.sha256) == 64


def test_discover_accepts_a_str_data_dir(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(4)])
    assert corpus.discover_corpus(str(data_dir)).role == "eval"


def test_a_missing_eval_directory_is_reported_by_name(tmp_path):
    data_dir = _make_data_dir(tmp_path)
    with pytest.raises(CorpusMissing) as caught:
        corpus.discover_corpus(data_dir)
    assert "eval/" in str(caught.value)


def test_a_calib_directory_alone_does_not_satisfy_the_contract(tmp_path):
    # Only ``eval/`` is read; a ``calib/`` sitting next to nothing is not a
    # corpus, and must not be mistaken for one.
    data_dir = _make_data_dir(tmp_path, calib=[_words(4)])
    with pytest.raises(CorpusMissing):
        corpus.discover_corpus(data_dir)


def test_a_plain_file_where_the_directory_is_expected_counts_as_missing(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "eval").write_text("not a directory\n", encoding="utf-8")
    with pytest.raises(CorpusMissing):
        corpus.discover_corpus(data_dir)


def test_a_directory_without_any_jsonl_is_a_corpus_problem_not_a_missing_dir(tmp_path):
    data_dir = tmp_path / "data"
    (data_dir / "eval").mkdir(parents=True)
    (data_dir / "eval" / "notes.txt").write_text("hello\n", encoding="utf-8")
    with pytest.raises(CorpusInvalid) as caught:
        corpus.discover_corpus(data_dir)
    assert caught.value.role == "eval"
    assert caught.value.line == 0


# --- manifest --------------------------------------------------------------


def test_manifest_prefixes_the_digest(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(4)])
    spec = corpus.discover_corpus(data_dir)
    manifest = corpus.corpus_manifest(spec)
    assert tuple(manifest) == ("eval",)
    assert manifest["eval"] == "sha256:" + spec.sha256


def test_manifest_is_stable_for_identical_layouts_and_moves_with_content(tmp_path):
    first = _make_data_dir(tmp_path / "one", [_words(4), _words(5)])
    second = _make_data_dir(tmp_path / "two", [_words(4), _words(5)])
    third = _make_data_dir(tmp_path / "three", [_words(4), _words(9)])

    def manifest_of(root):
        return corpus.corpus_manifest(corpus.discover_corpus(root))

    assert manifest_of(first) == manifest_of(second)
    assert manifest_of(first) != manifest_of(third)


def test_manifest_depends_on_file_names_not_only_on_bytes(tmp_path):
    left = tmp_path / "left" / "data"
    right = tmp_path / "right" / "data"
    _write_texts(left / "eval" / "aaa.jsonl", [_words(4)])
    _write_texts(right / "eval" / "zzz.jsonl", [_words(4)])
    assert corpus.discover_corpus(left).sha256 != corpus.discover_corpus(right).sha256


# --- jsonl records ---------------------------------------------------------


def test_records_come_back_in_file_order_with_file_relative_line_numbers(tmp_path):
    spec_dir = tmp_path / "data" / "eval"
    _write_texts(spec_dir / "b.jsonl", ["second file", "second file again"])
    _write_texts(spec_dir / "a.jsonl", ["first file"])

    records = list(corpus.read_text_records(corpus.discover_corpus(tmp_path / "data")))
    assert records == [(1, "first file"), (1, "second file"), (2, "second file again")]


def test_blank_lines_are_skipped_but_still_count_towards_the_line_number(tmp_path):
    spec_dir = tmp_path / "data" / "eval"
    _write_lines(
        spec_dir / "part-0.jsonl",
        [json.dumps({"text": "kept"}), "", "   ", json.dumps({"text": "also kept"})],
    )
    spec = corpus.discover_corpus(tmp_path / "data")
    assert list(corpus.read_text_records(spec)) == [(1, "kept"), (4, "also kept")]


def test_extra_json_fields_are_ignored(tmp_path):
    spec_dir = tmp_path / "data" / "eval"
    _write_lines(
        spec_dir / "part-0.jsonl",
        [json.dumps({"text": "body", "meta": 1, "split": "train"})],
    )
    spec = corpus.discover_corpus(tmp_path / "data")
    assert list(corpus.read_text_records(spec)) == [(1, "body")]


def test_surrounding_whitespace_is_stripped_like_the_ptq_loader(tmp_path):
    spec_dir = tmp_path / "data" / "eval"
    _write_lines(spec_dir / "part-0.jsonl", [json.dumps({"text": "  padded body \n"})])
    spec = corpus.discover_corpus(tmp_path / "data")
    assert list(corpus.read_text_records(spec)) == [(1, "padded body")]


@pytest.mark.parametrize(
    "bad_line",
    ["{not json", '{"text": }', "just a string", "[1, 2, 3]"],
)
def test_a_line_that_is_not_a_json_object_reports_its_line_number(tmp_path, bad_line):
    spec_dir = tmp_path / "data" / "eval"
    _write_lines(spec_dir / "part-0.jsonl", [json.dumps({"text": "ok"}), "", bad_line])
    spec = corpus.discover_corpus(tmp_path / "data")
    with pytest.raises(CorpusInvalid) as caught:
        list(corpus.read_text_records(spec))
    assert caught.value.line == 3
    assert caught.value.role == "eval"
    assert "line 3" in str(caught.value)


@pytest.mark.parametrize(
    "payload",
    [{"nope": "x"}, {"text": 123}, {"text": None}, {"text": ["a"]}, {"text": {"a": 1}}],
)
def test_a_missing_or_non_string_text_field_reports_its_line_number(tmp_path, payload):
    spec_dir = tmp_path / "data" / "eval"
    _write_lines(spec_dir / "part-0.jsonl", [json.dumps(payload)])
    spec = corpus.discover_corpus(tmp_path / "data")
    with pytest.raises(CorpusInvalid) as caught:
        list(corpus.read_text_records(spec))
    assert caught.value.line == 1
    assert caught.value.role == "eval"


def test_record_errors_name_the_eval_subdirectory(tmp_path):
    spec_dir = tmp_path / "data" / "eval"
    _write_lines(spec_dir / "part-0.jsonl", ["{broken"])
    spec = corpus.discover_corpus(tmp_path / "data")
    with pytest.raises(CorpusInvalid) as caught:
        list(corpus.read_text_records(spec))
    assert caught.value.role == "eval"
    assert "eval/" in str(caught.value)


# --- token blocking --------------------------------------------------------


def test_blocks_are_concatenated_and_the_ragged_tail_is_dropped(tmp_path):
    texts = [_words(3), _words(5), _words(4)]  # 12 tokens
    data_dir = _make_data_dir(tmp_path, texts)
    spec = corpus.discover_corpus(data_dir)
    batch = corpus.build_blocks(spec, _StubTokenizer(), nsamples=2, seq_len=4, seed=0)
    assert batch.role == "eval"
    assert batch.input_ids.shape == (2, 4)
    assert batch.input_ids.dtype == torch.long
    assert batch.samples_used == 2


def test_long_records_are_split_across_blocks_instead_of_being_dropped(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(10)])
    spec = corpus.discover_corpus(data_dir)
    batch = corpus.build_blocks(spec, _StubTokenizer(), nsamples=2, seq_len=4, seed=0)
    assert batch.input_ids.shape == (2, 4)
    flat = batch.input_ids.reshape(-1).tolist()
    assert sorted(flat) == sorted(_StubTokenizer.encode(_words(10))[:8])


def test_too_few_blocks_for_the_requested_samples_is_rejected(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(6)])
    spec = corpus.discover_corpus(data_dir)
    with pytest.raises(CorpusInvalid) as caught:
        corpus.build_blocks(spec, _StubTokenizer(), nsamples=3, seq_len=4, seed=0)
    assert caught.value.role == "eval"


def test_a_corpus_shorter_than_one_block_is_rejected(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(3)])
    spec = corpus.discover_corpus(data_dir)
    with pytest.raises(CorpusInvalid):
        corpus.build_blocks(spec, _StubTokenizer(), nsamples=1, seq_len=8, seed=0)


def test_an_empty_corpus_is_rejected(tmp_path):
    spec_dir = tmp_path / "data" / "eval"
    _write_lines(spec_dir / "part-0.jsonl", [])
    spec = corpus.discover_corpus(tmp_path / "data")
    with pytest.raises(CorpusInvalid):
        corpus.build_blocks(spec, _StubTokenizer(), nsamples=1, seq_len=4, seed=0)


def test_allow_short_returns_everything_available_and_says_how_much(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(6)])
    spec = corpus.discover_corpus(data_dir)
    batch = corpus.build_blocks(
        spec, _StubTokenizer(), nsamples=5, seq_len=4, seed=0, allow_short=True
    )
    assert batch.samples_used == 1
    assert batch.input_ids.shape == (1, 4)


def test_allow_short_still_refuses_a_corpus_with_no_whole_block(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(3)])
    spec = corpus.discover_corpus(data_dir)
    with pytest.raises(CorpusInvalid):
        corpus.build_blocks(
            spec, _StubTokenizer(), nsamples=1, seq_len=8, seed=0, allow_short=True
        )


def test_seed_decides_block_order_and_nothing_else(tmp_path):
    texts = [_words(4, seed_char=chr(ord("a") + i)) for i in range(8)]
    data_dir = _make_data_dir(tmp_path, texts)
    spec = corpus.discover_corpus(data_dir)
    tokenizer = _StubTokenizer()

    first = corpus.build_blocks(spec, tokenizer, nsamples=8, seq_len=4, seed=7)
    again = corpus.build_blocks(spec, tokenizer, nsamples=8, seq_len=4, seed=7)
    other = corpus.build_blocks(spec, tokenizer, nsamples=8, seq_len=4, seed=8)

    assert torch.equal(first.input_ids, again.input_ids)
    assert not torch.equal(first.input_ids, other.input_ids)
    key = lambda t: sorted(map(tuple, t.tolist()))  # noqa: E731
    assert key(first.input_ids) == key(other.input_ids)


def test_the_global_rng_does_not_leak_into_block_order(tmp_path):
    import random

    data_dir = _make_data_dir(
        tmp_path, [_words(4, seed_char=chr(ord("a") + i)) for i in range(6)]
    )
    spec = corpus.discover_corpus(data_dir)
    tokenizer = _StubTokenizer()

    random.seed(1234)
    first = corpus.build_blocks(spec, tokenizer, nsamples=6, seq_len=4, seed=3)
    random.seed(99)
    second = corpus.build_blocks(spec, tokenizer, nsamples=6, seq_len=4, seed=3)
    assert torch.equal(first.input_ids, second.input_ids)


# --- load_corpus -----------------------------------------------------------


def test_load_corpus_returns_the_batch_the_spec_and_a_manifest(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(12)])
    loaded = corpus.load_corpus(
        data_dir, _StubTokenizer(), nsamples=4, seq_len=4, seed=0
    )
    assert loaded.batch.role == "eval"
    assert loaded.batch.input_ids.shape == (3, 4)
    assert loaded.batch.samples_used == 3
    assert loaded.spec.path == data_dir / "eval"
    assert tuple(loaded.manifest) == ("eval",)
    assert loaded.manifest["eval"].startswith("sha256:")


def test_load_corpus_reports_a_missing_directory_before_touching_the_tokenizer(
    tmp_path,
):
    class _ExplodingTokenizer:
        def encode(self, text):
            raise AssertionError(
                "tokenizer must not be reached when the corpus is absent"
            )

    with pytest.raises(CorpusMissing):
        corpus.load_corpus(
            tmp_path / "nope", _ExplodingTokenizer(), nsamples=1, seq_len=4, seed=0
        )


def test_load_corpus_is_idempotent_for_the_same_seed(tmp_path):
    data_dir = _make_data_dir(tmp_path, [_words(24)])
    tokenizer = _StubTokenizer()
    first = corpus.load_corpus(data_dir, tokenizer, nsamples=4, seq_len=4, seed=5)
    second = corpus.load_corpus(data_dir, tokenizer, nsamples=4, seq_len=4, seed=5)
    assert torch.equal(first.batch.input_ids, second.batch.input_ids)
    assert first.manifest == second.manifest
