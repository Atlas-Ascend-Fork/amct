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

"""The ``eval/`` corpus: discovery, manifest, jsonl records, token blocks.

A corpus directory holds one subdirectory, ``eval/``, containing one or more
``*.jsonl`` shards of ``{"text": ...}`` records.  There is no ``calib/`` role:
direct quantization derives every scale from the tensor it is handed, so a
calibration pass would read a directory whose contents no number in the report
depends on.

Discovery, digesting and blocking are separate steps on purpose:

* :func:`discover_corpus` never reads a record, so a missing directory is
  reported before any tokenizer is constructed or model is loaded.
* :func:`corpus_manifest` turns the digest into the string the report
  publishes, which makes a rerun on a different corpus visibly a different run.
* :func:`build_blocks` turns records into fixed-width token blocks.  Records are
  concatenated and read continuously, then cut into blocks, so one long record
  contributes several blocks instead of being dropped -- this deliberately
  departs from :func:`amct_pytorch.common.datasets.preproc.pileval_awq`, which
  skips any record longer than ``seq_len`` and can therefore starve a corpus
  made of few long documents.

Block order depends on ``seed`` alone: shuffling uses a private
:class:`random.Random` instance, so neither the global RNG state nor the order in
which the analysis builds its batches can change the result.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import torch

from amct_pytorch.experimental.analysis.constants import EVAL_ROLE, MANIFEST_PREFIX
from amct_pytorch.experimental.analysis.errors import CorpusInvalid, CorpusMissing

_READ_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class CorpusSpec:
    """The corpus directory: where it lives and what it digests to.

    ``files`` is sorted by subdirectory-relative posix path so that discovery
    order is reproducible across filesystems, and ``sha256`` is computed over
    those relative names plus the file bytes, which makes the digest
    independent of where the corpus happens to be checked out.
    """

    role: str
    path: Path
    files: tuple[Path, ...]
    sha256: str


@dataclass(frozen=True)
class CorpusBatch:
    """Token blocks of the corpus, ready to be fed to a model.

    ``samples_used`` is the number of rows actually built, which may be smaller
    than the requested sample count when the corpus is short.
    """

    role: str
    input_ids: torch.Tensor
    samples_used: int


@dataclass(frozen=True)
class Corpus:
    """The measurement batch of one run, plus the manifest the report publishes."""

    batch: CorpusBatch
    spec: CorpusSpec
    manifest: dict[str, str]


def discover_corpus(data_dir: str | Path) -> CorpusSpec:
    """Describe ``data_dir / "eval"`` without reading a record.

    Raises:
        CorpusMissing: the ``eval/`` subdirectory is absent or is not a
            directory.
        CorpusInvalid: the subdirectory exists but holds no ``*.jsonl`` shard.
    """
    root = Path(data_dir)
    if not (root / EVAL_ROLE).is_dir():
        raise CorpusMissing(
            f"corpus directory {root} holds no '{EVAL_ROLE}/' subdirectory"
        )
    return _build_spec(EVAL_ROLE, root)


def corpus_manifest(spec: CorpusSpec) -> dict[str, str]:
    """Publish ``spec``'s digest under its role name."""
    return {spec.role: f"{MANIFEST_PREFIX}{spec.sha256}"}


def read_text_records(spec: CorpusSpec) -> Iterator[tuple[int, str]]:
    """Yield ``(line, text)`` pairs in discovery order.

    ``line`` is the 1-based physical line number *inside the file the record came
    from*, which is what a user needs to fix a bad shard.  Blank lines are
    skipped but still advance that counter.

    Raises:
        CorpusInvalid: a line is not JSON, is not a JSON object, has no ``text``
            field, or its ``text`` field is not a string.  Extra fields on a
            record are ignored.
    """
    for file_path in spec.files:
        rel = file_path.relative_to(spec.path).as_posix()
        with file_path.open("r", encoding="utf-8") as handle:
            for lineno, raw in enumerate(handle, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                yield lineno, _record_text(stripped, spec.role, rel, lineno).strip()


def iter_token_ids(records: Iterable[tuple[int, str]], tokenizer: Any) -> Iterator[int]:
    """Flatten records into a single token id stream, encoding one record at a time."""
    for _lineno, text in records:
        for token in _as_token_list(tokenizer.encode(text)):
            yield int(token)


def build_blocks(
    spec: CorpusSpec,
    tokenizer: Any,
    nsamples: int,
    seq_len: int,
    seed: int,
    *,
    allow_short: bool = False,
) -> CorpusBatch:
    """Cut the corpus of ``spec`` into ``nsamples`` blocks of ``seq_len`` tokens.

    All records are concatenated and read continuously, then cut, so a record
    longer than ``seq_len`` spans several blocks instead of being dropped.  The
    ragged tail shorter than one block is discarded.  ``seed`` picks the block
    order through a private :class:`random.Random`, leaving the global RNG
    untouched.

    Args:
        allow_short: accept fewer blocks than ``nsamples``; a short corpus is
            measured as far as it goes rather than refused.  It never accepts
            a corpus that cannot fill a single block.

    Raises:
        ValueError: ``nsamples`` or ``seq_len`` is not positive.
        CorpusInvalid: the corpus holds no whole block, or -- without
            ``allow_short`` -- fewer blocks than requested.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if nsamples <= 0:
        raise ValueError(f"nsamples must be positive, got {nsamples}")

    token_ids = list(iter_token_ids(read_text_records(spec), tokenizer))
    n_blocks = len(token_ids) // seq_len
    if n_blocks == 0:
        raise CorpusInvalid(
            f"corpus holds {len(token_ids)} token(s), not one whole block of seq_len={seq_len}",
            role=spec.role,
            path=spec.path,
            line=0,
        )

    order = list(range(n_blocks))
    random.Random(seed).shuffle(order)

    if n_blocks < nsamples and not allow_short:
        raise CorpusInvalid(
            f"corpus holds {n_blocks} block(s) of seq_len={seq_len}, "
            f"fewer than the {nsamples} sample(s) requested",
            role=spec.role,
            path=spec.path,
            line=0,
        )

    rows = [
        token_ids[index * seq_len : (index + 1) * seq_len] for index in order[:nsamples]
    ]
    return CorpusBatch(
        role=spec.role,
        input_ids=torch.tensor(rows, dtype=torch.long),
        samples_used=len(rows),
    )


def load_corpus(
    data_dir: str | Path,
    tokenizer: Any,
    nsamples: int,
    seq_len: int,
    seed: int,
) -> Corpus:
    """Discover, block and manifest the ``eval/`` corpus in one call.

    Discovery runs before the tokenizer is touched, so an absent corpus is
    reported as :class:`CorpusMissing` without paying for a tokenizer or a
    model load.  A corpus shorter than ``nsamples`` blocks is measured as far
    as it goes, and ``CorpusBatch.samples_used`` says how far that was.
    """
    spec = discover_corpus(data_dir)
    batch = build_blocks(spec, tokenizer, nsamples, seq_len, seed, allow_short=True)
    return Corpus(batch=batch, spec=spec, manifest=corpus_manifest(spec))


def _build_spec(role: str, root: Path) -> CorpusSpec:
    """Describe ``root / role``: its shards in stable order and their digest."""
    path = root / role
    files = tuple(
        sorted(
            path.glob("**/*.jsonl"), key=lambda item: item.relative_to(path).as_posix()
        )
    )
    if not files:
        raise CorpusInvalid("no *.jsonl shard found", role=role, path=path, line=0)
    return CorpusSpec(role=role, path=path, files=files, sha256=_digest(files, path))


def _digest(files: Sequence[Path], root: Path) -> str:
    """Hash relative names and bytes, so the digest ignores the checkout path."""
    hasher = hashlib.sha256()
    for file_path in files:
        hasher.update(file_path.relative_to(root).as_posix().encode("utf-8"))
        hasher.update(b"\0")
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_READ_CHUNK_BYTES), b""):
                hasher.update(chunk)
        hasher.update(b"\0")
    return hasher.hexdigest()


def _record_text(stripped: str, role: str, rel: str, lineno: int) -> str:
    """Decode one non-blank jsonl line and return its ``text`` field."""
    try:
        record = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise CorpusInvalid(
            f"not a valid JSON object: {exc.msg}", role=role, path=rel, line=lineno
        ) from exc
    if not isinstance(record, dict):
        raise CorpusInvalid(
            f"record is a {type(record).__name__}, not a JSON object",
            role=role,
            path=rel,
            line=lineno,
        )
    if "text" not in record:
        raise CorpusInvalid(
            "record has no 'text' field", role=role, path=rel, line=lineno
        )
    body = record["text"]
    if not isinstance(body, str):
        raise CorpusInvalid(
            f"'text' field is a {type(body).__name__}, not a string",
            role=role,
            path=rel,
            line=lineno,
        )
    return body


def _as_token_list(encoded: Any) -> list:
    """Normalise whatever ``tokenizer.encode`` returned into a flat id list."""
    if isinstance(encoded, torch.Tensor):
        return encoded.reshape(-1).tolist()
    if isinstance(encoded, (list, tuple)):
        return list(encoded)
    raise TypeError(
        f"tokenizer.encode must return a tensor or a sequence of ids, got {type(encoded).__name__}"
    )
