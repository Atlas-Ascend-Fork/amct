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

"""Engineering error vocabulary for the sensitivity analysis.

Every failure the analysis distinguishes exists here as a class, so a caller can
catch :class:`AnalysisError` and read ``code`` to decide whether the run should
be retried, skipped, or reported to the user.  Nothing in this module
raises on its own: raising is always the caller's decision, made at the point
where the offending object (model, corpus line, block) is still in scope.
"""

from __future__ import annotations

ERROR_CODES = (
    "model_not_registered",
    "corpus_missing",
    "corpus_invalid",
    "approx_unsupported_blockwise",
    "snapshot_restore_failed",
    "measurement_unstable",
    "oom",
)


class AnalysisError(RuntimeError):
    """Base class of every analysis error, carrying a machine-readable ``code``.

    ``code`` is a class attribute so that it stays readable on the class itself
    (used by dispatch tables and tests) as well as on an instance.
    """

    code: str = "analysis_error"

    def __init__(self, message: str = "") -> None:
        self.message = message
        super().__init__(self._render())

    def _render(self) -> str:
        if self.message:
            return f"[{self.code}] {self.message}"
        return f"[{self.code}]"


class ModelNotRegistered(AnalysisError):
    """The requested model name has no registered adapter."""

    code = "model_not_registered"


class CorpusMissing(AnalysisError):
    """The corpus directory the run reads is absent or unreadable."""

    code = "corpus_missing"


class CorpusInvalid(AnalysisError):
    """A corpus directory exists but its contents cannot be consumed.

    ``role`` names the subdirectory (``eval``), ``path`` the file
    inside it, and ``line`` the 1-based physical line to blame -- or 0 when no
    single line is at fault (missing files, too few tokens).  All three are
    rendered into ``str()`` so that a log line alone is enough to locate the
    problem.

    ``role`` defaults to the empty string so that every documented code can be
    raised uniformly with a bare message (dispatch tables, generic error-code
    tests).  A real call site always knows which role it was reading, and then
    the location is rendered; with no role there is no location to render and
    ``str()`` falls back to the plain ``[code] message`` shape.
    """

    code = "corpus_invalid"

    def __init__(
        self,
        message: str = "",
        *,
        role: str = "",
        path: str | None = None,
        line: int = 0,
    ) -> None:
        self.role = role
        self.path = str(path) if path is not None else None
        self.line = line
        super().__init__(message)

    def _render(self) -> str:
        if not self.role:
            return super()._render()
        where = f"{self.role}/"
        if self.path:
            where = f"{where}{self.path} "
        where = f"{where}line {self.line}"
        if self.message:
            return f"[{self.code}] {where}: {self.message}"
        return f"[{self.code}] {where}"


class ApproxUnsupportedBlockwise(AnalysisError):
    """The approx method has no defined behaviour for this block shape."""

    code = "approx_unsupported_blockwise"


class SnapshotRestoreFailed(AnalysisError):
    """The exempt measurement came back systematically inverted.

    An exempt gain is a delta between two measured states of the same model --
    the fully quantized baseline and that baseline with one unit's quantizers
    switched off -- so a run of negative gains means the measurement is wrong,
    not noisy.  The name predates the direct-quantization path, which keeps no
    weight snapshot; the code is kept for compatibility, the meaning is
    "the exempt measurement is broken".
    """

    code = "snapshot_restore_failed"


class MeasurementUnstable(AnalysisError):
    """Repeated measurements of the same variant disagree beyond tolerance."""

    code = "measurement_unstable"


class OutOfMemory(AnalysisError):
    """The device ran out of memory for this variant."""

    code = "oom"


ANALYSIS_ERROR_CLASSES: dict[str, type[AnalysisError]] = {
    "model_not_registered": ModelNotRegistered,
    "corpus_missing": CorpusMissing,
    "corpus_invalid": CorpusInvalid,
    "approx_unsupported_blockwise": ApproxUnsupportedBlockwise,
    "snapshot_restore_failed": SnapshotRestoreFailed,
    "measurement_unstable": MeasurementUnstable,
    "oom": OutOfMemory,
}
