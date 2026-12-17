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

"""Quantization sensitivity analysis: per-unit loss attribution.

The public entry point is :func:`analyze_sensitivity`; everything else the
package exposes is the vocabulary a caller needs to read or extend a report
(:class:`~amct_pytorch.experimental.analysis.unit_builder.AnalysisUnit`,
the error codes of :mod:`~amct_pytorch.experimental.analysis.errors`)
rather than an alternative way to run the analysis.
"""

from __future__ import annotations

from amct_pytorch.experimental.analysis.pipeline import analyze_sensitivity

__all__ = ["analyze_sensitivity"]
