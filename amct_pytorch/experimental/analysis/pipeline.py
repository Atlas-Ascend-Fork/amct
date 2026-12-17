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

"""The direct-quantization orchestration behind ``analyze_sensitivity``.

This module is the ``analyze_sensitivity`` entry point.  "Direct" names the
quantization it builds: no PTQ algorithm runs, so no calibration corpus is
read.  The one dtype the analysis measures -- int -- quantizes from the
tensor it is handed: the weight scale is per-channel absmax and
activations are quantized per token on the fly.  A variant is therefore
exactly "which quantizers are enabled",
no variant writes a weight, and every measured variant is reachable by
switch alone.

What the orchestration adds over the modules it drives:

* The resident-model assembly.  The adapters load one transformer block at
  a time (:meth:`BaseModel.build_quant_block`) and the analysis needs the
  whole graph resident for the mixed-path backward.
  :func:`assemble_model` materializes every quantized block into the HF
  skeleton, loads the embedding, the final norm and the head, and moves
  the result to the device.  Blockwise residency stays a caller decision
  -- ``mode="blockwise"`` with ``methods=("full",)`` -- and
  :func:`~amct_pytorch.experimental.analysis.probe.check_approx_supported` refuses the
  ``approx`` half of such a plan before any forward runs.
* The per-format rebuild.  A bit width lives inside every quantizer
  object, so each format rebuilds its blocks from the checkpoint -- the
  source of truth -- instead of mutating live quantizers.  The rebuild is
  what keeps a W4A4 run and a W8A8 run independent measurements rather
  than one model with stale widths.
* The phase order, per format: units; the
  approximation (when the methods ask for it); the probe reconciliation;
  the measured pass -- FP baseline, solo harms, full-quantization
  baseline, exempt gains -- every score landing on the "mean per-token
  loss delta" scale through
  :func:`~amct_pytorch.experimental.analysis.measure.mean_token_delta`.
* The aborts, the resume state and the partial report.  The sentinel, the
  monotonicity check and the fingerprint live in their own modules; this
  one decides when they run, what a partial report holds when they fire,
  and when the state file is written and cleared.

Direct quantization also settles a question the calibrated path answers
with machinery: a fixed batch always produces the same forward, so the
noise floor measures the corpus -- the standard error of the whole-set
delta, estimated from the spread of the delta across disjoint slices of the
measurement set -- not the quantizer.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from amct_pytorch.experimental.analysis.constants import (
    ADDITIVITY_RESIDUAL_LIMIT,
    ANALYSIS_SUPPORTED_MODELS,
    CALI_BSZ,
    COLLAPSE_LOSS,
    DEFAULT_FORMATS,
    DEFAULT_METHODS,
    MODE_BLOCKWISE,
    NOISE_REPEATS,
    NSAMPLES,
    PROBE_UNITS,
    REFINE_UNITS,
    SEQ_LEN,
    SOURCE_APPROX_FILLED,
    SOURCE_MEASURED,
    UNATTRIBUTABLE_AMPLIFICATION,
    VALID_METHODS,
)
from amct_pytorch.experimental.analysis.corpus import load_corpus
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    ApproxUnsupportedBlockwise,
    ModelNotRegistered,
)
from amct_pytorch.experimental.analysis.measure import (
    BaselineCache,
    abort_if_unstable,
    amp_ratio_of,
    apply_negative_sentinel,
    callable_fingerprint,
    check_exempt_negative_batch,
    check_monotonicity,
    clear_state,
    estimate_sigma,
    is_routing_dominant,
    load_state,
    mean_token_delta,
    measure_variant,
    save_state,
    state_fingerprint,
    variant_losses,
)
from amct_pytorch.experimental.analysis.probe import (
    ProbeVerdict,
    approx_unit_harm,
    judge_format,
    probe_summary,
    select_probe_units,
    select_refine_units,
)
from amct_pytorch.experimental.analysis.report import (
    additivity_verdict,
    advise_unit,
    build_report,
    completeness_of,
    monotonicity_flag,
    protect_gain_of,
    rank_by_exempt_gain,
    rank_by_scores,
    sigma_for,
    unit_flags,
    write_report,
)
from amct_pytorch.experimental.analysis.unit_builder import AnalysisUnit, build_units
from amct_pytorch.experimental.analysis.variant import (
    FormatSpec,
    VariantBuilder,
    exempt_variant,
    float_variant,
    full_variant,
    parse_formats,
    solo_variant,
)
from amct_pytorch.quantization.bit_policy import BitPolicy

_tool_version: str | None = None


def tool_version() -> str:
    """Return the amct-pytorch version string the report publishes.

    Read from the ``.version`` file the packaging itself uses, once per
    process; a tree without one (an installed wheel, say) falls back to
    naming the torch runtime so the string still identifies something.
    """
    global _tool_version
    if _tool_version is None:
        candidate = Path(__file__).resolve().parents[2] / ".version"
        try:
            version = candidate.read_text(encoding="utf-8").strip() or "unknown"
        except OSError:
            version = f"unknown (torch {torch.__version__})"
        _tool_version = f"amct-pytorch {version}"
    return _tool_version


# --- the arguments the adapters read ----------------------------------------------


def direct_quant_args(
    model: str,
    device: str,
    fmt: FormatSpec,
    *,
    quant_target: Sequence[str] = ("mlp", "attn-linear"),
    seq_len: int = SEQ_LEN,
    trust_remote_code: bool = False,
) -> SimpleNamespace:
    """Return the argument namespace a direct-quant adapter reads.

    The algorithm list is empty, which is what makes this "direct": the
    quantizers fall through ``algo_forward`` untouched and quantize with
    their dtype object alone.  The bit policy is a real
    :class:`~amct_pytorch.quantization.bit_policy.BitPolicy` built from the
    uniform cfg, because the quant wrappers subscript it for
    ``LayerBits`` objects, not plain dictionaries.  The bit policy is uniform -- one
    ``(w_bits, a_bits)`` pair for every projection -- because the analysis
    compares formats, and a per-projection policy would make "the W4A4
    run" name a model it did not measure.
    """
    # Every projection name the quant wrappers subscript their group with,
    # each carrying the format's uniform pair: the wrappers read
    # ``bit_policy[group][projection]`` directly, and a missing key is a
    # KeyError at build time rather than a fallback.
    per_projection = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
        "wq_a",
        "wq_b",
        "wkv",
        "wo_b",
        "wo_a",
        "out_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "in_proj_qkvz",
        "in_proj_ba",
    )
    projection_bits = {
        name: {"w_bits": fmt.w_bits, "a_bits": fmt.a_bits} for name in per_projection
    }
    group_cfg = {
        "w_bits": fmt.w_bits,
        "a_bits": fmt.a_bits,
        **projection_bits,
    }
    bits: dict[str, Any] = {
        "w_bits": fmt.w_bits,
        "a_bits": fmt.a_bits,
        # The cache group is read only through ``BitPolicy.cache_bits`` with
        # the four projection names ``q``/``k``/``p``/``v`` -- the exact keys
        # ``ensure_bit_policy`` builds.  Anything else (``q_bits``, ``w_bits``)
        # has no reader, so ``cache_bits`` would stay on its 16-bit default and
        # a run labelled W4A4 would keep a float attention cache.
        "attn-cache": {key: fmt.a_bits for key in ("q", "k", "p", "v")},
        "attn-linear": dict(group_cfg),
        "mlp": dict(group_cfg),
        "moe": dict(group_cfg),
        "moe.routed": dict(group_cfg),
        "moe.shared": dict(group_cfg),
    }
    return SimpleNamespace(
        model=model,
        model_name="",
        device=device,
        quant_dtype=fmt.dtype_name,
        quant_target=tuple(quant_target),
        algos=[],
        seq_len=seq_len,
        trust_remote_code=trust_remote_code,
        bit_policy=BitPolicy(bits),
        w_bits=fmt.w_bits,
        a_bits=fmt.a_bits,
    )


def resolve_model_name(model: str) -> str:
    """Return the registry name for ``model``: itself, its basename, or
    the architecture its checkpoint declares.

    A path names the model by its directory while the registry holds the
    short name.  The basename rarely matches either -- a checkpoint is
    called "Qwen3-0.6B" while the registry holds "qwen3" -- so the
    checkpoint's ``config.json`` ``architectures`` field is the third and
    decisive spelling: the ``Qwen3ForCausalLM`` it declares resolves to
    the adapter that builds exactly that architecture.  An unregistered
    name is returned as typed: the adapter lookup that follows raises the
    error, and the error should name what the caller actually passed.

    A *registered* name that is not in
    :data:`~amct_pytorch.experimental.analysis.constants.ANALYSIS_SUPPORTED_MODELS`
    is refused here instead: the registry says an adapter can build the model,
    which is a weaker claim than "this analysis has measured it end to end".

    Raises:
        ModelNotRegistered: the checkpoint resolves to an adapter that is
            registered but not supported by this analysis.
    """
    from amct_pytorch.common.models import MODEL_REGISTRY
    from amct_pytorch.common.models.llm import register_llm_models

    register_llm_models()
    candidates = [model, Path(model).name]
    declared = _declared_architectures(model)
    for architecture in declared:
        stem = architecture.removesuffix("ForCausalLM")
        candidates.extend([stem, stem.lower(), _snake_case(stem)])
    registered: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        try:
            MODEL_REGISTRY.get_item(candidate)
        except KeyError:
            continue
        # A supported spelling wins even when a later/unrelated candidate is
        # also registered: a directory named after one model can hold another
        # model's checkpoint, and the architecture the checkpoint declares is
        # the one that describes its weights.
        if candidate in ANALYSIS_SUPPORTED_MODELS:
            return candidate
        registered.append(candidate)
    # The declared class name and the registry key do not have to be spelled
    # the same way: DeepSeek V3.2 declares ``DeepseekV32`` while the registry
    # holds ``deepseek_v3_2``, and no spelling rule recovers the underscore
    # the class name never had.  This pass runs whenever an architecture is
    # declared -- not only when the direct spellings found nothing: a
    # checkpoint whose directory happens to be named after some *other*
    # registered model would otherwise never have its declared architecture
    # looked at, and once the declared model is added to the supported set the
    # directory name would start refusing it.
    aliases = _registered_aliases(MODEL_REGISTRY, declared)
    for alias in aliases:
        if alias in ANALYSIS_SUPPORTED_MODELS:
            return alias
    # The declared spelling comes first in the refusal below: it is the one
    # the checkpoint itself claims, while the directory name is only a label
    # the caller may have put on it.
    registered = list(dict.fromkeys(aliases + registered))
    if registered:
        # Registered is not the same as verified: an adapter that can build a
        # model has not necessarily been measured through this analysis's four
        # legs.  Refusing here keeps an unverified architecture from producing
        # a report whose numbers nobody has ever read plausibly.
        raise ModelNotRegistered(
            f"model '{registered[0]}' is registered but has not been verified for "
            f"this analysis; supported models: "
            f"{', '.join(sorted(ANALYSIS_SUPPORTED_MODELS))}"
        )
    if declared:
        # The checkpoint names its architecture and we know no adapter for it.
        # Saying so here beats returning the path and failing inside the
        # adapter lookup, where the message can only quote what the caller
        # passed -- a directory name that has nothing to do with the model.
        raise ModelNotRegistered(
            f"the checkpoint at {model!r} declares architecture(s) "
            f"{', '.join(declared)}, none of which has a registered adapter; "
            f"supported models: {', '.join(sorted(ANALYSIS_SUPPORTED_MODELS))}"
        )
    return model


def _declared_architectures(model: str) -> tuple[str, ...]:
    """Return the ``architectures`` names of ``model``'s checkpoint, if any.

    Every malformed shape a real ``config.json`` can carry collapses to "no
    architecture declared" instead of escaping as a bare ``TypeError`` /
    ``AttributeError``: the field is ``null`` in plenty of hand-edited
    configs, a single string when someone wrote it without the list, and an
    entry that is not a string in the odd converted checkpoint.  None of
    those says *which* model the checkpoint holds, so the name resolution
    falls back to the directory spelling, as it does for any checkpoint
    without a usable declaration.
    """
    config = Path(model) / "config.json"
    if not config.is_file():
        return ()
    try:
        payload = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if not isinstance(payload, dict):
        return ()
    declared = payload.get("architectures")
    if isinstance(declared, str):
        # A string where a list belongs is one architecture, not a sequence
        # of characters -- the old loop spelled "Qwen3ForCausalLM" out as Q,
        # w, e...
        declared = [declared]
    if not isinstance(declared, (list, tuple)):
        return ()
    return tuple(name for name in declared if isinstance(name, str) and name.strip())


def _registered_aliases(registry: Any, declared: Sequence[str]) -> list[str]:
    """Return the registered keys that spell one of ``declared`` differently.

    Both sides are compared with everything but letters and digits removed
    (``DeepseekV32ForCausalLM`` -> ``deepseekv32forcausallm``, then the
    ``ForCausalLM`` suffix dropped) so that ``DeepseekV32`` meets
    ``deepseek_v3_2``.  The comparison only widens the set of names the
    *error* can name correctly; it can never admit a format the registry does
    not hold, and the supported-set check still runs on the result.
    """
    try:
        keys = tuple(registry.items())
    except AttributeError:
        return []
    wanted = {
        _collapsed_spelling(name.removesuffix("ForCausalLM")) for name in declared
    }
    return [key for key in keys if _collapsed_spelling(key) in wanted]


def _collapsed_spelling(name: str) -> str:
    """Return ``name`` lowercased with every non-alphanumeric removed."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _snake_case(name: str) -> str:
    """Return ``name`` in the registry's snake spelling ("DeepseekV32" ->
    "deepseek_v32"), so a declared architecture matches an adapter whose
    name kept its family prefix."""
    result = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", result).lower()


# --- the resident-model assembly ----------------------------------------------------


def assemble_model(adapter: Any, device: str) -> torch.nn.Module:
    """Materialize every quantized block into the skeleton, on ``device``.

    After this returns, the skeleton's decoder layers hold the quantized
    blocks, the embedding, the final norm and the head are loaded, and the
    whole module sits on ``device`` in eval mode.  The assembled module is
    returned -- the same object as ``adapter.model`` -- so the caller
    forwards through it while the adapter keeps addressing its parts.

    Raises:
        AnalysisError: the adapter holds no skeleton or reports no layer
            count, so the analysis cannot know what to materialize.
    """
    skeleton = getattr(adapter, "model", None)
    if not isinstance(skeleton, torch.nn.Module):
        raise AnalysisError(
            "the adapter holds no model skeleton to assemble into; the "
            "direct analysis needs an adapter that builds quantized blocks"
        )
    num_layers = getattr(adapter, "num_layers", None)
    if not isinstance(num_layers, int) or num_layers <= 0:
        raise AnalysisError(
            f"the adapter reports no usable layer count (got {num_layers!r}); "
            "the analysis cannot size the resident model"
        )
    adapter.load_embed_state_dict()
    # The decoder layer list does not sit at one fixed path: HuggingFace-style
    # skeletons nest it under a ``.model`` submodule, while the vendored
    # DeepSeek/GLM ones hang it directly off the root.  Resolve it instead of
    # spelling one of the two.
    container = getattr(skeleton, "model", skeleton)
    layers = getattr(container, "layers", None)
    if layers is None:
        raise AnalysisError(
            "the adapter's skeleton exposes no decoder layer list under "
            "'.model.layers' or '.layers'; the analysis cannot materialize the "
            "quantized blocks"
        )
    for layer_idx in range(num_layers):
        layers[layer_idx] = adapter.build_quant_block(layer_idx)
    target = torch.device(device)
    skeleton.to(device=target)
    skeleton.eval()
    if target.type == "npu":
        torch.npu.empty_cache()
    return skeleton


def model_fingerprint_of(model_path: str) -> str:
    """Return a content digest of the checkpoint at ``model_path``.

    The digest covers the weight map -- every weight name and the shard it
    lives in -- plus each shard's byte size, so it moves whenever the
    checkpoint does.  It is the identity the report publishes for manually
    comparing two runs and the one the resume state includes; it is
    deliberately not a full content hash, because hashing a 671B
    checkpoint would outlast the analysis of it.
    """
    from compressed_tensors.utils.safetensors_load import get_weight_mappings

    weight_map = get_weight_mappings(model_path)
    payload = hashlib.sha256()
    for name in sorted(weight_map):
        payload.update(name.encode("utf-8"))
        payload.update(weight_map[name].encode("utf-8"))
    for shard in sorted(set(weight_map.values())):
        try:
            size = Path(model_path, shard).stat().st_size
        except OSError:
            size = -1
        payload.update(shard.encode("utf-8"))
        payload.update(str(size).encode("ascii"))
    return f"sha256:{payload.hexdigest()}"


# --- small pieces the phases share ----------------------------------------------------


def _default_loss(
    module: torch.nn.Module,
    batch: torch.Tensor,
    forward_fn: Callable[..., Any] | None = None,
) -> torch.Tensor:
    """The approximation loss: minus the summed per-token logprobs.

    Built from the same shifted-logprob computation the measured pass
    scores with, so the two legs judge the model on one scale; a loss
    spelled differently here would put the approximation and the
    measurement out of proportion without either noticing.

    ``forward_fn`` travels with the loss rather than being dropped: the
    measured legs go through :func:`measure_variant`, which takes the
    caller's forward hook, and a model that needs extra inputs (position
    ids, an attention mask) would otherwise be approximated through a
    different forward than the one it was measured with -- two legs, two
    models, and a probe verdict that means nothing.
    """
    from amct_pytorch.experimental.analysis.measure import logits_of, shifted_logprobs

    with torch.enable_grad():
        logits = logits_of(module, batch, forward_fn)
    return -shifted_logprobs(logits, batch).sum()


def _noise_floor(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    forward_fn: Callable[..., Any] | None,
    batch_size: int,
    repeats: int,
    baseline: torch.Tensor,
) -> float:
    """Return the noise floor of the *whole-set* mean delta.

    The repeats are disjoint slices of the measurement set, and each slice's
    mean is one observation of how much the delta moves when the sample set
    moves.  The spread of those slice means is not yet the number the
    thresholds compare against: every score in the report is a mean over the
    *whole* set, and the standard error of that mean is the slice spread
    divided by ``sqrt(k)`` for ``k`` slices.  Dividing here is what puts the
    floor on the same scale as the scores -- left undivided it would be
    ``sqrt(k)`` too wide (about 2.8x at the default eight repeats), making
    ``gain < sigma`` fire on numbers that are inside the noise and
    ``gain >= 2 * sigma`` miss gains that are not.

    Under direct quantization a fixed batch always forwards identically, so
    the spread measures the corpus: how much the per-token delta moves when
    the sample set moves.  Each repeat measures one disjoint slice of the
    set against the same slice of the cached baseline, which keeps the
    comparison per-token exact.
    """
    if repeats < 2:
        return 0.0
    rows = inputs.shape[0]
    slice_size = max(1, rows // repeats)
    deltas: list[float] = []
    for start in range(0, rows, slice_size):
        piece = inputs[start : start + slice_size]
        if piece.shape[0] == 0:
            continue
        losses = variant_losses(model, piece, forward_fn, batch_size)
        base = baseline[start : start + slice_size]
        if base.shape[0] != losses.shape[0]:
            continue
        deltas.append(mean_token_delta(base, losses))
    if len(deltas) < 2:
        return 0.0
    # ``deltas`` holds one mean per slice; the report's scores are means over
    # all of them, so the floor is their standard error, not their spread.
    return estimate_sigma(deltas) / math.sqrt(len(deltas))


def collapsed_formats_of(
    all_quant_loss: Mapping[str, float | None],
    formats: Sequence[Any],
) -> frozenset[str]:
    """Return the formats whose whole-model loss reached the collapse mark.

    A collapsed format is published rather than refused: it is flagged
    ``collapsed`` and its advice is read with that in mind.  The decision is
    taken here rather than inside the summary block because the monotonicity
    check needs it *first*: a collapsed format inverts the gain order by
    construction, so judging it for monotonicity would abort a run whose
    numbers are exactly reproducible.

    ``None`` names a format with no whole-model baseline, which is not a
    collapse -- nothing was measured to compare against.
    """
    return frozenset(
        fmt.identifier
        for fmt in formats
        if all_quant_loss.get(fmt.identifier) is not None
        and all_quant_loss[fmt.identifier] >= COLLAPSE_LOSS
    )


def additive_residuals(
    all_quant_loss: Mapping[str, float | None],
    solo_by_format: Mapping[str, Mapping[str, float]],
) -> dict[str, float | None]:
    """Return ``{format: |amplification - 1|}`` for the additivity verdict.

    ``amplification = all_quant_loss / sum(solo_harm)``: how much the units
    amplify once they are quantized together.  Near 1 the whole-model loss is
    what the per-unit scores add up to; 13 means it is not, and the per-unit
    numbers are a decomposition of something that does not decompose.

    ``None`` where the sum is not positive or the baseline is missing: an
    amplification cannot be formed, and inventing 0.0 would publish "green"
    for a format that was never checked.
    """
    result: dict[str, float | None] = {}
    for fmt, total in all_quant_loss.items():
        scores = solo_by_format.get(fmt) or {}
        summed = sum(float(value) for value in scores.values())
        if total is None or summed <= 0.0 or not math.isfinite(summed):
            result[fmt] = None
            continue
        amplification = float(total) / summed
        result[fmt] = abs(amplification - 1.0)
    return result


def unattributable_formats(
    residuals: Mapping[str, float | None],
    *,
    limit: float = UNATTRIBUTABLE_AMPLIFICATION - 1.0,
) -> frozenset[str]:
    """Return the formats whose per-unit scores no longer describe the whole.

    This is the verdict that decides whether advice and a ranking are
    published.  A degraded format (:func:`collapsed_formats_of`) is still
    actionable as long as its units add up: recovering from a large loss and
    having additive unit scores are independent facts, so the two decisions
    are taken separately.  The measured values behind both marks are in
    :mod:`amct_pytorch.experimental.analysis.constants`.
    """
    return frozenset(
        fmt
        for fmt, residual in residuals.items()
        if residual is not None
        and math.isfinite(float(residual))
        and float(residual) >= limit
    )


def _monotonic_flags(report: Any) -> dict[str, list[str]]:
    """Return ``{unit: [format pairs it inverted on]}`` from the check."""
    flags: dict[str, list[str]] = {}
    for unit, pair, _values in report.violations:
        flags.setdefault(unit, []).append(f"{pair.low}<{pair.high}")
    return flags


# --- the entry point ----------------------------------------------------------------------


def analyze_sensitivity(
    model: str,
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    formats: Sequence[str] = DEFAULT_FORMATS,
    methods: Sequence[str] = DEFAULT_METHODS,
    probe_units: int = PROBE_UNITS,
    refine_units: int = REFINE_UNITS,
    protect_gain: float | None = None,
    noise_repeats: int = NOISE_REPEATS,
    device: str = "npu:0",
    cali_bsz: int = CALI_BSZ,
    nsamples: int = NSAMPLES,
    seq_len: int = SEQ_LEN,
    seed: int = 0,
    mode: str = "resident",
    forward_fn: Callable[[torch.nn.Module, torch.Tensor], Any] | None = None,
    loss_fn: Callable[[torch.nn.Module, object], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run the sensitivity analysis and return the report document.

    The direct-quantization contract:

    * ``formats`` are parsed by
      :func:`~amct_pytorch.experimental.analysis.variant.parse_formats`; each format is
      measured against the same corpus and the same units, with the model
      rebuilt per format from the checkpoint.
    * ``methods`` sequences the phases.  ``("approx",
      "full")`` runs the mixed-path approximation, the per-format probe
      reconciliation, and the measured pass; ``("full",)`` measures
      everything with no approximation; ``("approx",)`` stops after the
      probe and reports what the approximation may be trusted for.
    * ``probe_units`` and ``refine_units`` spend the measurement budget on
      two different questions.  ``probe_units`` draws a stratified sample
      over the whole score range and asks whether the approximation can be
      trusted at all; ``refine_units`` re-measures the highest-ranked units
      and asks what the recommendation actually buys.  Only the second one
      grounds the head of the ranking, which is the part a consumer acts on
      -- the approximation ranks well but estimates the amplitude at about
      half its measured value, so a protection list built from estimates
      understates its own value.  Both default to
      :data:`~amct_pytorch.experimental.analysis.constants.PROBE_UNITS` and
      :data:`~amct_pytorch.experimental.analysis.constants.REFINE_UNITS`;
      ``refine_units=0`` disables the refinement.
    * ``mode="resident"`` assembles the whole model on ``device``.
      ``mode="blockwise"`` has no driver in this release: the call raises
      ``ApproxUnsupportedBlockwise`` up front rather than running a resident
      measurement while claiming blockwise residency, which would defeat the
      one thing the caller asked for.
    * ``forward_fn`` is how every forward is run: a callable
      ``(module, input_ids) -> logits`` whose return is a tensor or an object
      with a ``.logits`` tensor.  ``None`` runs the bare ``module(input_ids)``.
      Pass it when the model needs inputs beyond the token ids (an attention
      mask, position ids).  The measured legs and the approximate leg both
      call it, so the whole run judges the model through one forward contract
      -- an approximation scored through a different call would not be
      comparable with what it is reconciled against.  A non-``None`` hook is
      digested into the resume fingerprint, so replacing it forces a
      re-measure rather than mixing two contracts in one report.
    * ``loss_fn`` is how the approximate leg scores a forward: a callable
      ``(module, input_ids) -> Tensor`` returning the scalar loss to minimise.
      ``None`` uses the negated summed log probabilities, computed from the
      same shifted logprobs the measured pass scores with.  It affects
      ``approx_harm`` and the probe reconciliation only -- ``solo_harm`` and
      ``exempt_gain`` come from the per-forward token losses and do not read
      it.  It is still digested into the resume fingerprint: the approximate
      results are not written to the state, so the digest is not what keeps
      them apart, but a resumed run that swapped this hook would read the
      probe verdict and the ``approx_only`` fills of one contract against a
      measurement made under another.  Replacing either hook therefore
      re-measures rather than resumes.

    ``data_dir`` must hold one subdirectory, ``eval/``.  It is the only
    corpus the run reads: direct quantization derives every scale from the
    tensor it is handed, so there is no calibration pass to feed.

    The checkpoint is loaded without executing code shipped inside it: the
    tokenizer and the adapter both open it with ``trust_remote_code=False``.
    The supported set ships in ``transformers``, and turning the flag on
    would run Python that travels with the weights.

    Raises:
        AnalysisError: any argument is malformed or the corpus contract
            is violated (the startup errors).
        ApproxUnsupportedBlockwise: ``mode="blockwise"`` was requested.  No
            blockwise driver exists yet, so this is refused instead of being
            silently served the resident path.
        ModelNotRegistered: the model has no adapter declaration.
        OutOfMemory: a measurement forward did not fit.
        SnapshotRestoreFailed: the exempt gains inverted in a batch.
        MeasurementUnstable: monotonicity inverted on a quarter of the
            comparable unit-format pairs.
    """
    _validate_run_arguments(
        probe_units=probe_units,
        refine_units=refine_units,
        noise_repeats=noise_repeats,
        cali_bsz=cali_bsz,
        nsamples=nsamples,
        seq_len=seq_len,
        protect_gain=protect_gain,
        mode=mode,
        device=device,
    )
    format_specs = list(parse_formats(formats))
    parsed = tuple(fmt.identifier for fmt in format_specs)
    method_order = _validate_methods(methods)
    from amct_pytorch.experimental.analysis.probe import check_approx_supported

    check_approx_supported(mode, method_order)
    if mode == MODE_BLOCKWISE:
        # ``check_approx_supported`` only refuses ``blockwise`` together with
        # ``approx``.  On its own, ``blockwise`` reaches the resident path
        # below and assembles the whole model -- exactly the thing the caller
        # passed it to avoid -- and then reports ``mode: blockwise`` in a
        # report that was measured resident.  There is no blockwise driver in
        # this release, so the honest answer is to refuse.
        raise ApproxUnsupportedBlockwise(
            f"{MODE_BLOCKWISE} loading has no measurement driver in this "
            "release: the run would assemble the whole model on the device "
            "while reporting blockwise residency.  Use 'resident', or wait "
            "for the blockwise driver"
        )

    model_name = resolve_model_name(model)
    model_fp = model_fingerprint_of(model)
    corpus = load_corpus(data_dir, _tokenizer_of(model), nsamples, seq_len, seed)
    inputs = corpus.batch.input_ids
    # The measurement batch travels to the device the model was assembled
    # on; every shard of every variant forward then reads tokens that are
    # already resident, and no per-forward copy hides in the loop.
    inputs = inputs.to(torch.device(device))
    manifest = corpus.manifest

    # ``nsamples``/``seq_len``/``cali_bsz`` are in the fingerprint because
    # they decide *which tokens* every cached score was measured over.  The
    # manifest hashes the corpus files, which do not move when the requested
    # sample count does -- without these three a resumed run would difference
    # scores from one measurement set against baselines from another.
    #
    # ``device`` and the two hooks are there for the same reason one step
    # further out: they decide *how* each forward runs, so a resume that
    # swapped either would mix scores measured two different ways.
    fingerprint = state_fingerprint(
        data_manifest=manifest,
        seed=seed,
        formats=parsed,
        methods=method_order,
        tool_version=tool_version(),
        model_fingerprint=model_fp,
        nsamples=nsamples,
        seq_len=seq_len,
        cali_bsz=cali_bsz,
        device=device,
        hooks={
            "forward_fn": callable_fingerprint(forward_fn, "forward_fn"),
            "loss_fn": callable_fingerprint(loss_fn, "loss_fn"),
        },
    )
    state: dict[str, Any] = dict(load_state(output_dir, fingerprint) or {})

    approx_by_format: dict[str, dict[str, float | None]] = {}
    verdicts: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    all_quant_loss: dict[str, float | None] = {}
    solo_by_format: dict[str, dict[str, float]] = {}
    sigma_by_format: dict[str, float] = {}
    # Per-layer noise floors, keyed by decimal layer index.  Not yet populated
    # -- the measurement publishes a per-format sigma only -- but resolved
    # through one helper everywhere so that wiring it later cannot make the
    # published ``amp_ratio`` and the flags read two different sigmas.
    per_layer: dict[str, float] = {}
    # The formats decided ``collapsed`` inside the loop, so the summary that
    # publishes the set does not have to re-derive it.
    collapsed_formats: frozenset[str] = frozenset()

    for fmt in format_specs:
        adapter = _build_adapter(model, model_name, device, fmt, seq_len)
        resident = assemble_model(adapter, device)
        units = build_units(resident, model_name)
        builder = VariantBuilder(resident, units, model_name=model_name)
        cache = BaselineCache()
        done: dict[str, float] = dict(state.get(fmt.identifier, {}))

        float_losses = measure_variant(
            resident, builder, float_variant(fmt), inputs, forward_fn, cali_bsz, cache
        )

        solo_by_unit: dict[str, float] = {}
        if "full" in method_order:
            for unit in units:
                variant = solo_variant(fmt, unit.name)
                if variant.label in done:
                    solo_by_unit[unit.name] = done[variant.label]
                    continue
                losses = measure_variant(
                    resident,
                    builder,
                    variant,
                    inputs,
                    forward_fn,
                    cali_bsz,
                    cache,
                )
                solo_by_unit[unit.name] = mean_token_delta(float_losses, losses)
                done[variant.label] = solo_by_unit[unit.name]
                state[fmt.identifier] = done
                save_state(output_dir, fingerprint, state)

        solo_by_format[fmt.identifier] = dict(solo_by_unit)

        full_losses = measure_variant(
            resident, builder, full_variant(fmt), inputs, forward_fn, cali_bsz, cache
        )
        all_quant_loss[fmt.identifier] = mean_token_delta(float_losses, full_losses)
        # The noise floor is the standard error of the whole-set *delta* --
        # full against FP -- estimated from the spread of the delta across
        # disjoint slices: how much the quantization loss itself moves when
        # the sample set moves, on the scale of the mean the scores publish.
        # The switches sit at the full-quantization state and the baseline is
        # the FP slice, so a slice that repeats the same delta contributes
        # zero spread and only the corpus's real variability shows.
        builder.apply(full_variant(fmt))
        sigma = _noise_floor(
            resident, inputs, forward_fn, cali_bsz, noise_repeats, float_losses
        )
        sigma_by_format[fmt.identifier] = sigma

        approx_scores: dict[str, float | None] = {}
        if "approx" in method_order:
            run = approx_unit_harm(
                resident,
                units,
                inputs,
                (
                    loss_fn
                    if loss_fn is not None
                    else functools.partial(_default_loss, forward_fn=forward_fn)
                ),
                mode=mode,
                methods=method_order,
                batch_size=cali_bsz,
            )
            approx_scores = rescale_approx(
                dict(run.scores), all_quant_loss[fmt.identifier]
            )
            approx_by_format[fmt.identifier] = approx_scores

        exempt_by_unit: dict[str, float | None] = {}
        sources: dict[str, str] = {}
        if "approx" in method_order:
            selection = selection_units(
                fmt.identifier,
                approx_scores,
                unit_names=[unit.name for unit in units],
                probe_units=probe_units,
                refine_units=refine_units,
                seed=seed,
            )
            measured_units = list(selection.measured)
        else:
            measured_units = [unit.name for unit in units]

        triples: list[tuple[str, float, float]] = []

        def _measure_exempt(
            names: Sequence[str],
            model: torch.nn.Module,
            vbuilder: VariantBuilder,
        ) -> None:
            """Really measure ``exempt_gain`` for every name in ``names``.

            One body serves both exemption paths: the probe round
            (``measured_units``) and the whole-format switch to full
            measurement that a failed probe reconciliation triggers.  Each
            unit it touches is scored against the full-quantization baseline,
            recorded as ``measured``, cached under its variant label so a
            resumed run does not pay for it twice, and appended to
            ``triples`` in the order the caller declared -- the order
            matters because :func:`check_exempt_negative_batch` counts
            consecutive negative gains.

            The model and the builder are passed in rather than read
            from the enclosing loop: the loop unbinds them at the end of
            each format (``del resident, builder, adapter``) to give the
            device its memory back, so a closure that captured them would
            keep a reference to a name that no longer exists.
            """
            for name in names:
                variant = exempt_variant(fmt, name)
                if variant.label in done:
                    gain = done[variant.label]
                else:
                    losses = measure_variant(
                        model,
                        vbuilder,
                        variant,
                        inputs,
                        forward_fn,
                        cali_bsz,
                        cache,
                    )
                    # exempt_gain: the exempt state is the "unquantized"
                    # side of the delta (the unit was put back), the full
                    # quantization the "quantized" side -- positive means
                    # putting the unit back improved the loss.
                    gain = mean_token_delta(losses, full_losses)
                    done[variant.label] = gain
                    state[fmt.identifier] = done
                    save_state(output_dir, fingerprint, state)
                exempt_by_unit[name] = gain
                sources[name] = SOURCE_MEASURED
                triples.append((name, gain, sigma))

        # A collapsed format is judged before the negative-value sentinel, not
        # after: ``collapsed_formats_of`` reads the whole-model loss, which this
        # format already has, and a collapsed format's exempt gains *are*
        # expected to run negative -- that is what the destruction of the model
        # looks like from the inside.  Running the sentinel first would abort
        # such a format as ``snapshot_restore_failed`` long before the summary
        # could report it as ``collapsed``, which is the wrong name for a
        # perfectly reproducible result.
        collapsed_now = fmt.identifier in collapsed_formats_of(
            {fmt.identifier: all_quant_loss[fmt.identifier]}, [fmt]
        )
        if collapsed_now:
            collapsed_formats = collapsed_formats | {fmt.identifier}
        _measure_exempt(measured_units, resident, builder)
        if not collapsed_now:
            check_exempt_negative_batch(triples)

        if "approx" in method_order:
            # Judged on the stratified probe only.  The refinement units are
            # the head of the ranking -- exactly where the approximation is
            # known to understate the amplitude -- so folding them in makes
            # the criterion test the estimator on the sample it is worst at
            # and reject a format the probe sample itself would accept.
            #
            # With no probe sample there is nothing to reconcile against, and
            # falling back to ``measured_units`` would do exactly the thing the
            # paragraph above refuses: judge the estimator on the refinement
            # head.  The approximation is published as unverified instead.
            judged = list(selection.probe)
            if judged:
                verdict = judge_format(
                    fmt.identifier,
                    {name: approx_scores.get(name) for name in judged},
                    {name: exempt_by_unit.get(name) for name in judged},
                    noise_floor=sigma,
                )
            else:
                verdict = ProbeVerdict(
                    passed=False,
                    format=fmt.identifier,
                    rank_corr=None,
                    rel_err=None,
                    units=(),
                    reason=(
                        "no probe units were selected, so the approximation was "
                        "never reconciled against the measured leg"
                    ),
                )
            verdicts[fmt.identifier] = verdict
            to_measure, approx_filled = plan_exemption(
                unit_names=[unit.name for unit in units],
                measured=measured_units,
                approx_scores=approx_scores,
                probe_passed=verdict.passed,
                want_full="full" in method_order,
            )
            if to_measure:
                _measure_exempt(to_measure, resident, builder)
                if not collapsed_now:
                    check_exempt_negative_batch(triples)
            for name in approx_filled:
                exempt_by_unit[name] = approx_scores[name]
                sources[name] = SOURCE_APPROX_FILLED

        rows.extend(
            _unit_rows(
                fmt,
                units,
                resident,
                solo_by_unit,
                exempt_by_unit,
                sources,
                sigma,
                per_layer,
                approx_scores,
            )
        )
        # ``units`` holds live ``QuantLinear`` references inside every member,
        # so leaving it bound keeps the whole previous format's weights alive
        # until the next iteration rebinds it -- which happens *after* that
        # iteration assembles its own model.  The peak is then two models, on
        # a path whose point is to fit one.  The per-format rows are already
        # built, so nothing here reads ``units`` again.
        del resident, builder, adapter, units
        if torch.device(device).type == "npu":
            torch.npu.empty_cache()

    units_rows = _merge_rows(rows, [fmt.identifier for fmt in format_specs])

    # How much of the report is an estimate rather than a measurement.  A
    # consumer needs this before using any number: the approximation ranks
    # well but estimates the amplitude at roughly half its measured value, so
    # a budget summed over `approx_filled` entries is wrong by that factor.
    # Publishing the share lets the reader see at a glance whether the report
    # is mostly measured or mostly estimated, instead of discovering it by
    # walking `units[].scores.exempt_gain[fmt].source`.
    estimated = sum(
        1
        for row in units_rows
        for _fmt, entry in row["scores"]["exempt_gain"].items()
        if entry is not None and entry.get("source") == SOURCE_APPROX_FILLED
    )
    scored = sum(
        1
        for row in units_rows
        for _fmt, entry in row["scores"]["exempt_gain"].items()
        if entry is not None
    )
    gain_values = {
        row["name"]: {
            fmt.identifier: row["scores"]["exempt_gain"][fmt.identifier]
            for fmt in format_specs
        }
        for row in units_rows
    }
    gain_values = {
        name: {
            key: (None if value is None else value["value"])
            for key, value in scores.items()
        }
        for name, scores in gain_values.items()
    }
    # Collapse was decided per format inside the loop, before that format's
    # negative-value sentinel could abort it (see ``collapsed_now``).  The set
    # gathered there is what the monotonicity check skips and what the summary
    # publishes, so the two can never disagree.  The union below is a no-op
    # for every format the loop saw; it is the definition, stated once.
    collapsed_formats = frozenset(collapsed_formats) | collapsed_formats_of(
        all_quant_loss, format_specs
    )
    # Whether the per-unit scores still describe the whole is a *different*
    # decision from whether the format is degraded, and it is the one that
    # governs advice, ranking and completeness.  Taking them together would
    # discard an actionable format for having a large loss.
    residuals = additive_residuals(all_quant_loss, solo_by_format)
    unattributable = unattributable_formats(residuals)
    # ``check_monotonicity`` reads its scores as *harm*: a lower-precision
    # format must not measure less of it.  ``exempt_gain`` already runs that
    # way -- restoring one unit in a more damaged model recovers more, so the
    # gain grows as precision falls -- and the check's own docstring names it
    # as a qualifying score.  Feeding it raw is therefore the whole mapping;
    # negating it would invert a healthy run into 100% "violations".
    monotonic = check_monotonicity(gain_values, collapsed=collapsed_formats)
    abort_if_unstable(monotonic)
    inverted = _monotonic_flags(monotonic)

    thresholds = protect_gain_of(
        {
            fmt.identifier: [
                value
                for value in (
                    gain_values[row["name"]][fmt.identifier] for row in units_rows
                )
                if value is not None
            ]
            for fmt in format_specs
        },
        explicit=protect_gain,
    )
    ranking = rank_by_exempt_gain(gain_values)
    # The second ranking, and the reason it exists.  On a collapsed format
    # ``exempt_gain`` is measured inside a model that is already destroyed:
    # putting one layer back cannot repair it, so every unit's recoverable
    # loss is squeezed into a narrow band and the ranking loses resolution.
    # ``solo_harm`` is measured against the float model and keeps it.
    # The two orderings swap between healthy and collapsed formats (see
    # :mod:`amct_pytorch.experimental.analysis.constants`), so the report
    # publishes both and leaves the choice to the caller.
    solo_values = {
        row["name"]: {
            fmt.identifier: row["scores"]["solo_harm"][fmt.identifier]
            for fmt in format_specs
        }
        for row in units_rows
    }
    solo_ranking = rank_by_scores(solo_values, label="solo_harm")
    summary = {
        # The probe set is drawn per format (the selectors take one format's
        # scores at a time), so two formats do not necessarily judge the same
        # units.  Stating the size explicitly keeps ``probe_summary`` from
        # refusing a run whose formats simply drew different samples; the
        # per-format unit sets stay visible in each verdict's ``units``.
        "probe": (
            probe_summary(
                verdicts,
                units=max(len(verdict.units) for verdict in verdicts.values()),
            )
            if verdicts
            else {"units": 0}
        ),
        "noise_floor": {
            # Per format, not one global maximum.  Sigma is a property of a
            # format's own quantization delta over corpus slices, and two
            # formats of one run routinely differ by orders of magnitude.
            # Publishing the maximum alone judges a healthy format's units
            # against a floor far above their own, which flags the right units
            # for the wrong reason and hides how far below the floor they are.
            # ``global`` stays as the run-wide maximum for readers that only
            # want one number.
            "global": max(sigma_by_format.values() or [0.0]),
            "per_format": {
                fmt.identifier: sigma_by_format.get(fmt.identifier, 0.0)
                for fmt in format_specs
            },
            "per_layer": per_layer,
        },
        "global": {
            "all_quant_loss": all_quant_loss,
            "completeness": {
                fmt.identifier: (
                    # A collapsed format's exempt gains are not a statement
                    # about where the loss went -- they are what the
                    # destruction of the model looks like from the inside,
                    # and a good share of them turn negative.  Dividing them
                    # by the collapse margin produces a number with no
                    # meaning; the margin itself stays in all_quant_loss.
                    None
                    if fmt.identifier in unattributable
                    else completeness_of(
                        sum(
                            value
                            for value in (
                                gain_values[row["name"]][fmt.identifier]
                                for row in units_rows
                            )
                            if value is not None
                        ),
                        all_quant_loss[fmt.identifier],
                    )
                )
                for fmt in format_specs
            },
            "additivity_check": {
                fmt.identifier: {
                    "residual": residuals.get(fmt.identifier),
                    "verdict": additivity_verdict(
                        collapsed=fmt.identifier in collapsed_formats,
                        threshold=ADDITIVITY_RESIDUAL_LIMIT,
                        residual=residuals.get(fmt.identifier),
                    ),
                }
                for fmt in format_specs
            },
        },
    }
    # The flags, advice and ranking are filled before the document is
    # built: build_report stores a copy of every unit row, so finalizing
    # after it would leave the published copy without them.
    for row in units_rows:
        _finalize_row(
            row,
            thresholds,
            sigma_by_format,
            inverted,
            ranking,
            per_layer,
            collapsed=unattributable,
            solo_ranking=solo_ranking,
        )
    document = build_report(
        model_name=model_name,
        model_fingerprint=model_fp,
        formats=parsed,
        methods=method_order,
        protect_gain=thresholds,
        seed=seed,
        run={
            "data_dir": str(data_dir),
            "data_manifest": manifest,
            "eval_samples_used": corpus.batch.samples_used,
            "tool_version": tool_version(),
            "cali_bsz": cali_bsz,
            "nsamples": nsamples,
            "seq_len": seq_len,
            "device": device,
            "mode": mode,
            "exempt_gain_estimated_share": (0.0 if scored == 0 else estimated / scored),
        },
        summary=summary,
        units=units_rows,
    )
    write_report(output_dir, document)
    clear_state(output_dir)
    return document


# --- helpers the entry point names above -------------------------------------------------


def _validate_run_arguments(
    *,
    probe_units: int,
    refine_units: int,
    noise_repeats: int,
    cali_bsz: int,
    nsamples: int,
    seq_len: int,
    protect_gain: float | None,
    mode: str,
    device: str,
) -> None:
    """Refuse a malformed run request before any model or corpus is touched.

    Every check here has a downstream caller that would otherwise fail much
    later and with the wrong error: a zero ``nsamples`` surfaces as a bare
    ``ValueError`` out of :func:`corpus.build_blocks`, a negative
    ``probe_units`` after the whole approximate pass, and a bad ``device`` as
    a ``torch`` ``RuntimeError``.  Doing it at the entry point keeps all of
    them on one error type (``AnalysisError``) and one place.

    ``noise_repeats`` has a hard floor of two because the floor of one has no
    spread to estimate: :func:`_noise_floor` would return ``0.0``, every
    negative ``exempt_gain`` would then sit below ``-sigma``, and a format
    with a quarter of them would abort as ``snapshot_restore_failed`` --
    a noise floor of zero turns measurement noise into a systematic-error
    verdict.

    Raises:
        AnalysisError: an argument is out of range or not of its type.
    """
    for name, value in (("probe_units", probe_units), ("refine_units", refine_units)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AnalysisError(f"{name} must be a non-negative int, got {value!r}")
    if (
        isinstance(noise_repeats, bool)
        or not isinstance(noise_repeats, int)
        or noise_repeats < 2
    ):
        raise AnalysisError(
            f"noise_repeats must be an int of at least 2, got {noise_repeats!r}; "
            "a single repeat has no spread to estimate, and a zero noise floor "
            "would turn measurement noise into a systematic-error verdict"
        )
    for name, value in (("cali_bsz", cali_bsz), ("nsamples", nsamples)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise AnalysisError(f"{name} must be a positive int, got {value!r}")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 2:
        raise AnalysisError(
            f"seq_len must be an int of at least 2, got {seq_len!r}; "
            "a one-token sequence has no shifted next-token target"
        )
    if protect_gain is not None and (
        isinstance(protect_gain, bool)
        or not isinstance(protect_gain, (int, float))
        or not math.isfinite(float(protect_gain))
        or float(protect_gain) < 0.0
    ):
        raise AnalysisError(
            "protect_gain must be None or a finite non-negative number, got "
            f"{protect_gain!r}; a negative threshold makes every gain reach it"
        )
    if mode not in ("resident", "blockwise"):
        raise AnalysisError(f"mode must be 'resident' or 'blockwise', got {mode!r}")
    if not isinstance(device, str) or not device.strip():
        raise AnalysisError(
            "device must be a non-empty string such as 'npu:0' or 'cpu', got "
            f"{device!r}"
        )
    # ``torch.device`` is the check, but only on a host that has registered the
    # type: 'npu' exists *after* ``torch_npu`` is imported, and this module is
    # deliberately importable without it (the default device is 'npu:0').  A
    # plain CPU torch would therefore reject the default argument of this very
    # function.
    if not device.strip().lower().startswith("npu"):
        try:
            torch.device(device)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise AnalysisError(
                f"device {device!r} is not a torch device: {exc}"
            ) from exc


def _validate_methods(methods: Sequence[str]) -> tuple[str, ...]:
    """Return the validated, de-duplicated method tuple in caller order."""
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
        if name not in VALID_METHODS:
            raise AnalysisError(
                f"method {name!r} is not one of {', '.join(sorted(VALID_METHODS))}"
            )
    return tuple(dict.fromkeys(method_list))


def rescale_approx(
    scores: Mapping[str, float | None], all_quant_loss: float | None
) -> dict[str, float | None]:
    """Put the approximate scores on the measured loss scale.

    The endpoint-weighted rule overstates the whole-model delta by a factor
    of about two (:data:`constants.T_WEIGHTS` carries the measurement): the
    endpoint slope is a tangent whose integral overshoots a concave path.  The
    whole model's measured loss is available in the same run, so the factor
    needs no fixed constant -- divide the scores by their own sum and multiply
    by ``all_quant_loss``.

    This changes no ranking: a single positive factor is monotone.  What it
    buys is an amplitude a consumer can act on -- without it every filled
    ``exempt_gain`` would arrive at roughly twice the measured truth.

    A sum at or below zero, a non-finite ``all_quant_loss``, or a missing
    baseline leaves the scores untouched: rescaling by a meaningless factor
    would be worse than publishing the raw estimator, and the caller reports
    the source either way.

    The sum is taken over the magnitudes, not the signed values.  With signed
    values a set like ``{0.1, -0.099, 0.0005}`` -- near-cancelling entries,
    which a mixed-sign first-order estimate produces whenever two units'
    contributions point opposite ways -- sums to 0.0015 and the factor explodes
    to ~67x.  Every non-negative entry is then inflated by that factor, so a
    unit whose raw score was 0.1 is published at 6.7 while the measured
    baseline is 0.4.  The factor's job is only to cancel the endpoint rule's
    overshoot on the *magnitude* scale, so only magnitudes may be summed; the
    signs travel with the entries untouched.
    """
    if not isinstance(scores, Mapping):
        raise AnalysisError(f"scores must be a mapping, got {type(scores).__name__}")
    table = dict(scores)
    usable = [value for value in table.values() if value is not None]
    if not usable:
        return table
    total = sum(abs(float(value)) for value in usable)
    if not math.isfinite(total) or total <= 0.0:
        return table
    if all_quant_loss is None:
        return table
    target = float(all_quant_loss)
    if not math.isfinite(target) or target <= 0.0:
        return table
    factor = target / total
    return {
        name: (None if value is None else float(value) * factor)
        for name, value in table.items()
    }


@dataclasses.dataclass(frozen=True)
class Selection:
    """Which units one format's probe round measures, and why each was picked.

    ``probe`` is the stratified sample that judges the approximation;
    ``refine`` is the head of the ranking, measured so the recommendation
    rests on numbers; ``measured`` is their union in measurement order.  The
    two are kept separate because they answer different questions and only
    ``probe`` may feed back into the verdict -- see :func:`judge_format`'s
    caller.
    """

    probe: tuple[str, ...]
    refine: tuple[str, ...]
    measured: tuple[str, ...]


def selection_units(
    format_id: str,
    approx_scores: Mapping[str, float | None],
    *,
    unit_names: Sequence[str],
    probe_units: int,
    refine_units: int,
    seed: int | random.Random | None = 0,
) -> Selection:
    """Return the units one format's probe round should really measure.

    Two budgets, two questions, one measurement pass:

    * :func:`~amct_pytorch.experimental.analysis.probe.select_probe_units` draws a
      *stratified* sample over the whole score range, which is the right
      shape for judging whether the approximation can be trusted at all;
    * :func:`~amct_pytorch.experimental.analysis.probe.select_refine_units` re-measures
      the *head* of the ranking, which is the only part a consumer acts on.

    The union keeps the probe first and the refinement after it, so the plan
    is deterministic for a given seed.  ``unit_names`` is the declaration
    order and is used only to keep the probe's pool faithful to the documented
    unit set; the selectors themselves work off the scores.

    Both selectors take ``{format: {unit: score}}``.  That shape is asserted
    here rather than at the call site because the call site is inside the
    per-format loop where a flat mapping looks just as natural -- and a flat
    mapping does not fail loudly, it fails by treating unit names as format
    names.
    """
    if isinstance(format_id, (bytes, bytearray)) or not isinstance(format_id, str):
        raise AnalysisError(
            f"format_id must be a string, got {type(format_id).__name__}"
        )
    if not isinstance(approx_scores, Mapping):
        raise AnalysisError(
            f"approx_scores must be a mapping, got {type(approx_scores).__name__}"
        )
    try:
        names = list(unit_names)
    except TypeError as exc:
        raise AnalysisError(
            f"unit_names must be iterable, got {type(unit_names).__name__}"
        ) from exc
    scored = {name: approx_scores.get(name) for name in names}
    by_format = {format_id: scored}
    probe_set = (
        select_probe_units(by_format, count=probe_units, rng=seed)
        if probe_units
        else ()
    )
    refine_set = select_refine_units(by_format, count=refine_units)
    return Selection(
        probe=tuple(probe_set),
        refine=tuple(refine_set),
        measured=tuple(dict.fromkeys(list(probe_set) + list(refine_set))),
    )


def plan_exemption(
    *,
    unit_names: Sequence[str],
    measured: Sequence[str],
    approx_scores: Mapping[str, float | None],
    probe_passed: bool,
    want_full: bool,
) -> tuple[list[str], list[str]]:
    """Return ``(to_measure, approx_filled)`` for the units the probe round left out.

    Branch 2 of the probe outcome: the probe round really measures
    ``exempt_gain`` on a few units per format and compares it with the
    approximate score; what happens to the remaining units depends on that
    comparison and nothing else:

    * the format agrees (``probe_passed``) -- the format is downgraded to
      measurement and the remaining units take their ``exempt_gain`` from the
      approximate score, reported as ``approx_filled``;
    * the format disagrees -- the whole format switches to full measurement,
      so every remaining unit is really measured and **no** unit may be scored
      by the approximation that was just judged unusable.

    ``want_full`` gates both branches: ``exempt_gain`` is a delta against the
    full-quantization baseline, and without ``full`` in
    the method set that baseline does not exist, so there is nothing to
    measure against and nothing to fill.

    ``to_measure`` keeps the order of ``unit_names``: the caller feeds the
    resulting triples to :func:`check_exempt_negative_batch`, which counts
    consecutive negative batches, so the order must be the declared one rather
    than whatever order the measurements happened to finish in.
    """
    if isinstance(unit_names, (str, bytes)):
        raise AnalysisError(
            "unit_names must be a collection of unit names, not a string"
        )
    if isinstance(measured, (str, bytes)):
        raise AnalysisError("measured must be a collection of unit names, not a string")
    try:
        names = list(unit_names)
    except TypeError as exc:
        raise AnalysisError(
            f"unit_names must be iterable, got {type(unit_names).__name__}"
        ) from exc
    try:
        already = set(measured)
    except TypeError as exc:
        raise AnalysisError(
            f"measured must be iterable, got {type(measured).__name__}"
        ) from exc
    if not isinstance(approx_scores, Mapping):
        raise AnalysisError(
            f"approx_scores must be a mapping, got {type(approx_scores).__name__}"
        )
    if not isinstance(probe_passed, bool):
        raise AnalysisError(
            f"probe_passed must be a bool, got {type(probe_passed).__name__}"
        )
    if not isinstance(want_full, bool):
        raise AnalysisError(f"want_full must be a bool, got {type(want_full).__name__}")
    if not want_full:
        return [], []
    if probe_passed:
        return [], [
            name
            for name in names
            if name not in already and approx_scores.get(name) is not None
        ]
    return [name for name in names if name not in already], []


def _tokenizer_of(model: str) -> Any:
    """Return the tokenizer of the checkpoint directory ``model``.

    ``trust_remote_code`` is off, which matches the model side:
    :func:`direct_quant_args` builds the adapter with it off too, so one
    checkpoint is never loaded one way for its weights and another for its
    tokenizer.  Off is also the only setting the supported set needs --
    ``qwen3`` ships in ``transformers`` -- and turning it on would execute
    Python that travels inside the checkpoint directory at analysis start.
    An architecture that does need custom code has to expose the switch
    together with the support for that architecture, not ahead of it.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=False)


def _build_adapter(
    model: str, model_name: str, device: str, fmt: FormatSpec, seq_len: int
) -> Any:
    """Return the adapter for ``model`` built for direct quantization.

    ``model_name`` is the registry entry (resolved by
    :func:`resolve_model_name`); the raw ``model`` path still travels in
    the args, because the adapter reads its checkpoint from there.  The
    dtype registry registers lazily on first import of the dtype modules,
    so it is triggered here -- before the first quantizer constructor
    asks it for the format's dtype.
    """
    from amct_pytorch.common.models import MODEL_REGISTRY
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()

    args = direct_quant_args(model, device, fmt, seq_len=seq_len)
    try:
        entry = MODEL_REGISTRY.get_item(model_name)
    except KeyError as exc:
        # ``str(KeyError)`` re-quotes its one argument; report it verbatim.
        raise ModelNotRegistered(str(exc.args[0]) if exc.args else str(exc)) from exc
    return entry.target(args)


def _unit_rows(
    fmt: FormatSpec,
    units: Sequence[AnalysisUnit],
    model: torch.nn.Module,
    solo_by_unit: Mapping[str, float],
    exempt_by_unit: Mapping[str, float | None],
    sources: Mapping[str, str],
    sigma: float,
    per_layer: Mapping[str, float],
    approx_scores: Mapping[str, float | None],
) -> list[dict[str, Any]]:
    """Return one partial row per unit, holding this format's scores.

    The row carries every per-format quantity nested under ``scores`` (each
    keyed by format), the per-unit identity fields, and
    the shape outcomes that depend on this format's sigma.  The solo harm
    is shaped here rather than where it was measured, because shaping
    needs the sigma and the sigma exists only after the
    full-quantization baseline -- which is measured after the solo pass.  Flags, advice and the ranking stay unset at this
    stage: they need every format's numbers, so :func:`_finalize_row`
    fills them once the last format is measured.

    A later format's row for the same unit carries the same identity
    fields (the builder is deterministic), which is what
    :func:`_merge_rows` relies on to fold the per-format rows into the
    per-unit rows the report publishes.
    """
    paths = dict(_member_paths(model))
    rows: list[dict[str, Any]] = []
    for unit in units:
        # One sigma for every derived quantity of this unit under this format.
        # Resolving it here and again in ``_finalize_row`` would put the
        # published ``amp_ratio`` and the flags behind it on two rulers the
        # moment ``per_layer`` stops being empty.
        unit_sigma = sigma_for(unit.layer_idx, per_layer, sigma)
        raw_solo = solo_by_unit.get(unit.name)
        shaped = (
            apply_negative_sentinel(raw_solo, unit_sigma)
            if raw_solo is not None
            else None
        )
        solo_value = None if shaped is None else shaped.value
        gain = exempt_by_unit.get(unit.name)
        source = sources.get(unit.name)
        ratio = (
            amp_ratio_of(gain, solo_value, unit_sigma)
            if gain is not None and solo_value is not None
            else None
        )
        routing = (
            unit.kind == "moe"
            and gain is not None
            and is_routing_dominant(gain, unit_sigma)
        )
        rows.append(
            {
                "name": unit.name,
                "layer_idx": unit.layer_idx,
                "type": unit.kind,
                "linears": [
                    paths[id(member)] for member in unit.members if id(member) in paths
                ],
                "scores": {
                    "solo_harm": {fmt.identifier: solo_value},
                    "exempt_gain": {
                        fmt.identifier: (
                            None if gain is None else {"value": gain, "source": source}
                        )
                    },
                    "amp_ratio": {
                        fmt.identifier: None if ratio is None else ratio.value
                    },
                    "approx_harm": {fmt.identifier: approx_scores.get(unit.name)},
                    "unstable": {
                        fmt.identifier: bool(ratio is not None and ratio.unstable)
                    },
                    "negative_harm": {
                        fmt.identifier: bool(shaped is not None and shaped.negative)
                    },
                    "routing_noise_dominant": {fmt.identifier: bool(routing)},
                },
                "flags": [],
                "advice": None,
                "rank_by_exempt_gain": {},
                "rank_by_solo_harm": {},
            }
        )
    return rows


def _merge_rows(
    rows: Sequence[Mapping[str, Any]], formats: Sequence[str]
) -> list[dict[str, Any]]:
    """Fold the per-format partial rows into one row per unit.

    The report's ``units[]`` is per unit with per-format nested scores, but
    the measurement loop produces one partial row per unit per format --
    each format rebuilds the model, so the rows could not have been
    produced whole.  The fold preserves the order the units were first
    seen in and merges every per-format key of ``scores``; two formats
    that disagree on a unit's identity fields mean the unit lists drifted
    apart between rebuilds, which is refused rather than papered over.
    """
    merged: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = row["name"]
        target = by_name.get(name)
        if target is None:
            target = dict(row)
            target["scores"] = {
                key: dict(value) for key, value in row["scores"].items()
            }
            by_name[name] = target
            merged.append(target)
            continue
        for field in ("layer_idx", "type", "linears"):
            if target[field] != row[field]:
                raise AnalysisError(
                    f"unit {name!r} changed its {field} between formats "
                    f"({target[field]!r} then {row[field]!r}); the per-format "
                    "unit lists have drifted apart"
                )
        for key, value in row["scores"].items():
            target["scores"][key].update(value)
    for row in merged:
        scores = row["scores"]
        for key in ("solo_harm", "exempt_gain", "amp_ratio", "approx_harm"):
            scores[key] = {fmt: scores[key].get(fmt) for fmt in formats}
        for key in ("unstable", "negative_harm", "routing_noise_dominant"):
            scores[key] = {fmt: bool(scores[key].get(fmt)) for fmt in formats}
    return merged


def _member_paths(model: torch.nn.Module) -> dict[int, str]:
    """Return ``{id(module): qualified path}`` for every module of ``model``."""
    return {id(module): name for name, module in model.named_modules()}


def _finalize_row(
    row: dict[str, Any],
    thresholds: Mapping[str, float],
    sigma_by_format: Mapping[str, float],
    inverted: Mapping[str, Sequence[str]],
    ranking: Mapping[str, Mapping[str, int | None]],
    per_layer: Mapping[str, float],
    collapsed: frozenset[str] = frozenset(),
    solo_ranking: Mapping[str, Mapping[str, int | None]] | None = None,
) -> None:
    """Fill the flags, the advice and the ranking of one unit row, in place.

    Everything here needed the whole run: the flags are emitted per format
    against that format's sigma and the monotonicity inversions, the advice
    needs the per-format threshold derived from every unit's gain, and the
    ranking needs every unit's gain under the format.  Flags and advice are
    per unit per format; the report nests them
    under the format inside one row, so the emission is a loop over the
    formats the run measured.

    A format named in ``collapsed`` publishes neither advice nor a rank.
    Its exempt gains stay visible as numbers, but they are what the
    destruction of the model looks like from the inside -- half of them
    negative, the rest noise -- so an advice drawn from them and a rank
    built from them would both read as actionable when they are not.  The
    collapsed marker itself is published once per format in
    ``summary.global.additivity_check``; repeating a recommendation per
    unit under it would contradict that verdict.
    """
    scores = row["scores"]
    layer = row["layer_idx"]
    flags: list[dict[str, str]] = []
    advice: dict[str, Any] = {}
    for fmt, sigma in sorted(sigma_by_format.items()):
        sigma_layer = sigma_for(layer, per_layer, sigma)
        gain_entry = scores["exempt_gain"].get(fmt)
        gain = None if gain_entry is None else gain_entry.get("value")
        source = None if gain_entry is None else gain_entry.get("source")
        solo = scores["solo_harm"].get(fmt)
        flags.extend(
            unit_flags(
                kind=row["type"],
                solo_harm=solo,
                exempt_gain=gain,
                exempt_source=source,
                amp_ratio=scores["amp_ratio"].get(fmt),
                sigma_layer=sigma_layer,
                format_name=fmt,
            )
        )
        if fmt in collapsed:
            advice[fmt] = None
            continue
        advice[fmt] = advise_unit(
            kind=row["type"],
            exempt_gain=gain,
            exempt_source=source,
            solo_harm=solo,
            protect_gain=thresholds[fmt],
            sigma_layer=sigma_layer,
            routing_dominant=bool(scores["routing_noise_dominant"].get(fmt)),
        )
    # One entry per inverted format pair, emitted once for the unit rather than
    # once per measured format.  The pair travels under ``pair``, not
    # ``format``: the rest of the report uses ``format`` for single format
    # identifiers, and "W4A4<W8A8" in that key would split its value domain.
    for pair in inverted.get(row["name"], ()):
        flags.append(monotonicity_flag(pair))
    row["flags"] = flags
    row["advice"] = advice
    row["rank_by_exempt_gain"] = {
        fmt: (None if fmt in collapsed else rank)
        for fmt, rank in ranking.get(row["name"], {}).items()
    }
    row["rank_by_solo_harm"] = {
        fmt: (None if fmt in collapsed else rank)
        for fmt, rank in (solo_ranking or {}).get(row["name"], {}).items()
    }
