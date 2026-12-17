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

"""The mixed forward path and the probe that judges the approximation.

The approximate score is not a measurement. It is the first order term of the
loss with respect to how far a unit's output has been pushed towards its
quantized value, integrated over that push:

    approx_harm_i = sum_t w_t <dL/dy_i, Q(y_i) - y_i>

with ``y_i`` the output of unit ``i``, ``Q(y_i)`` the same output under the
format's fully quantized snapshot, and ``(t, w_t)`` the nodes and weights of
:data:`~amct_pytorch.experimental.analysis.constants.T_NODES` /
:data:`~amct_pytorch.experimental.analysis.constants.T_WEIGHTS`. Both values
are produced by *one* forward pass per node, which is what makes the
approximate pass cheap enough to run over every unit of the model.

Two consequences follow from that sentence, and they shape the whole module:

* The mixed forward is a hook, not a graph rewrite. ``y`` and ``Q(y)`` are
  obtained *at the same time*, with the clean value kept aside for the
  backward pass, without changing the graph or copying the model.
  :class:`MixedPath` therefore registers a forward
  hook on every member of every unit and returns ``y + t * (Q(y) - y)`` in
  place of the module output. The clean value stays connected to the graph, so
  ``torch.autograd.grad`` against it yields exactly ``dL/dz`` -- the mixed
  tensor is the clean tensor plus a constant.
* ``Q(y) - y`` cannot be recomputed from ``y`` alone. Weight quantization
  happens *inside* the module, before its matmul, so running the output
  quantizer a second time over ``y`` would silently drop the weight term. The
  hook instead runs the module twice: once as the surrounding forward does it,
  and once with that member's own quantizer chain disabled, feeding both runs
  the identical ``args`` and ``kwargs``.

Deliberate choices worth stating, because they are the ones a reader would
otherwise have to reverse engineer:

* The second run is scoped to the member's *subtree*, not to the whole model.
  A per-unit score needs the quantizers of sibling and ancestor units to stay
  enabled while this member's clean output is recomputed.
  A nested member's hook does not re-fire inside its parent's clean re-run --
  the re-entrancy guard suppresses every hook until the re-run returns -- so
  the nested member is not separately recorded there. A container member is
  therefore cleaned completely, nested children included. That is a per-unit
  isolation convention, not an oversight: the alternative would make every
  score depend on the unit list, and the scores would stop being comparable
  across formats.
* ``Q(y) - y`` is treated as a constant perturbation. It is detached before it
  is added, so no gradient flows back through the quantizer. This is what the
  first order expansion means, and it is also what keeps the backward pass to a
  single graph traversal per node.
* Gradients are taken against activations only, and parameter gradients are
  dropped before the backward, which keeps peak memory comparable to a single
  training backward.  :func:`release_param_grads` is what makes that true
  rather than approximate, because parameter ``.grad``
  buffers left behind by an earlier measurement step would otherwise be
  accumulated into on top of the activation gradients.
* Out of memory halves the batch and retries, and the halving is recorded in
  :class:`ApproxRun` so it is not invisible.  Halving is bounded by
  ``_MIN_BATCH``: below that a shard cannot be split, and it is refused with
  ``OutOfMemory`` rather than dropped, because the scores would then cover
  only part of the measurement set while the measured leg covers all of it.
* The approximate pass requires the whole model to be resident:
  backpropagating through the entire graph needs every cross-layer activation
  kept or recomputed, which is mutually exclusive with blockwise residency. :func:`check_approx_supported` turns that into an error
  code instead of a slow corruption.
* Passing the probe does not mean the two scores agree unit by unit.
  ``approx_harm`` is a first order expansion that is mathematically closer to
  ``solo_harm``, and it can stand in for ``exempt_gain`` only under first
  order additivity. Hence two criteria -- rank
  correlation and relative deviation -- and never an equality test.
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence

import torch
from torch import nn

from amct_pytorch.experimental.analysis.constants import (
    CALI_BSZ,
    MODE_BLOCKWISE,
    PROBE_RANK_CORR,
    PROBE_REL_ERR,
    PROBE_UNITS,
    REFINE_UNITS,
    T_NODES,
    T_WEIGHTS,
)
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    ApproxUnsupportedBlockwise,
    OutOfMemory,
)
from amct_pytorch.experimental.analysis.unit_builder import AnalysisUnit
from amct_pytorch.experimental.analysis.variant import (
    enable_weight_caches,
    quantizer_chain,
    quantizers,
    restore_weight_cache_flags,
    set_quantizer_enabled,
    weight_cache_flags,
)

# Substrings that identify an allocator refusal, lowercased.  ``oom`` is
# reported when halving no longer helps, which first requires recognising the
# error across the CUDA, Ascend and CPU wording.
#
# ``"failed to allocate"`` is deliberately absent: it is generic enough to
# match an ordinary allocation failure (a bad shape, a device that cannot hold
# the dtype), and a false positive here is not a harmless retry -- it halves the
# batch, and at batch size one it *drops the shard* from the score.
_OOM_MARKERS: tuple[str, ...] = (
    "out of memory",
    "memory2_out_of_memory",
    "malloc physical memory",
    "memory is not enough",
    "not enough memory",
    "aclrtmalloc",
    "cuda out of memory",
    "npu out of memory",
)

# The batch a shard may be halved down to. Below this the shard cannot be split
# any further, so ``oom`` is reported instead of retried.
_MIN_BATCH: int = 1


def is_oom_error(exc: BaseException | str) -> bool:
    """Return whether ``exc`` reports that the allocator refused a request.

    Recognising the condition by message rather than by type is deliberate: the
    Ascend runtime surfaces allocator refusals as a generic ``RuntimeError``
    carrying an ``ACL_ERROR_RT_MEMORY2_OUT_OF_MEMORY`` string, and the same
    ``oom`` code is wanted whether the refusal came from NPU, CUDA or CPU. The type name is checked as well, so
    ``torch.cuda.OutOfMemoryError`` is caught without importing CUDA.
    """
    text = exc if isinstance(exc, str) else str(exc)
    lowered = (
        f"{type(exc).__name__} {text}".lower()
        if not isinstance(exc, str)
        else text.lower()
    )
    return any(marker in lowered for marker in _OOM_MARKERS)


def release_param_grads(model: nn.Module) -> int:
    """Drop every parameter ``.grad`` buffer and return how many were dropped.

    Gradients are needed with respect to activations only, so a parameter
    buffer is pure overhead here -- and worse, a leftover buffer from
    an earlier measurement step would be accumulated into. Called right before
    each backward, which is the point where the buffers are known to be dead.
    """
    released = 0
    for param in model.parameters():
        if param.grad is not None:
            param.grad = None
            released += 1
    return released


def shard_inputs(
    inputs: torch.Tensor | Sequence[object],
    batch_size: int = CALI_BSZ,
) -> tuple:
    """Split ``inputs`` along its leading axis into shards of ``batch_size``.

    The last shard keeps the remainder, so ``shard_inputs`` never drops or pads
    a sample: the batch count is the number of shards of the measurement set, and the per-unit score is divided by the token count
    of the *whole* set, which only stays correct if the shards tile it exactly.

    Accepts a tensor (split on dimension 0) or a sequence of samples (chunked
    into tuples). Anything else is refused rather than wrapped, because a
    silently wrong shard count changes the loss normalisation.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise AnalysisError(f"batch_size must be an int, got {batch_size!r}")
    if batch_size <= 0:
        raise AnalysisError(f"batch_size must be positive, got {batch_size}")
    if isinstance(inputs, torch.Tensor):
        if inputs.dim() == 0:
            raise AnalysisError("cannot shard a 0-dim tensor along a batch axis")
        return tuple(
            inputs[start : start + batch_size]
            for start in range(0, inputs.shape[0], batch_size)
        )
    if isinstance(inputs, (list, tuple)):
        return tuple(
            tuple(inputs[start : start + batch_size])
            for start in range(0, len(inputs), batch_size)
        )
    raise AnalysisError(f"cannot shard inputs of type {type(inputs).__name__}")


def check_approx_supported(mode: str, methods: Iterable[str]) -> None:
    """Refuse the approximate method when the model is loaded blockwise.

    The two are mutually exclusive: the mixed path backpropagates through the
    whole graph, so
    every layer's activation must be reachable, which "residents one block at a
    time and releases it" contradicts. Raising here keeps the failure at the
    argument boundary instead of surfacing as a backward through freed weights.

    The repair named is the *only* one this release has.  Dropping ``approx``
    from ``methods`` is the obvious reading of the contradiction, but it is a
    dead end: ``blockwise`` has no measurement driver at all yet, so the
    resident orchestration refuses it for the ``full``-only plan too.  Pointing
    the caller at a plan that is refused two frames later would send them in a
    circle.
    """
    wanted = tuple(str(method) for method in methods)
    if str(mode) == MODE_BLOCKWISE and "approx" in wanted:
        raise ApproxUnsupportedBlockwise(
            "the approximate method needs the whole model resident, which "
            f"{MODE_BLOCKWISE} loading contradicts; {MODE_BLOCKWISE} loading has "
            "no measurement driver in this release at all, so use 'resident' "
            "for this analysis"
        )


def spearman(
    xs: Sequence[float | None],
    ys: Sequence[float | None],
) -> float | None:
    """Return the Spearman rank correlation of two equally long score lists.

    Pure Python on purpose: the probe needs one correlation over at most
    ``probe_units`` pairs, and pulling in ``scipy`` or ``numpy`` for that
    would add a dependency to a module that otherwise only needs ``torch``.

    Ties take the average of the ranks they span, which is the convention the
    threshold ``PROBE_RANK_CORR`` is calibrated against. Pairs where either
    side is ``None`` are dropped first -- a unit that was nullified by a
    blockwise downgrade must not be scored as zero. Fewer than two usable pairs
    is not a correlation, so ``None`` is returned and the caller has to treat
    that as "cannot judge" rather than as agreement.
    """
    if len(xs) != len(ys):
        raise AnalysisError(
            f"spearman needs equally long inputs, got {len(xs)} and {len(ys)}"
        )
    pairs = [
        (float(x), float(y)) for x, y in zip(xs, ys) if x is not None and y is not None
    ]
    if len(pairs) < 2:
        return None
    left = _average_ranks([pair[0] for pair in pairs])
    right = _average_ranks([pair[1] for pair in pairs])
    return _pearson(left, right)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Return ``values`` replaced by their average ranks, ties sharing a rank."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        # Rank positions are one based, and a tie group takes their mean.
        shared = (start + stop) / 2.0 + 1.0
        for position in range(start, stop + 1):
            ranks[order[position]] = shared
        start = stop + 1
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Return the Pearson correlation of two ranks, or ``None`` if degenerate."""
    count = len(left)
    mean_left = sum(left) / count
    mean_right = sum(right) / count
    covar = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right))
    var_left = sum((a - mean_left) ** 2 for a in left)
    var_right = sum((b - mean_right) ** 2 for b in right)
    if var_left <= 0.0 or var_right <= 0.0:
        # One side is constant: every unit scores the same, so there is no
        # ordering to correlate. Reported as "cannot judge", never as 1.0.
        return None
    return covar / math.sqrt(var_left * var_right)


@dataclasses.dataclass(frozen=True)
class MixedRecord:
    """One unit's contribution to a single mixed-path forward.

    ``delta`` is ``Q(y) - y`` detached. Detaching is what makes the
    perturbation a *constant*: the gradient flowing back through the hook
    output ``clean + t * delta`` is then exactly ``dL/dy``, the same gradient
    the clean graph would have produced, so the first order term needs no
    second forward and no graph rewrite.

    ``clean`` keeps the graph-connected ``y`` for that purpose. It is *not*
    the value the rest of the model consumed, and handing it to a caller as if
    it were would be a lie; it exists so ``autograd.grad`` has a node to
    differentiate against.
    """

    unit: str
    delta: torch.Tensor
    clean: torch.Tensor


class MixedPath:
    """Run a model whose probed units sit at ``y + t * (Q(y) - y)``.

    A forward hook is attached to every member of every unit. Inside the hook
    the member is run a second time with its own quantizers switched off, which
    yields the clean ``y``; the difference against the already computed
    quantized output is the detached ``delta``. The hook returns
    ``y + t * delta``, so the rest of the model sees a point on the straight
    line between the clean and the quantized activation.
    Nothing is rewritten, nothing is copied: the graph is the ordinary one plus
    one detached addition per member.

    Three consequences of running ``QuantLinear.forward`` twice per member are
    worth stating, because they are the reason this class touches caches and
    switches at all:

    1. The evaluation-time weight cache holds a *quantized* weight. Were
       ``cached_eval_weight`` left enabled, the clean re-run would be served
       that cached quantized weight, the weight-quantization term would appear
       on both sides of ``Q(y) - y`` and cancel, and the delta would silently
       collapse to whatever the activation quantizer alone contributes.
       ``__enter__`` therefore disables the caches: the clean re-run has to
       recompute the weight through the (now pass-through) quantizer.
    2. That cache is built with ``.detach()``, so the evaluation path is not
       differentiable with respect to ``linear.weight``. This probe only needs
       ``dL/dy`` for the module *output*, so it is harmless here, but it does
       mean no weight-gradient variant can ever be built on the cached path --
       one more reason to run cache-less.
    3. The non-evaluation path calls ``observe_input`` on every forward, and
       ``WeightQuantizer.observe_input`` dispatches to each algorithm *without*
       consulting ``is_observe`` (that flag is only read in ``algo_forward``
       and ``fake_quant``). A probe pass therefore mutates calibration
       statistics twice per member per forward. That is a known side effect,
       not a bug in this class: callers must snapshot calibration state before
       probing if they intend to keep using the model afterwards.

    The clean re-run is scoped to the member's *subtree*, not to the whole
    model: quantizers of sibling and ancestor units stay enabled while this
    member is being recomputed, because the question being asked is "what does
    *this* unit's quantization contribute", holding everything else at the
    format's quantized state. Re-entrancy is suppressed globally for the
    duration of a re-run, so a nested member's hook does not fire inside its
    parent's clean pass and the nested member is not separately recorded
    there; a container member is cleaned completely, nested children included.
    """

    def __init__(self, model: nn.Module, units: Iterable[AnalysisUnit]) -> None:
        """Validate the unit list and index members by identity.

        Validation happens here rather than in ``__enter__`` so that a bad unit
        list is refused before any hook is attached and before the weight
        caches are touched.
        """
        if not isinstance(model, nn.Module):
            raise AnalysisError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        try:
            unit_list = tuple(units)
        except TypeError as exc:
            raise AnalysisError(
                f"units must be iterable, got {type(units).__name__}"
            ) from exc
        owner: dict[int, str] = {}
        members: list[nn.Module] = []
        seen_names: set[str] = set()
        for unit in unit_list:
            if not isinstance(unit, AnalysisUnit):
                raise AnalysisError(
                    f"units must hold AnalysisUnit, got {type(unit).__name__}"
                )
            if unit.name in seen_names:
                # Two units claiming the same name would make the per-unit
                # totals ambiguous: the score could not be attributed.
                raise AnalysisError(f"duplicate unit name {unit.name!r}")
            seen_names.add(unit.name)
            for member in unit.members:
                if not isinstance(member, nn.Module):
                    raise AnalysisError(
                        f"unit {unit.name!r} member must be an nn.Module, "
                        f"got {type(member).__name__}"
                    )
                previous = owner.get(id(member))
                if previous is not None and previous != unit.name:
                    # autograd.grad refuses duplicate input tensors, and even
                    # if it did not, the same activation would be charged to
                    # two units at once.
                    raise AnalysisError(
                        f"module is claimed by both {previous!r} and {unit.name!r}"
                    )
                if previous is None:
                    owner[id(member)] = unit.name
                    members.append(member)
        self._model = model
        self._owner = owner
        self._members = tuple(members)
        self._handles: list = []
        self._records: list[MixedRecord] = []
        self._t: float | None = None
        self._clean_depth = 0
        self._saved_flags: list[tuple[nn.Module, bool]] = []

    def __enter__(self) -> MixedPath:
        """Snapshot the cache flags, disable them, attach one hook per member.

        The snapshot is taken before anything is written and covers the whole
        model, not just the members, because ``enable_weight_caches`` walks
        ``named_modules()`` and flips every flag holder it finds. Restoring a
        narrower set would leave every other quantized layer in evaluation mode
        after one probe -- a mode change no downstream reader would notice, so
        the corruption would be silent.

        Restoring what was *found* rather than re-enabling is also what makes
        nesting safe: an inner path sees the outer path's ``False``, puts
        ``False`` back, and the outer path stays cache-less while it runs. A
        hard ``enable_weight_caches(model, True)`` on the way out would instead
        turn the caches back on underneath the outer probe, which is exactly the
        stale-quantized-weight hazard consequence 1 exists to avoid.

        A module that entered cache-less therefore leaves cache-less: a
        calibrating or training module is not flipped into evaluation mode as a
        side effect of being measured, so its next ``observe_input`` still runs.
        """
        self._saved_flags = weight_cache_flags(self._model)
        enable_weight_caches(self._model, False)
        for member in self._members:
            self._handles.append(
                member.register_forward_hook(self._hook, with_kwargs=True)
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Detach every hook and put the cache flags back as they were found.

        Hooks go first so no hook can fire while the flags are being rewritten:
        a forward running concurrently with the restore would read a half
        restored model. The restore then runs even when the body raised, which
        is what keeps a failed probe from leaving the model in a different mode
        than the one it was measured in.

        Derived weights are *not* invalidated here. ``enable_weight_caches``
        already dropped them on the way in, no cache can be rebuilt while the
        flags are off, and the first forward after they come back rebuilds from
        scratch. Dropping them again would at best be a no-op and at worst
        would paper over a caller that left a stale weight behind.
        """
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        restore_weight_cache_flags(self._saved_flags)
        self._saved_flags = []

    @property
    def records(self) -> list[MixedRecord]:
        """Return a copy of the records accumulated by the last forward."""
        # A copy, not the live list: a caller appending to the live list would
        # desynchronize records from the gradients tuple and silently charge
        # one unit's gradient to another.
        return list(self._records)

    def begin_node(self, t: float) -> None:
        """Start a quadrature node: set the mixing factor, drop old records."""
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise AnalysisError(f"t must be a number, got {type(t).__name__}")
        value = float(t)
        if not 0.0 <= value <= 1.0:
            raise AnalysisError(f"t must lie in [0, 1], got {value!r}")
        self._t = value
        self._records.clear()

    def gradients(self, loss: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Return ``dL/dy`` for every record, in record order.

        Eager on purpose: a generator would not execute its validation at all
        when the record list is empty, and an empty record list is exactly the
        case where a wrong ``loss`` (a float, a non-scalar, a detached tensor)
        must still be refused rather than silently yielding nothing.

        ``allow_unused=True`` keeps positions aligned with ``records``: a unit
        whose output the loss never consumed gets ``None`` at its own index
        instead of shifting every later gradient onto the wrong unit.
        """
        if not isinstance(loss, torch.Tensor):
            raise AnalysisError(f"loss must be a tensor, got {type(loss).__name__}")
        if loss.dim() != 0:
            raise AnalysisError(f"loss must be a scalar, got shape {tuple(loss.shape)}")
        if not loss.requires_grad:
            raise AnalysisError(
                "loss is detached, so there is no gradient to attribute"
            )
        release_param_grads(self._model)
        if not self._records:
            return ()
        return tuple(
            torch.autograd.grad(
                loss, [record.clean for record in self._records], allow_unused=True
            )
        )

    def _hook(self, module: nn.Module, args: tuple, kwargs: Mapping, output: object):
        """Replace a member's output with ``y + t * (Q(y) - y)``."""
        if self._clean_depth > 0:
            # Inside a clean re-run: every hook stays silent, so nested members
            # are cleaned by their parent instead of being recorded twice.
            return None
        if self._t is None:
            raise AnalysisError("forward ran before begin_node set the mixing factor")
        if not isinstance(output, torch.Tensor):
            # Refused before the re-run, not after: a member returning a tuple
            # or a dataclass cannot be mixed, and discovering that only after
            # paying for a second forward would double the cost of a run that
            # was never going to work.
            raise AnalysisError(
                f"probed member must return a tensor, got {type(output).__name__}"
            )
        clean = self._clean_run(module, args, kwargs)
        delta = (output - clean).detach()
        self._records.append(MixedRecord(self._owner[id(module)], delta, clean))
        return torch.add(clean, delta, alpha=self._t)

    def _clean_run(self, module: nn.Module, args: tuple, kwargs: Mapping):
        """Re-run one member with its own quantizers switched off."""
        saved = self._save_switches(module)
        self._clean_depth += 1
        try:
            return module(*args, **kwargs)
        finally:
            self._clean_depth -= 1
            self._restore_switches(saved)

    @staticmethod
    def _save_switches(module: nn.Module) -> list[tuple[nn.Module, bool]]:
        """Turn off every quantizer in the subtree, remembering raw states."""
        saved: list[tuple[nn.Module, bool]] = []
        for _name, root in quantizers(module):
            for switch in quantizer_chain(root):
                saved.append((switch, bool(switch.is_observe)))
            set_quantizer_enabled(root, False)
        return saved

    @staticmethod
    def _restore_switches(saved: Iterable[tuple[nn.Module, bool]]) -> None:
        """Put the raw per-layer states back, outermost switch last.

        Raw restore rather than ``set_quantizer_enabled``: a chain's saved
        state may be non-uniform (a half-flipped chain, which
        ``is_quantizer_enabled`` deliberately reads as disabled), and one
        boolean cannot express it. Restoring in reverse order leaves the chain
        root written last, matching the order the flags were read in.
        """
        for switch, value in reversed(list(saved)):
            switch.is_observe = value


@dataclasses.dataclass(frozen=True)
class ApproxRun:
    """The result of one approximate pass over a measurement set.

    ``scores`` maps unit name to ``approx_harm`` per token, or to ``None`` for
    a unit that produced no record at all -- a member that never fired carries
    no information, and scoring it ``0.0`` would rank it as "harmless" and
    could win a rank correlation by accident. A member that *did* fire but
    whose output the loss never consumed scores ``0.0``: that is a real
    measurement of a zero first order term, not a missing one.

    ``batches`` is the *plan* (the shard count), while ``halving`` counts the
    times a shard had to be split to fit, so the real forward count is higher
    than ``batches`` whenever ``halving`` is non-zero.  ``tokens`` is the
    token count every score was divided by -- the whole measurement set, on a
    completed run.

    There is no ``oom`` flag: a shard that cannot fit even at the minimum
    batch size raises ``OutOfMemory`` instead of being dropped, because a
    score over part of the set is not comparable with the measured leg's
    whole-set score.  A run that halved successfully and finished paid more
    compute and still covers the whole set, which is why ``halving`` is a
    diagnostic and not an error.
    """

    scores: Mapping[str, float | None]
    batches: int
    tokens: int
    halving: int


def nullify_approx(
    scores: Mapping[str, float | None], names: Iterable[str] | None = None
) -> dict[str, float | None]:
    """Return a copy of ``scores`` with the named units downgraded to ``None``.

    ``None`` means "not scored", which is what ``spearman`` and criterion 2 of
    ``judge_format`` already drop. Downgrading to ``0.0`` instead would invent
    an agreement between two formats that were never compared: a unit refused
    by one method is absent from the comparison, not equal to zero harm.

    ``names=None`` selects every unit. An unknown name is refused rather than
    ignored, because it almost always means the caller's unit list and the
    score dict have drifted apart.
    """
    if not isinstance(scores, Mapping):
        raise AnalysisError(f"scores must be a mapping, got {type(scores).__name__}")
    result = dict(scores)
    if names is None:
        selected: Iterable[str] = tuple(result)
    elif isinstance(names, (str, bytes)):
        # A bare string would iterate character by character and "refuse" on
        # the first one that is not a unit name, which reads like a typo in the
        # unit list rather than the caller mistake it actually is.
        raise AnalysisError("names must be a collection of unit names, not a string")
    else:
        try:
            selected = tuple(names)
        except TypeError as exc:
            raise AnalysisError(
                f"names must be iterable, got {type(names).__name__}"
            ) from exc
    for name in selected:
        if name not in result:
            raise AnalysisError(f"unknown unit {name!r}")
        result[name] = None
    return result


def _count_tokens(inputs: object) -> int:
    """Count the tokens of a whole measurement set.

    Counted once for the entire set rather than per shard: a run that had to
    halve its shards must stay comparable to one that did not, and a per-shard
    denominator would make the two differ by construction.
    """
    if isinstance(inputs, torch.Tensor):
        return int(inputs.numel())
    if isinstance(inputs, (list, tuple)):
        return sum(_count_tokens(item) for item in inputs)
    raise AnalysisError(
        f"cannot count tokens in {type(inputs).__name__}; expected a tensor or a "
        "list/tuple of tensors"
    )


def _shard_size(shard: object) -> int:
    """Return how many samples a shard holds, along its batch dimension."""
    if isinstance(shard, torch.Tensor):
        return int(shard.shape[0])
    if isinstance(shard, (list, tuple)):
        return len(shard)
    raise AnalysisError(f"cannot size a shard of {type(shard).__name__}")


def _split_shard(shard):
    """Halve a shard, keeping the container type ``shard_inputs`` produced."""
    size = _shard_size(shard)
    if size < 2:
        raise AnalysisError(f"cannot halve a shard of {size} sample(s)")
    middle = size // 2
    if isinstance(shard, torch.Tensor):
        return shard[:middle], shard[middle:]
    return tuple(shard[:middle]), tuple(shard[middle:])


def approx_unit_harm(
    model: nn.Module,
    units: Iterable[AnalysisUnit],
    inputs: object,
    loss_fn: Callable[[nn.Module, object], torch.Tensor],
    *,
    mode: str = "",
    methods: Sequence[str] = ("approx",),
    batch_size: int = CALI_BSZ,
) -> ApproxRun:
    """Score every unit by the first order term of the loss.

    ``loss_fn(model, batch)`` must return a scalar tensor connected to the
    graph. Two nodes are run over the measurement set -- ``T_NODES``, whose
    last entry is ``t = 1`` because that is where ``exempt_gain`` lives -- and
    each node's per-unit inner products are accumulated with that node's
    weight; the total is divided by the token count of the whole set so the
    score is on the same "per token" scale as the measured one.

    The sum of these scores over the model is *not* the whole-model delta: the
    endpoint-weighted rule overshoots a concave path by a factor of about two
    (:data:`~amct_pytorch.experimental.analysis.constants.T_WEIGHTS` carries
    the measurement).  The caller divides that back out against the measured
    ``all_quant_loss``
    (:func:`~amct_pytorch.experimental.analysis.pipeline.rescale_approx`);
    the ranking is unaffected either way.

    Memory is kept in check: gradients are taken with respect to member
    outputs only, parameter grads are released before each backward, and a
    shard that does not fit is halved and retried. Halving is recorded.

    A shard that still does not fit at ``_MIN_BATCH`` is *refused*, not
    skipped.  A score measured over part of the set is not comparable with
    the measured leg, which covers the whole set: the two would be
    differenced against different token counts, probe reconciliation would
    compare numbers produced over different corpora, and
    ``rescale_approx`` would scale by a whole-set loss.  Raising keeps one
    normalisation -- the full set -- for every score this module returns.
    """
    check_approx_supported(mode, methods)
    if not callable(loss_fn):
        raise AnalysisError(f"loss_fn must be callable, got {type(loss_fn).__name__}")
    try:
        unit_list = tuple(units)
    except TypeError as exc:
        raise AnalysisError(
            f"units must be iterable, got {type(units).__name__}"
        ) from exc
    shards = tuple(shard_inputs(inputs, batch_size))
    if not shards:
        raise AnalysisError(
            "measurement set produced no shard, so nothing can be scored"
        )
    tokens = _count_tokens(inputs)
    if tokens <= 0:
        raise AnalysisError(
            f"measurement set holds {tokens} token(s), expected at least one"
        )
    names = tuple(unit.name for unit in unit_list)
    totals = dict.fromkeys(names, 0.0)
    seen: set[str] = set()
    halving = 0
    # Tokens actually scored, counted once per quadrature node.  A complete
    # run scores the whole set on both nodes, so the two counts agree and the
    # shared value is the normalisation every score is divided by.  A shard
    # dropped at ``_MIN_BATCH`` raises below instead of shrinking this count:
    # see the docstring for why one normalisation has to cover the leg.
    pass_tokens: list[int] = []
    with MixedPath(model, unit_list) as path:
        for t, weight in zip(T_NODES, T_WEIGHTS):
            queue = list(shards)
            node_tokens = 0
            while queue:
                shard = queue.pop(0)
                local = dict.fromkeys(names, 0.0)
                try:
                    path.begin_node(t)
                    with torch.enable_grad():
                        loss = loss_fn(model, shard)
                        for record, grad in zip(path.records, path.gradients(loss)):
                            seen.add(record.unit)
                            if grad is None:
                                continue
                            product = grad.to(torch.float32) * record.delta.to(
                                torch.float32
                            )
                            local[record.unit] += float(product.sum())
                except Exception as exc:  # noqa: BLE001 - narrowed by is_oom_error
                    if not is_oom_error(exc):
                        raise
                    if _shard_size(shard) <= _MIN_BATCH:
                        # Already at the smallest batch: there is nothing left
                        # to halve, and a score over part of the set cannot be
                        # compared with the measured leg's whole-set score.
                        raise OutOfMemory(
                            f"the forward of a {_shard_size(shard)}-sample "
                            f"shard ran out of memory at node t={t} even at "
                            f"the minimum batch size {_MIN_BATCH}; the "
                            "approximate scores would cover only part of the "
                            "measurement set, and lower cali_bsz or the sample "
                            f"count and retry: {exc}"
                        ) from exc
                    halving += 1
                    first, second = _split_shard(shard)
                    queue.insert(0, second)
                    queue.insert(0, first)
                    continue
                # Kept only on success: a shard that died half way through
                # its backward must not leak a partial sum into the score.
                for name, value in local.items():
                    totals[name] += weight * value
                node_tokens += _count_tokens(shard)
            pass_tokens.append(node_tokens)
    if len(set(pass_tokens)) > 1:
        # The nodes are weighted copies of one sum, so they must cover the
        # same tokens.  Reaching this means the two passes saw different
        # shards -- a shape that cannot be normalised by a single count.
        raise AnalysisError(
            f"the quadrature nodes scored different token counts {pass_tokens}; "
            "the approximation cannot be normalised"
        )
    scored_tokens = pass_tokens[0]
    if scored_tokens <= 0:
        raise AnalysisError(
            "the approximate pass scored no token at all; there is nothing to normalise"
        )
    scores = {
        name: (totals[name] / scored_tokens if name in seen else None) for name in names
    }
    return ApproxRun(
        scores=scores,
        batches=len(shards),
        tokens=scored_tokens,
        halving=halving,
    )


@dataclasses.dataclass(frozen=True)
class ProbeVerdict:
    """One format's probe verdict: the two criteria and their conclusion.

    ``passed`` rather than ``pass``, which is a keyword. ``rel_err`` is the
    worst per-unit relative deviation, i.e. the value criterion 2 is decided
    on. ``reason`` names each failing criterion and is empty when the verdict
    is a pass, so a report can print it without re-deriving anything.
    """

    passed: bool
    format: str
    rank_corr: float | None
    rel_err: float | None
    units: tuple[str, ...]
    reason: str = ""


def judge_format(
    fmt: str,
    approx: Mapping[str, float | None],
    measured: Mapping[str, float | None],
    *,
    noise_floor: float = 0.0,
) -> ProbeVerdict:
    """Judge one format against its measured scores.

    Two criteria, and both must hold:

    * rank agreement -- Spearman correlation over the probed units at least
      ``PROBE_RANK_CORR``. ``None`` (fewer than two usable pairs, or a
      constant side) fails: "cannot judge" is not agreement.
    * magnitude -- every per-unit relative deviation at most ``PROBE_REL_ERR``,
      with the denominator ``max(|measured|, noise_floor)``. The noise floor
      keeps a unit whose measured gain is inside the measurement noise from
      producing an arbitrarily large ratio.

    Deliberately not an equality check: ``approx_harm`` is a first order term
    and ``exempt_gain`` is a measurement; what is being tested is that the two
    agree closely enough to stand in for one another, not that they are equal.
    """
    if not isinstance(approx, Mapping):
        raise AnalysisError(f"approx must be a mapping, got {type(approx).__name__}")
    if not isinstance(measured, Mapping):
        raise AnalysisError(
            f"measured must be a mapping, got {type(measured).__name__}"
        )
    if set(approx) != set(measured):
        # Refused rather than intersected: a format whose approximate and
        # measured score sets differ means the two passes did not run over the
        # same units, and judging the intersection would hide that.
        raise AnalysisError(
            "approx and measured disagree on the unit set: only in approx "
            f"{sorted(set(approx) - set(measured))}, only in measured "
            f"{sorted(set(measured) - set(approx))}"
        )
    if isinstance(noise_floor, bool) or not isinstance(noise_floor, (int, float)):
        raise AnalysisError(
            f"noise_floor must be a number, got {type(noise_floor).__name__}"
        )
    floor = float(noise_floor)
    if floor < 0.0:
        raise AnalysisError(f"noise_floor must not be negative, got {floor!r}")
    names = tuple(sorted(approx))
    rank_corr = spearman(
        [approx[name] for name in names], [measured[name] for name in names]
    )
    rank_ok = rank_corr is not None and rank_corr >= PROBE_RANK_CORR
    ratios: list[float] = []
    for name in names:
        approximate = approx[name]
        truth = measured[name]
        if approximate is None or truth is None:
            continue
        numerator = abs(approximate - truth)
        denominator = max(abs(truth), floor)
        if denominator <= 0.0:
            # Nothing to scale by. A zero numerator agrees exactly; anything
            # else is an unbounded deviation and must fail, not be forgiven.
            ratios.append(0.0 if numerator == 0.0 else math.inf)
            continue
        ratios.append(numerator / denominator)
    rel_err = max(ratios) if ratios else None
    err_ok = rel_err is not None and rel_err <= PROBE_REL_ERR
    reasons: list[str] = []
    if not rank_ok:
        reasons.append(f"rank correlation {rank_corr!r} is below {PROBE_RANK_CORR}")
    if not err_ok:
        reasons.append(f"relative error {rel_err!r} is above {PROBE_REL_ERR}")
    return ProbeVerdict(
        passed=rank_ok and err_ok,
        format=str(fmt),
        rank_corr=rank_corr,
        rel_err=rel_err,
        units=names,
        reason="; ".join(reasons),
    )


def _split_count(count: int, parts: int) -> tuple[int, ...]:
    """Split ``count`` into ``parts`` near-equal integers, bigger slices first."""
    if parts <= 0:
        return ()
    base, extra = divmod(count, parts)
    return tuple(base + 1 if index < extra else base for index in range(parts))


def _strata(ranked: Sequence[str], budget: int) -> tuple[tuple[str, ...], ...]:
    """Cut a score-ordered name list into at most ``budget`` contiguous strata."""
    if budget <= 0 or not ranked:
        return ()
    if len(ranked) <= budget:
        return tuple((name,) for name in ranked)
    slices: list[tuple[str, ...]] = []
    position = 0
    for size in _split_count(len(ranked), budget):
        slices.append(tuple(ranked[position : position + size]))
        position += size
    return tuple(slices)


def select_probe_units(
    scores_by_format: Mapping[str, Mapping[str, float | None]],
    *,
    count: int = PROBE_UNITS,
    rng: int | random.Random | None = None,
) -> tuple[str, ...]:
    """Pick the shared probe units by stratified sampling.

    Per format the scored units are ordered by ``approx_harm`` and cut into
    contiguous quantile strata; one unit is drawn at random from each stratum.
    The union over formats is the probe set, which is what lets every format be
    judged on the same measured units -- measuring is the expensive leg, and
    sharing it is the whole point of the union.

    The sampling budget is split evenly across formats so the union cannot
    exceed ``count``; when formats overlap and the union falls short, the
    remainder is topped up at random from the units not yet selected. The
    result is therefore *about* ``count`` units, and never more.

    A unit scoring ``None`` in a format is not stratifiable and is skipped for
    that format; it can still be reached through another format or the top-up.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise AnalysisError(f"count must be an int, got {type(count).__name__}")
    if count <= 0:
        raise AnalysisError(f"count must be positive, got {count}")
    if rng is None:
        draw = random.Random(0)
    elif isinstance(rng, random.Random):
        draw = rng
    elif isinstance(rng, int) and not isinstance(rng, bool):
        draw = random.Random(rng)
    else:
        raise AnalysisError(
            "rng must be an int seed, a random.Random or None, "
            f"got {type(rng).__name__}"
        )
    if not isinstance(scores_by_format, Mapping):
        raise AnalysisError(
            f"scores_by_format must be a mapping, got {type(scores_by_format).__name__}"
        )
    ranked: dict[str, list[str]] = {}
    pool: set[str] = set()
    for fmt in sorted(scores_by_format):
        table = scores_by_format[fmt]
        if not isinstance(table, Mapping):
            raise AnalysisError(
                f"scores of format {fmt!r} must be a mapping, "
                f"got {type(table).__name__}"
            )
        scored = [
            (float(value), name) for name, value in table.items() if value is not None
        ]
        # Score first, name second: ties break deterministically, so the same
        # seed always produces the same probe set.
        scored.sort()
        ranked[fmt] = [name for _value, name in scored]
        pool.update(ranked[fmt])
    if not pool:
        return ()
    budgets = _split_count(count, len(ranked))
    selected: list[str] = []
    chosen: set[str] = set()
    for fmt, budget in zip(sorted(ranked), budgets):
        for stratum in _strata(ranked[fmt], budget):
            pick = draw.choice(list(stratum))
            if pick in chosen:
                # Already in the union through an earlier format: the overlap
                # is what makes the shared measurement cheaper, so it is kept
                # rather than replaced by a second draw.
                continue
            chosen.add(pick)
            selected.append(pick)
    remaining = sorted(pool - chosen)
    while len(selected) < count and remaining:
        pick = draw.choice(remaining)
        remaining.remove(pick)
        chosen.add(pick)
        selected.append(pick)
    return tuple(selected)


def select_refine_units(
    scores_by_format: Mapping[str, Mapping[str, float | None]],
    *,
    count: int = REFINE_UNITS,
) -> tuple[str, ...]:
    """Return the highest-ranked units to re-measure for the recommendation.

    A stratified probe (:func:`select_probe_units`) answers "can the
    approximation be trusted" and spreads its budget over the whole score
    range on purpose.  The question the report's advice rests on is narrower:
    *what do the units I am told to protect actually buy?*  That answer needs
    measured numbers at the head of the ranking, not a sample representative
    of the tail.

    The ranking is the approximation's own: the units are ordered by their
    best score across formats, highest first.  Using the approximation to
    choose what to verify is the standard screening arrangement -- a ranking
    that is right about which units matter and wrong about how much is
    exactly what a cheap screen can offer, and the verification is what fixes
    the second half without paying for a full pass.

    The result is deterministic and needs no seed: there is no random draw.

    Raises:
        AnalysisError: ``count`` is not a non-negative int, or the scores are
            not a mapping of mappings of numbers-or-None.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise AnalysisError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise AnalysisError(f"count must not be negative, got {count}")
    if count == 0:
        return ()
    if not isinstance(scores_by_format, Mapping):
        raise AnalysisError(
            f"scores_by_format must be a mapping, got {type(scores_by_format).__name__}"
        )
    best: dict[str, float] = {}
    for fmt, table in scores_by_format.items():
        if not isinstance(table, Mapping):
            raise AnalysisError(
                f"scores of format {fmt!r} must be a mapping, "
                f"got {type(table).__name__}"
            )
        for name, value in table.items():
            if value is None:
                continue
            score = float(value)
            if name not in best or score > best[name]:
                best[name] = score
    # Name second, score first: the sort is total and reproducible, so two
    # runs of the same analysis refine the same units.
    ordered = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    return tuple(name for name, _score in ordered[:count])


def probe_summary(
    verdicts: Mapping[str, ProbeVerdict], *, units: int | None = None
) -> dict[str, object]:
    """Assemble the ``summary.probe`` block of the report.

    Per format exactly the three keys the schema names -- ``rank_corr``,
    ``max_rel_err``, ``pass`` -- plus the shared ``units`` count at the top.
    ``pass`` comes from ``ProbeVerdict.passed``; the field is renamed here
    because the report is JSON, where ``pass`` is just a key.

    The unit count is checked against every verdict instead of trusted: a
    format judged on more units than were selected means the probe set and the
    judged set have drifted apart, and the report would claim a shared batch
    that was not shared.
    """
    if not isinstance(verdicts, Mapping):
        raise AnalysisError(
            f"verdicts must be a mapping, got {type(verdicts).__name__}"
        )
    for fmt, verdict in verdicts.items():
        if not isinstance(fmt, str) or not fmt:
            raise AnalysisError(f"format name must be a non-empty string, got {fmt!r}")
        if not isinstance(verdict, ProbeVerdict):
            raise AnalysisError(
                f"verdict of format {fmt!r} must be a ProbeVerdict, "
                f"got {type(verdict).__name__}"
            )
        if verdict.format != fmt:
            raise AnalysisError(
                f"verdict for key {fmt!r} was judged on format {verdict.format!r}"
            )
    if units is None:
        sizes = {len(verdict.units) for verdict in verdicts.values()}
        if len(sizes) > 1:
            raise AnalysisError(
                f"formats were judged on different unit counts {sorted(sizes)}, "
                "so there is no single shared probe size to report"
            )
        resolved = sizes.pop() if sizes else 0
    else:
        if isinstance(units, bool) or not isinstance(units, int):
            raise AnalysisError(f"units must be an int, got {type(units).__name__}")
        if units < 0:
            raise AnalysisError(f"units must not be negative, got {units}")
        resolved = units
    summary: dict[str, object] = {"units": resolved}
    for fmt in sorted(verdicts):
        verdict = verdicts[fmt]
        if len(verdict.units) > resolved:
            raise AnalysisError(
                f"format {fmt!r} was judged on {len(verdict.units)} unit(s), more "
                f"than the {resolved} probe unit(s) the summary declares"
            )
        summary[fmt] = {
            "rank_corr": verdict.rank_corr,
            "max_rel_err": verdict.rel_err,
            "pass": verdict.passed,
        }
    return summary
