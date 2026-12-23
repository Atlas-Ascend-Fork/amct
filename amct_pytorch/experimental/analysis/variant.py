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
"""Build the five measurement variants by switching quantizers.

A variant is not a model.  It is one setting of the quantizer switches that
already sit inside the quantized model; the weights never move.  Nothing is
rebuilt between two variants: all five are produced through the switches
alone -- no graph change, no weight change -- and that is the reason the
numbers are comparable at all.  Two variants that differ in anything other
than which quantizers run would be measuring two different models.

Every rule this module relies on (the duck-typed ``is_observe`` predicate and
its inverted polarity, the two-layer chain, the weight-cache invalidation,
the parse-time granularity, the ownership inventory) is stated next to the
function that implements it.  One has no single home:

* Flipping a switch does not by itself leave the calibration state alone.  With
  ``is_observe = True`` the quantizer passes its input through, but
  ``WeightQuantizer.algo_forward`` and ``ActivationQuantizer.forward`` then call
  ``algo.calib_forward(x)`` instead of ``algo(x)``, so a disabled quantizer can
  still move the algorithms it owns.  Every variant forward is therefore a
  fresh forward from the checkpoint, never a resumed one.  ``calib_forward``
  lives under :mod:`amct_pytorch.algorithms`, which this module deliberately
  does not import.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch.nn as nn

from amct_pytorch.experimental.analysis.constants import DEFAULT_FORMATS
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    ModelNotRegistered,
)
from amct_pytorch.experimental.analysis.unit_builder import AnalysisUnit

# ``W<w>A<a>`` with an optional ``-<dtype>`` suffix, case insensitive.
_FORMAT_RE = re.compile(r"^W(\d+)A(\d+)(?:-([A-Za-z0-9_]+))?$", re.IGNORECASE)

# The dtypes this analysis measures.  ``int`` is the only one: the toolkit
# registers ``mxfp`` and ``hifp`` too, but neither has been measured through
# this analysis's four legs, so both are refused at parse time rather than
# half-run.  There is no separate "registered but unmeasured" table: a copy
# of the dtype registry kept here would go stale exactly like any other
# hand-maintained list, and the refusal below reads the same for every dtype
# the analysis does not measure.
SUPPORTED_DTYPES = ("int",)

# Registered formats this analysis refuses, with the reason in the message.
REJECTED_DTYPES = frozenset({"fp"})

# Bit widths each format's dtype module accepts, mirrored from its constructor.
#
# ``QuantDequantInt`` takes 4/8/16.  The table is a mirror on purpose: the
# constructors are only reached after the model has been walked, so the analysis
# needs the same knowledge up front to fail at parse time.
VALID_BITS: dict[str, frozenset[int]] = {
    "int": frozenset({4, 8, 16}),
}

# Granularity implied by each format: one description per format, fixed by
# the format and not a configuration item.  Carried on :class:`FormatSpec` so
# every internal reader states the same thing; this release does not publish
# it in the report.
#
# ``int`` carries scales, so the description names the unit the scale is
# shared over.
GRANULARITY: dict[str, str] = {
    "int": "weight per-channel symmetric, activation per-token dynamic",
}

# Suffix assumed when an identifier names no format.
_DEFAULT_DTYPE = "int"


@dataclass(frozen=True)
class FormatSpec:
    """One quantization format, fully resolved at parse time.

    ``identifier`` is the normalized spelling (``W4A4``; an explicit ``-int``
    suffix is dropped), not whatever the caller typed, so that two spellings
    of one format produce one report row instead of two.  ``granularity`` is
    derived from ``dtype_name`` through :data:`GRANULARITY` and is carried
    here so that every reader of a spec states the same thing -- and none has
    the option to state another.
    """

    identifier: str
    w_bits: int
    a_bits: int
    dtype_name: str
    granularity: str

    @property
    def bits(self) -> tuple[int, int]:
        """Return ``(w_bits, a_bits)``, the ordering key the check uses.

        The monotonicity check compares two formats by their bit pair, so the
        pair is a property rather than something every caller
        rebuilds from two fields and can get the order wrong.
        """
        return (self.w_bits, self.a_bits)


def parse_format(identifier: str) -> FormatSpec:
    """Resolve one format identifier into a :class:`FormatSpec`.

    Accepted spellings are ``W<w>A<a>`` and ``W<w>A<a>-<dtype>``, in any case,
    with ``<dtype>`` one of :data:`SUPPORTED_DTYPES` and no suffix meaning
    ``int``.

    This function is strict on purpose: it is the boundary between what a human
    or a CLI typed and what the analysis will build, and every rejection below
    happens before any model is walked.  A lenient reader here would move the
    failure into ``DTYPE_REGISTRY.get`` (a bare ``KeyError``, because
    ``dtypes/__init__.py`` registers lazily) or into a dtype constructor (a
    ``ValueError`` about bit width), both raised with the model half switched.

    Raises:
        AnalysisError: the identifier does not match the shape at all, names a
            format the analysis refuses, names a dtype the analysis does not
            measure, or asks for a bit width the format's dtype module does
            not implement.  Every message names the offending part and lists
            what is accepted.
    """
    match = _FORMAT_RE.match(identifier)
    if match is None:
        raise AnalysisError(
            f"format identifier {identifier!r} is not shaped 'W<w>A<a>' or "
            f"'W<w>A<a>-<dtype>' with <dtype> in "
            f"{'/'.join(SUPPORTED_DTYPES)}"
        )
    w_bits = int(match.group(1))
    a_bits = int(match.group(2))
    suffix = (match.group(3) or "").lower()
    dtype_name = suffix or _DEFAULT_DTYPE
    if dtype_name in REJECTED_DTYPES:
        raise AnalysisError(
            f"format {identifier!r} names the block-fp format, which this "
            "interface does not support; the supported formats are "
            f"{'/'.join(SUPPORTED_DTYPES)}"
        )
    if dtype_name not in SUPPORTED_DTYPES:
        raise AnalysisError(
            f"format {identifier!r} names the dtype {dtype_name!r}, which this "
            f"analysis does not measure; the measured formats are "
            f"{'/'.join(SUPPORTED_DTYPES)}"
        )
    allowed = VALID_BITS[dtype_name]
    if w_bits not in allowed:
        raise AnalysisError(
            f"format {identifier!r} asks for {w_bits}-bit weights, which "
            f"{dtype_name} does not implement; accepted weight widths are "
            f"{'/'.join(str(bit) for bit in sorted(allowed))}"
        )
    if a_bits not in allowed:
        raise AnalysisError(
            f"format {identifier!r} asks for {a_bits}-bit activations, which "
            f"{dtype_name} does not implement; accepted activation widths are "
            f"{'/'.join(str(bit) for bit in sorted(allowed))}"
        )
    canonical = f"W{w_bits}A{a_bits}"
    if dtype_name != _DEFAULT_DTYPE:
        canonical = f"{canonical}-{dtype_name}"
    return FormatSpec(
        identifier=canonical,
        w_bits=w_bits,
        a_bits=a_bits,
        dtype_name=dtype_name,
        granularity=GRANULARITY[dtype_name],
    )


def parse_formats(
    identifiers: str | Iterable[str] | None = None,
) -> tuple[FormatSpec, ...]:
    """Resolve the format list of one analysis run.

    ``None`` and an empty request both fall back to
    :data:`~amct_pytorch.experimental.analysis.constants.DEFAULT_FORMATS`, so that "no
    ``--formats``" means the documented default instead of "measure nothing".

    A string is the one place this module splits on ``,`` and strips
    whitespace: ``--formats W4A4,W8A8`` arrives as a single argument, and
    rejecting it would push the splitting into every caller.  Any other
    iterable is taken element by element and passed straight to
    :func:`parse_format`, so a caller that already split its input keeps
    control of what one element means.

    The result is de-duplicated by normalized identifier and keeps the order it
    was asked in.  Duplicate formats would measure the same configuration
    twice, which doubles the cost of the most expensive stage of the analysis
    and produces two identical report rows.
    """
    if identifiers is None:
        items: Iterable[str] = DEFAULT_FORMATS
    elif isinstance(identifiers, str):
        items = [part.strip() for part in identifiers.split(",")]
        items = [part for part in items if part]
    else:
        items = identifiers
    specs: dict[str, FormatSpec] = {}
    for item in items:
        spec = parse_format(item)
        specs.setdefault(spec.identifier, spec)
    if not specs:
        return tuple(parse_format(name) for name in DEFAULT_FORMATS)
    return tuple(specs.values())


# --- the five measurement variants ------------------------------------------

# Every quantizer off: the reference the other four are compared against.
VARIANT_FLOAT = "float_baseline"

# One unit quantized, everything else left in float.
VARIANT_SOLO = "unit_quantized"

# Every quantizer on: the deployed configuration.
VARIANT_FULL = "full_quantized"

# One unit exempt from an otherwise fully quantized model.
VARIANT_EXEMPT = "unit_exempt"

# Fully quantized along the mixed-precision path.
#
# The switch state is identical to :data:`VARIANT_FULL`; what differs is the
# activation the probe feeds and how the two are interpolated, which belongs to
# the probe and measurement layers.  It is a distinct variant name here because
# there are five variants and a report row is keyed by variant name.
VARIANT_MIXED = "mixed_path"

# All five, in measurement order.
VARIANTS = (
    VARIANT_FLOAT,
    VARIANT_SOLO,
    VARIANT_FULL,
    VARIANT_EXEMPT,
    VARIANT_MIXED,
)

# The variants that must name exactly one unit.
_UNIT_VARIANTS = frozenset({VARIANT_SOLO, VARIANT_EXEMPT})


# --- discovering and flipping switches --------------------------------------

# Attribute through which an outer quantizer owns its dtype module.
_INNER_ATTR = "quant_obj"

# The only switch both quantizer classes of the main tree expose.
_OBSERVE_ATTR = "is_observe"


def _is_nested(name: str, ancestor: str) -> bool:
    """Return True when ``name`` is ``ancestor`` itself or lives inside it.

    The comparison is by dotted segment, not by prefix: ``a.qkv`` is not inside
    ``a.q``, and a substring test would say it is.  The empty string is the
    ancestor of everything, which is what makes the root module itself
    addressable as a unit member.
    """
    if not ancestor:
        return True
    if name == ancestor:
        return True
    return name.startswith(ancestor + ".")


def is_quantizer(module: Any) -> bool:
    """Return True when ``module`` carries the quantizer switch.

    The predicate is the switch attribute itself rather than a class or a name:
    both quantizer classes of the main tree -- ``ActivationQuantizer`` and
    ``WeightQuantizer`` -- expose ``is_observe`` and no ``enable`` attribute,
    while the activation quantizers are registered under at least eleven
    different names (``input_quant``, ``hidden_quant``, ``inp_afq``,
    ``o_proj_afq``, ``qkvz_afq``, ``q_afq``, ``k_afq``, ``kv_a_afq``,
    ``q_b_proj_afq``, ``qr_afq``, ``x_afq``), so any name-based rule is a
    partial rule.
    """
    return hasattr(module, _OBSERVE_ATTR)


def quantizer_chain(module: Any) -> Iterator[nn.Module]:
    """Yield ``module`` and every quantizer behind its :data:`_INNER_ATTR`.

    The chain is walked instead of assumed to be two long: ``ActivationQuantizer``
    and ``WeightQuantizer`` each own one dtype module today, and a future
    quantizer that owns another quantizer would then be handled without a
    change here.  A visited set keeps a cycle -- which would otherwise be an
    infinite loop rather than an error -- from hanging the analysis.
    """
    seen: set[int] = set()
    current = module
    while is_quantizer(current) and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, _INNER_ATTR, None)


def set_quantizer_enabled(module: Any, enabled: bool) -> int:
    """Write ``enabled`` through the whole quantizer chain; return the layers set.

    ``enabled`` is the caller-facing polarity.  What is written is
    ``is_observe = not enabled``, because ``is_observe = True`` is what makes
    ``fake_quant`` return its input untouched.

    Returns:
        The number of chain layers written.  A return of ``0`` means the object
        was not a quantizer at all, which callers can use instead of a second
        :func:`is_quantizer` test.
    """
    count = 0
    for layer in quantizer_chain(module):
        setattr(layer, _OBSERVE_ATTR, not enabled)
        count += 1
    return count


def is_quantizer_enabled(module: Any) -> bool:
    """Return True only when *every* layer of the chain is off-observe.

    A half-flipped chain -- outer quantizing, dtype module passing through, or
    the reverse -- reads as disabled.  Reporting it as enabled would claim a
    measurement that did not happen; reporting it as disabled makes the
    disagreement visible in the number, and the only way to get a "True" out of
    this function is to have set it through :func:`set_quantizer_enabled`.
    """
    layers = 0
    for layer in quantizer_chain(module):
        layers += 1
        if getattr(layer, _OBSERVE_ATTR, True):
            return False
    return layers > 0


def quantizers(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(qualified_name, quantizer)`` for every switch root in ``model``.

    Only chain roots are yielded.  The dtype modules are ``torch.nn.Module``
    subclasses, so they are registered in ``_modules`` and
    :meth:`~torch.nn.Module.named_modules` hands them back as if they were
    independent quantizers; yielding them too would double-count every switch
    and would let a caller flip the inner flag without the outer one.

    Order is ``named_modules`` order, which is what keeps
    :class:`QuantizerInventory` stable across runs.
    """
    inner_ids: set[int] = set()
    for _, module in model.named_modules():
        inner = getattr(module, _INNER_ATTR, None)
        if inner is not None and is_quantizer(inner):
            inner_ids.add(id(inner))
    for name, module in model.named_modules():
        if is_quantizer(module) and id(module) not in inner_ids:
            yield name, module


# --- which switches belong to which unit ------------------------------------


@dataclass(frozen=True)
class QuantizerSwitch:
    """One switch root, the modules that own it, and where it lives.

    ``path`` is the fully qualified name as ``named_modules`` reports it, so it
    is also the key a report row uses.  ``attr`` is
    the last segment -- the attribute the parent registered it under -- and is
    carried for the reader only: no decision in this module is made from it,
    because activation quantizers are named eleven different ways.  ``units``
    lists every unit that owns the switch, in the order the units were given,
    which is what makes a shared switch visible instead of implicit.
    """

    path: str
    attr: str
    module: nn.Module
    units: tuple[str, ...]


@dataclass(frozen=True)
class QuantizerInventory:
    """Every switch of a model, split by whether one unit can isolate it.

    ``by_unit`` maps a unit name to the paths it owns alone.  ``unassigned``
    and ``shared`` are published rather than folded into ``by_unit``: both
    defeat the isolation that ``unit_quantized`` and ``unit_exempt`` claim, and
    a caller that has to guess which case it is in would guess wrong silently.
    """

    switches: tuple[QuantizerSwitch, ...]
    by_unit: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unassigned: tuple[str, ...] = ()
    shared: tuple[str, ...] = ()


def _named(model: nn.Module) -> dict[str, nn.Module]:
    """Return the ``{qualified_name: module}`` map of ``model``."""
    return dict(model.named_modules())


def build_inventory(
    model: nn.Module,
    units: Sequence[AnalysisUnit] = (),
    *,
    model_name: str = "",
) -> QuantizerInventory:
    """Attribute every switch root of ``model`` to the units that contain it.

    Ownership is by subtree containment: a unit owns a switch when the switch's
    path is at or below the path of one of the unit's ``members``.  This is
    where the promise made by
    :class:`~amct_pytorch.experimental.analysis.unit_builder.AnalysisUnit` -- that
    ``members`` holds live references so the variant builder never looks a unit
    up by name a second time -- is kept: the members are resolved to paths once,
    here, and every later decision is a string containment test.

    A switch owned by no unit lands in ``unassigned``, a switch owned by two or
    more lands in ``shared``, and both are left out of ``by_unit``.  The
    per-unit variants then cannot select them, which is the point: a
    ``unit_quantized`` row that quietly also quantized a second unit would be
    indistinguishable from a correct one.

    Raises:
        ModelNotRegistered: the model holds no quantizer switch at all, i.e. it
            was never quantized.  Measuring five variants of a float model
            would produce five identical numbers, so this is refused instead of
            being reported as a clean result.
    """
    id_to_path: dict[int, str] = {}
    for name, module in model.named_modules():
        id_to_path.setdefault(id(module), name)
    unit_paths: list[tuple[str, tuple[str, ...]]] = []
    for unit in units:
        paths = tuple(
            id_to_path[id(member)]
            for member in unit.members
            if id(member) in id_to_path
        )
        unit_paths.append((unit.name, paths))
    switches: list[QuantizerSwitch] = []
    by_unit: dict[str, list[str]] = {}
    unassigned: list[str] = []
    shared: list[str] = []
    for path, module in quantizers(model):
        owners = tuple(
            name
            for name, member_paths in unit_paths
            if any(_is_nested(path, member) for member in member_paths)
        )
        switches.append(
            QuantizerSwitch(
                path=path,
                attr=path.rpartition(".")[2],
                module=module,
                units=owners,
            )
        )
        if not owners:
            unassigned.append(path)
        elif len(owners) > 1:
            shared.append(path)
        else:
            by_unit.setdefault(owners[0], []).append(path)
    if not switches:
        subject = f"model '{model_name}'" if model_name else "the model"
        raise ModelNotRegistered(
            f"{subject} holds no quantizer switch: no module exposes "
            f"'{_OBSERVE_ATTR}'.  Quantize the model before analysing it."
        )
    return QuantizerInventory(
        switches=tuple(switches),
        by_unit={name: tuple(paths) for name, paths in by_unit.items()},
        unassigned=tuple(unassigned),
        shared=tuple(shared),
    )


# --- derived-weight caches --------------------------------------------------

# The ``QuantLinear`` flag that makes ``forward`` reuse a cached weight.
_EVAL_MODE_ATTR = "eval_mode"

# The cached quantized weight itself.
_CACHED_WEIGHT_ATTR = "cached_eval_weight"

# Identity of the transform the cached weight was built with.
_TRANSFORM_KEY_ATTR = "_cached_transform_key"


def invalidate_weight_caches(model: nn.Module) -> int:
    """Drop every derived-weight cache of ``model``, returning how many went.

    ``QuantLinear.forward`` rebuilds the weight if ``cached_eval_weight`` is
    None, if ``_cached_transform_key`` changes, or if a supplied transform
    cannot be identified as the same live object via ``_cached_transform_ref``.
    Clearing ``cached_eval_weight`` alone forces a rebuild on the next forward.
    Flipping ``is_observe`` alone does not invalidate a reusable weight. A
    cache left over from the previous variant is therefore served to the next
    one and both variants measure the same quantized weight -- silently, because
    the forward still runs and still returns a plausible tensor.  The same
    reasoning is why ``QuantLinear._load_from_state_dict`` drops the cache
    before the parameters are copied in ("Derived weights must be rebuilt after
    checkpoint parameters are loaded.") and why ``_apply`` drops it too.
    """
    cleared = 0
    for _, module in model.named_modules():
        if not hasattr(module, _EVAL_MODE_ATTR):
            continue
        if not hasattr(module, _CACHED_WEIGHT_ATTR):
            continue
        if not hasattr(module, _TRANSFORM_KEY_ATTR):
            continue
        setattr(module, _CACHED_WEIGHT_ATTR, None)
        setattr(module, _TRANSFORM_KEY_ATTR, None)
        cleared += 1
    return cleared


def enable_weight_caches(model: nn.Module, enabled: bool = True) -> int:
    """Turn the derived-weight cache of every ``QuantLinear`` on or off.

    The caches are dropped first whichever way the flag goes: turning them off
    while they hold a weight leaves a stale tensor attached to a module that
    will never serve it, and turning them on while they hold a weight built
    under the previous variant serves that weight on the very next forward.
    Callers must therefore re-enable caches *after* :meth:`VariantBuilder.apply`,
    never before.
    """
    invalidate_weight_caches(model)
    set_count = 0
    for _, module in model.named_modules():
        if not hasattr(module, _EVAL_MODE_ATTR):
            continue
        setattr(module, _EVAL_MODE_ATTR, enabled)
        set_count += 1
    return set_count


def weight_cache_flags(model: nn.Module) -> list[tuple[nn.Module, bool]]:
    """Read the ``eval_mode`` flag of every module holding one, writing nothing.

    This is the read side of :func:`enable_weight_caches` and the two share a
    fingerprint: a module counts when it merely *has* ``eval_mode``, whether or
    not it also carries ``cached_eval_weight`` and ``_cached_transform_key``.
    :func:`invalidate_weight_caches` demands all three, so a flag holder that
    is not a full ``QuantLinear`` is snapshotted here and cleared by neither.
    A snapshot has to cover everything ``enable_weight_caches`` is about to
    overwrite, or the restore misses a module and leaves it in the probed mode.

    The snapshot holds the *modules*, not their dotted paths.  A path would
    have to be resolved again at restore time, and by then the model may have
    been rewrapped or a submodule swapped, so resolving either fails or lands
    on a different module.  Holding the object keeps the restore exact, at the
    cost of a strong reference that keeps those modules alive until the
    snapshot itself is dropped.

    Nothing is coerced: whatever object ``eval_mode`` holds is what comes back.
    ``QuantLinear`` only ever assigns a bool, so this is a distinction without
    a difference in production, but coercing would quietly turn a sentinel or a
    merely truthy object into ``True`` and make a mismatch undetectable.
    """
    saved: list[tuple[nn.Module, bool]] = []
    for _, module in model.named_modules():
        if not hasattr(module, _EVAL_MODE_ATTR):
            continue
        saved.append((module, getattr(module, _EVAL_MODE_ATTR)))
    return saved


def restore_weight_cache_flags(saved: Sequence[tuple[nn.Module, bool]]) -> int:
    """Put back the flags a :func:`weight_cache_flags` snapshot read.

    The write order is the reverse of the read order, the same convention the
    quantizer-switch restore of :mod:`amct_pytorch.experimental.analysis.probe` follows: the
    last thing changed is the first thing undone, so a nested user observes the
    state it was entered with rather than the state the innermost one left.

    Only the modules the snapshot actually read are written.  A submodule added
    afterwards keeps whatever ``enable_weight_caches`` put there, because the
    snapshot never saw its previous flag and cannot invent one.  The count
    returned is therefore ``len(saved)``; comparing it against the count
    ``enable_weight_caches`` returned compares "restored" with "overwritten at
    that moment", and the two agree only while the model went unchanged.

    The derived weights are deliberately *not* invalidated here.
    ``enable_weight_caches(model, False)`` already dropped them on the way in,
    no cache can be built while ``eval_mode`` is ``False``, and the first
    forward after the flags come back rebuilds from scratch.  Dropping them
    again would be a no-op at best, and at worst would paper over a caller that
    left a stale weight behind.
    """
    restored = 0
    for module, flag in reversed(list(saved)):
        setattr(module, _EVAL_MODE_ATTR, flag)
        restored += 1
    return restored


# --- the variant plan -------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One measurement point: a switch pattern, at a format, for one unit.

    ``unit`` is set exactly for the two per-unit variants and is ``None`` for
    the other three.  ``label`` is the identity a report row, a measurement
    cache key and a log line all use, so it has to be unique across a plan: two
    units at the same variant and format differ only by the unit name.
    """

    name: str
    fmt: FormatSpec
    unit: str | None = None

    @property
    def is_per_unit(self) -> bool:
        """Return True when this variant isolates a single unit."""
        return self.name in _UNIT_VARIANTS

    @property
    def label(self) -> str:
        """Return the unique identity of this measurement point."""
        if self.is_per_unit:
            return f"{self.name}:{self.fmt.identifier}:{self.unit}"
        return f"{self.name}:{self.fmt.identifier}"


def float_variant(fmt: FormatSpec) -> Variant:
    """Return the float baseline: every quantizer of the model off."""
    return Variant(name=VARIANT_FLOAT, fmt=fmt)


def solo_variant(fmt: FormatSpec, unit: str) -> Variant:
    """Return the variant that quantizes ``unit`` and nothing else."""
    return Variant(name=VARIANT_SOLO, fmt=fmt, unit=unit)


def full_variant(fmt: FormatSpec) -> Variant:
    """Return the variant that quantizes the whole model."""
    return Variant(name=VARIANT_FULL, fmt=fmt)


def exempt_variant(fmt: FormatSpec, unit: str) -> Variant:
    """Return the variant that quantizes everything except ``unit``."""
    return Variant(name=VARIANT_EXEMPT, fmt=fmt, unit=unit)


def mixed_variant(fmt: FormatSpec) -> Variant:
    """Return the mixed path: same switches as full, interpolated in probe.py.

    The switch state is identical to :func:`full_variant` on purpose.  What
    differs is which activations the probe feeds in, and that lives in
    :mod:`amct_pytorch.experimental.analysis.probe`; keeping the difference out of this
    module is what lets one switch table serve both.
    """
    return Variant(name=VARIANT_MIXED, fmt=fmt)


def plan_variants(
    fmt: FormatSpec, unit_names: Sequence[str] = ()
) -> tuple[Variant, ...]:
    """Return every variant, in measurement order.

    The order is fixed, not sorted: float baseline first because every
    sensitivity is a difference from it, then the per-unit quantizations, then
    the full quantization, then the per-unit exemptions, and the mixed path
    last.  A run that stops early therefore still has a baseline plus at least
    one comparison, which matters because a full plan is long.
    """
    plan = [float_variant(fmt)]
    plan.extend(solo_variant(fmt, name) for name in unit_names)
    plan.append(full_variant(fmt))
    plan.extend(exempt_variant(fmt, name) for name in unit_names)
    plan.append(mixed_variant(fmt))
    return tuple(plan)


class VariantBuilder:
    """Turn a plan into switch settings the model can actually be put in.

    The builder owns the mapping from a variant to ``{path: enabled}`` and is
    the only place that mapping exists -- as :meth:`expected_state`, which is
    what the inventory check verifies, and as :meth:`apply`, which
    writes it.  ``apply`` writes exactly the table ``expected_state`` returns, so
    the two cannot disagree about which quantizers a unit owns.
    """

    def __init__(
        self,
        model: nn.Module,
        units: Sequence[AnalysisUnit] = (),
        *,
        model_name: str = "",
        inventory: QuantizerInventory | None = None,
    ) -> None:
        self.model = model
        self.units = tuple(units)
        self.model_name = model_name
        self.inventory = (
            build_inventory(model, self.units, model_name=model_name)
            if inventory is None
            else inventory
        )

    @property
    def roots(self) -> tuple[str, ...]:
        """Return every switch root, in ``named_modules`` order."""
        return tuple(switch.path for switch in self.inventory.switches)

    def _check(self, variant: Variant) -> None:
        """Reject a variant this builder cannot honour.

        All three refusals are a plain
        :class:`~amct_pytorch.experimental.analysis.errors.AnalysisError`: none of the seven
        codes describes "the caller asked for a variant that does not exist",
        and inventing an eighth code for a programming mistake
        would put it in the same vocabulary as the failures a user can act on.
        """
        if variant.name not in VARIANTS:
            raise AnalysisError(
                f"{variant.name!r} is not one of the five variants: "
                f"{', '.join(VARIANTS)}."
            )
        if variant.is_per_unit:
            if variant.unit is None:
                raise AnalysisError(
                    f"variant {variant.name!r} isolates one unit but names "
                    "none.  Pass the unit it belongs to."
                )
            if variant.unit not in self.inventory.by_unit:
                raise AnalysisError(
                    f"variant {variant.name!r} names unit '{variant.unit}', "
                    "which owns no quantizer switch of its own.  Units that do: "
                    f"{', '.join(sorted(self.inventory.by_unit)) or 'none'}."
                )
        elif variant.unit is not None:
            raise AnalysisError(
                f"variant {variant.name!r} covers the whole model but names "
                f"unit '{variant.unit}'.  Drop the unit, or use one of "
                f"{', '.join(sorted(_UNIT_VARIANTS))}."
            )

    def expected_state(self, variant: Variant) -> dict[str, bool]:
        """Return ``{switch_path: enabled}`` for ``variant``, without writing it.

        This is the table the inventory check verifies -- switching a subset
        of units must match the expected quantizer enable states -- so it is a
        pure function of the variant and the inventory.

        The two per-unit variants are complements with respect to the unit, not
        to the model: ``unit_quantized`` enables the unit's own switches and
        nothing else, ``unit_exempt`` disables the unit's own switches and
        enables everything else.  A switch this unit shares with another one
        stays enabled under ``unit_exempt`` -- it cannot be lifted for one unit
        without lifting it for the other -- and so does an ``unassigned`` switch,
        because exempting means "full minus this unit".  That is exactly why
        :class:`QuantizerInventory` publishes ``shared`` and ``unassigned``
        instead of folding them in: an ``exempt_gain`` computed over a shared
        switch is not attributable to the unit, and a report has to be able to
        say so.
        """
        self._check(variant)
        own = set(self.inventory.by_unit.get(variant.unit or "", ()))
        if variant.name == VARIANT_FLOAT:
            return {path: False for path in self.roots}
        if variant.name in (VARIANT_FULL, VARIANT_MIXED):
            return {path: True for path in self.roots}
        if variant.name == VARIANT_SOLO:
            return {path: path in own for path in self.roots}
        return {path: path not in own for path in self.roots}

    def apply(self, variant: Variant) -> dict[str, bool]:
        """Put ``model`` in ``variant`` and return the state that was written.

        Every switch is written on every apply, including the ones this variant
        leaves as they are: a variant is a whole-model setting, and writing only
        the differences would leave the previous variant behind in whatever the
        plan did not mention.  The derived weight caches are dropped afterwards,
        so the next forward rebuilds them under the new setting instead of
        serving the previous variant's quantized weight.
        """
        state = self.expected_state(variant)
        by_path = {switch.path: switch.module for switch in self.inventory.switches}
        for path, enabled in state.items():
            set_quantizer_enabled(by_path[path], enabled)
        invalidate_weight_caches(self.model)
        return state
