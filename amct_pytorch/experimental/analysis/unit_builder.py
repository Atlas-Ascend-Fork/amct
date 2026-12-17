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
"""Turn a quantized model into the analysis units the report scores.

An analysis unit is the smallest thing the report scores on its own, and it is
never a module that quantization skipped: only wrappers that actually carry a
weight quantizer become members.  Two consequences shape this module.

* Membership is decided by duck typing, not by attribute name.
  :func:`is_quantized_linear` asks for both ``weight_quantizer`` and ``linear``,
  which is exactly what
  :class:`amct_pytorch.quantization.modules.quant_linear.QuantLinear` exposes.
  Names cannot be trusted because
  :func:`amct_pytorch.common.models.llm.common.quant_apply.apply_quant_to_attn`
  substitutes a *plain* pass-through wrapper for the very same ``q_proj`` name
  when ``attn-linear`` is not in ``quant_target``; ``QuantizedMatmul`` is
  excluded as well, since it holds neither attribute.
* Grouping is declared by the adapter, discovered by the builder.  Each adapter
  module publishes a module level ``ANALYSIS_UNIT_MAP`` and the builder only
  walks the model to attach real modules to it, so a new architecture needs no
  change here.  Anything the adapter forgot to declare still becomes a unit --
  one ``other`` unit per projection, named after its own qualified path -- so
  an incomplete declaration shows up in the report instead of silently
  shrinking it.

Deliberate choices worth stating, because they are the ones a reader would
otherwise have to reverse engineer:

* A declared name that is missing from the checkpoint, or that resolves to a
  module which is not a quantized wrapper, drops that kind instead of raising.
  Fused and unfused checkpoints share one adapter declaration (``qkv_proj`` vs
  ``q_proj/k_proj/v_proj``), so "absent here" is a normal outcome; the affected
  projections then surface as ``other`` units, which is visible.
* ``moe`` takes the whole ``mlp`` container minus the router children, but only
  once the declared ``moe`` names actually resolve in that container.  A
  ``moe`` unit is all routed experts plus the shared experts and no router,
  and the shared experts are not part of the declared ``experts`` subtree, so
  listing containers cannot express what a real MoE layer holds.
  The gate matters because a hybrid adapter declares ``moe`` for every layer
  while the first ``first_k_dense_replace`` layers are dense: without it, a dense
  ``mlp`` would be reported as one ``moe`` unit and its ``gate_up``/``down``
  declaration would never be reached.
* ``linear_attn`` is one unit per container.  Its projections are coupled by the
  recurrence, so scoring them apart would produce numbers with no meaning.
* Unit names are built from the *role* label, not from the real child name:
  ``model.layers.17.attn.qkv`` even though the child is ``self_attn``.  Only
  ``other`` units use a real path.
* A model without a single quantized wrapper is an error, not an empty result.
  "The adapter did not apply quantization" reports as
  ``model_not_registered``; an empty unit list would otherwise travel all the
  way into a report that claims nothing is sensitive.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import torch.nn as nn

from amct_pytorch.experimental.analysis.constants import UNIT_KINDS
from amct_pytorch.experimental.analysis.errors import ModelNotRegistered
from amct_pytorch.experimental.analysis.unit_map import UNIT_MAPS

# Where the per-model unit table lives.
_UNIT_MAP_MODULE = "amct_pytorch.experimental.analysis.unit_map"

_UNIT_MAP_SCHEMA = (
    '{"attn": {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"]}, '
    '"mlp": {"gate_up": ["gate_proj", "up_proj"], "down": ["down_proj"]}, '
    '"top": {"lm_head": ["lm_head"]}}'
)

# Which unit kinds each role may declare, in the order units are emitted.
_ROLE_KINDS: dict[str, tuple[str, ...]] = {
    "attn": ("qkv", "o", "mla"),
    "mlp": ("gate_up", "down", "moe"),
    "top": ("lm_head",),
}

# Real child names a block uses for each role, in walk order.
#
# The defaults cover every adapter whose blocks name their attention
# ``self_attn`` and their feed-forward ``mlp`` -- the HuggingFace convention
# most models in the registry follow. An adapter whose blocks use other
# names (DeepSeek V4 stacks ``attn``/``ffn``) declares them under the
# ``children`` key of its :data:`ANALYSIS_UNIT_MAP` instead, and the
# declaration wins per role. Several names may be declared for one role
# (LongCat stacks two attention modules in a ``ModuleList``; the name it
# declares addresses the list and the walk enters every entry of it);
# they are visited in the declared order.
_ROLE_CHILDREN: dict[str, tuple[str, ...]] = {
    "attn": ("self_attn",),
    "linear_attn": ("linear_attn",),
    "mlp": ("mlp",),
}

# Optional map key declaring the real block child names of each role.
CHILDREN_KEY = "children"

# ``mlp`` children that must never join the ``moe`` unit.
_MOE_ROUTER_CHILDREN = ("gate", "router")

_TOP_LABEL = "top"


@dataclass(frozen=True)
class AnalysisUnit:
    """One scored unit: its kind, its report name, and the modules it covers.

    ``members`` holds live references so that the variant builder can flip the
    quantizers of exactly this unit without a second lookup by name.
    """

    kind: str
    name: str
    layer_idx: int | None
    members: list[nn.Module] = field(default_factory=list)


# Activation quantizer attribute -> the unit kind that owns it.
#
# A deployment that protects a unit leaves its weights *and* the activations
# feeding it in float, so a score built from weights alone understates what
# protecting it buys.  The activation quantizers move their input by an amount
# of the same order as the weight quantization error, and the difference between
# a working format and a collapsed one is almost entirely activation width --
# a quantity the weight-only scores could not see at all.  The measurement
# behind that statement is recorded in
# :mod:`amct_pytorch.experimental.analysis.constants`.
#
# Deliberately absent: ``qk_matmul``/``pv_matmul``'s two ``ActivationQuantizer``
# children.  ``QuantizedMatmul.forward`` returns a plain ``torch.matmul`` unless
# ``attn-cache`` is in ``quant_target``, and the analysis quantizes ``mlp`` plus
# ``attn-linear``; those four per layer exist in the module tree and never run.
# Counting them as switches would put a hundred dead toggles in every variant.
ACTIVATION_SWITCH_KINDS = {
    # Attribute name -> the projection role whose activations it quantizes.
    # Declared here rather than in the adapters: which switches a unit owns is
    # an analysis decision, and the analysis must not require a change to a
    # model implementation to know it.  The names are the ones the quant
    # wrappers actually use (nine adapters, collected by inspection); a name
    # missing from this table is not silently ignored -- the switch lands in
    # ``unassigned`` and the report shows it.
    #
    # The activation quantizer is a *sibling* of the projection it feeds, not
    # a descendant: ``self_attn.inp_afq`` feeds ``q_proj``/``k_proj``/
    # ``v_proj`` from outside them.  Subtree containment therefore cannot
    # reach it, which is why the inventory used to report every one of them as
    # owned by nobody and the per-unit scores described weight quantization
    # alone.
    "inp_afq": "qkv",
    "o_proj_afq": "o",
    "input_quant": "gate_up",
    "hidden_quant": "down",
}

# Module names whose activation children are skipped: they do not execute.
_DEAD_SWITCH_OWNERS = ("qk_matmul", "pv_matmul")


def is_activation_switch(module: Any) -> bool:
    """Return True for a quantizer that is not a weight quantizer.

    The predicate is the switch attribute every quantizer carries; the weight
    quantizer is excluded by name because it is already owned through the
    linear wrapper that contains it.
    """
    return hasattr(module, "is_observe") and not is_quantized_linear(module)


def is_quantized_linear(module: Any) -> bool:
    """Return True when ``module`` is a quantized linear projection wrapper.

    The predicate is the pair of attributes that
    :class:`~amct_pytorch.quantization.modules.quant_linear.QuantLinear` owns:
    ``linear`` for the wrapped projection and ``weight_quantizer`` for the
    switch the analysis toggles.  Pass-through wrappers that only carry
    ``linear``, and ``QuantizedMatmul`` which carries neither, are excluded.
    """
    return hasattr(module, "weight_quantizer") and hasattr(module, "linear")


def quantized_linears(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(qualified_name, module)`` for every quantized wrapper in ``model``.

    Order is :meth:`torch.nn.Module.named_modules` order -- registration order,
    depth first -- which keeps unit and member order stable across runs.
    """
    for name, module in model.named_modules():
        if is_quantized_linear(module):
            yield name, module


def resolve_unit_map(model_name: str) -> dict[str, dict[str, tuple[str, ...]]]:
    """Return the normalized unit map the package holds for ``model_name``.

    The table lives in :mod:`amct_pytorch.experimental.analysis.unit_map`, so
    resolving a name never imports the adapters behind it -- their
    ``transformers`` chain pulls ``torch_npu`` and fails on a host whose ABI
    does not match.

    Raises:
        ModelNotRegistered: ``model_name`` has no entry in the table.  The
            message names the module to edit and the available keys.
    """
    declared = UNIT_MAPS.get(model_name)
    if declared is None:
        available = ", ".join(sorted(UNIT_MAPS)) or "<none>"
        raise ModelNotRegistered(
            f"'{model_name}' is not registered for analysis. Available keys: {available}. "
            f"Add ``\"{model_name}\"`` to UNIT_MAPS in {_UNIT_MAP_MODULE} with the shape "
            f"{_UNIT_MAP_SCHEMA} (roles: {', '.join(_ROLE_KINDS)}; moe models declare "
            f"mlp.moe, MLA models declare attn.mla)"
        )
    return _normalize_unit_map(declared, _UNIT_MAP_MODULE, model_name)


def build_units(model: nn.Module, model_name: str = "") -> list[AnalysisUnit]:
    """Build the units of ``model`` from the declaration of ``model_name``.

    ``model_name`` is optional and only used to make the "no quantized wrapper"
    message name the model.

    Raises:
        ModelNotRegistered: ``model_name`` has no usable declaration, or
            ``model`` contains no quantized linear wrapper at all.
    """
    return AnalysisUnitBuilder(
        resolve_unit_map(model_name), model_name=model_name
    ).build(model)


class AnalysisUnitBuilder:
    """Attach the adapter declaration to the real modules of one model."""

    def __init__(
        self,
        unit_map: Mapping[str, Mapping[str, Sequence[str]]],
        *,
        model_name: str = "",
    ) -> None:
        self.unit_map = unit_map
        self.model_name = model_name
        self._children = _resolve_children(unit_map)

    def build(self, model: nn.Module) -> list[AnalysisUnit]:
        """Return every unit of ``model``, blocks first then top then ``other``.

        Raises:
            ModelNotRegistered: no module of ``model`` is a quantized linear
                wrapper, i.e. the adapter never applied quantization.
        """
        wrappers = list(quantized_linears(model))
        if not wrappers:
            subject = f"model '{self.model_name}'" if self.model_name else "the model"
            raise ModelNotRegistered(
                f"{subject} holds no quantized linear wrapper (a member needs both 'weight_quantizer' "
                f"and 'linear'); apply quantization before running the analysis"
            )
        consumed: set[int] = set()
        units: list[AnalysisUnit] = []
        for block_name, block in _blocks(model, self._children):
            layer_idx = _layer_index(block_name)
            for role, child_name in _walk_order(self._children):
                child = _child(block, child_name)
                if child is None:
                    continue
                units.extend(
                    self._role_units(
                        block_name, role, child, layer_idx, consumed, child_name
                    )
                )
        units.extend(self._top_units(model, consumed))
        _attach_activation_switches(units, model, consumed)
        units.extend(_other_units(model, consumed, self._children))
        return units

    def _role_units(
        self,
        block_name: str,
        role: str,
        container: nn.Module,
        layer_idx: int | None,
        consumed: set[int],
        child_name: str = "",
    ) -> list[AnalysisUnit]:
        """Return the units contributed by one role container of one block.

        ``role`` is one of ``attn``/``linear_attn``/``mlp`` -- resolved by
        the walk from the (possibly overridden) child names, so the label
        a unit is named after never depends on what an architecture calls
        its submodules. Two blocks of two different adapters therefore
        produce comparable names: ``...attn.qkv`` and ``...mlp.down``.

        ``child_name`` only enters the name when a role resolves to more than
        one container.  A role declaration may name several children (LongCat
        stacks two MLPs under ``mlp`` and ``mlps``); naming both after the
        role alone gave two units the same name, and a same-named unit is the
        same variant label -- so the second one was served the first one's
        cached losses instead of being measured.  The single-container case
        keeps its historical name, which is what the report's readers are
        used to.
        """
        label = role
        # A role that resolves to several containers is named after the
        # container instead of the role, which is what keeps the two sets of
        # units distinct: ``...mlp.gate_up`` / ``...mlps.gate_up`` rather than
        # two units both called ``...mlp.gate_up``.  The single-container case
        # keeps the historical role-based name.
        if len(self._children.get(role, ())) > 1 and child_name:
            prefix = f"{block_name}.{child_name}" if block_name else child_name
        else:
            prefix = f"{block_name}.{label}" if block_name else label
        if role == "linear_attn":
            return self._whole_container_units(
                prefix, "linear_attn", container, layer_idx, consumed
            )
        declared = self.unit_map.get(role, {})
        if label == "mlp" and declared.get("moe"):
            # A hybrid adapter declares ``moe`` for every layer even though the
            # first ``first_k_dense_replace`` layers are dense, so the declared
            # names decide: only when they resolve does this ``mlp`` really hold
            # routed experts.  ``_resolve_members`` is a peek, so nothing is
            # consumed on the way to a negative answer.
            declared_moe = _resolve_members(container, declared["moe"], consumed)
            moe = (
                self._moe_units(prefix, container, layer_idx, consumed)
                if declared_moe
                else []
            )
            if moe:
                return moe
        units: list[AnalysisUnit] = []
        for kind in _ROLE_KINDS[role]:
            if kind == "moe":
                continue
            names = declared.get(kind)
            if not names:
                continue
            members = _resolve_members(container, names, consumed)
            if not members:
                continue
            _consume(members, consumed)
            units.append(
                AnalysisUnit(
                    kind=kind,
                    name=_unit_name(prefix, kind),
                    layer_idx=layer_idx,
                    members=members,
                )
            )
        return units

    def _moe_units(
        self, prefix: str, mlp: nn.Module, layer_idx: int | None, consumed: set[int]
    ) -> list[AnalysisUnit]:
        """Return the single ``moe`` unit of ``mlp``: all experts, no router."""
        members: list[nn.Module] = []
        for child_name, child in mlp.named_children():
            if child_name in _MOE_ROUTER_CHILDREN:
                continue
            members.extend(m for m in _wrappers_under(child) if id(m) not in consumed)
        if not members:
            return []
        _consume(members, consumed)
        return [
            AnalysisUnit(
                kind="moe",
                name=_unit_name(prefix, "moe"),
                layer_idx=layer_idx,
                members=members,
            )
        ]

    def _whole_container_units(
        self,
        prefix: str,
        kind: str,
        container: nn.Module,
        layer_idx: int | None,
        consumed: set[int],
    ) -> list[AnalysisUnit]:
        """Return one unit covering every wrapper below ``container``."""
        members = [m for m in _wrappers_under(container) if id(m) not in consumed]
        if not members:
            return []
        _consume(members, consumed)
        return [
            AnalysisUnit(
                kind=kind,
                name=_unit_name(prefix, kind),
                layer_idx=layer_idx,
                members=members,
            )
        ]

    def _top_units(self, model: nn.Module, consumed: set[int]) -> list[AnalysisUnit]:
        """Return the units declared under the ``top`` role, resolved on the root."""
        declared = self.unit_map.get("top", {})
        units: list[AnalysisUnit] = []
        for kind in _ROLE_KINDS["top"]:
            names = declared.get(kind)
            if not names:
                continue
            members = _resolve_members(model, names, consumed)
            if not members:
                continue
            _consume(members, consumed)
            units.append(
                AnalysisUnit(
                    kind=kind,
                    name=_unit_name(_TOP_LABEL, kind),
                    layer_idx=None,
                    members=members,
                )
            )
        return units


def _normalize_unit_map(
    declared: Any, module_name: str, model_name: str
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Validate ``declared`` and return it as ``{role: {kind: (names...)}}``.

    Raises:
        ModelNotRegistered: the declaration is not a mapping of role to mapping
            of kind to non-empty sequence of non-empty strings, or it names a
            role or kind that this builder cannot honor.
    """

    def reject(detail: str) -> ModelNotRegistered:
        return ModelNotRegistered(
            f"the unit map of model '{model_name}' (from {_UNIT_MAP_MODULE}) is invalid: "
            f"{detail}; expected {_UNIT_MAP_SCHEMA}"
        )

    if not isinstance(declared, Mapping):
        raise reject(f"the constant is a {type(declared).__name__}, not a mapping")
    normalized: dict[str, dict[str, tuple[str, ...]]] = {}
    children: dict[str, tuple[str, ...]] = {}
    for role, kinds in declared.items():
        if role == CHILDREN_KEY:
            # Keep it.  Dropping it here used to be invisible: ``_resolve_children``
            # reads this key, so a dropped declaration silently fell back to the
            # HuggingFace default names and every unit of an architecture that
            # renames its block children (DeepSeek V4's ``attn``/``ffn``,
            # LongCat's ``mlps``) degenerated into ``other``.  The shapes are
            # checked in one place, :func:`_normalize_children`, so this path
            # and the builder's direct-map path cannot drift apart.
            children = _normalize_children(kinds, reject)
            continue
        if role not in _ROLE_KINDS:
            raise reject(
                f"unknown role {role!r}, valid roles are {', '.join(_ROLE_KINDS)}"
            )
        if not isinstance(kinds, Mapping):
            raise reject(
                f"role {role!r} maps to a {type(kinds).__name__}, not a mapping of kind to names"
            )
        per_role: dict[str, tuple[str, ...]] = {}
        for kind, names in kinds.items():
            if kind not in UNIT_KINDS:
                raise reject(
                    f"unknown unit kind {kind!r}, valid kinds are {', '.join(UNIT_KINDS)}"
                )
            if kind not in _ROLE_KINDS[role]:
                detail = (
                    f"kind {kind!r} cannot be declared under role {role!r}, "
                    f"which takes {', '.join(_ROLE_KINDS[role])}"
                )
                if kind in ("linear_attn", "other"):
                    detail += f" ({kind!r} is assigned by the builder itself)"
                raise reject(detail)
            if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
                raise reject(
                    f"{role}.{kind} maps to a {type(names).__name__}, not a sequence of names"
                )
            if not names:
                raise reject(f"{role}.{kind} declares an empty name list")
            for name in names:
                if not isinstance(name, str) or not name.strip():
                    raise reject(
                        f"{role}.{kind} declares the non-string or blank name {name!r}"
                    )
            per_role[kind] = tuple(names)
        normalized[role] = per_role
    if children:
        normalized[CHILDREN_KEY] = children
    return normalized


def _walk_order(
    children: Mapping[str, tuple[str, ...]],
) -> tuple[tuple[str, str], ...]:
    """Return ``(role, child name)`` pairs to visit inside a block.

    Attention children come first, then the linear attention, then the
    feed-forward, which keeps a report's ``units[]`` in a fixed, predictable
    order.
    """
    pairs: list[tuple[str, str]] = []
    for role in ("attn", "linear_attn", "mlp"):
        pairs.extend((role, name) for name in children[role])
    return tuple(pairs)


def _blocks(
    model: nn.Module, children: Mapping[str, tuple[str, ...]]
) -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(qualified_name, module)`` for every module that hosts a role child.

    A decoder layer is recognized by structure rather than by the name
    ``layers``, so an adapter that stacks its blocks differently still works.
    """
    wanted = [child for _, child in _walk_order(children)]
    for name, module in model.named_modules():
        sub_children = dict(module.named_children())
        if any(child in sub_children for child in wanted):
            yield name, module


def _resolve_children(
    unit_map: Mapping[str, Mapping[str, Sequence[str]]],
) -> dict[str, tuple[str, ...]]:
    """Return the real block child names each role walks, per declaration.

    The ``children`` key of the declaration maps a role to the child names
    this architecture really uses; a role it leaves out keeps the default
    name. LongCat declares one name whose module is a ``ModuleList`` of
    attention containers -- the walk resolves the declared name once and
    ``named_modules`` enters the list, so one name per role stays enough.
    """
    resolved = {role: tuple(names) for role, names in _ROLE_CHILDREN.items()}
    declared = unit_map.get(CHILDREN_KEY)
    if not declared:
        return resolved
    # A caller may hand the builder a raw declaration (the tests do, and
    # ``AnalysisUnitBuilder`` is public); the shapes are therefore checked
    # here too -- through the same helper ``_normalize_unit_map`` uses, with
    # the same messages, differing only in the exception construction.
    resolved.update(_normalize_children(declared, ModelNotRegistered))
    return resolved


def _normalize_children(
    declared: Any, reject: Callable[[str], Exception]
) -> dict[str, tuple[str, ...]]:
    """Validate a ``children`` declaration and return ``{role: names}``.

    ``reject`` builds the exception, so the same checks serve both call sites
    with consistent wording: :func:`_normalize_unit_map` wraps the detail in
    its "the unit map of model X is invalid" header, while
    :func:`_resolve_children` raises the detail alone.
    """
    if not isinstance(declared, Mapping):
        raise reject(
            f"{CHILDREN_KEY!r} maps to a {type(declared).__name__}, not a "
            "mapping of role to child names"
        )
    children: dict[str, tuple[str, ...]] = {}
    for role, names in declared.items():
        if role not in _ROLE_CHILDREN:
            raise reject(
                f"{CHILDREN_KEY!r} names the unknown role {role!r}, "
                f"valid roles are {', '.join(_ROLE_CHILDREN)}"
            )
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise reject(
                f"{CHILDREN_KEY}[{role!r}] must be a sequence of "
                f"child names, got {type(names).__name__}"
            )
        if not names:
            raise reject(f"{CHILDREN_KEY}[{role!r}] declares an empty name list")
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise reject(
                    f"{CHILDREN_KEY}[{role!r}] declares the "
                    f"non-string or blank child name {name!r}"
                )
        children[role] = tuple(names)
    return children


def _child(container: nn.Module, child_name: str) -> nn.Module | None:
    """Return the direct child called ``child_name``, or None."""
    for name, module in container.named_children():
        if name == child_name:
            return module
    return None


def _wrappers_under(root: nn.Module) -> list[nn.Module]:
    """Return every quantized wrapper in the subtree of ``root``, inclusive."""
    return [module for _, module in root.named_modules() if is_quantized_linear(module)]


def _resolve_members(
    container: nn.Module, names: Sequence[str], consumed: set[int]
) -> list[nn.Module]:
    """Return the unconsumed wrappers the declared ``names`` point at.

    A name may address a wrapper directly (``q_proj``) or a container of them
    (``experts``, ``shared_experts``).  Names that are missing from this
    checkpoint and names that resolve to an unquantized module contribute
    nothing, which is how one declaration serves fused and unfused variants.
    """
    members: list[nn.Module] = []
    seen: set[int] = set()
    for name in names:
        for target in _targets_of(container, name):
            found = [target] if is_quantized_linear(target) else _wrappers_under(target)
            for module in found:
                key = id(module)
                if key in consumed or key in seen:
                    continue
                seen.add(key)
                members.append(module)
    return members


def _targets_of(container: nn.Module, name: str) -> list[nn.Module]:
    """Return every module ``name`` addresses below ``container``.

    One name may address several modules when the container stacks several
    role modules in a ``ModuleList`` -- LongCat's attention is two MLAs under
    ``self_attn``, and a declared ``q_proj`` belongs to both of them. The
    direct dotted lookup answers first; a container that also holds indexed
    elements contributes each element's own hit, so a stacked architecture
    resolves a projection name once per stacked module instead of only for
    the first.
    """
    targets: list[nn.Module] = []
    try:
        module = container.get_submodule(name)
    except (AttributeError, KeyError, TypeError):
        module = None
    if isinstance(module, nn.Module):
        targets.append(module)
    if isinstance(container, nn.ModuleList):
        for element in container:
            if element is module:
                continue
            found = _targets_of(element, name)
            targets.extend(item for item in found if item not in targets)
    return targets


def _consume(members: Sequence[nn.Module], consumed: set[int]) -> None:
    """Mark ``members`` as claimed so no later unit can take them again."""
    for module in members:
        consumed.add(id(module))


def _attach_activation_switches(
    units: list[AnalysisUnit], model: nn.Module, consumed: set[int]
) -> None:
    """Give every activation switch to the unit whose block and role it serves.

    Ownership is by containment in the unit's *block*, not in its projections:
    ``model.layers.0.self_attn.inp_afq`` lives next to ``q_proj`` rather than
    under it, so the switch is matched to the unit that
    :data:`ACTIVATION_SWITCH_KINDS` names and that shares the block prefix.

    A switch whose name is not in the table, or whose block holds no unit of
    the named kind, stays unowned and shows up as ``unassigned`` in the
    inventory.  That is deliberate: an unowned switch silently folded into
    some unit would make that unit's score claim a coverage it does not have.
    """
    if not units:
        return
    # Keyed by a *real* ancestor path of the unit's members, not by the unit's
    # report name: the report name uses the role label (``...attn.qkv``) while
    # the model calls the same container ``self_attn``.
    id_to_path = {id(module): name for name, module in model.named_modules()}
    by_prefix: dict[tuple[str, str], AnalysisUnit] = {}
    for unit in units:
        for member in unit.members:
            path = id_to_path.get(id(member))
            if not path:
                continue
            # Every ancestor of the member is a candidate container: ``q_proj``
            # sits at ``...self_attn.q_proj`` and its switch at
            # ``...self_attn.inp_afq``, one level up.
            head = path.rpartition(".")[0]
            by_prefix.setdefault((head, unit.kind), unit)
    for path, module in model.named_modules():
        if not is_activation_switch(module) or id(module) in consumed:
            continue
        attribute = path.rpartition(".")[2]
        kind = ACTIVATION_SWITCH_KINDS.get(attribute)
        if kind is None:
            continue
        if any(part in _DEAD_SWITCH_OWNERS for part in path.split(".")):
            continue
        head = path.rpartition(".")[0]
        unit = by_prefix.get((head, kind))
        if unit is None:
            continue
        unit.members.append(module)
        consumed.add(id(module))


def _other_units(
    model: nn.Module,
    consumed: set[int],
    children: Mapping[str, tuple[str, ...]],
) -> list[AnalysisUnit]:
    """Return one ``other`` unit per quantized wrapper no declaration claimed.

    ``layer_idx`` comes from containment in a block, because the wrapper's own
    path carries more numbers than just the layer: an undeclared MoE projection
    is ``model.layers.0.mlp.experts.1.gate_proj``, and a nesting such as
    ``model.layers.0.blocks.1`` repeats them.  Scoring groups units by layer --
    the per-layer noise floor and the monotonicity check -- so filing an
    expert under its expert number would report a layer that does not exist.  Only a wrapper outside every block falls back to
    reading its path.
    """
    blocks = [(name, _layer_index(name)) for name, _ in _blocks(model, children)]
    units: list[AnalysisUnit] = []
    for name, module in quantized_linears(model):
        if id(module) in consumed:
            continue
        units.append(
            AnalysisUnit(
                kind="other",
                name=name,
                layer_idx=_enclosing_layer_index(name, blocks),
                members=[module],
            )
        )
    return units


def _enclosing_layer_index(
    qualified_name: str, blocks: Sequence[tuple[str, int | None]]
) -> int | None:
    """Return the ``layer_idx`` of the innermost block holding ``qualified_name``.

    ``blocks`` holds ``(qualified_name, layer_idx)`` pairs in module order, so a
    nested block is visited after the one containing it and the longest prefix
    wins.  A name no block contains falls back to :func:`_layer_index`.
    """
    index: int | None = None
    found = False
    best = -1
    for block_name, layer_idx in blocks:
        prefix = f"{block_name}."
        if not qualified_name.startswith(prefix) or len(prefix) <= best:
            continue
        best = len(prefix)
        index = layer_idx
        found = True
    if found:
        return index
    return _layer_index(qualified_name)


def _unit_name(prefix: str, kind: str) -> str:
    """Return the report name of a unit, e.g. ``model.layers.17.attn.qkv``.

    A whole-container unit is named after its container alone, so the linear
    attention unit reads ``model.layers.3.linear_attn`` instead of repeating the
    kind.
    """
    if prefix.endswith(kind):
        return prefix
    return f"{prefix}.{kind}"


def _layer_index(qualified_name: str) -> int | None:
    """Return the outermost numeric path component of ``qualified_name``, if any.

    Outermost, not innermost: a block path reads ``model.layers.0`` where the
    only number is the layer, but an unclaimed projection under it can carry
    further ones (``…layers.0.mlp.experts.1…``), and every number after the
    first indexes something inside the layer rather than the layer itself.
    This is the fallback for a name no block contains; inside a block,
    :func:`_enclosing_layer_index` reads the index from containment instead of
    from the spelling, which is what a nested ``blocks.1`` needs.
    """
    for part in qualified_name.split("."):
        if part.isdigit():
            return int(part)
    return None
