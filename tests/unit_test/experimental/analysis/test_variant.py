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

"""Variants: format parsing, switches, snapshots, plans."""

import dataclasses

import pytest
import torch
import torch.nn as nn

from amct_pytorch.experimental.analysis import variant as variant_module
from amct_pytorch.experimental.analysis.constants import DEFAULT_FORMATS
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    ModelNotRegistered,
)
from amct_pytorch.experimental.analysis.unit_builder import AnalysisUnit
from amct_pytorch.experimental.analysis.variant import (
    GRANULARITY,
    REJECTED_DTYPES,
    SUPPORTED_DTYPES,
    VALID_BITS,
    VARIANT_EXEMPT,
    VARIANT_FLOAT,
    VARIANT_FULL,
    VARIANT_MIXED,
    VARIANT_SOLO,
    VARIANTS,
    FormatSpec,
    QuantizerInventory,
    QuantizerSwitch,
    Variant,
    VariantBuilder,
    build_inventory,
    enable_weight_caches,
    exempt_variant,
    float_variant,
    full_variant,
    invalidate_weight_caches,
    is_quantizer,
    is_quantizer_enabled,
    mixed_variant,
    parse_format,
    parse_formats,
    plan_variants,
    quantizer_chain,
    quantizers,
    restore_weight_cache_flags,
    set_quantizer_enabled,
    solo_variant,
    weight_cache_flags,
)

INT_GRANULARITY = "weight per-channel symmetric, activation per-token dynamic"

# One format reused by the plan and builder tests that need a real spec.
FMT = parse_format("W4A4")


class StubQuantizer(nn.Module):
    """A switch root: ``is_observe`` is the only flag, and it is inverted.

    ``is_observe=True`` means "observe, i.e. do not quantize", which is why
    :func:`set_quantizer_enabled` writes ``not enabled``.  The ``linear``
    submodule gives the switch a member to own and to name.
    """

    def __init__(self, inner: nn.Module | None = None, size: int = 2) -> None:
        super().__init__()
        self.is_observe = False
        self.linear = nn.Linear(size, size)
        if inner is not None:
            self.quant_obj = inner


class StubCacheLinear(nn.Module):
    """The three attributes ``invalidate_weight_caches`` looks for, together."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.eval_mode = False
        self.cached_eval_weight = torch.arange(4.0)
        self._cached_transform_key = "k0"


class Net(nn.Module):
    """Two switch roots under known paths, the shape most tests here uses."""

    def __init__(self) -> None:
        super().__init__()
        self.qa = StubQuantizer()
        self.qb = StubQuantizer()


def make_unit(kind: str, name: str, members: list[nn.Module]) -> AnalysisUnit:
    """Return an ``AnalysisUnit`` without going through the real builder."""
    return AnalysisUnit(kind=kind, name=name, layer_idx=None, members=members)


def builder_of(net: nn.Module, units=(), **kwargs) -> VariantBuilder:
    """Return a builder over ``net`` so tests do not repeat the constructor."""
    return VariantBuilder(net, units, **kwargs)


# --- the format tables ------------------------------------------------------


def test_supported_dtypes_are_exactly_int():
    # Only int has been measured through this analysis's four legs; the
    # toolkit's mxfp and hifp are refused at parse time, not half-run.
    assert SUPPORTED_DTYPES == ("int",)


def test_rejected_dtypes_hold_only_the_block_fp_format():
    assert REJECTED_DTYPES == frozenset({"fp"})


def test_every_supported_dtype_has_a_bit_width_table_and_a_granularity():
    assert set(VALID_BITS) == set(SUPPORTED_DTYPES)
    assert set(GRANULARITY) == set(SUPPORTED_DTYPES)


def test_int_accepts_four_eight_and_sixteen_bit_widths():
    assert VALID_BITS["int"] == frozenset({4, 8, 16})


def test_no_rejected_dtype_leaks_into_the_tables():
    assert not (set(VALID_BITS) & set(REJECTED_DTYPES))
    assert not (set(GRANULARITY) & set(REJECTED_DTYPES))


def test_int_granularity_is_per_channel_weights_and_per_token_activations():
    assert GRANULARITY["int"] == INT_GRANULARITY


# --- FormatSpec --------------------------------------------------------------


def test_format_spec_is_frozen_so_a_report_row_cannot_be_edited_in_place():
    assert dataclasses.is_dataclass(FormatSpec)
    spec = parse_format("W4A4")
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.w_bits = 8


def test_format_spec_field_names_are_the_five_a_report_reads():
    names = tuple(f.name for f in dataclasses.fields(FormatSpec))
    assert names == ("identifier", "w_bits", "a_bits", "dtype_name", "granularity")


def test_format_spec_no_field_has_a_default_so_a_spec_is_always_whole():
    assert all(f.default is dataclasses.MISSING for f in dataclasses.fields(FormatSpec))
    assert all(
        f.default_factory is dataclasses.MISSING for f in dataclasses.fields(FormatSpec)
    )


def test_bits_property_returns_the_pair_in_weight_then_activation_order():
    assert parse_format("W4A8").bits == (4, 8)


def test_bits_property_of_a_symmetric_format_repeats_the_width():
    assert parse_format("W8A8").bits == (8, 8)


def test_format_spec_is_hashable_so_it_can_key_a_measurement_cache():
    specs = {parse_format("W4A4"), parse_format("w4a4")}
    assert len(specs) == 1


def test_two_spellings_of_one_format_compare_equal():
    assert parse_format("W8A8-INT") == parse_format("w8a8")


# --- parse_format: the accepted spellings ------------------------------------


def test_parse_format_resolves_the_default_format():
    assert parse_format("W4A4") == FormatSpec(
        identifier="W4A4",
        w_bits=4,
        a_bits=4,
        dtype_name="int",
        granularity=INT_GRANULARITY,
    )


def test_parse_format_defaults_the_dtype_to_int_when_no_suffix_is_given():
    assert parse_format("W8A16").dtype_name == "int"


def test_parse_format_canonicalizes_a_lowercase_identifier():
    assert parse_format("w8a8").identifier == "W8A8"


def test_parse_format_canonicalizes_a_mixed_case_identifier():
    assert parse_format("W8a8").identifier == "W8A8"


def test_parse_format_canonicalizes_an_explicit_int_suffix_away():
    assert parse_format("W8A8-INT").identifier == "W8A8"


def test_parse_format_reads_the_weight_width():
    assert parse_format("W16A4").w_bits == 16


def test_parse_format_reads_the_activation_width():
    assert parse_format("W4A16").a_bits == 16


def test_parse_format_carries_the_int_granularity():
    assert parse_format("W4A4").granularity == INT_GRANULARITY


def test_parse_format_accepts_every_bit_width_int_implements():
    assert [parse_format(f"W{b}A{b}").w_bits for b in (4, 8, 16)] == [4, 8, 16]


def test_parse_format_accepts_an_asymmetric_width_pair():
    assert parse_format("W4A8").bits == (4, 8)


def test_parse_format_refuses_a_dtype_suffix_that_names_no_supported_format():
    with pytest.raises(AnalysisError) as excinfo:
        parse_format("W4A4-hi_fp")
    assert excinfo.value.message == (
        "format 'W4A4-hi_fp' names the dtype 'hi_fp', which this analysis "
        "does not measure; the measured formats are int"
    )


@pytest.mark.parametrize(
    "raw, dtype",
    [
        # Registered in the toolkit, not measured by this analysis: the same
        # refusal as any other unmeasured spelling, with no separate table to
        # keep in step with the registry.
        ("W4A4-mxfp", "mxfp"),
        ("W8A8-hifp", "hifp"),
        ("W4A4-MXFP", "mxfp"),
    ],
)
def test_parse_format_refuses_an_unmeasured_dtype(raw, dtype):
    with pytest.raises(AnalysisError) as excinfo:
        parse_format(raw)
    assert "does not measure" in excinfo.value.message
    assert repr(dtype) in excinfo.value.message


def test_default_formats_constant_holds_one_format():
    assert DEFAULT_FORMATS == ("W4A4",)


def test_parse_formats_of_the_default_constant_resolves_that_one_format():
    assert parse_formats(DEFAULT_FORMATS) == (parse_format("W4A4"),)


NOT_SHAPED = (
    "format identifier {raw!r} is not shaped 'W<w>A<a>' or "
    "'W<w>A<a>-<dtype>' with <dtype> in int"
)
BLOCK_FP = (
    "format {raw!r} names the block-fp format, which this interface does not "
    "support; the supported formats are int"
)
UNMEASURED = (
    "format {raw!r} names the dtype {dtype!r}, which this analysis does not "
    "measure; the measured formats are int"
)
BAD_WEIGHT = (
    "format {raw!r} asks for {bits}-bit weights, which {dtype} does not "
    "implement; accepted weight widths are {widths}"
)
BAD_ACT = (
    "format {raw!r} asks for {bits}-bit activations, which {dtype} does not "
    "implement; accepted activation widths are {widths}"
)


def refuses(raw, expected):
    with pytest.raises(AnalysisError) as excinfo:
        parse_format(raw)
    assert excinfo.value.message == expected
    assert excinfo.value.code == "analysis_error"
    return excinfo.value


# --- parse_format: the refusals, each message naming the offending part -------


def test_parse_format_refuses_an_identifier_that_is_not_a_format_at_all():
    refuses("nonsense", NOT_SHAPED.format(raw="nonsense"))


def test_parse_format_refuses_an_empty_identifier():
    refuses("", NOT_SHAPED.format(raw=""))


def test_parse_format_refuses_an_identifier_with_the_two_halves_swapped():
    refuses("A4W4", NOT_SHAPED.format(raw="A4W4"))


def test_parse_format_refuses_an_identifier_that_drops_the_activation_half():
    refuses("W4", NOT_SHAPED.format(raw="W4"))


def test_parse_format_refuses_an_identifier_that_drops_the_weight_half():
    refuses("A4", NOT_SHAPED.format(raw="A4"))


def test_parse_format_refuses_a_trailing_dtype_separator_with_no_dtype():
    refuses("W8A8-", NOT_SHAPED.format(raw="W8A8-"))


def test_parse_format_refuses_a_second_dtype_suffix():
    refuses("W8A8-int-extra", NOT_SHAPED.format(raw="W8A8-int-extra"))


def test_parse_format_refuses_a_non_numeric_bit_width():
    refuses("WxAy", NOT_SHAPED.format(raw="WxAy"))


def test_parse_format_does_not_strip_surrounding_whitespace():
    refuses(" W4A4", NOT_SHAPED.format(raw=" W4A4"))


def test_parse_format_refuses_the_block_fp_format():
    refuses("W4A4-fp", BLOCK_FP.format(raw="W4A4-fp"))


def test_parse_format_refuses_the_block_fp_format_in_any_case():
    refuses("W4A4-FP", BLOCK_FP.format(raw="W4A4-FP"))


def test_parse_format_names_the_block_fp_refusal_before_the_unmeasured_refusal():
    # 'fp' is both rejected and unmeasured: the rejection has to win, or the
    # message would tell the reader that fp is merely not measured, when the
    # block-fp format is refused for what it is.
    message = refuses("W8A8-fp", BLOCK_FP.format(raw="W8A8-fp")).message
    assert "does not measure" not in message


def test_parse_format_refuses_a_dtype_outside_the_supported_set():
    refuses("W4A4-fp8", UNMEASURED.format(raw="W4A4-fp8", dtype="fp8"))


def test_parse_format_reports_the_unmeasured_dtype_in_lowercase():
    refuses("W4A4-INT8X", UNMEASURED.format(raw="W4A4-INT8X", dtype="int8x"))


def test_parse_format_refuses_a_weight_width_the_format_does_not_implement():
    refuses(
        "W32A64", BAD_WEIGHT.format(raw="W32A64", bits=32, dtype="int", widths="4/8/16")
    )


def test_parse_format_refuses_an_activation_width_the_format_does_not_implement():
    refuses("W8A32", BAD_ACT.format(raw="W8A32", bits=32, dtype="int", widths="4/8/16"))


def test_parse_format_checks_the_weight_width_before_the_activation_width():
    # Both halves are wrong here; only the weight half may be reported, because
    # a reader fixing one thing at a time must not be told about the second.
    message = refuses(
        "W32A64",
        BAD_WEIGHT.format(raw="W32A64", bits=32, dtype="int", widths="4/8/16"),
    ).message
    assert "activations" not in message


def test_parse_format_lists_only_the_widths_that_int_implements():
    message = refuses(
        "W32A16",
        BAD_WEIGHT.format(raw="W32A16", bits=32, dtype="int", widths="4/8/16"),
    ).message
    assert "32" not in message.split("widths are")[1]


def test_parse_format_refuses_a_zero_bit_width():
    refuses("W0A0", BAD_WEIGHT.format(raw="W0A0", bits=0, dtype="int", widths="4/8/16"))


def test_parse_format_keeps_the_identifier_as_typed_in_every_refusal():
    for raw in ("W4A4-fp", "W4A4-FP", "w4a4-fp"):
        with pytest.raises(AnalysisError) as excinfo:
            parse_format(raw)
        assert repr(raw) in excinfo.value.message


# --- parse_formats: the run level request -----------------------------------


def test_parse_formats_of_none_falls_back_to_the_documented_default():
    assert parse_formats(None) == (parse_format("W4A4"),)


def test_parse_formats_of_nothing_falls_back_to_the_documented_default():
    assert parse_formats() == (parse_format("W4A4"),)


def test_parse_formats_of_an_empty_string_falls_back_to_the_default():
    assert parse_formats("") == (parse_format("W4A4"),)


def test_parse_formats_of_an_empty_list_falls_back_to_the_default():
    assert parse_formats([]) == (parse_format("W4A4"),)


def test_parse_formats_of_an_empty_tuple_falls_back_to_the_default():
    assert parse_formats(()) == (parse_format("W4A4"),)


def test_parse_formats_of_only_separators_falls_back_to_the_default():
    assert parse_formats(" , ") == (parse_format("W4A4"),)


def test_parse_formats_returns_a_tuple_not_a_list():
    assert type(parse_formats("W4A4")) is tuple


def test_parse_formats_splits_a_single_comma_separated_argument():
    assert parse_formats("W4A4,W8A8") == (parse_format("W4A4"), parse_format("W8A8"))


def test_parse_formats_strips_whitespace_around_each_part_of_a_string():
    assert parse_formats("  W8A8 ,  W4A4  ") == (
        parse_format("W8A8"),
        parse_format("W4A4"),
    )


def test_parse_formats_keeps_the_order_the_caller_asked_for():
    assert [s.identifier for s in parse_formats("W8A8,W4A4,W16A16")] == [
        "W8A8",
        "W4A4",
        "W16A16",
    ]


def test_parse_formats_deduplicates_by_canonical_identifier_not_by_spelling():
    assert parse_formats("w8a8,W8A8") == (parse_format("W8A8"),)


def test_parse_formats_deduplicates_an_explicit_int_suffix_against_a_bare_one():
    assert parse_formats("W8A8,W8A8-int") == (parse_format("W8A8"),)


def test_parse_formats_refuses_an_unmeasured_dtype_anywhere_in_the_list():
    with pytest.raises(AnalysisError, match="does not measure"):
        parse_formats("W4A4,W4A4-mxfp")


def test_parse_formats_takes_an_iterable_element_by_element():
    assert parse_formats(["w8a8", "W8A8"]) == (parse_format("W8A8"),)


def test_parse_formats_does_not_split_commas_inside_a_list_element():
    with pytest.raises(AnalysisError) as excinfo:
        parse_formats(["W4A4,W8A8"])
    assert excinfo.value.message == NOT_SHAPED.format(raw="W4A4,W8A8")


def test_parse_formats_does_not_strip_whitespace_in_a_list_element():
    with pytest.raises(AnalysisError) as excinfo:
        parse_formats(["  "])
    assert excinfo.value.message == NOT_SHAPED.format(raw="  ")


def test_parse_formats_propagates_the_first_refusal_it_meets():
    with pytest.raises(AnalysisError) as excinfo:
        parse_formats("W4A4,W4A4-fp,W8A8")
    assert excinfo.value.message == BLOCK_FP.format(raw="W4A4-fp")


def test_parse_formats_of_a_generator_consumes_it_once():
    assert parse_formats(iter(["W4A4", "w8a8"])) == (
        parse_format("W4A4"),
        parse_format("W8A8"),
    )


# --- switch discovery: what counts as a quantizer ----------------------------


def test_a_module_exposing_is_observe_is_a_quantizer_whatever_its_class():
    class NotNamedQuantizer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.is_observe = False

    assert is_quantizer(NotNamedQuantizer()) is True


def test_a_plain_linear_is_not_a_quantizer():
    assert is_quantizer(nn.Linear(2, 2)) is False


def test_a_module_that_only_carries_a_quant_obj_is_not_a_quantizer():
    class Holder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_obj = StubQuantizer()

    assert is_quantizer(Holder()) is False


def test_is_quantizer_reads_the_flag_not_its_value():
    switch = StubQuantizer()
    switch.is_observe = True
    assert is_quantizer(switch) is True


def test_is_nested_compares_path_segments_and_not_raw_prefixes():
    assert variant_module._is_nested("layers.0.qkv", "layers.0") is True
    assert variant_module._is_nested("layers.0", "layers.0") is True
    assert variant_module._is_nested("layers.01", "layers.0") is False
    assert variant_module._is_nested("layers.0abc", "layers.0") is False


def test_an_empty_ancestor_contains_every_path_including_the_root():
    assert variant_module._is_nested("", "") is True
    assert variant_module._is_nested("qa.linear", "") is True


# --- switch flipping: is_observe is written inverted -------------------------


def test_set_quantizer_enabled_writes_the_inverted_flag():
    switch = StubQuantizer()
    switch.is_observe = False
    assert set_quantizer_enabled(switch, True) == 1
    assert switch.is_observe is False
    assert set_quantizer_enabled(switch, False) == 1
    assert switch.is_observe is True


def test_set_quantizer_enabled_of_a_non_quantizer_flips_nothing_and_counts_zero():
    plain = nn.Linear(2, 2)
    assert set_quantizer_enabled(plain, True) == 0
    assert hasattr(plain, "is_observe") is False


def test_set_quantizer_enabled_flips_every_layer_of_a_nested_chain():
    inner = StubQuantizer()
    outer = StubQuantizer(inner=inner)
    assert set_quantizer_enabled(outer, True) == 2
    assert outer.is_observe is False
    assert inner.is_observe is False


def test_quantizer_chain_walks_the_inner_attribute():
    inner = StubQuantizer()
    outer = StubQuantizer(inner=inner)
    assert list(quantizer_chain(outer)) == [outer, inner]


def test_quantizer_chain_of_a_single_switch_is_one_layer():
    switch = StubQuantizer()
    assert list(quantizer_chain(switch)) == [switch]


def test_quantizer_chain_of_a_non_quantizer_is_empty():
    assert list(quantizer_chain(nn.Linear(2, 2))) == []


def test_quantizer_chain_stops_on_a_self_reference_instead_of_looping():
    switch = StubQuantizer()
    switch.quant_obj = switch
    assert list(quantizer_chain(switch)) == [switch]


def test_quantizer_chain_stops_on_a_two_module_cycle():
    first = StubQuantizer()
    second = StubQuantizer()
    first.quant_obj = second
    second.quant_obj = first
    assert list(quantizer_chain(first)) == [first, second]


def test_is_quantizer_enabled_reads_the_inverted_flag():
    switch = StubQuantizer()
    switch.is_observe = True
    assert is_quantizer_enabled(switch) is False
    switch.is_observe = False
    assert is_quantizer_enabled(switch) is True


def test_is_quantizer_enabled_of_a_non_quantizer_is_false_not_an_error():
    assert is_quantizer_enabled(nn.Linear(2, 2)) is False


def test_is_quantizer_enabled_of_a_half_flipped_chain_is_false():
    inner = StubQuantizer()
    outer = StubQuantizer(inner=inner)
    outer.is_observe = False
    inner.is_observe = True
    assert is_quantizer_enabled(outer) is False


def test_set_then_read_round_trips_a_nested_chain():
    inner = StubQuantizer()
    outer = StubQuantizer(inner=inner)
    set_quantizer_enabled(outer, True)
    assert is_quantizer_enabled(outer) is True
    set_quantizer_enabled(outer, False)
    assert is_quantizer_enabled(outer) is False


# --- quantizers(): only chain roots are reported -----------------------------


def test_quantizers_yields_the_path_and_the_module_of_each_root():
    net = Net()
    assert [(path, module) for path, module in quantizers(net)] == [
        ("qa", net.qa),
        ("qb", net.qb),
    ]


def test_quantizers_swallows_an_inner_switch_reachable_by_quant_obj():
    inner = StubQuantizer()
    outer = StubQuantizer(inner=inner)

    class TwoRoots(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = outer
            self.b = inner

    assert [path for path, _ in quantizers(TwoRoots())] == ["a"]


def test_quantizers_of_a_model_without_any_switch_is_empty():
    class Bare(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 2)

    assert list(quantizers(Bare())) == []


def test_quantizers_follows_named_module_order_depth_first():
    class Deep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.zeta = nn.Module()
            self.zeta.alpha = StubQuantizer()
            self.beta = StubQuantizer()

    assert [path for path, _ in quantizers(Deep())] == ["zeta.alpha", "beta"]


# --- build_inventory: who owns which switch ----------------------------------


def test_an_inventory_over_a_model_without_units_leaves_every_switch_unassigned():
    inventory = build_inventory(Net())
    assert inventory.unassigned == ("qa", "qb")
    assert inventory.by_unit == {}
    assert inventory.shared == ()


def test_a_switch_is_owned_by_the_unit_whose_member_contains_it():
    net = Net()
    unit = make_unit("qkv", "qkv.0", [net.qa])
    inventory = build_inventory(net, (unit,))
    assert inventory.by_unit == {"qkv.0": ("qa",)}
    assert inventory.unassigned == ("qb",)
    assert inventory.shared == ()


def test_a_switch_owned_by_a_unit_that_points_at_the_model_root_is_owned_by_that_unit():
    net = Net()
    unit = make_unit("qkv", "qkv.0", [net])
    inventory = build_inventory(net, (unit,))
    assert inventory.by_unit == {"qkv.0": ("qa", "qb")}
    assert inventory.unassigned == ()


def test_a_unit_member_deeper_than_the_switch_owns_nothing():
    net = Net()
    unit = make_unit("qkv", "qkv.0", [net.qa.linear])
    inventory = build_inventory(net, (unit,))
    assert inventory.by_unit == {}
    assert inventory.unassigned == ("qa", "qb")


def test_a_switch_owned_by_two_units_is_shared_and_not_counted_for_either():
    net = Net()
    first = make_unit("qkv", "qkv.0", [net.qa])
    second = make_unit("o", "o.0", [net.qa])
    inventory = build_inventory(net, (first, second))
    assert inventory.shared == ("qa",)
    assert inventory.by_unit == {}
    assert inventory.unassigned == ("qb",)


def test_a_shared_switch_still_records_both_owning_units_on_the_switch_itself():
    net = Net()
    first = make_unit("qkv", "qkv.0", [net])
    second = make_unit("o", "o.0", [net.qa])
    inventory = build_inventory(net, (first, second))
    qa = next(switch for switch in inventory.switches if switch.path == "qa")
    assert qa.units == ("qkv.0", "o.0")
    assert inventory.shared == ("qa",)
    assert inventory.by_unit == {"qkv.0": ("qb",)}


def test_a_unit_member_that_is_not_in_the_model_is_skipped_not_an_error():
    net = Net()
    stray = make_unit("qkv", "qkv.0", [StubQuantizer()])
    inventory = build_inventory(net, (stray,))
    assert inventory.by_unit == {}
    assert inventory.unassigned == ("qa", "qb")


def test_a_switch_records_the_attribute_name_that_holds_it():
    class Nested(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = nn.Module()
            self.block.qa = StubQuantizer()

    switch = build_inventory(Nested()).switches[0]
    assert switch.path == "block.qa"
    assert switch.attr == "qa"


def test_a_switch_at_the_root_of_the_model_has_an_empty_attribute_name():
    class Rooted(StubQuantizer):
        pass

    switch = build_inventory(Rooted()).switches[0]
    assert switch.path == ""
    assert switch.attr == ""


def test_switches_keep_the_module_they_point_at():
    net = Net()
    switches = build_inventory(net).switches
    assert [switch.module for switch in switches] == [net.qa, net.qb]


def test_a_switch_lists_every_unit_that_contains_it():
    net = Net()
    outer = make_unit("qkv", "qkv.0", [net])
    inner = make_unit("o", "o.0", [net.qa])
    switches = build_inventory(net, (outer, inner)).switches
    assert switches[0].units == ("qkv.0", "o.0")
    assert switches[1].units == ("qkv.0",)


def test_an_inventory_over_a_model_without_any_switch_refuses_to_guess():
    with pytest.raises(ModelNotRegistered) as excinfo:
        build_inventory(nn.Linear(2, 2))
    assert excinfo.value.message == (
        "the model holds no quantizer switch: no module exposes 'is_observe'."
        "  Quantize the model before analysing it."
    )


def test_the_refusal_names_the_model_when_one_was_declared():
    with pytest.raises(ModelNotRegistered) as excinfo:
        build_inventory(nn.Linear(2, 2), model_name="qwen")
    assert excinfo.value.message.startswith("model 'qwen' holds no quantizer switch:")


def test_the_refusal_of_a_switchless_model_arrives_after_the_units_are_read():
    unit = make_unit("qkv", "qkv.0", [nn.Linear(2, 2)])
    with pytest.raises(ModelNotRegistered):
        build_inventory(nn.Linear(3, 3), (unit,), model_name="qwen")


# --- the eval weight cache: clear and re-enable -----------------------------


class CacheNet(nn.Module):
    """A switch root next to a module that caches its eval weight."""

    def __init__(self) -> None:
        super().__init__()
        self.qa = StubQuantizer()
        self.cache = StubCacheLinear()


class FlagOnlyLinear(nn.Module):
    """Only ``eval_mode``: the single attribute ``enable_weight_caches`` reads."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.eval_mode = False


class TwoCacheNet(nn.Module):
    """Two cache modules and one quantizer, so counts are distinguishable."""

    def __init__(self) -> None:
        super().__init__()
        self.qa = StubQuantizer()
        self.c0 = StubCacheLinear()
        self.c1 = StubCacheLinear()


class FlagNet(nn.Module):
    """Only ``eval_mode`` holders: the asymmetry of ``enable_weight_caches``."""

    def __init__(self) -> None:
        super().__init__()
        self.qa = StubQuantizer()
        self.f0 = FlagOnlyLinear()
        self.f1 = FlagOnlyLinear()


def test_invalidate_drops_the_derived_weight_and_the_key_it_was_built_under():
    net = CacheNet()
    assert invalidate_weight_caches(net) == 1
    assert net.cache.cached_eval_weight is None
    assert net.cache._cached_transform_key is None


def test_invalidate_leaves_eval_mode_alone_because_it_is_not_a_cache():
    net = CacheNet()
    before = net.cache.eval_mode
    invalidate_weight_caches(net)
    assert net.cache.eval_mode is before


def test_invalidate_counts_every_cache_module_it_reaches():
    assert invalidate_weight_caches(TwoCacheNet()) == 2


def test_invalidate_on_a_model_without_caches_reports_zero():
    assert invalidate_weight_caches(Net()) == 0


def test_invalidate_reports_the_number_of_cache_modules_not_of_cached_tensors():
    """Clearing to None keeps the fingerprint, so the count is a module census."""

    net = CacheNet()
    assert invalidate_weight_caches(net) == 1
    assert net.cache.cached_eval_weight is None
    assert net.cache._cached_transform_key is None

    net.cache.cached_eval_weight = torch.arange(3.0)
    net.cache._cached_transform_key = "k1"
    assert invalidate_weight_caches(net) == 1
    assert net.cache.cached_eval_weight is None

    assert invalidate_weight_caches(net) == 1
    assert net.cache.cached_eval_weight is None
    assert net.cache._cached_transform_key is None


@pytest.mark.parametrize(
    "missing", ["eval_mode", "cached_eval_weight", "_cached_transform_key"]
)
def test_a_module_missing_any_one_cache_attribute_is_not_a_cache(missing):
    """All three attributes are the fingerprint; two of three must not match."""

    class Partial(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 2)
            self.eval_mode = True
            self.cached_eval_weight = torch.arange(3.0)
            self._cached_transform_key = "k0"
            delattr(self, missing)

    class PartialNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qa = StubQuantizer()
            self.partial = Partial()

    net = PartialNet()
    assert invalidate_weight_caches(net) == 0
    for attr in ("eval_mode", "cached_eval_weight", "_cached_transform_key"):
        if attr == missing:
            assert not hasattr(net.partial, attr)
        else:
            assert getattr(net.partial, attr) is not None


def test_enable_drops_the_cache_on_the_way_to_turning_it_on():
    """A weight cached under the previous variant must not survive the flip."""
    net = CacheNet()
    assert enable_weight_caches(net, True) == 1
    assert net.cache.cached_eval_weight is None
    assert net.cache._cached_transform_key is None
    assert net.cache.eval_mode is True


def test_enable_drops_the_cache_on_the_way_to_turning_it_off():
    """Turning caches off while one still holds a tensor leaves a stale weight."""
    net = CacheNet()
    net.cache.cached_eval_weight = torch.arange(3.0)
    assert enable_weight_caches(net, False) == 1
    assert net.cache.cached_eval_weight is None
    assert net.cache.eval_mode is False


def test_enable_defaults_to_turning_caches_on():
    net = CacheNet()
    assert enable_weight_caches(net) == 1
    assert net.cache.eval_mode is True


def test_enable_counts_every_flag_holder_it_reaches():
    assert enable_weight_caches(TwoCacheNet(), True) == 2
    assert enable_weight_caches(FlagNet(), True) == 2


def test_enable_on_a_model_without_flags_reports_zero():
    assert enable_weight_caches(Net(), True) == 0


def test_a_flag_only_module_is_counted_by_enable_but_not_invalidated():
    """The two functions read different fingerprints; this pins the asymmetry."""
    net = FlagNet()
    assert invalidate_weight_caches(net) == 0
    assert enable_weight_caches(net, True) == 2
    assert net.f0.eval_mode is True
    assert not hasattr(net.f0, "cached_eval_weight")
    assert not hasattr(net.f0, "_cached_transform_key")


def test_enable_is_the_only_way_a_flag_holder_gets_written():
    net = FlagNet()
    invalidate_weight_caches(net)
    assert net.f0.eval_mode is False
    assert net.f1.eval_mode is False


# --- the eval weight cache flags: snapshot and restore ----------------------


class RecordingFlag(nn.Module):
    """A flag holder that appends its name to a shared log on every write."""

    def __init__(self, log: list[str], name: str) -> None:
        super().__init__()
        self._name = name
        self._log = log
        self.eval_mode = False
        log.clear()

    def __setattr__(self, key: str, value: object) -> None:
        if key == "eval_mode":
            log = getattr(self, "_log", None)
            if log is not None:
                log.append(self._name)
        super().__setattr__(key, value)


class RecordingNet(nn.Module):
    """Three flag holders over one log, so a write order is observable."""

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.r0 = RecordingFlag(log, "r0")
        self.r1 = RecordingFlag(log, "r1")
        self.r2 = RecordingFlag(log, "r2")


def test_a_snapshot_reads_one_flag_per_holder_in_module_order():
    net = TwoCacheNet()
    net.c0.eval_mode = False
    net.c1.eval_mode = True
    saved = weight_cache_flags(net)
    assert [module for module, _ in saved] == [net.c0, net.c1]
    assert [flag for _, flag in saved] == [False, True]


def test_a_snapshot_holds_the_modules_themselves_and_not_their_paths():
    """A path would have to be resolved again, and by then it may be gone."""
    net = TwoCacheNet()
    saved = weight_cache_flags(net)
    assert saved[0][0] is net.c0
    assert saved[1][0] is net.c1


def test_a_snapshot_writes_nothing():
    net = TwoCacheNet()
    net.c0.eval_mode = True
    weight_cache_flags(net)
    assert net.c0.eval_mode is True
    assert torch.equal(net.c0.cached_eval_weight, torch.arange(4.0))
    assert net.c0._cached_transform_key == "k0"


def test_a_model_without_flag_holders_snapshots_to_an_empty_list():
    assert weight_cache_flags(Net()) == []


def test_a_flag_only_module_is_snapshotted_the_way_enable_counts_it():
    """Same fingerprint as ``enable_weight_caches``, not as ``invalidate``."""
    net = FlagNet()
    net.f1.eval_mode = True
    saved = weight_cache_flags(net)
    assert len(saved) == enable_weight_caches(net, False)
    assert [flag for _, flag in saved] == [False, True]
    assert invalidate_weight_caches(net) == 0


def test_restore_puts_back_a_mixture_of_flags_and_returns_how_many():
    net = TwoCacheNet()
    net.c0.eval_mode = False
    net.c1.eval_mode = True
    saved = weight_cache_flags(net)
    enable_weight_caches(net, True)
    assert net.c0.eval_mode is True
    assert restore_weight_cache_flags(saved) == 2
    assert net.c0.eval_mode is False
    assert net.c1.eval_mode is True


def test_restore_of_an_empty_snapshot_touches_nothing():
    assert restore_weight_cache_flags([]) == 0


def test_restore_writes_in_the_reverse_of_the_snapshot_order():
    log: list[str] = []
    net = RecordingNet(log)
    saved = weight_cache_flags(net)
    log.clear()
    restore_weight_cache_flags(saved)
    assert log == ["r2", "r1", "r0"]


def test_restore_leaves_the_cached_weight_alone():
    """``enable_weight_caches`` drops the cache; restoring a flag must not."""
    net = TwoCacheNet()
    saved = weight_cache_flags(net)
    enable_weight_caches(net, False)
    net.c0.cached_eval_weight = torch.arange(4.0)
    net.c0._cached_transform_key = "k1"
    restore_weight_cache_flags(saved)
    assert torch.equal(net.c0.cached_eval_weight, torch.arange(4.0))
    assert net.c0._cached_transform_key == "k1"


def test_restore_writes_the_snapshotted_modules_and_not_the_ones_added_later():
    net = TwoCacheNet()
    saved = weight_cache_flags(net)
    net.c2 = StubCacheLinear()
    net.c2.eval_mode = False
    enable_weight_caches(net, True)
    assert net.c2.eval_mode is True
    assert restore_weight_cache_flags(saved) == 2
    assert net.c2.eval_mode is True


def test_restore_puts_back_the_object_it_read_instead_of_coercing_it():
    net = TwoCacheNet()
    sentinel = object()
    net.c0.eval_mode = sentinel  # type: ignore[assignment]
    saved = weight_cache_flags(net)
    enable_weight_caches(net, False)
    assert net.c0.eval_mode is False
    restore_weight_cache_flags(saved)
    assert net.c0.eval_mode is sentinel


# --- Variant and its five factories ----------------------------------------


def test_a_variant_is_frozen_and_therefore_hashable():
    variant = Variant(name=VARIANT_FULL, fmt=FMT)
    with pytest.raises(dataclasses.FrozenInstanceError):
        variant.name = VARIANT_FLOAT
    assert len({variant, Variant(name=VARIANT_FULL, fmt=FMT)}) == 1


def test_unit_defaults_to_none():
    assert Variant(name=VARIANT_FULL, fmt=FMT).unit is None


@pytest.mark.parametrize("name", list(VARIANTS))
def test_only_the_two_per_unit_variants_report_is_per_unit(name):
    """Both spellings of the two per-unit names are pinned, not just the constants."""

    literal = name in ("unit_quantized", "unit_exempt")
    variant = Variant(name=name, fmt=FMT, unit="qkv.0" if literal else None)
    assert variant.is_per_unit is (name in (VARIANT_SOLO, VARIANT_EXEMPT))
    assert variant.is_per_unit is literal


def test_is_per_unit_reads_the_name_and_not_the_unit_field():
    """A model-wide variant carrying a stray unit is still not per-unit."""
    assert Variant(name=VARIANT_FULL, fmt=FMT, unit="qkv.0").is_per_unit is False


def test_a_per_unit_label_has_three_parts():
    variant = Variant(name=VARIANT_SOLO, fmt=FMT, unit="qkv.0")
    assert variant.label == "unit_quantized:W4A4:qkv.0"
    assert variant.label.split(":") == [VARIANT_SOLO, "W4A4", "qkv.0"]


def test_a_model_wide_label_has_two_parts():
    assert Variant(name=VARIANT_FLOAT, fmt=FMT).label == "float_baseline:W4A4"
    assert Variant(name=VARIANT_MIXED, fmt=FMT).label == "mixed_path:W4A4"


def test_the_label_carries_the_format_identifier_not_the_spec_object():
    variant = Variant(name=VARIANT_FULL, fmt=parse_format("W8A8"))
    assert variant.label == "full_quantized:W8A8"


def test_the_label_separates_two_units_at_the_same_variant_and_format():
    """Uniqueness across a plan is why the unit is part of the label."""
    first = solo_variant(FMT, "qkv.0")
    second = solo_variant(FMT, "o.0")
    assert first.fmt == second.fmt
    assert first.name == second.name
    assert first.label != second.label


def test_float_variant_is_the_baseline_with_no_unit():
    variant = float_variant(FMT)
    assert (variant.name, variant.unit, variant.fmt) == (VARIANT_FLOAT, None, FMT)


def test_solo_variant_keeps_the_unit_it_is_given():
    variant = solo_variant(FMT, "mlp.1")
    assert (variant.name, variant.unit) == (VARIANT_SOLO, "mlp.1")


def test_full_variant_names_no_unit():
    variant = full_variant(FMT)
    assert (variant.name, variant.unit) == (VARIANT_FULL, None)


def test_exempt_variant_keeps_the_unit_it_is_given():
    variant = exempt_variant(FMT, "other")
    assert (variant.name, variant.unit) == (VARIANT_EXEMPT, "other")


def test_mixed_variant_names_no_unit():
    variant = mixed_variant(FMT)
    assert (variant.name, variant.unit) == (VARIANT_MIXED, None)


def test_every_factory_keeps_the_format_it_was_given():
    variants = [
        float_variant(FMT),
        solo_variant(FMT, "qkv.0"),
        full_variant(FMT),
        exempt_variant(FMT, "qkv.0"),
        mixed_variant(FMT),
    ]
    assert [variant.name for variant in variants] == list(VARIANTS)
    assert all(variant.fmt is FMT for variant in variants)


def test_mixed_and_full_differ_only_by_name():
    """The switch table is identical on purpose; probe.py carries the difference."""
    full = full_variant(FMT)
    mixed = mixed_variant(FMT)
    assert (full.fmt, full.unit) == (mixed.fmt, mixed.unit)
    assert full.label != mixed.label


def test_plan_variants_returns_a_tuple():
    assert type(plan_variants(FMT)) is tuple


def test_a_plan_without_units_has_three_variants():
    plan = plan_variants(FMT)
    assert len(plan) == 3
    assert [variant.name for variant in plan] == [
        VARIANT_FLOAT,
        VARIANT_FULL,
        VARIANT_MIXED,
    ]
    assert all(variant.unit is None for variant in plan)


def test_a_plan_with_two_units_has_seven_variants_in_measurement_order():
    plan = plan_variants(FMT, ("qkv.0", "o.0"))
    assert len(plan) == 7
    assert [variant.name for variant in plan] == [
        VARIANT_FLOAT,
        VARIANT_SOLO,
        VARIANT_SOLO,
        VARIANT_FULL,
        VARIANT_EXEMPT,
        VARIANT_EXEMPT,
        VARIANT_MIXED,
    ]
    assert [variant.unit for variant in plan] == [
        None,
        "qkv.0",
        "o.0",
        None,
        "qkv.0",
        "o.0",
        None,
    ]


def test_the_label_order_of_a_plan_is_the_measurement_order():
    plan = plan_variants(FMT, ("qkv.0", "o.0"))
    assert [variant.label for variant in plan] == [
        "float_baseline:W4A4",
        "unit_quantized:W4A4:qkv.0",
        "unit_quantized:W4A4:o.0",
        "full_quantized:W4A4",
        "unit_exempt:W4A4:qkv.0",
        "unit_exempt:W4A4:o.0",
        "mixed_path:W4A4",
    ]


def test_the_labels_of_a_plan_are_unique():
    """A label is a report row, a cache key and a log line at once."""
    plan = plan_variants(FMT, ("qkv.0", "o.0", "mlp.1", "other"))
    labels = [variant.label for variant in plan]
    assert len(labels) == len(set(labels)) == 11


def test_the_plan_does_not_sort_or_deduplicate_the_unit_names():
    plan = plan_variants(FMT, ("o.0", "qkv.0", "o.0"))
    assert [variant.unit for variant in plan if variant.is_per_unit] == [
        "o.0",
        "qkv.0",
        "o.0",
        "o.0",
        "qkv.0",
        "o.0",
    ]
    assert len(plan) == 9


def test_the_plan_grows_by_two_variants_per_extra_unit():
    """Each unit adds one solo and one exempt variant; the other three are fixed."""

    assert len(plan_variants(FMT)) == 3
    assert len(plan_variants(FMT, ("a",))) == 5
    assert len(plan_variants(FMT, ("a", "b", "c"))) == 9


def test_every_plan_variant_carries_the_format_of_the_plan():
    fmt = parse_format("W4A8")
    plan = plan_variants(fmt, ("qkv.0",))
    assert all(variant.fmt is fmt for variant in plan)
    assert {variant.label for variant in plan if not variant.is_per_unit} == {
        "float_baseline:W4A8",
        "full_quantized:W4A8",
        "mixed_path:W4A8",
    }


def test_the_baseline_is_first_because_every_sensitivity_is_a_difference_from_it():
    plan = plan_variants(FMT, ("qkv.0", "o.0"))
    assert plan[0].name == VARIANT_FLOAT
    assert plan[0].label == "float_baseline:W4A4"


def test_the_mixed_path_is_last():
    assert plan_variants(FMT, ("qkv.0",))[-1].name == VARIANT_MIXED


def test_a_plan_accepts_a_list_as_well_as_a_tuple():
    assert len(plan_variants(FMT, ["qkv.0", "o.0"])) == 7
    assert len(plan_variants(FMT, ("qkv.0", "o.0"))) == 7


def test_a_one_shot_iterator_loses_the_exempt_pass():
    """plan_variants walks unit_names twice, so callers must pass a sequence.

    The unit_quantized pass consumes the iterator and the unit_exempt pass
    then comes out empty.  Pinned here rather than fixed because a plan is
    always built from ``inventory.by_unit`` keys, which are tuples.
    """
    assert len(plan_variants(FMT, iter(["qkv.0", "o.0"]))) == 5


# --- VariantBuilder: the switch table of one measurement point ---------------


class ReverseNet(nn.Module):
    """Two switches declared out of alphabetical order.

    ``roots`` promises ``named_modules`` order, which is declaration order; a
    net whose paths happen to sort the same way would not be able to tell the
    two apart.
    """

    def __init__(self) -> None:
        super().__init__()
        self.qb = StubQuantizer()
        self.qa = StubQuantizer()


class SharedNet(nn.Module):
    """One switch two units claim, one switch only one unit claims.

    ``qkv.0`` is the whole model, so it owns both switches; ``o.0`` is ``qa``
    alone, so ``qa`` ends up shared and ``qb`` ends up owned by ``qkv.0``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.qa = StubQuantizer()
        self.qb = StubQuantizer()

    def units(self) -> list[AnalysisUnit]:
        return [
            make_unit("qkv", "qkv.0", [self]),
            make_unit("o", "o.0", [self.qa]),
        ]


def enabled_paths(net: nn.Module) -> set[str]:
    """Return the paths whose switch currently quantizes."""
    return {name for name, module in quantizers(net) if is_quantizer_enabled(module)}


def two_unit_builder(net: Net | None = None) -> VariantBuilder:
    """Return a builder whose two units own one switch each."""
    net = Net() if net is None else net
    return builder_of(
        net,
        [make_unit("qkv", "qkv.0", [net.qa]), make_unit("o", "o.0", [net.qb])],
    )


def test_a_builder_holds_the_units_it_was_given_as_a_tuple():
    net = Net()
    unit = make_unit("qkv", "qkv.0", [net.qa])
    builder = builder_of(net, [unit])
    assert isinstance(builder.units, tuple)
    assert builder.units == (unit,)
    assert builder.model is net


def test_a_builder_builds_its_own_inventory_when_none_is_injected():
    builder = two_unit_builder()
    assert isinstance(builder.inventory, QuantizerInventory)
    assert builder.inventory.by_unit == {"qkv.0": ("qa",), "o.0": ("qb",)}
    assert builder.inventory.unassigned == ()
    assert builder.inventory.shared == ()


def test_an_injected_inventory_is_used_verbatim():
    """The inventory is a constructor argument so a caller can narrow it."""

    net = Net()
    injected = QuantizerInventory(
        switches=(QuantizerSwitch(path="qa", attr="qa", module=net.qa, units=()),),
        by_unit={},
        unassigned=("qa",),
    )
    builder = builder_of(net, inventory=injected)
    assert builder.inventory is injected
    assert builder.roots == ("qa",)


def test_the_roots_follow_declaration_order_and_not_the_alphabet():
    assert builder_of(ReverseNet()).roots == ("qb", "qa")


def test_the_roots_are_exactly_the_paths_of_the_inventory_switches():
    builder = two_unit_builder()
    assert builder.roots == tuple(switch.path for switch in builder.inventory.switches)
    assert builder.roots == ("qa", "qb")


def test_a_builder_over_an_unquantized_model_refuses_at_construction():
    with pytest.raises(ModelNotRegistered) as excinfo:
        builder_of(nn.Sequential(nn.Linear(2, 2)))
    assert excinfo.value.message == (
        "the model holds no quantizer switch: no module exposes 'is_observe'."
        "  Quantize the model before analysing it."
    )


def test_the_model_name_reaches_that_same_refusal():
    with pytest.raises(ModelNotRegistered) as excinfo:
        builder_of(nn.Sequential(nn.Linear(2, 2)), model_name="qwen")
    assert excinfo.value.message.startswith("model 'qwen' holds no quantizer switch")
    assert excinfo.value.code == "model_not_registered"


def test_the_float_baseline_disables_every_switch():
    builder = two_unit_builder()
    assert builder.expected_state(float_variant(FMT)) == {"qa": False, "qb": False}


def test_full_quantization_enables_every_switch():
    builder = two_unit_builder()
    assert builder.expected_state(full_variant(FMT)) == {"qa": True, "qb": True}


def test_the_mixed_path_expects_the_same_switch_table_as_full_quantization():
    """The two differ in the activations probe.py feeds, not in the switches."""

    builder = two_unit_builder()
    assert builder.expected_state(mixed_variant(FMT)) == builder.expected_state(
        full_variant(FMT)
    )


def test_a_solo_variant_enables_only_the_switches_of_its_own_unit():
    builder = two_unit_builder()
    assert builder.expected_state(solo_variant(FMT, "qkv.0")) == {
        "qa": True,
        "qb": False,
    }
    assert builder.expected_state(solo_variant(FMT, "o.0")) == {
        "qa": False,
        "qb": True,
    }


def test_an_exempt_variant_is_the_complement_of_the_solo_one():
    builder = two_unit_builder()
    for name in ("qkv.0", "o.0"):
        solo = builder.expected_state(solo_variant(FMT, name))
        exempt = builder.expected_state(exempt_variant(FMT, name))
        assert exempt == {path: not enabled for path, enabled in solo.items()}


def test_a_unit_that_owns_two_switches_enables_both():
    net = Net()
    builder = builder_of(net, [make_unit("qkv", "qkv.0", [net])])
    assert builder.inventory.by_unit == {"qkv.0": ("qa", "qb")}
    assert builder.expected_state(solo_variant(FMT, "qkv.0")) == {
        "qa": True,
        "qb": True,
    }


def test_a_shared_switch_stays_enabled_under_an_exempt_variant():
    """Lifting a shared switch would lift the other unit with it."""

    net = SharedNet()
    builder = builder_of(net, net.units())
    assert builder.inventory.shared == ("qa",)
    assert builder.inventory.by_unit == {"qkv.0": ("qb",)}
    assert builder.expected_state(exempt_variant(FMT, "qkv.0")) == {
        "qa": True,
        "qb": False,
    }


def test_a_shared_switch_is_never_selected_by_a_solo_variant():
    net = SharedNet()
    builder = builder_of(net, net.units())
    assert builder.expected_state(solo_variant(FMT, "qkv.0")) == {
        "qa": False,
        "qb": True,
    }


def test_an_unassigned_switch_stays_enabled_under_an_exempt_variant():
    """Exempting means "full minus this unit", so a stray switch follows full."""

    net = Net()
    builder = builder_of(net, [make_unit("qkv", "qkv.0", [net.qa])])
    assert builder.inventory.unassigned == ("qb",)
    assert builder.expected_state(exempt_variant(FMT, "qkv.0")) == {
        "qa": False,
        "qb": True,
    }


def test_an_unassigned_switch_is_not_selected_by_a_solo_variant():
    net = Net()
    builder = builder_of(net, [make_unit("qkv", "qkv.0", [net.qa])])
    assert builder.expected_state(solo_variant(FMT, "qkv.0")) == {
        "qa": True,
        "qb": False,
    }


def test_expected_state_writes_nothing():
    net = Net()
    builder = two_unit_builder(net)
    before = {name: module.is_observe for name, module in quantizers(net)}
    for variant in plan_variants(FMT, builder.inventory.by_unit):
        builder.expected_state(variant)
    assert {name: module.is_observe for name, module in quantizers(net)} == before
    assert enabled_paths(net) == {"qa", "qb"}


def test_expected_state_returns_a_fresh_table_every_call():
    builder = two_unit_builder()
    table = builder.expected_state(full_variant(FMT))
    table["qa"] = False
    assert builder.expected_state(full_variant(FMT)) == {"qa": True, "qb": True}


def test_the_table_covers_every_root_and_nothing_else():
    builder = two_unit_builder()
    for variant in plan_variants(FMT, builder.inventory.by_unit):
        assert set(builder.expected_state(variant)) == set(builder.roots)
