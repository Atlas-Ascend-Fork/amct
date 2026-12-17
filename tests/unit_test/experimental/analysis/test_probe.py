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

"""Mixed path and probe: quadrature, verdicts."""

import pytest
import torch
import torch.nn as nn

from amct_pytorch.experimental.analysis import probe as probe_module
from amct_pytorch.experimental.analysis.constants import (
    CALI_BSZ,
    MODE_BLOCKWISE,
    PROBE_RANK_CORR,
    PROBE_REL_ERR,
)
from amct_pytorch.experimental.analysis.errors import (
    AnalysisError,
    ApproxUnsupportedBlockwise,
)
from amct_pytorch.experimental.analysis.probe import (
    MixedPath,
    check_approx_supported,
    is_oom_error,
    release_param_grads,
    shard_inputs,
    spearman,
)
from amct_pytorch.experimental.analysis.unit_builder import AnalysisUnit
from amct_pytorch.experimental.analysis.variant import (
    quantizers,
    set_quantizer_enabled,
)

WIDTH = 4
VOCAB = 7


# --- toy stand-ins for the quantized model -----------------------------------


class ToyQuantizer(nn.Module):
    """Stand-in for the repository switch, with the ``is_observe`` polarity.

    ``is_observe = True`` passes the input through, which is the polarity
    :func:`~amct_pytorch.experimental.analysis.variant.set_quantizer_enabled` writes, so the
    toy can be driven by the production switch helpers unchanged.
    """

    def __init__(self, delta: float) -> None:
        super().__init__()
        self.is_observe = False
        self.register_buffer("delta", torch.tensor(float(delta)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add a constant offset while enabled, so ``Q(y) - y`` is known."""
        if self.is_observe:
            return x
        return x + self.delta


class ToyLinear(nn.Module):
    """Stand-in for ``QuantLinear``: ``.linear`` plus ``.weight_quantizer``.

    The three cache attributes are declared as well so that
    :func:`~amct_pytorch.experimental.analysis.variant.enable_weight_caches` recognises the
    module and the tests can assert what the mixed path leaves behind.
    """

    def __init__(self, in_features: int, out_features: int, delta: float) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.weight_quantizer = ToyQuantizer(delta)
        self.eval_mode = True
        self.cached_eval_weight = None
        self._cached_transform_key = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project, then quantize the projection output."""
        return self.weight_quantizer(self.linear(x))


class ToyModel(nn.Module):
    """Embedding, residual quantized projections, dead branch, linear head.

    Deliberate choices worth stating, because they are what makes the expected
    numbers computable by hand:

    * no nonlinearity anywhere, so the loss is a polynomial in ``t`` whose
      degree is set by ``loss_fn`` alone -- linear loss makes every quadrature
      rule exact, squared loss makes the two-node rule exact, cubed loss is
      where the two-node rule and a single midpoint node finally disagree;
    * ``dead`` is computed and thrown away, which is the smallest possible
      ``allow_unused=True`` case (an unrouted expert, a masked branch);
    * ``repeats`` calls the *same* member more than once per forward, the shape
      a shared expert or a tied head produces.
    """

    def __init__(
        self,
        deltas: tuple[float, ...] = (0.25,),
        *,
        dead: bool = False,
        repeats: int = 1,
        vocab: int = VOCAB,
        width: int = WIDTH,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList(
            [ToyLinear(width, width, value) for value in deltas]
        )
        self.head = nn.Linear(width, vocab, bias=False)
        self.dead = ToyLinear(width, width, 0.5) if dead else None
        self.repeats = repeats

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the toy pipeline and return logits, not a loss."""
        hidden = self.embed(input_ids)
        for _ in range(self.repeats):
            for layer in self.layers:
                hidden = hidden + layer(hidden)
        if self.dead is not None:
            _ = self.dead(hidden)
        return self.head(hidden)


def unit_of(model: ToyModel, name: str) -> AnalysisUnit:
    """Return the unit that covers the single member ``model.<name>``."""
    member = model.layers[0] if name == "layers.0" else getattr(model, name)
    return AnalysisUnit(kind="qkv", name=name, layer_idx=0, members=[member])


def layer_units(model: ToyModel) -> list[AnalysisUnit]:
    """Return one unit per projection layer, named after its index."""
    return [
        AnalysisUnit(kind="qkv", name=f"layer{i}", layer_idx=i, members=[layer])
        for i, layer in enumerate(model.layers)
    ]


def sum_loss(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Loss linear in every unit output: any quadrature rule is exact."""
    return model(input_ids).sum()


def square_loss(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Loss quadratic in ``t``, so ``dL/dt`` is linear and two nodes suffice."""
    return (model(input_ids) ** 2).sum()


def cube_loss(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Loss cubic in ``t``: the node set starts to matter here."""
    return (model(input_ids) ** 3).sum()


def direct_loss(
    model: ToyModel,
    input_ids: torch.Tensor,
    loss_fn,
    *,
    quantized: bool,
) -> float:
    """Evaluate ``loss_fn`` with every switch on or off, without any hook.

    This is the reference the mixed path is checked against: it shares nothing
    with :class:`MixedPath` but the model, so agreement is evidence rather than
    a tautology.
    """
    for _, quantizer in quantizers(model):
        set_quantizer_enabled(quantizer, quantized)
    try:
        with torch.no_grad():
            return float(loss_fn(model, input_ids))
    finally:
        for _, quantizer in quantizers(model):
            set_quantizer_enabled(quantizer, True)


def node_scores(
    model: ToyModel,
    units: list[AnalysisUnit],
    input_ids: torch.Tensor,
    loss_fn,
    t: float,
    weight: float,
) -> dict[str, float]:
    """One quadrature node, spelled out against the public context manager.

    Written on purpose without touching the internals of
    :func:`~amct_pytorch.experimental.analysis.probe.approx_unit_harm`, so a bug in its
    accumulation loop cannot hide behind its own helper.
    """
    totals = {unit.name: 0.0 for unit in units}
    with MixedPath(model, units) as path, torch.enable_grad():
        path.begin_node(t)
        loss = loss_fn(model, input_ids)
        for record, grad in zip(path.records, path.gradients(loss)):
            if grad is None:
                continue
            product = grad.to(torch.float32) * record.delta.to(torch.float32)
            totals[record.unit] += float(product.sum())
    tokens = int(input_ids.numel())
    return {name: value * weight / tokens for name, value in totals.items()}


def token_ids(rows: int = 2, cols: int = 3, vocab: int = VOCAB) -> torch.Tensor:
    """Return a deterministic ``int64`` batch of token ids."""
    base = torch.arange(rows * cols, dtype=torch.int64) % vocab
    return base.reshape(rows, cols)


# --- the mixed path and the derived-weight caches ----------------------------


def test_mixed_path_disables_the_weight_caches_while_it_is_open() -> None:
    """Inside the probe the caches are off, and they come back on the way out.

    This is the behaviour ``MixedPath`` documents as consequence 1: a cached
    *quantized* weight served to the clean re-run would make the weight term
    cancel out of ``Q(y) - y``.
    """
    model = ToyModel((0.25,))
    with MixedPath(model, layer_units(model)):
        assert model.layers[0].eval_mode is False
        assert model.layers[0].cached_eval_weight is None
    assert model.layers[0].eval_mode is True


def test_mixed_path_puts_back_the_eval_mode_flag_it_found() -> None:
    """A module that entered the probe cache-less leaves cache-less.

    ``__exit__`` hard-writing ``eval_mode = True`` flips a calibrating or
    training module into evaluation mode as a side effect of measuring it, and
    nothing downstream reads the flag back, so the damage is silent: the next
    ``observe_input`` call is skipped and calibration quietly stops.
    """
    model = ToyModel((0.25,))
    model.layers[0].eval_mode = False
    with MixedPath(model, layer_units(model)) as path:
        path.begin_node(0.5)
        with torch.enable_grad():
            path.gradients(sum_loss(model, token_ids()))
    assert model.layers[0].eval_mode is False


def test_mixed_path_restores_the_flags_of_modules_it_does_not_probe() -> None:
    """The restore is model-wide, because so is the disable.

    ``enable_weight_caches`` walks ``named_modules()``, so a member no unit
    claims is flipped too.  Only restoring the members would leave every other
    quantized layer of the model in evaluation mode after one probe.
    """
    model = ToyModel((0.25,), dead=True)
    model.dead.eval_mode = False
    assert model.dead is not None
    with MixedPath(model, layer_units(model)):
        assert model.dead.eval_mode is False
    assert model.dead is not None
    assert model.dead.eval_mode is False


def test_mixed_path_restores_a_mixture_of_flags_per_module() -> None:
    """The snapshot is per module, not one flag for the whole model."""
    model = ToyModel((0.25, 0.5, -0.25))
    model.layers[0].eval_mode = False
    model.layers[1].eval_mode = True
    model.layers[2].eval_mode = False
    with MixedPath(model, layer_units(model)):
        assert [layer.eval_mode for layer in model.layers] == [False] * 3
    assert [layer.eval_mode for layer in model.layers] == [False, True, False]


def test_a_nested_mixed_path_does_not_leak_the_outer_flag() -> None:
    """The inner path restores what it found, which is the outer path's off.

    Nesting is how a caller probes a unit whose member contains another probed
    member; the inner ``__exit__`` must not re-enable caches while the outer
    path is still running.
    """
    model = ToyModel((0.25,))
    units = layer_units(model)
    with MixedPath(model, units):
        assert model.layers[0].eval_mode is False
        with MixedPath(model, units):
            assert model.layers[0].eval_mode is False
        assert model.layers[0].eval_mode is False
    assert model.layers[0].eval_mode is True


def test_mixed_path_restores_the_flags_even_when_the_body_raises() -> None:
    """A failed probe must not leave the model in a different mode."""
    model = ToyModel((0.25,))
    model.layers[0].eval_mode = False
    with pytest.raises(RuntimeError, match="boom"):
        with MixedPath(model, layer_units(model)) as path:
            path.begin_node(0.5)
            raise RuntimeError("boom")
    assert model.layers[0].eval_mode is False
    assert model.layers[0].cached_eval_weight is None


# --- out-of-memory detection -------------------------------------------------


class AclrtMallocError(Exception):
    """Named so the *type* carries a marker while the message does not."""


class NpuOutOfMemory(Exception):
    """Almost matches ``npu out of memory``, but the spaces are missing."""


@pytest.mark.parametrize("marker", list(probe_module._OOM_MARKERS))
def test_every_marker_is_recognised_as_a_bare_message(marker: str) -> None:
    """A plain string is matched on its own text, with no type name added."""
    assert is_oom_error(marker) is True
    assert is_oom_error(f"prefix {marker} suffix") is True


@pytest.mark.parametrize("marker", list(probe_module._OOM_MARKERS))
def test_every_marker_is_recognised_inside_an_exception_message(
    marker: str,
) -> None:
    """A neutrally named exception is still caught, via its message."""
    assert is_oom_error(RuntimeError(marker)) is True


def test_the_marker_table_is_lowercase_unique_text() -> None:
    """The whole table, not a sample of it: eight markers, no duplicates."""
    markers = probe_module._OOM_MARKERS
    assert isinstance(markers, tuple)
    assert len(markers) == 8
    assert all(isinstance(marker, str) for marker in markers)
    assert all(marker and marker == marker.lower() for marker in markers)
    assert len(set(markers)) == len(markers)


def test_an_exception_type_name_alone_can_carry_the_marker() -> None:
    """``f"{type(exc).__name__} {exc}"`` is what gets searched."""
    assert is_oom_error(AclrtMallocError("nothing about memory here")) is True


def test_a_torch_oom_error_with_an_unrelated_message_is_not_matched() -> None:
    """The class does not decide; ``OutOfMemoryError`` has no space in it."""
    error = torch.cuda.OutOfMemoryError("tried to allocate 20.00 MiB")
    assert is_oom_error(error) is False


def test_the_cuda_wording_is_matched_through_the_message() -> None:
    error = torch.cuda.OutOfMemoryError(
        "CUDA out of memory. Tried to allocate 20.00 MiB"
    )
    assert is_oom_error(error) is True


def test_an_error_class_that_only_almost_matches_is_not_matched() -> None:
    """Substring matching means a missing space is a missing match."""
    assert is_oom_error(NpuOutOfMemory("nothing about memory here")) is False
    assert is_oom_error("NPU out of memory") is True


def test_a_shape_mismatch_is_not_out_of_memory() -> None:
    """The retry path must not swallow an ordinary numerical failure."""
    error = RuntimeError("mat1 and mat2 shapes cannot be multiplied (2x3 and 4x5)")
    assert is_oom_error(error) is False


def test_marker_matching_ignores_case() -> None:
    assert is_oom_error("Tried to allocate: OUT OF MEMORY") is True
    assert is_oom_error(RuntimeError("AcLrTmAlLoC failed")) is True


# --- releasing parameter gradients -------------------------------------------


def test_release_param_grads_clears_every_grad_and_counts_them() -> None:
    model = ToyModel((0.25, 0.5))
    params = list(model.parameters())
    for param in params[:3]:
        param.grad = torch.zeros_like(param)
    assert release_param_grads(model) == 3
    assert all(param.grad is None for param in params)


def test_release_param_grads_on_a_fresh_model_touches_nothing() -> None:
    model = ToyModel((0.25,))
    assert release_param_grads(model) == 0
    assert all(param.grad is None for param in model.parameters())


def test_release_param_grads_leaves_requires_grad_alone() -> None:
    """Only the gradient is dropped; the parameter stays trainable.

    This is what makes "peak memory of one training backward" a claim about
    activations rather than about accumulated weight gradients.
    """
    model = ToyModel((0.25,))
    before = [param.requires_grad for param in model.parameters()]
    for param in model.parameters():
        param.grad = torch.zeros_like(param)
    assert release_param_grads(model) == len(before)
    after = [param.requires_grad for param in model.parameters()]
    assert after == before


def test_release_param_grads_accepts_any_submodule() -> None:
    model = ToyModel((0.25,))
    model.head.weight.grad = torch.zeros_like(model.head.weight)
    assert release_param_grads(model.head) == 1
    assert model.head.weight.grad is None


# --- sharding the measurement set --------------------------------------------


def test_a_tensor_is_sharded_along_its_first_axis() -> None:
    batch = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    shards = shard_inputs(batch, 2)
    assert isinstance(shards, tuple)
    assert [shard.shape[0] for shard in shards] == [2, 2, 1]
    assert torch.equal(torch.cat(shards), batch)


def test_the_batch_size_defaults_to_the_calibration_constant() -> None:
    rows = CALI_BSZ * 3
    batch = torch.arange(rows, dtype=torch.float32).reshape(rows, 1)
    shards = shard_inputs(batch)
    assert len(shards) == 3
    assert all(shard.shape[0] == CALI_BSZ for shard in shards)


def test_an_exact_multiple_produces_no_short_tail() -> None:
    shards = shard_inputs(torch.zeros(4, 2), 2)
    assert [shard.shape[0] for shard in shards] == [2, 2]


def test_a_list_of_tensors_is_sharded_into_tuples() -> None:
    samples = [torch.full((2,), float(index)) for index in range(5)]
    shards = shard_inputs(samples, 2)
    assert isinstance(shards, tuple)
    assert all(isinstance(shard, tuple) for shard in shards)
    assert [len(shard) for shard in shards] == [2, 2, 1]
    assert shards[0][0] is samples[0]
    assert shards[2][0] is samples[4]


def test_a_tuple_input_is_accepted_too() -> None:
    samples = tuple(torch.zeros(1) for _ in range(3))
    shards = shard_inputs(samples, 2)
    assert [len(shard) for shard in shards] == [2, 1]


def test_a_batch_larger_than_the_input_yields_a_single_shard() -> None:
    batch = torch.zeros(2, 3)
    shards = shard_inputs(batch, 8)
    assert len(shards) == 1
    assert torch.equal(shards[0], batch)


def test_an_empty_input_produces_no_shard() -> None:
    """The caller turns an empty shard list into a refusal, not a zero."""
    assert shard_inputs(torch.zeros(0, 3), 2) == ()
    assert shard_inputs([], 2) == ()
    assert shard_inputs((), 2) == ()


def test_a_zero_dimensional_tensor_cannot_be_sharded() -> None:
    with pytest.raises(
        AnalysisError,
        match="cannot shard a 0-dim tensor along a batch axis",
    ):
        shard_inputs(torch.tensor(1.0), 2)


@pytest.mark.parametrize("batch_size", [0, -1, -CALI_BSZ])
def test_a_non_positive_batch_size_is_refused(batch_size: int) -> None:
    with pytest.raises(
        AnalysisError,
        match=f"batch_size must be positive, got {batch_size}",
    ):
        shard_inputs(torch.zeros(4, 2), batch_size)


@pytest.mark.parametrize("batch_size", [True, False, 2.5, "2", None])
def test_a_non_integer_batch_size_is_refused(batch_size) -> None:
    """``bool`` is an ``int`` subclass, so it is named explicitly."""
    with pytest.raises(
        AnalysisError,
        match=f"batch_size must be an int, got {batch_size!r}",
    ):
        shard_inputs(torch.zeros(4, 2), batch_size)


@pytest.mark.parametrize("inputs", ["abcd", {"a": 1}, 3, None, iter(())])
def test_an_input_that_is_neither_tensor_nor_sequence_is_refused(inputs) -> None:
    name = type(inputs).__name__
    with pytest.raises(
        AnalysisError,
        match=f"cannot shard inputs of type {name}",
    ):
        shard_inputs(inputs, 2)


def test_the_batch_size_is_checked_before_the_input_type() -> None:
    """One entry point, one order: an unusable batch size wins."""
    with pytest.raises(AnalysisError, match="batch_size must be positive"):
        shard_inputs("not shardable", 0)


# --- the blockwise/approx guard ----------------------------------------------


def test_approx_is_refused_under_blockwise_loading() -> None:
    with pytest.raises(
        ApproxUnsupportedBlockwise,
        match="the approximate method needs the whole model resident",
    ):
        check_approx_supported(MODE_BLOCKWISE, ("approx", "exact"))


def test_the_guard_names_a_repair_that_exists() -> None:
    """The message is the repair instruction, and it must not be a dead end.

    It used to say "drop 'approx' from methods"; that plan is then refused by
    the entry point as well (``blockwise`` has no measurement driver in this
    release), so following the advice landed the caller on a second error
    two frames later.  The message names ``resident`` instead.
    """
    with pytest.raises(ApproxUnsupportedBlockwise) as excinfo:
        check_approx_supported(MODE_BLOCKWISE, ["approx"])
    text = str(excinfo.value)
    assert "'resident'" in text
    assert "drop 'approx' from methods" not in text
    assert MODE_BLOCKWISE in text


@pytest.mark.parametrize(
    ("mode", "methods"),
    [
        (MODE_BLOCKWISE, ()),
        (MODE_BLOCKWISE, ("exact",)),
        (MODE_BLOCKWISE, ("approximate",)),
        ("full", ("approx",)),
        ("", ("approx",)),
        ("blockwisex", ("approx",)),
    ],
)
def test_the_guard_only_fires_on_the_one_contradiction(mode, methods) -> None:
    assert check_approx_supported(mode, methods) is None


def test_the_guard_reads_the_mode_as_text_and_the_methods_as_text() -> None:
    class Mode:
        def __str__(self) -> str:
            return MODE_BLOCKWISE

    with pytest.raises(ApproxUnsupportedBlockwise):
        check_approx_supported(Mode(), ("approx",))
    assert check_approx_supported(Mode(), ("exact",)) is None


# --- rank correlation --------------------------------------------------------


def test_spearman_of_an_increasing_sequence_is_one() -> None:
    assert spearman([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0


def test_spearman_of_a_reversed_sequence_is_minus_one() -> None:
    assert spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == -1.0


def test_spearman_only_reads_the_order() -> None:
    """A monotone but wildly nonlinear map still correlates perfectly."""
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [1.0, 1000.0, 1e9, 1e12]
    assert spearman(xs, ys) == pytest.approx(1.0)


def test_a_single_swapped_pair_drops_the_correlation_below_the_gate() -> None:
    value = spearman([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 3.0])
    assert value == pytest.approx(0.8)
    assert value is not None
    assert value < PROBE_RANK_CORR


def test_spearman_of_unequal_length_inputs_is_refused() -> None:
    with pytest.raises(
        AnalysisError,
        match="spearman needs equally long inputs, got 3 and 2",
    ):
        spearman([1.0, 2.0, 3.0], [1.0, 2.0])


def test_spearman_needs_two_comparable_points() -> None:
    assert spearman([], []) is None
    assert spearman([1.0], [2.0]) is None


def test_missing_scores_are_dropped_before_ranking() -> None:
    """A unit no format could score must not poison the correlation."""
    assert spearman([None, 1.0, 2.0], [None, 10.0, 20.0]) == 1.0
    assert spearman([None, 1.0], [None, 2.0]) is None
    assert spearman([None, None], [None, None]) is None


def test_a_constant_side_reports_cannot_judge_instead_of_one() -> None:
    """All-equal scores carry no ranking, so the verdict is ``None``.

    Reporting 1.0 here would pass the rank gate on a probe that measured
    nothing at all.
    """
    assert spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert spearman([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None
    assert spearman([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) is None


def test_ties_on_both_sides_are_ranked_together_and_still_correlate() -> None:
    assert spearman([1.0, 1.0, 2.0], [3.0, 3.0, 4.0]) == 1.0


def test_ties_on_one_side_only_make_the_correlation_undefined() -> None:
    assert spearman([1.0, 1.0], [2.0, 3.0]) is None


def test_spearman_reads_integers_and_does_not_mutate_its_inputs() -> None:
    xs = [3, 1, 2]
    ys = [30, 10, 20]
    assert spearman(xs, ys) == 1.0
    assert xs == [3, 1, 2]
    assert ys == [30, 10, 20]


def test_average_ranks_are_one_based_and_share_a_tie_group() -> None:
    assert probe_module._average_ranks([10.0, 20.0, 20.0, 30.0]) == [
        1.0,
        2.5,
        2.5,
        4.0,
    ]
    assert probe_module._average_ranks([]) == []
    assert probe_module._average_ranks([7.0, 7.0, 7.0]) == [2.0, 2.0, 2.0]
    assert probe_module._average_ranks([5.0, 4.0]) == [2.0, 1.0]


def test_pearson_reports_none_when_a_side_has_no_variance() -> None:
    assert probe_module._pearson([1.0, 1.0], [1.0, 2.0]) is None
    assert probe_module._pearson([1.0, 2.0], [3.0, 3.0]) is None
    assert probe_module._pearson([1.0, 2.0], [1.0, 2.0]) == 1.0
    assert probe_module._pearson([1.0, 2.0], [2.0, 1.0]) == -1.0


# --- the refinement sample: the head of the ranking, not a stratified slice --------


def test_refine_takes_the_highest_scored_units() -> None:
    from amct_pytorch.experimental.analysis.probe import select_refine_units

    scores = {"W4A8": {"a": 0.1, "b": 0.9, "c": 0.3, "d": 0.7}}
    assert select_refine_units(scores, count=2) == ("b", "d")


def test_refine_orders_by_the_best_score_across_formats() -> None:
    from amct_pytorch.experimental.analysis.probe import select_refine_units

    # `a` is mediocre in both formats, `d` is mediocre in one and top in the
    # other: the per-unit best is what decides.
    scores = {
        "W8A8": {"a": 0.2, "b": 0.5, "c": 0.1, "d": 0.95},
        "W4A4": {"a": 0.6, "b": 0.05, "c": 0.4, "d": 0.02},
    }
    assert select_refine_units(scores, count=3) == ("d", "a", "b")


def test_refine_is_deterministic_on_ties() -> None:
    from amct_pytorch.experimental.analysis.probe import select_refine_units

    scores = {"W4A8": {"z": 0.5, "y": 0.5, "x": 0.5}}
    # Ties break by name, so two runs refine the same units.
    assert select_refine_units(scores, count=2) == ("x", "y")
    assert select_refine_units(scores, count=2) == ("x", "y")


def test_refine_skips_unscored_units_and_honours_a_zero_count() -> None:
    from amct_pytorch.experimental.analysis.probe import select_refine_units

    assert select_refine_units({"W4A8": {"a": None, "b": 0.4}}, count=5) == ("b",)
    assert select_refine_units({"W4A8": {"a": 0.4}}, count=0) == ()


@pytest.mark.parametrize(
    "scores, message",
    [
        ("W4A8", "must be a mapping"),
        ({"W4A8": 5}, "must be a mapping"),
    ],
)
def test_refine_validates_its_scores(scores, message) -> None:
    from amct_pytorch.experimental.analysis.errors import AnalysisError
    from amct_pytorch.experimental.analysis.probe import select_refine_units

    with pytest.raises(AnalysisError, match=message):
        select_refine_units(scores, count=2)


@pytest.mark.parametrize("count", [-1, True, "2"])
def test_refine_validates_its_count(count) -> None:
    from amct_pytorch.experimental.analysis.errors import AnalysisError
    from amct_pytorch.experimental.analysis.probe import select_refine_units

    with pytest.raises(AnalysisError):
        select_refine_units({"W4A8": {"a": 1.0}}, count=count)


# --- the approximate pass itself ---------------------------------------------
#
# ``approx_unit_harm`` is what the pipeline's ``approx`` leg calls; the tests
# below drive it directly, on the toy model whose losses are small enough to
# compute by hand.  ``node_scores`` above is the independent reference: it
# shares nothing with the accumulation loop under test but the model.


def approx_of(model: ToyModel, units, ids, loss_fn, **kwargs):
    from amct_pytorch.experimental.analysis.probe import approx_unit_harm

    return approx_unit_harm(model, units, ids, loss_fn, **kwargs)


def test_the_approximate_pass_agrees_with_a_hand_rolled_quadrature() -> None:
    """Every score equals the two-node rule spelled out without the loop."""
    from amct_pytorch.experimental.analysis.constants import T_NODES, T_WEIGHTS

    model = ToyModel((0.25, -0.5))
    units = layer_units(model)
    ids = token_ids()
    run = approx_of(model, units, ids, square_loss)

    expected = {unit.name: 0.0 for unit in units}
    for t, weight in zip(T_NODES, T_WEIGHTS):
        for name, value in node_scores(
            model, units, ids, square_loss, t, weight
        ).items():
            expected[name] += value

    assert set(run.scores) == set(expected)
    for name, value in expected.items():
        assert run.scores[name] == pytest.approx(value, abs=1e-9)
    assert run.tokens == ids.numel()
    assert run.halving == 0


def test_a_linear_loss_makes_the_sum_exactly_the_whole_model_delta() -> None:
    """The quadrature property the pipeline's rescale depends on.

    With a loss linear in the mixing factor ``t`` the two-node rule
    integrates exactly, so the per-unit scores must sum back to the measured
    ``full - float`` delta once multiplied by the token count.  This is the
    invariant ``rescale_approx`` divides out of the nonlinear case, checked
    here where the answer is known.
    """
    for deltas in ((0.25,), (0.25, -0.5), (0.1, 0.2, 0.3)):
        model = ToyModel(deltas)
        units = layer_units(model)
        ids = token_ids()
        run = approx_of(model, units, ids, sum_loss)

        whole = direct_loss(model, ids, sum_loss, quantized=True) - direct_loss(
            model, ids, sum_loss, quantized=False
        )
        assert sum(value for value in run.scores.values()) * run.tokens == (
            pytest.approx(whole, abs=1e-5)
        )


def test_a_member_that_never_fires_scores_none_not_zero() -> None:
    """A unit whose forward never ran carries no information.

    ``0.0`` would rank it as harmless and could win a rank correlation by
    accident; ``None`` is what the selectors and ``judge_format`` drop.
    """
    model = ToyModel((0.25,), dead=True)
    model.spare = nn.Identity()
    units = layer_units(model) + [unit_of(model, "dead"), unit_of(model, "spare")]

    run = approx_of(model, units, token_ids(), sum_loss)

    assert run.scores["spare"] is None
    # ``dead`` did fire; its output the loss never consumed, so the first
    # order term is a real, measured zero.
    assert run.scores["dead"] == pytest.approx(0.0)


def test_a_shard_that_does_not_fit_is_halved_and_the_whole_set_still_scores() -> None:
    """Halving is a retry, not a downgrade: the score still covers every token."""
    model = ToyModel((0.25, -0.5))
    units = layer_units(model)
    ids = token_ids()

    def oom_above_one_sample(module, batch):
        if batch.shape[0] > 1:
            raise torch.cuda.OutOfMemoryError(
                "CUDA out of memory. Tried to allocate 20.00 MiB"
            )
        return sum_loss(module, batch)

    halved = approx_of(model, units, ids, oom_above_one_sample, batch_size=2)
    steady = approx_of(model, units, ids, sum_loss, batch_size=2)

    assert halved.halving == 2
    assert halved.tokens == ids.numel()
    for name, value in steady.scores.items():
        assert halved.scores[name] == pytest.approx(value, abs=1e-6)


def test_a_shard_that_cannot_fit_at_one_sample_is_refused() -> None:
    """The unified abandonment policy: refuse, do not score part of the set.

    A score over fewer tokens than the measured leg is differenced against
    different denominators, and rescaling would multiply it by a whole-set
    loss.  The refusal names the minimum batch and the repair.
    """
    from amct_pytorch.experimental.analysis.errors import OutOfMemory

    model = ToyModel((0.25,))
    units = layer_units(model)

    def never_fits(module, batch):
        raise torch.cuda.OutOfMemoryError(
            "CUDA out of memory. Tried to allocate 20.00 MiB"
        )

    with pytest.raises(OutOfMemory, match="minimum batch size 1") as excinfo:
        approx_of(model, units, token_ids(), never_fits, batch_size=2)
    text = str(excinfo.value)
    assert "part of the measurement set" in text
    assert "cali_bsz" in text


def test_an_error_that_is_not_an_allocator_refusal_is_not_retried() -> None:
    """Only allocator refusals halve; a shape bug must surface unchanged."""
    model = ToyModel((0.25,))
    units = layer_units(model)

    def broken(module, batch):
        raise RuntimeError("hidden size mismatch")

    with pytest.raises(RuntimeError, match="hidden size mismatch"):
        approx_of(model, units, token_ids(), broken, batch_size=2)


def test_the_probe_floor_is_the_relative_error_denominator_and_sigma_drives_it() -> (
    None
):
    """``noise_floor`` enters the verdict as the denominator of ``rel_err``.

    That couples the criterion to the sigma convention: the standard error is
    smaller than the slice spread by ``sqrt(repeats)``, so a change of
    convention tightens the magnitude criterion for every unit whose measured
    gain sits near the floor.  This test pins the coupling so the two cannot
    move independently without someone seeing it.
    """
    measured = {"a": 0.0005, "b": 0.0005}
    approx = {"a": 0.0007, "b": 0.0007}

    # rel_err = |approx - measured| / max(|measured|, floor): 0.2 / 0.0005
    # is 0.4 once the floor drops below the score, and 0.2 while the floor
    # still dominates the denominator.
    from amct_pytorch.experimental.analysis.probe import judge_format

    wide = judge_format("W4A8", approx, measured, noise_floor=0.001)
    narrow = judge_format("W4A8", approx, measured, noise_floor=0.00035)

    assert wide.rel_err == pytest.approx(0.2)
    assert narrow.rel_err == pytest.approx(0.4)
    assert wide.rel_err < PROBE_REL_ERR <= narrow.rel_err
