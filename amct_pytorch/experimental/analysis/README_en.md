# analyze_sensitivity

> **Experimental feature.** This package lives under `amct_pytorch/experimental/` and is shipped with `AMCT_EXPERIMENTAL=TRUE`; a default install does not include it. The interface and the report fields may change before they are finalized.

## Supported products

| Product        | Supported |
| -------------- | --------- |
| Ascend 950PR&950DT series | Yes |
| Atlas A3 series            | Yes |
| Atlas A2 series            | Yes |

## Function description

Given a trained model and an evaluation corpus, score every analysis unit of the model for quantization sensitivity and write a report, answering "which units lose the most after quantization, and which are worth keeping at high precision".

The interface only analyses and scores: it does not run quantization, does not produce a quantized model, and does not modify the model passed in.

The quantization is **direct quant**: no PTQ runs and no calibration corpus is read; the quantizer is decided by the format alone -- a per-channel absmax weight scale and per-token dynamic activation quantization. A "variant" is exactly "which quantizers are on"; the weights never move.

## Function prototype

```python
from amct_pytorch.experimental.analysis import analyze_sensitivity

report = analyze_sensitivity(
    model,                       # model checkpoint directory
    data_dir,                    # corpus directory: contains an eval/ subdirectory
    output_dir,                  # directory the report is written to
    formats=("W4A4",),           # formats to analyse
    methods=("approx", "full"),  # phase orchestration
    probe_units=8,               # units sampled for probe reconciliation
    refine_units=32,             # top-ranked units re-measured
    protect_gain=None,           # protect threshold; None takes the per-format upper quartile
    noise_repeats=8,             # number of corpus slices for the noise floor
    device="npu:0",              # "npu:0" or "cpu"
    cali_bsz=4,                  # batch size of the measurement forwards
    nsamples=128,                # number of measurement samples
    seq_len=4096,                # truncation length of one sample
    seed=0,                      # seed of the sampling / batch order
    mode="resident",             # "resident" (whole model resident)
    forward_fn=None,             # custom forward; None runs model(input_ids)
    loss_fn=None,                # custom loss; None uses -sum(logprob), approx leg only
)
```

## Parameters

| Name | In/Out | Description |
| ---- | ------ | ----------- |
| model | input | Model checkpoint directory path (string). The analysis resolves it to a registered adapter through the directory name or the `architectures` field of `config.json`. **This interface currently supports `qwen3` (dense) only.** The other architectures (`qwen3_moe` / `qwen3_5` / `qwen3_5_moe` / `qwen3_6` / `qwen3_6_moe` / `qwen3_next` / `deepseek_v3_2` / `deepseek_v4` / `glm5` / `glm5_2` / `hy_v3` / `longcat_lite` / `longcat_next`) are registered in `MODEL_REGISTRY` (an adapter can build the model) but have not been verified end to end through this analysis; calling with one raises `model_not_registered`. The supported set is decided by `constants.ANALYSIS_SUPPORTED_MODELS`; pass the directory path directly, there is no need to look up the registry's short name first. |
| data_dir | input | Corpus directory, which **only needs to hold the `eval/` subdirectory**: it contains one or more `*.jsonl` shards, one JSON object per line, each with a string field `text`. Every loss measurement reads it. A missing `eval/` raises `corpus_missing`; malformed content raises `corpus_invalid` (the message carries the file name and line number). |
| output_dir | input | Directory the report and the resume state are written to. A finished run produces `sensitivity_report.json` and deletes the state file; an aborted run keeps `.analysis_state.json` for resuming. |
| formats | input | Set of formats, each `W<weight bits>A<activation bits>` with an optional `-int` suffix (the default, may be omitted), case insensitive; the bit widths are 4/8/16. Example: `("W4A4", "W8A8", "W4A8")`; a comma-separated string `"W4A4,W8A8"` is accepted too. Default `("W4A4",)`; duplicates are removed by normalized identifier. **Only int formats are measured today**: the `mxfp` and `hifp` dtypes the toolkit registers have not been verified through this analysis's full measurement chain, so `W4A4-mxfp` and the like are refused at the entry point with `analysis_error` instead of being half-measured at another quantization granularity. |
| methods | input | Phase orchestration. `("approx", "full")`: approximate first, then probe-reconcile; when **the probe passes** the remaining units take their approximate score (cost ~ `probe_units + refine_units` measurements); when **the probe fails** every remaining unit of that format is measured instead (cost = all units, about `N/(probe+refine)` times the former). `("full",)`: no approximation, everything measured. `("approx",)`: stop after the probe and report whether the approximation can be trusted. Default `("approx", "full")`. |
| probe_units | input | Number of units sampled for probe reconciliation. Per format a **stratified random** sample is drawn over `approx_harm` quantiles, and **only those units enter that format's reconciliation criterion** (the refinement units do not count). It decides whether the approximate score may be used as `exempt_gain`: on a pass the remaining units are filled from the approximation; on a failure **the whole format switches to full measurement** (see `methods`). The draw is **per format**, so the two formats do not necessarily judge the same units; `summary.probe.units` reports the largest sample size, and each format's actually judged units are visible in `units[]`'s flags. `0` means no sampling, the probe necessarily fails (that format's `summary.probe.<format>.pass` is `false`) and it **is therefore the same as a full measurement** of the format -- keep the default if you want to save time, do not set 0. Default 8. |
| refine_units | input | Number of refinement units: the top N of the approximate ranking are measured so the protect advice rests on measured values. They do not count toward the reconciliation criterion. Default 32; 0 disables the refinement. |
| protect_gain | input | Threshold of the protect decision. `None` (default) takes the upper quartile of the format's `exempt_gain` per format; an explicit scalar applies to every format. Both are written to `config.protect_gain`. |
| noise_repeats | input | Number of corpus slices for the noise floor: the measurement set is cut into this many slices, one delta is measured per slice, and their standard error is sigma. Default 8; **must be >= 2** -- a value below 2 raises `analysis_error` at the entry point, because a single repeat has no spread to estimate and sigma 0 would make every negative `exempt_gain` look significant. |
| device | input | Compute device, e.g. `"npu:0"`, `"cpu"`. The whole model stays resident on it (see `mode`). |
| cali_bsz | input | Batch size of the measurement and approximation forwards; the approximation halves it and retries when one forward does not fit. Default 4. |
| nsamples | input | Number of samples drawn from `eval/`. The approximation and the measurements share the same samples so the two legs are directly comparable. Default 128. |
| seq_len | input | Truncation / padding length of one sample. Default 4096. |
| seed | input | Seed of the sampling and the batch order; the same inputs (including seed) reproduce the same result. Default 0. |
| mode | input | Model residency mode. Only `"resident"` (the default: the whole model resides on `device`) is implemented; `"blockwise"` has no measurement driver yet and raises `approx_unsupported_blockwise` before any model is loaded, instead of quietly running the resident path. |
| forward_fn | input | Custom forward, `forward_fn(module, input_ids) -> logits`, returning a tensor or an object with a `.logits` tensor. `None` (the default) runs `module(input_ids)`. Pass it when the model's forward needs extra inputs (an attention mask, position ids): **both the measured and the approximate legs use it**, so the two legs keep one forward contract. A non-`None` callable is part of the resume fingerprint, so replacing it forces a re-measure. |
| loss_fn | input | Custom loss, `loss_fn(module, input_ids) -> Tensor` (scalar, lower is better). `None` (the default) uses `-sum(logprob)`. **It affects the approximate leg only** (`approx_harm` and the probe reconciliation); the measured `solo_harm` / `exempt_gain` come from the per-token loss of the forward and do not depend on it. The approximate results themselves are not written to the resume state, but this hook **is still part of the resume fingerprint**: a resumed run that swapped it would mix one contract's probe verdict and `approx_only` fills with measured scores from another, so either hook changing forces a re-measure instead of a resume. |

## The report

The call returns a `dict` and writes it to `output_dir/sensitivity_report.json`. This section explains every item of the report.

### Analysis units

Units are cut along deployment semantics, usually a group of projections inside one block:

| Unit kind | Coverage |
| --------- | -------- |
| `qkv` / `o` | the q/k/v projections and the output projection of attention |
| `gate_up` / `down` | the two FFN projections |
| `moe` | the routed experts (of a MoE layer) |
| `mla` | every projection of an MLA attention (the low-rank decomposition counts as one unit) |
| `linear_attn` | the linear attention container |
| `lm_head` | the output head |
| `other` | a quantized layer belonging to none of the above |

### Four scores per unit

All scores share one ruler -- **the mean per-token difference in log probability (Delta logprob/token)**; a larger absolute value means this quantization step hurts the model more.

| Score | How it is obtained | How to read it |
| ----- | ------------------ | -------------- |
| `solo_harm` | measured: only this unit is quantized, the rest stays float | the loss increase this unit causes **on its own** |
| `exempt_gain` | measured: this unit is put back to float inside the fully quantized model | how much loss putting it back **recovers**; larger means more worth protecting |
| `amp_ratio` | `exempt_gain / solo_harm` | large when the unit is harmless alone but harmful together; flagged `fake_safe` at `>= 2` with `solo_harm < 2*sigma` and `gain >= 2*sigma` |
| `approx_harm` | approximated: one forward + backward each at two endpoint nodes yields every unit at once; not measured | the estimate of `exempt_gain`, used for ranking and probe reconciliation; comparable with the measured value once rescaled |

Note the sign convention: a positive `solo_harm` or `approx_harm` means the loss went up; a positive `exempt_gain` means the loss went **down** (putting the unit back is a gain). `methods=("approx",)` has no measured leg, so `solo_harm` is `null`.

### Global quantities

Published under `summary.global`, one entry per format:

- `all_quant_loss`: how much the format's fully quantized model raises the loss over the float model.
- `completeness`: the share of `all_quant_loss` that the per-unit `exempt_gain`s add up to -- read as a direction, not an exact ratio.
- `additivity_check`: `residual = |amplification - 1|` with `amplification = all_quant_loss / sum(solo_harm)`. At `residual >= 3.0` the format's `completeness`, `advice` and both rankings are `null`, because the per-unit scores no longer describe the whole; a degraded format is marked `collapsed` directly.

### Flags and advice

Every unit carries flags and advice under every format. The flags:

| Flag | Trigger |
| ---- | ------- |
| `below_noise_floor` | the primary score (`exempt_gain` when present, `solo_harm` otherwise) sits under the format's noise floor sigma |
| `fake_safe` | `amp_ratio >= 2` with `solo_harm < 2*sigma` and `exempt_gain >= 2*sigma`: noise-level alone, real harm together |
| `negative_harm` | `solo_harm < -sigma`: quantization actually lowered the loss (a regularizing effect); the negative value is reported as-is |
| `unstable` | `solo_harm` in `[0.5*sigma, 2*sigma)`: the denominator is unstable, the ratio is a hint only |
| `approx_only` | this unit's `exempt_gain` was filled from `approx_harm`, not measured |
| `monotonicity_violation` | a lower-precision format measured less harm than a higher one for the same unit. One entry per format pair, written under the `pair` key as `low<high` (e.g. `W4A4<W8A8`), at most one per unit. Every other flag's `format` is a single format identifier; the pair therefore does not reuse that key |
| `routing_noise_dominant` | a MoE unit with `exempt_gain < 2*sigma`: the number is dominated by routing flips and is a ranking hint only |

The advice (`advice`) is decided in this order, first match wins:

1. `lm_head` -> `null`: its score is for cross-checking only, no advice.
2. `routing_noise_dominant` or `approx_only` -> `caution`: an estimate or noise does not support a protection decision.
3. `exempt_gain` positive, at or above the format's protect threshold, and `solo_harm` not significantly negative -> `protect`. The default threshold is the upper quartile, and it can be negative in a `collapsed` format; without the "positive" requirement a harmful negative gain above that negative threshold would be advised for protection.
4. both `solo_harm` and `exempt_gain` under the format's noise floor -> `free`.
5. otherwise -> `caution`.

The protect threshold defaults to the format's upper quartile of `exempt_gain`; an explicit `protect_gain` scalar applies to every format. The value actually in effect is written to `config.protect_gain`.

### The two rankings

The report publishes both rankings, by `exempt_gain` and by `solo_harm` (`rank_by_exempt_gain` / `rank_by_solo_harm`), and **does not pick one for the user**, because which one is right depends on the format and flips with the model and the format (see the measurements below).

The reason: in a working format restoring one layer still recovers loss; in a collapsed format it does not -- per-unit recovery is squeezed into a narrow band there and loses resolution, while `solo_harm` is measured against the float model and is not squeezed by the collapsed state.

Automatic dispatch needs a rule, and the most natural one (by `collapsed`) is wrong: 0.6B W4A8 is marked `collapsed` yet still needs the `exempt_gain` ranking. No criterion separates the two cases reliably, so both are published and the consumer picks by its own format. What actually nulls the rankings is "not attributable", which has nothing to do with `collapsed`.

### Top-level structure

- `model`: model name and fingerprint.
- `config`: the effective inputs of this call -- formats, methods, per-format protect thresholds, seed, threshold constants.
- `run`: the environment of the run -- corpus directory, `data_manifest`, `eval_samples_used`, tool version, split parameters, device, mode, and `exempt_gain_estimated_share`: the share of every `exempt_gain` filled from the approximation (`source = approx_filled`); 0 means the whole report is measured.
- `summary`:
  - `probe`: the reconciliation result, per format `rank_corr` (rank correlation of the approximation with the measurement), `max_rel_err` (largest relative deviation), `pass`.
  - `noise_floor`: `per_format` the per-format sigma, `global` the run-wide maximum. `per_layer` is a reserved key for per-layer sigmas and is always `{}` in this release -- every flag is read against its own format's sigma.
  - `global`: per format `all_quant_loss`, `completeness`, `additivity_check`.
- `units[]`: one row per unit:
  - `name` / `type` / `layer_idx` / `linears`: identity and covered projections;
  - `scores`: `solo_harm` / `exempt_gain` / `amp_ratio` / `approx_harm` nested per format (`exempt_gain` carries `source`: `measured` or `approx_filled`), plus the three booleans `unstable` / `negative_harm` / `routing_noise_dominant`;
  - `flags`: each entry carries `format`, naming the format whose sigma it was read against; `monotonicity_violation` is the exception and carries `pair` (a format pair);
  - `advice`: per format `protect` / `free` / `caution` (`lm_head` is always `null`);
  - `rank_by_exempt_gain` / `rank_by_solo_harm`: the two rankings, per format.

## Measurements

Measured on Qwen3-0.6B (112 units) and Qwen3-8B (144 units). Conditions: wikitext-2, a 65536-token measurement set, direct quant, Ascend 950PR.

### The fully quantized loss and attributability per format

| Model | Format | Full-quant loss | PPL factor | Amplification | Attributable |
| ----- | ------ | --------------- | ---------- | ------------- | ------------ |
| 0.6B | W8A8 | 0.019 nat | x1.02 | 0.83 | yes |
| 8B | W4A8 | 0.265 nat | x1.30 | 1.03 | yes |
| 0.6B | W4A8 | 0.892 nat | x2.44 | 1.30 | yes |
| 0.6B | W4A4 | 8.956 nat | x7754 | 1.13 | yes |
| 8B | W4A4 | 8.064 nat | x3178 | 3.85 | yes (near the mark) |

The five amplification factors form a continuous run (0.83 to 3.85), none of them crossing the 4.0 unattributability mark; 0.6B W4A4 loses as much as 8.956 nat yet stays additive (1.13), while 0.6B W4A8 loses only 0.892 nat and its amplification of 1.30 sits further from 1 -- **"a large loss" and "not additive" are two independent quantities**.

W4A4 is unusable in deployment, but its per-unit scores still discriminate: protecting 28 units by `solo_harm` recovers 60.8% (0.6B) / 45.6% (8B), against 5.3% / 12.9% for a random pick. **"Is this format deployable" and "are this format's scores useful" are two different questions.** (8-bit weights with 4-bit activations collapses the same way, so activation width decides usability; that combination is not a supported format and serves only as a control.)

On W8A8 the per-unit signal is of order 0.0005, below the noise floor: there is signal globally, none per layer. (This was concluded under the earlier sigma convention -- the standard deviation of the slice means, undivided by sqrt(k). With this round's standard error sigma is about 2.8x smaller, so whether this still holds under the new convention needs a re-measurement, which this round did not run.)

### Protection curve: how much loss protecting the top K units recovers

| Model / format | K | By `exempt_gain` | By `solo_harm` |
| -------------- | - | ---------------- | -------------- |
| 0.6B W4A8 | 8 | **37.6%** | 29.7% |
| 0.6B W4A8 | 12 | **48.9%** | 38.9% |
| 0.6B W4A8 | 28 | **70.1%** | 67.4% |
| 0.6B W4A4 | 8 | 35.1% | **43.8%** |
| 0.6B W4A4 | 28 | 40.1% | **60.8%** |
| 8B W4A4 | 8 | 21.4% | **11.9%** |
| 8B W4A4 | 28 | 26.1% | **45.6%** |

Four conclusions:

- **The two formats call for opposite rankings.** On the low-loss format (0.6B W4A8 -- note that by the 0.5 nat mark it is in fact marked `collapsed`, but the damage is still light and the per-unit recovery keeps its resolution, so the ranking still follows `exempt_gain`) `exempt_gain` wins throughout (70.1% vs 67.4% at K=28); on the collapsed format (0.6B W4A4) `solo_harm` leads from K=4 and overtakes at K=28 with 60.8% vs 40.1%. 8B W4A4 turns to `solo_harm` from K>=12 as well (45.6% vs 26.1% at K=28), reproduced on both models.
- **The 8B W4A4 `exempt_gain` ranking has broken down**: K=16 is 29.2%, and raising K to 28 drops it to 26.1%.
- **The 8B W4A4 `solo_harm` ranking is negative at small K**: protecting 4 units at K=4 raises the loss by 5.0% -- in a collapsed state removing a few layers can break the wrong equilibrium that had formed, so small K is meaningless in that format.
- **The low-loss curve is stable across corpora**: 8B W4A8 over four corpora gives top-8 recovery of 36.6% / 38.0% / 37.2% / 36.5%.

### Coverage of the approximate ranking

Without refinement, ranking directly by the approximate score (`methods=("approx",)`), the number of true head units hit:

| Model (W4A8) | top-8 | top-12 | top-28 |
| ------------ | ----- | ------ | ------ |
| 8B | 7/8 | 10/12 | 18/28 |
| 0.6B | 6/8 | 9/12 | 24/28 |

After picking 32 refinement candidates from the same ranking: both models cover the top-8 and top-12 fully (8/8, 12/12), and the top-28 at 19/28 and 26/28.

### Sensitivity is not a property of a layer

On one model (Qwen3-0.6B) and one corpus, changing only the bit width replaces almost every unit that should be protected: the top-8 of W4A8 and W4A4 overlaps by only **1/8**, the top-12 by 2/12, the top-28 by 5/28. The unit-kind mix flips with it (W4A8 is mostly `qkv`, W4A4 mostly `gate_up`), and the depth distribution is opposite (W4A8's top-10 sits in later layers, W4A4's in earlier ones). **To use a report, use the one measured at the same format.**

The one conclusion that holds across models is that the `o` projection is the least sensitive: on both models `o` ranks last by both `exempt_gain` and `solo_harm` (mechanistically explained -- the `o` output enters the residual stream and passes LayerNorm at once, so a magnitude error is normalized away).

## Reading notes

- **Everything is on one ruler**: Delta logprob, differenced per token and then averaged.
- **Sigma is published per format**: one value per format in `noise_floor.per_format`, and every flag is read against the sigma of its own format. Sigma is the **standard error** of the per-slice delta means (standard deviation / sqrt(`noise_repeats`)), on the same scale as the whole-set means the report publishes; it drives two criteria at once -- the flag thresholds `0.5*sigma / 2*sigma / -sigma` and the denominator `max(|measured|, sigma)` of the probe's `max_rel_err`. Raising `noise_repeats` therefore not only stabilizes sigma but also lowers it and tightens the probe, which can turn a passing format into a failing one (and then into a full measurement).
- **Approximate scores are usable only after reconciliation**: only when `summary.probe.<format>.pass` is `true` may a filled `exempt_gain` be used as a score. **A failure is not merely "recommend a downgrade"**: when `methods` contains `full`, every remaining unit of that format switches to full measurement and no approximate score is published -- the report then carries no `approx_only` flag at all, because no filled score exists; the cost is `N - probe_units - refine_units` extra measured forwards. Estimate the time by this, never by `probe_units + refine_units`. (`methods=("approx",)` has no `full` leg, so it neither fills nor measures more; it only reports "the probe failed" under `summary.probe`.)
- **A single number is relative**: good for ranking and unit-to-unit comparison, not an absolute loss budget.

## Notes

- **Idempotent**: the same inputs (including seed, `nsamples`, `seq_len`, `cali_bsz`) reproduce the same result. A leftover `.analysis_state.json` under `output_dir` is checked against the input fingerprint: a match resumes (measured units are not re-measured), a mismatch discards and reruns. The fingerprint covers the data manifest, seed, formats, methods, tool and model fingerprints, the split parameters `nsamples` / `seq_len` / `cali_bsz`, and `device` together with a digest of the `forward_fn` / `loss_fn` hooks -- the first group decides which tokens every cached score was measured over and the second decides how each forward ran, so changing any of them must re-measure rather than resume. A hook digest covers its qualified name and source (bytecode when no source is available), the values it captures in its closure and its bound arguments; among those, only `bool`/`int`/`float`/`complex`/`str`/`bytes`/`None` and tuples, lists, sets and frozensets of them (including subclasses such as `namedtuple`) contribute their value; enum members contribute their enum type and member name, and anything else contributes its type name (a capture that cannot be described degrades to its type name rather than failing the call) -- any other captured object contributes its type name only, because a `repr` carrying an address would make the digest differ in every process and the resume would never match. If a hook depends on state none of that sees, such as a module-level flag or a mutated captured object, clear the state file under `output_dir` yourself when you change it.
- **The model is not modified**: the analysis never changes a bit-width configuration and never writes a PTQ parameter directory; every format rebuilds the model from the checkpoint, the quantized variants live in memory only, and the original model is untouched when the analysis ends.
- **When the run aborts** (no report is written; only `.analysis_state.json` is kept for resuming): four consecutive `exempt_gain`s, or at least 25%, below `-sigma` in the same format raises `snapshot_restore_failed` (the error code keeps its historical name; the direct-quant path takes no weight snapshot, so here it means "the exempt measurements inverted systematically"); monotonicity violations on at least 25% of the comparable pairs raise `measurement_unstable`; a shard of the approximate pass that still does not fit at the minimum batch size 1 raises `oom` (never downgraded to a score covering only part of the set, because the approximate leg must use the same token set as the measured leg). A degraded format (`all_quant_loss >= collapse_loss`) is decided **before** the negative-value sentinel is skipped: a collapsed format's `exempt_gain` is expected to turn negative, so it is reported as `collapsed` rather than `snapshot_restore_failed`, and it takes no part in the monotonicity check.
- **The direction of monotonicity**: what is checked is "a lower-precision format must not measure less harm than a higher one". `exempt_gain` already runs that way -- the harder the model is quantized, the more loss restoring a unit recovers -- so it is compared as-is, and a healthy result is not judged a violation.
- When `all_quant_loss` is negative (the quantized loss sits marginally below the noise floor) `completeness` is published as `null` rather than aborting, and the negative value itself is reported as-is.

## Example

```python
from amct_pytorch.experimental.analysis import analyze_sensitivity

report = analyze_sensitivity(
    model="/models/Qwen3-1.7B",
    data_dir="/data/wikitext2",          # contains eval/ *.jsonl
    output_dir="/tmp/analysis_out",
    formats=("W4A4", "W8A8"),            # two formats: the monotonicity check applies
    methods=("approx", "full"),
    device="npu:0",
)

for unit in report["units"]:
    gain = unit["scores"]["exempt_gain"]["W4A4"]
    if gain is not None and unit["advice"]["W4A4"] == "protect":
        print(f"{unit['name']}: exempt_gain={gain['value']:.4f} keep at high precision")
```

After the analysis, adjust each module's bit width from the report and finish the quantization through the existing `quantize` flow.
