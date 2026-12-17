# analyze_sensitivity

> **试验特性。** [English version](README_en.md)
>
> 本包位于 `amct_pytorch/experimental/`，随 `AMCT_EXPERIMENTAL=TRUE` 打包，默认安装不含；接口与报告字段在定型前可能变化。

## 产品支持情况

| 产品        | 是否支持 |
| ----------- | -------- |
| Ascend 950PR&950DT系列产品 | √ |
| Atlas A3系列产品 | √        |
| Atlas A2系列产品 | √        |

## 功能说明

输入一个已训练的模型和一份评测语料，对模型的每个分析单元做量化敏感度打分，输出一份报告，用于回答"哪些单元量化后损失上升最多、哪些值得保留高精度"。

本接口只做分析与打分：不执行量化、不产出量化模型、不修改传入的模型。

量化口径为**直转（direct quant）**：不运行 PTQ、不读校准语料，量化器只由格式决定——权重取 per-channel absmax、激活 per-token 动态量化。分析的每个"变体"就是"哪些量化器开着"，权重从头到尾不变。

## 函数原型

```python
from amct_pytorch.experimental.analysis import analyze_sensitivity

report = analyze_sensitivity(
    model,                       # 模型 checkpoint 目录
    data_dir,                    # 语料目录：内含 eval/ 子目录
    output_dir,                  # 报告落盘目录
    formats=("W4A4",),           # 分析档位
    methods=("approx", "full"),  # 阶段编排
    probe_units=8,               # 对账抽查单元数
    refine_units=32,             # 头部精测单元数
    protect_gain=None,           # protect 阈值；None 取逐档上四分位
    noise_repeats=8,             # 噪声底切片重复数
    device="npu:0",              # "npu:0" 或 "cpu"
    cali_bsz=4,                  # 测量前向的批大小
    nsamples=128,                # 测量样本数
    seq_len=4096,                # 样本截断长度
    seed=0,                      # 抽样 / 批顺序随机种子
    mode="resident",             # "resident"（整模型常驻）
    forward_fn=None,             # 自定义前向；None 走 model(input_ids)
    loss_fn=None,                # 自定义损失；None 用 -Σlogprob，仅近似腿使用
)
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
| ------ | --------- | ---- |
| model | 输入 | 模型 checkpoint 目录路径（字符串）。分析按目录名或 `config.json` 的 `architectures` 字段把它解析到已注册的适配器。**本接口目前只支持 `qwen3`（dense）。** 其余架构（`qwen3_moe` / `qwen3_5` / `qwen3_5_moe` / `qwen3_6` / `qwen3_6_moe` / `qwen3_next` / `deepseek_v3_2` / `deepseek_v4` / `glm5` / `glm5_2` / `hy_v3` / `longcat_lite` / `longcat_next`）虽已在 `MODEL_REGISTRY` 注册（即适配器能建出模型），但尚未在本分析的完整流程上验证过，调用会报 `model_not_registered`。支持范围由 `constants.ANALYSIS_SUPPORTED_MODELS` 决定；传目录路径即可，不需要先查注册表里的短名。 |
| data_dir | 输入 | 语料目录，**只需包含 `eval/` 一个子目录**：内含一个或多个 `*.jsonl` 分片，每行一个 JSON 对象，必含字符串字段 `text`。全部损失测量都读它。缺少 `eval/` 报 `corpus_missing`，内容非法报 `corpus_invalid`（错误信息带文件名与行号）。 |
| output_dir | 输入 | 报告与断点状态落盘目录。正常完成产出 `sensitivity_report.json` 并删除状态文件；中途中止保留 `.analysis_state.json` 供续跑。 |
| formats | 输入 | 分析档位集合，元素为格式标识 `W<权重位宽>A<激活位宽>`，可加 `-int` 后缀（缺省，可省略），不区分大小写；位宽可取 4/8/16。例：`("W4A4", "W8A8", "W4A8")`，也可直接传逗号分隔的字符串 `"W4A4,W8A8"`。默认 `("W4A4",)`；重复项按规范化后的标识去重。**当前只测 int 格式**：工具包注册的 `mxfp`、`hifp` 尚未在本分析的完整测量流程上验证，传 `W4A4-mxfp` 之类会在入口报 `analysis_error`，而不是按另一种量化粒度半途测量。 |
| methods | 输入 | 阶段编排。`("approx", "full")`：先近似、再抽查对账，**对账通过**时剩余单元用近似分补齐（成本 ≈ `probe_units + refine_units` 个实测），**对账不通过**时该档剩下的全部单元都转实测（成本 = 全部单元，约为前者的 `N/(probe+refine)` 倍）；`("full",)`：不近似，全部实测；`("approx",)`：只做到对账，报告近似分是否可信。默认 `("approx", "full")`。 |
| probe_units | 输入 | 对账抽查的单元数。每档按 `approx_harm` 分位**分层随机**抽样，**只有这些单元参与该档的对账判据**（精测单元不算），用于决定近似分能否作为 `exempt_gain` 使用：通过则其余单元用近似分补齐，不通过则**整档转全量实测**（见 `methods` 一行）。注意抽样是**逐档**进行的，两档选中的单元集合不保证相同；`summary.probe.units` 报各档里最大的抽查单元数，每档实际判读的单元见 `units[]` 的旗标。置 0 表示不抽样、对账必然不通过（该档在 `summary.probe.<档位>.pass` 里为 `false`），**因此等同于该档全量实测**——想省钱留默认值，不要置 0。默认 8。 |
| refine_units | 输入 | 精测单元数：按近似排名取最前面的 N 个实测，使 protect 建议落在实测值上。不计入对账判据。默认 32；置 0 关闭精测。 |
| protect_gain | 输入 | protect 判定阈值。`None`（默认）时逐档取该档 `exempt_gain` 的上四分位；显式传标量时对所有档生效。两者都写进 `config.protect_gain`。 |
| noise_repeats | 输入 | 噪声底估计的切片重复数：把测量集切成这么多片，各片测一次 Δ，取各片均值的**标准误**（标准差 ÷ √切片数）作为 σ——报告里的分数是全测量集的均值，σ 与它同尺度才有可比性。默认 8；**必须 ≥ 2**，小于 2 会在入口报 `analysis_error`——单个重复值没有离散度可估，σ 取 0 会让任何负的 `exempt_gain` 都被判为显著。 |
| device | 输入 | 计算设备，如 `"npu:0"`、`"cpu"`。需整模型常驻（见 `mode`）。 |
| cali_bsz | 输入 | 测量与近似前向的批大小；近似路径遇到显存不足会自动折半重试。默认 4。 |
| nsamples | 输入 | 从 `eval/` 抽取的测量样本数。近似与实测共用同一批样本，两边分数才可直接比较。默认 128。 |
| seq_len | 输入 | 每个样本的截断/补齐长度。默认 4096。 |
| seed | 输入 | 抽样与批顺序的随机种子；同输入（含 seed）重复调用结果一致。默认 0。 |
| mode | 输入 | 模型驻留模式。目前只有 `"resident"`（默认，整模型常驻 `device`）有实现；`"blockwise"` 尚无测量驱动，调用会在任何模型加载之前报 `approx_unsupported_blockwise`，而不是悄悄按 resident 跑。 |
| forward_fn | 输入 | 自定义前向，签名为 `forward_fn(module, input_ids) -> logits`，返回张量或带 `.logits` 的对象。缺省 `None` 时走 `module(input_ids)`。模型的前向需要额外输入（attention mask、position ids）时传它——**实测腿与近似腿都会用它**，两条腿因此走同一个前向契约。传了非 `None` 的可调用对象会进续跑指纹，换一个就要重测。 |
| loss_fn | 输入 | 自定义损失，签名为 `loss_fn(module, input_ids) -> Tensor`（标量，越小越好）。缺省 `None` 时用 `-Σ logprob`。**只影响近似腿**（`approx_harm` 与对账），实测腿的 `solo_harm` / `exempt_gain` 由前向的逐 token 损失算出，不受它影响。近似结果本身不写进续跑状态，但这个钩子**仍参与续跑指纹**：续跑的 run 若换了 loss_fn，会把一种口径算出的对账结论和 `approx_only` 补齐值，与另一种口径下的实测分数拼进同一份报告，因此换钩子一律重测而非续跑。 |

## 输出报告说明

返回 `dict`，同时落盘到 `output_dir/sensitivity_report.json`。本节说明报告里每一项的含义。

### 分析单元

按部署语义划分，通常是块内的一组投影：

| 单元类型 | 覆盖范围 |
| -------- | -------- |
| `qkv` / `o` | 注意力的 q/k/v 投影与输出投影 |
| `gate_up` / `down` | FFN 的两级投影 |
| `moe` | 路由专家（MoE 层） |
| `mla` | MLA 注意力的全部投影（低秩分解算作一个单元） |
| `linear_attn` | 线性注意力容器 |
| `lm_head` | 输出头 |
| `other` | 不归属以上任何一类的量化层 |

### 每个单元输出四个分数

全部分数用同一个标尺：**每 token 的平均对数概率损失差（Δlogprob/token）**，绝对值越大，这一步量化对模型的影响越大。

| 分数 | 怎么得到 | 读法 |
| ---- | -------- | ---- |
| `solo_harm` | 实测：只量化这一个单元、其余保持浮点 | 该单元**单独**量化造成的损失上升 |
| `exempt_gain` | 实测：在全量化模型里把这一个单元放回浮点 | 放回它能**挽回**多少损失；越大越值得保护 |
| `amp_ratio` | 上两项之比 `exempt_gain ÷ solo_harm` | 单独看无害、叠加后有害时比值大；`≥ 2` 且 `solo_harm < 2σ`、`gain ≥ 2σ` 时标 `fake_safe` |
| `approx_harm` | 近似：沿两个端点节点各做一次前向 + 反向，一次算出全部单元；不实测 | `exempt_gain` 的估计值，用于排序与抽查对账；重标定后与实测值可比 |

注意符号约定：`solo_harm` 与 `approx_harm` 为正表示损失上升；`exempt_gain` 为正表示**损失下降**（放回该单元是收益）。`methods=("approx",)` 不测实测腿，此时 `solo_harm` 为 `null`。

### 全局量

随 `summary.global` 输出，每档一组：

- `all_quant_loss`：该档全量化模型的损失相对浮点模型的上升量。
- `completeness`：各单元 `exempt_gain` 之和占 `all_quant_loss` 的份额，读作方向而非精确比例。
- `additivity_check`：`residual = |放大系数 − 1|`（放大系数 = `all_quant_loss / Σ solo_harm`）。`residual ≥ 3.0` 时该档的 `completeness`、`advice` 与两个排名都置 `null`，因为逐单元分数不再描述整体；已塌坏的档直接标 `collapsed`。

### 旗标与建议

每个单元、每一档都带旗标与建议。旗标含义：

| 旗标 | 触发条件 |
| ---- | -------- |
| `below_noise_floor` | 主读分数（有 `exempt_gain` 读它，否则读 `solo_harm`）低于该档噪声底 σ |
| `fake_safe` | `amp_ratio ≥ 2`，且 `solo_harm < 2σ`、`exempt_gain ≥ 2σ`：单独看是噪声级，叠加后是真伤害 |
| `negative_harm` | `solo_harm < −σ`：量化反而降低了损失（起正则化作用），负值保留上报 |
| `unstable` | `solo_harm` 落在 `[0.5σ, 2σ)`：分母不稳，比值只作参考 |
| `approx_only` | 该单元的 `exempt_gain` 由 `approx_harm` 补齐，不是实测 |
| `monotonicity_violation` | 同一单元在更低精度的档上测得的伤害反而更小。每条一个档对，写在 `pair` 键里写作 `低档<高档`（如 `W4A4<W8A8`），每个单元只出一条。其它旗标的 `format` 一直是单档标识，档对因此不占用这个键 |
| `routing_noise_dominant` | MoE 单元的 `exempt_gain < 2σ`：数字被路由翻转主导，仅作排序参考 |

建议（`advice`）按以下顺序判定，先命中先返回：

1. `lm_head` → `null`：它的分数只用于交叉核对，不给建议。
2. 带 `routing_noise_dominant` 或 `approx_only` → `caution`：估计或噪声不构成保护决定。
3. `exempt_gain` 为正、达到该档 protect 阈值、且 `solo_harm` 不显著为负 → `protect`。阈值默认取上四分位，`collapsed` 档里它可能为负；没有“为正”这一条，一个有害的负 gain 只要高过负阈值就会被建议保护。
4. `solo_harm` 与 `exempt_gain` 都低于该档噪声底 → `free`。
5. 其余 → `caution`。

protect 阈值默认取该档全体单元 `exempt_gain` 的上四分位；`protect_gain` 显式传标量时对所有档生效。实际生效值写在报告的 `config.protect_gain`。

### 两个排名

报告同时发布按 `exempt_gain` 与按 `solo_harm` 的两个排名（`rank_by_exempt_gain` / `rank_by_solo_harm`），**不自动替用户选一个**，因为哪个排名更准取决于档位，而且这一点随模型和档位翻转（实测见下一节）。

原因是：成功档里"放回一层"还有可挽回的损失，塌坏档里没有——逐单元挽回量在塌坏档被压成窄带、失去分辨力，而 `solo_harm` 在浮点模型上测，不受塌坏态挤压。

自动分派需要一条规则，但最自然的规则（按是否 `collapsed`）是错的：0.6B W4A8 被标 `collapsed`，却仍该用 `exempt_gain` 排名。目前没有可靠的判据区分两者，所以两个都发布，由使用方按自己的档位情况选。真正把排名置 `null` 的是"不可归因"，与 `collapsed` 无关。

### 报告顶层结构

- `model`：模型名与指纹。
- `config`：本次调用的生效输入——档位、方法、逐档 protect 阈值、种子、阈值常量。
- `run`：运行环境——语料目录、语料摘要 `data_manifest`、实际用量 `eval_samples_used`、工具版本、切分参数、设备、模式，以及 `exempt_gain_estimated_share`：全部 `exempt_gain` 里由近似补齐（`source = approx_filled`）的占比，0 表示整份报告都是实测。
- `summary`：
  - `probe`：对账结果，逐档 `rank_corr`（近似与实测的秩相关）、`max_rel_err`（最大相对偏差）、`pass`。
  - `noise_floor`：`per_format` 逐档 σ，`global` 为全 run 最大值。`per_layer` 是为逐层 σ 预留的键，当前版本恒为 `{}`——判读旗标一律用所在档的 σ。
  - `global`：逐档 `all_quant_loss`、`completeness`、`additivity_check`。
- `units[]`：逐单元一行：
  - `name` / `type` / `layer_idx` / `linears`：身份与覆盖的投影；
  - `scores`：`solo_harm` / `exempt_gain` / `amp_ratio` / `approx_harm` 逐档嵌套（`exempt_gain` 带 `source`：`measured` 或 `approx_filled`），以及 `unstable` / `negative_harm` / `routing_noise_dominant` 三个布尔；
  - `flags`：每条带 `format`，标明判读所用 σ 属于哪一档；`monotonicity_violation` 例外，它带的是 `pair`（档对）；
  - `advice`：逐档 `protect` / `free` / `caution`（`lm_head` 恒为 `null`）；
  - `rank_by_exempt_gain` / `rank_by_solo_harm`：两个排名，逐档给出名次。

## 实测结果

在 Qwen3-0.6B（112 个单元）与 Qwen3-8B（144 个单元）上的实测。条件统一为：wikitext-2，测量集 65536 token，直转口径，Ascend 950PR。

### 各档的全量化损失与可归因性

| 模型 | 档位 | 全量化损失 | PPL 倍数 | 放大系数 | 可归因 |
| ---- | ---- | ---------- | -------- | -------- | ------ |
| 0.6B | W8A8 | 0.019 nat | ×1.02 | 0.83 | 是 |
| 8B | W4A8 | 0.265 nat | ×1.30 | 1.03 | 是 |
| 0.6B | W4A8 | 0.892 nat | ×2.44 | 1.30 | 是 |
| 0.6B | W4A4 | 8.956 nat | ×7754 | 1.13 | 是 |
| 8B | W4A4 | 8.064 nat | ×3178 | 3.85 | 是（贴近判据线） |

五档放大系数连续分布（0.83 ~ 3.85），没有一个跨过 4.0 的不可归因线；其中 0.6B W4A4 损失高达 8.956 nat 却仍然可加（1.13），而 0.6B W4A8 损失只有 0.892 nat、放大系数 1.30 反而更远离 1——**"损失大"与"不可加"是两个独立的量**。

W4A4 在部署意义上不可用，但它的逐单元分数依然有区分度：按 `solo_harm` 保护 28 个单元能拿回 60.8%（0.6B）/ 45.6%（8B），随机只有 5.3% / 12.9%。**"这一档能不能部署"与"这一档的分数有没有用"是两个问题。**（另测 8 bit 权重 + 4 bit 激活同样塌坏，说明决定可用性的是激活位宽；该组合不是支持档位，仅作对照。）

W8A8 上逐单元信号量级 0.0005，低于噪声底：全局有信号，逐层没有。（此结论按早期 σ 口径——切片均值的标准差、不除 √k——得出；本轮改为标准误后 σ 缩小约 2.8 倍，该档低于噪声底是否仍成立需要按新口径重测，本轮未重跑。）

### 保护曲线：保护前 K 个单元能挽回多少损失

| 模型 / 档位 | K | 按 `exempt_gain` 排 | 按 `solo_harm` 排 |
| ----------- | - | ------------------- | ----------------- |
| 0.6B W4A8 | 8 | **37.6%** | 29.7% |
| 0.6B W4A8 | 12 | **48.9%** | 38.9% |
| 0.6B W4A8 | 28 | **70.1%** | 67.4% |
| 0.6B W4A4 | 8 | 35.1% | **43.8%** |
| 0.6B W4A4 | 28 | 40.1% | **60.8%** |
| 8B W4A4 | 8 | 21.4% | **11.9%** |
| 8B W4A4 | 28 | 26.1% | **45.6%** |

由此得到四条结论：

- **两个档位的排名口径相反。** 低损失档（0.6B W4A8——注意它按 0.5 nat 的判据其实已被标 `collapsed`，但损伤尚轻、逐单元挽回量仍有分辨力，排名仍以 `exempt_gain` 为准）上 `exempt_gain` 全程小胜（K=28 时 70.1% 对 67.4%）；塌坏档（0.6B W4A4）上 `solo_harm` 从 K=4 起就领先，K=28 时以 60.8% 对 40.1% 反超。8B W4A4 在 K≥12 后同样倒向 `solo_harm`（K=28 时 45.6% 对 26.1%），两个模型复现。
- **8B W4A4 的 `exempt_gain` 排序已失效**：K=16 是 29.2%，K 加到 28 反而掉到 26.1%。
- **8B W4A4 的 `solo_harm` 在小 K 为负**：K=4 时保护 4 个单元让损失上升 5.0%——塌坏态里拆掉几层可能破坏已经形成的错误平衡，小 K 在该档没有意义。
- **健康档的曲线跨语料稳定**：8B W4A8 换 4 组语料，top-8 挽回率分别是 36.6% / 38.0% / 37.2% / 36.5%。

### 近似排序的覆盖率

不精测、直接用近似分排序（`methods=("approx",)`），命中真头部的个数：

| 模型（W4A8） | top-8 | top-12 | top-28 |
| ------------ | ----- | ------ | ------ |
| 8B | 7/8 | 10/12 | 18/28 |
| 0.6B | 6/8 | 9/12 | 24/28 |

用同一排序挑 32 个精测候选后：两个模型的 top-8 与 top-12 都是满覆盖（8/8、12/12），top-28 分别为 19/28 与 26/28。

### 敏感性不是层的属性

同一模型（Qwen3-0.6B）、同一语料，只换位宽，最该保护的单元几乎全换：W4A8 与 W4A4 的 top-8 只重合 **1/8**，top-12 重合 2/12，top-28 重合 5/28。单元类型分布也随之反转（W4A8 以 `qkv` 为主，W4A4 以 `gate_up` 为主），深度分布相反（W4A8 的 top-10 集中在后层，W4A4 在前层）。**要用一份报告的结果，必须用同一个档位测出来的那份。**

唯一的跨模型稳定结论是 `o` 投影最不敏感：两个模型上 `o` 的 `exempt_gain` 与 `solo_harm` 都垫底（机制上可解释——`o` 的输出直接进入残差流并立刻过 LayerNorm，幅度偏差被归一化抹掉）。

## 读数须知

- **一切在同一标尺上**：Δlogprob，逐 token 求差后再平均。
- **σ 逐档发布**：`noise_floor.per_format` 每档各一个，旗标按"单元所在档的 σ"判读。σ 是各片 Δ 均值的**标准误**（标准差 ÷ √`noise_repeats`），与报告里的全集均值同尺度；它对两处判据同时生效——旗标阈值 `0.5σ / 2σ / −σ`，以及对账判据 `max_rel_err` 的分母 `max(|实测|, σ)`。因此调大 `noise_repeats` 不只让 σ 更稳，也会把它变小、把对账改严，可能让原判通过的档转为不通过（进而整档转全量实测）。
- **近似分要经过对账才可用**：`summary.probe` 里该档 `pass = true` 时，`approx_harm` 补齐的 `exempt_gain` 才可直接当分数用。**不通过时不是"建议降级"这么轻**：`methods` 里含 `full` 时，该档剩余单元全部转实测，不发任何近似分——报告里不会有 `approx_only` 旗标，因为根本没有补齐的分数；代价是这一档多跑 `N - probe_units - refine_units` 次实测前向。判断耗时请以这一条为准，不要按 `probe_units + refine_units` 估算。（`methods=("approx",)` 没有 `full` 腿，不补齐也不追加实测，只在 `summary.probe` 里报告"对账未通过"。）
- **单个数是相对量**：适合排序与单元间比较，不构成绝对损失预算。

## 注意事项

- **幂等**：同输入（含 seed、`nsamples`、`seq_len`、`cali_bsz`）重复调用结果一致。`output_dir` 下遗留的 `.analysis_state.json` 按输入指纹校验：匹配则续跑（已完成单元不重测），不匹配则作废重跑。指纹覆盖语料摘要、seed、档位、方法、工具与模型指纹、切分参数 `nsamples` / `seq_len` / `cali_bsz`，以及 `device` 与 `forward_fn` / `loss_fn` 两个可调用钩子的摘要——前三项决定每个缓存分数是在哪些 token 上测的，后三项决定每次前向是怎么跑的，改了都必须重测而不是续跑。钩子摘要取函数名与其源码（取不到源码时取字节码）、捕获的闭包值与绑定参数；其中闭包值与绑定参数只对 bool/int/float/complex/str/bytes/None 及由它们组成的 tuple/list/set/frozenset（含 namedtuple 等子类）取具体值，枚举成员记类型名与成员名，其它对象只记类型名（描述不了时降级为类型名，不会让调用失败）——否则 `repr` 里的内存地址会让摘要每进程都不同，续跑永远不命中。钩子若依赖模块级变量、或被捕获对象的内容在两次 run 之间被改动，这类状态摘要看不到，换值时请自行清空 `output_dir` 下的状态文件。
- **不改模型**：分析全程不改量化位宽配置、不写 PTQ 参数目录；每档都从 checkpoint 重建模型，量化变体只存在于内存，分析结束原模型不受影响。
- **会中止的情形**（均不产出报告，仅保留 `.analysis_state.json` 供续跑）：同档 `exempt_gain` 连续 4 个或占比 ≥ 25% 低于 −σ，报 `snapshot_restore_failed`（错误码沿用历史命名，直转流程不做权重快照，此处含义是"豁免测量系统性翻转"）；单调性违例占可比对 ≥ 25%，报 `measurement_unstable`；近似阶段有 shard 在最小批大小 1 上仍放不下，报 `oom`（不降级为"覆盖部分测量集"的分数，因为近似腿必须与实测腿用同一个 token 集）。已退化档位（`all_quant_loss ≥ collapse_loss`）**先**判定再跳过负值哨兵：塌坏档的 `exempt_gain` 变负是预期现象，报的是 `collapsed` 而不是 `snapshot_restore_failed`，也不参与单调性判定。
- **单调性的方向**：检查的对象是"低精度档的伤害不低于高精度档"。`exempt_gain` 本身就是这个方向——模型被量化得越狠，把某一个单元恢复回高精度能挽回的损失越多——所以它原样参与比较，健康结果不会被判成违例。
- `all_quant_loss` 为负（量化后损失略低于噪声底）时 `completeness` 输出 `null` 而非中止，负值本身照常上报。

## 调用示例

```python
from amct_pytorch.experimental.analysis import analyze_sensitivity

report = analyze_sensitivity(
    model="/models/Qwen3-1.7B",
    data_dir="/data/wikitext2",          # 内含 eval/ *.jsonl
    output_dir="/tmp/analysis_out",
    formats=("W4A4", "W8A8"),            # 两档对比：单调性检查生效
    methods=("approx", "full"),
    device="npu:0",
)

for unit in report["units"]:
    gain = unit["scores"]["exempt_gain"]["W4A4"]
    if gain is not None and unit["advice"]["W4A4"] == "protect":
        print(f"{unit['name']}: exempt_gain={gain['value']:.4f} 建议保持高精度")
```

分析后按报告调整各模块位宽，走既有 `quantize` 流程完成量化。
