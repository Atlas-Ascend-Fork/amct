# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

"""Metadata and tensor contracts for offline conversion of one logical weight."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    import torch

    from .schemes import QuantSpec


@dataclass(frozen=True)
class TensorRef:
    """A physical checkpoint tensor and an optional logical slice."""

    # 规划时用这些元数据记录源张量的读取位置和范围。
    shard: str  # 相对于 checkpoint 目录的分片路径。
    key: str  # 分片内的物理张量名。
    storage_dtype: str  # 分片头中记录的存储 dtype。
    storage_shape: tuple[int, ...]  # 切片前的完整存储形状。
    # 按维度指定整数索引或切片，空元组表示读取完整张量。
    # Inkling 的 w2_weight 按 (E, R, Cp) 堆叠多个专家，Cp 是存储列数。
    # (e, slice(None), slice(None)) 取第 e 个专家的 down_proj，得到 (R, Cp)。
    # Inkling 的 w13_weight 为 (E, 2 * R, Cp)，gate/up 按行交错。
    # (e, slice(0, None, 2), slice(None)) 取 gate_proj 的偶数行，
    # (e, slice(1, None, 2), slice(None)) 取 up_proj 的奇数行，结果均为 (R, Cp)。
    selection: tuple[int | slice, ...] = ()

    # 只根据元数据计算切片后的存储形状。整数索引移除维度，
    # 切片按选中的元素计数，省略的维度完整保留。
    # FP4 的列在此仍按打包字节计数。
    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(
            len(range(*part.indices(size)))
            for size, part in zip(
                self.storage_shape,
                (
                    *self.selection,
                    *(slice(None),) * (len(self.storage_shape) - len(self.selection)),
                ),
            )
            if isinstance(part, slice)
        )


@dataclass(frozen=True)
class WeightFormat:
    """Numerical representation after resolving the physical storage layout."""

    kind: str  # 格式类别，如 block_fp8 或 mxfp4。
    element_encoding: str  # 单个逻辑权重的数值编码，如 F8_E4M3 或 E2M1。
    block_shape: tuple[int, int] | None = (
        None  # 一个 scale 覆盖的逻辑权重块形状，无块 scale 时为 None。
    )
    scale_encoding: str | None = None  # 块 scale 的数值编码，无块 scale 时为 None。
    # plain 表示每个存储元素对应一个权重编码。
    # low_nibble_first 每字节沿输入列存两个相邻 FP4 编码，低 4 位在前，高 4 位在后。
    # row_low_nibble_first 每字节沿输出行存两个相邻有符号 INT4 编码，低 4 位在前，高 4 位在后。
    packing: str = "plain"
    # 反量化时，q 为解码后的权重值，s 为解码后的块 scale。
    # multiply 使用 q * s，reciprocal 使用 q / s。
    # amax_over_denominator 使用 q * s * (amax / outer_scale_denominator)。
    scale_rule: str = "multiply"


BF16 = WeightFormat("bf16", "BF16")
FP32 = WeightFormat("fp32", "F32")
INT8 = WeightFormat("int8", "I8", None, "BF16")
INT4 = WeightFormat("int4", "I4", None, "U64", "row_low_nibble_first")
HIFP8 = WeightFormat("hifp8", "HIF8", None, "F32")
MXFP4 = WeightFormat("mxfp4", "E2M1", (1, 32), "UE8M0", "low_nibble_first")
MXFP8 = WeightFormat("mxfp8", "F8_E4M3", (1, 32), "UE8M0")
NVFP4 = WeightFormat(
    "nvfp4", "E2M1", (1, 16), "F8_E4M3", "low_nibble_first", "amax_over_denominator"
)


@dataclass(frozen=True)
class LogicalProjection:
    """Architecture-specific mapping and exporter declarations for a projection."""

    logical_name: str  # 归一化后的逻辑权重键。
    module_role: str  # 模型中的投影角色，如 routed_experts。
    weight: TensorRef  # 主权重的源张量引用。
    format_hint: WeightFormat | None = None  # 适配器根据模型声明推断的候选格式。
    auxiliary: Mapping[str, TensorRef | None] = field(
        default_factory=dict
    )  # 按逻辑角色索引的辅助张量引用，缺失项可记为 None。
    evidence: tuple[str, ...] = ()  # 支持源格式识别的配置或张量元数据。
    expected_shape: tuple[int, int] | None = None  # 模型结构给出的预期二维逻辑形状。
    problem: str = ""  # 适配器发现的问题，空字符串表示未发现问题。


@dataclass(frozen=True)
class WeightReadPlan:
    # 描述单个逻辑权重从 checkpoint 读取所需的信息，依赖均已校验。
    logical_name: str  # 与部署配置关联的逻辑权重键。
    logical_shape: tuple[int, int]  # 解包后的二维权重形状。
    module_role: str  # 源适配器标记的投影角色。
    source_format: WeightFormat  # 公共校验确认的源格式。
    weight: TensorRef  # 主权重的已校验引用。
    auxiliary: Mapping[str, TensorRef]  # 按逻辑角色索引的已校验辅助张量引用。
    evidence: tuple[str, ...]  # 源格式识别和校验的依据。


_T = TypeVar("_T")

# 公共量化 scale 后缀常量，供 config_source_layout 与 source_checkpoint 共用。
SCALE_SUFFIXES = (".scale", ".weight_scale", ".weight_scale_inv", ".weight_scale_2")


def unconsumed_tensors(
    physical: Mapping[str, _T], reads: Iterable[WeightReadPlan]
) -> dict[str, _T]:
    """Apply the same physical-key partition to shard names and source headers."""
    consumed = {
        ref.key for read in reads for ref in (read.weight, *read.auxiliary.values())
    }
    return {key: value for key, value in physical.items() if key not in consumed}


@dataclass(frozen=True)
class SourceCheckpointPlan:
    # 汇总一个源 checkpoint 的逻辑权重读取计划和识别诊断。
    source_id: str  # 根据配置、量化 sidecar 和分片索引计算的标识。
    weights: Mapping[str, WeightReadPlan]  # 按逻辑权重键索引的读取计划。
    diagnostics: Mapping[str, str]  # 按相关键记录的源权重读取或识别问题。
    # 未被主权重或辅助引用消费的物理张量，保留原始文件头用于写出校验。
    passthrough_tensors: Mapping[str, TensorRef] = field(default_factory=dict)


@dataclass(frozen=True)
class TensorOutput:
    # 约定单个输出张量的键、dtype 和形状，用于执行结果校验。
    key: str  # 输出 checkpoint 中的张量键。
    dtype: str  # 输出张量的存储 dtype。
    shape: tuple[int, ...]  # 输出张量的存储形状，打包权重按存储元素计数。


@dataclass(frozen=True)
class WeightConversionJob:
    # 描述单个逻辑权重的转换任务，包括源读取计划、目标和执行路径。
    source: WeightReadPlan  # 读取主权重及其辅助张量所需的计划。
    target_format: WeightFormat  # 转换完成后应得到的权重格式。
    quant_spec: QuantSpec | None  # 部署选择的量化规格，可省略。
    steps: tuple[str, ...]  # 按执行顺序排列的转换边 ID，零跳路径为空元组。
    output: Mapping[
        str, TensorOutput
    ]  # 按 weight、block_scale 等逻辑角色索引的输出规格。
    # Corresponding output rows in these groups share a HiFP8 scale.
    hifp8_groups: int = 1


@dataclass(frozen=True)
class WeightPayload:
    # 承载当前转换阶段已加载或生成的主权重与辅助张量。
    weight: torch.Tensor  # 当前转换阶段的主权重张量，可为打包或浮点数据。
    # 当前转换阶段的辅助张量，按 block_scale 等逻辑角色索引。
    auxiliary: Mapping[str, torch.Tensor] = field(default_factory=dict)
