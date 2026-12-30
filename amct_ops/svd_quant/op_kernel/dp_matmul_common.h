/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file dp_matmul_common.h
 * \brief
 */

#ifndef D_P_MATMUL_COMMON_H
#define D_P_MATMUL_COMMON_H

#include "matmul_enums.h"

namespace DownProjectionUtils {
using TensorDataFormat = MatmulShared::TensorDataFormat;
using EmptyStruct = MatmulShared::EmptyType;
template <typename Ta, typename Tb>
static constexpr __aicore__ inline auto Min(Ta a, Tb b) {
    return (a < b) ? a : b;
}

template <uint16_t FACTOR>
static constexpr __aicore__ inline uint8_t GetBitNum() {
    switch (FACTOR) {
        case 8: return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return 0;
    }
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilDivUpByFactor(T value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return ((value + FACTOR - 1) >> bitnum);
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilAlignByFactor(T value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return CeilDivUpByFactor<FACTOR>(value) << bitnum;
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilAlign(const T value) {
    return ((value + FACTOR - 1) / FACTOR) * FACTOR;
}

template <uint16_t FACTOR>
static constexpr __aicore__ inline uint16_t CeilDivByFactor(const uint16_t value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return value >> bitnum;
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilDiv(const T value) {
    return value / FACTOR;
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilDownAlignByFactor(T value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return CeilDivByFactor<FACTOR>(value) << bitnum;
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilDownAlign(T value) {
    return CeilDiv<FACTOR>(value) * FACTOR;
}

static constexpr uint32_t EVT_A_MTE1_MTE2_0 = EVENT_ID3;
static constexpr uint32_t EVT_A_MTE1_MTE2_1 = EVT_A_MTE1_MTE2_0 + 1;

static constexpr uint32_t EVT_B_MTE1_MTE2_0 = EVT_A_MTE1_MTE2_0 + 2;
static constexpr uint32_t EVT_B_MTE1_MTE2_1 = EVT_A_MTE1_MTE2_0 + 3;

static constexpr uint32_t EVT_A_MTE1_M_0 = EVENT_ID3;
static constexpr uint32_t EVT_A_MTE1_M_1 = EVT_A_MTE1_M_0 + 1;

static constexpr uint32_t EVT_B_MTE1_M_0 = EVT_A_MTE1_M_0 + 2;
static constexpr uint32_t EVT_B_MTE1_M_1 = EVT_A_MTE1_M_0 + 3;

static constexpr uint32_t EVT_FIX_M_0 = EVENT_ID3;
static constexpr uint32_t EVT_FIX_M_1 = EVT_FIX_M_0 + 1;
static constexpr uint32_t EVT_FIX_M_2 = EVT_FIX_M_0 + 2;
static constexpr uint32_t EVT_FIX_M_3 = EVT_FIX_M_0 + 3;

static constexpr uint32_t EVT_AIV_2_AIC_0 = 3;
static constexpr uint32_t EVT_AIV_2_AIC_1 = EVT_AIV_2_AIC_0 + 1;
static constexpr uint32_t EVT_AIC_2_AIV_0 = EVT_AIV_2_AIC_0;
static constexpr uint32_t EVT_AIC_2_AIV_1 = EVT_AIC_2_AIV_0 + 1;
static constexpr uint32_t EVT_AIC_2_AIV_2 = EVT_AIC_2_AIV_0 + 2;
static constexpr uint32_t EVT_V_MTE3_0 = EVENT_ID3;
static constexpr uint32_t EVT_V_MTE3_1 = EVT_V_MTE3_0 + 1;
static constexpr uint32_t EVT_V_MTE2_0 = EVENT_ID3;
static constexpr uint32_t EVT_V_MTE2_1 = EVT_V_MTE2_0 + 1;

enum class DownProjectionMode : uint8_t { None, Prefill, Decode };

enum class DimOrder : uint8_t { None, MK, KM, NK, KN, MN, NM };

enum class WeightsCachingRule : uint8_t {
    FullL1Caching,    // Preffil
    PartialL1Caching, // Preffil
    NoCaching         // Decode
};

template <typename Type, DimOrder DimensionOrder = DimOrder::None,
    TensorDataFormat TensorFormat = TensorDataFormat::None>
struct MatriceDescriptor {
    static_assert(DimensionOrder != DimOrder::None, "Unknown DimOrder!!!");
    static_assert(TensorFormat != TensorDataFormat::None, "Unknown TensorDataFormat!!!");
    using DType = Type;
    static constexpr DimOrder ORDER = DimensionOrder;
    static constexpr TensorDataFormat FORMAT = TensorFormat;
};

template <typename Quantizer_ = EmptyStruct, TensorDataFormat SrcUBFormat_ = TensorDataFormat::NZ,
    typename QuantA_ = MatriceDescriptor<uint8_t>, typename ScaledA = MatriceDescriptor<uint8_t>>
struct QuantizeDescriptor {
    using Quantizer = Quantizer_;
    using QAMatriceDescriptor = QuantA_;
    using SAMatriceDescriptor = ScaledA;
    static constexpr bool CONVERT_TO_ND = (SrcUBFormat_ == TensorDataFormat::ND);
    static constexpr bool HAS_VEC_QUANTIZER = !AscendC::IsSameType<Quantizer, EmptyStruct>::value;
};

template <typename ADescr = MatriceDescriptor<half>, typename BDescr = MatriceDescriptor<half>,
    typename CDescr = MatriceDescriptor<half>, WeightsCachingRule Rule_ = WeightsCachingRule::NoCaching,
    typename QuantDescr = QuantizeDescriptor<EmptyStruct, TensorDataFormat::None>>
struct DownProjectionDescriptor {
    static_assert(
        (ADescr::ORDER == DimOrder::MK) || (ADescr::ORDER == DimOrder::KM), "Unsupported formats for ADescr!!!");
    static_assert(
        (BDescr::ORDER == DimOrder::NK) || (BDescr::ORDER == DimOrder::KN), "Unsupported formats for BDescr!!!");
    static_assert(
        (CDescr::ORDER == DimOrder::MN) || (CDescr::ORDER == DimOrder::NM), "Unsupported formats for CDescr!!!");
    using AMatriceDescriptor = ADescr;
    using BMatriceDescriptor = BDescr;
    using CMatriceDescriptor = CDescr;
    using QuantDescriptor = QuantDescr;
    static constexpr WeightsCachingRule WEIGHTS_CACHING_RULE = Rule_;
};

} // namespace DownProjectionUtils
#endif // D_P_MATMUL_COMMON_H
