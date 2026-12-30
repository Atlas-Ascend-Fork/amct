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
 * \file mx4_up_matmul_common.h
 * \brief
 */

#ifndef M_X_4_U_P_MATMUL_COMMON_H
#define M_X_4_U_P_MATMUL_COMMON_H

#include "matmul_enums.h"

namespace Mx4UpMatmulUtils {
using TensorDataFormat = MatmulShared::TensorDataFormat;
using EmptyType = MatmulShared::EmptyType;
template <typename Ta, typename Tb>
static constexpr __aicore__ inline auto Min(Ta a, Tb b) {
    return (a < b) ? a : b;
}
template <typename Ta, typename Tb>
static constexpr __aicore__ inline auto Max(Ta a, Tb b) {
    return (a > b) ? a : b;
}
template <typename T>
static constexpr __aicore__ inline T Abs(T x) {
    return (x >= static_cast<T>(0)) ? x : (static_cast<T>(-1) * x);
}
template <uint16_t FACTOR>
static constexpr __aicore__ inline uint8_t GetBitNum() {
    switch (FACTOR) {
        case 8: return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        case 128: return 7;
        case 256: return 8;
        case 512: return 9;
        default: return 0;
    }
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilUpDivByFactor(T value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return (value + FACTOR - 1) >> bitnum;
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilAlignByFactor(T value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return CeilUpDivByFactor<FACTOR>(value) << bitnum;
}

template <uint16_t FACTOR>
static constexpr __aicore__ inline uint16_t CeilDivByFactor(const uint16_t value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return value >> bitnum;
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline T CeilDownAlignByFactor(T value) {
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return CeilDivByFactor<FACTOR>(value) << bitnum;
}

template <uint16_t FACTOR, typename T>
static constexpr __aicore__ inline uint16_t CalculateKL1BlockSize(
    uint16_t mL1BlockSize, uint16_t nL1BlockSize, uint32_t l1BlockSize) {
    uint32_t kL1ABlockSize = l1BlockSize / sizeof(T) / mL1BlockSize;
    uint32_t kL1BBlockSize = l1BlockSize / sizeof(T) / nL1BlockSize;
    uint32_t kL1BlockSize = (kL1ABlockSize < kL1BBlockSize) ? kL1ABlockSize : kL1BBlockSize;
    constexpr uint8_t bitnum = GetBitNum<FACTOR>();
    return (kL1BlockSize >> bitnum) << bitnum;
}

constexpr uint32_t EVT_A_MTE1_MTE2_0 = 0;
constexpr uint32_t EVT_A_MTE1_MTE2_1 = 1;

constexpr uint32_t EVT_B_MTE1_MTE2_0 = 2;
constexpr uint32_t EVT_B_MTE1_MTE2_1 = 3;

constexpr uint32_t EVT_C_MTE1_M_0 = EVENT_ID4;
constexpr uint32_t EVT_C_MTE1_M_1 = EVT_C_MTE1_M_0 + 1;

constexpr uint32_t EVT_C_A_MTE1_M_0 = 4;
constexpr uint32_t EVT_C_A_MTE1_M_1 = 5;

constexpr uint32_t EVT_C_B_MTE1_M_0 = 6;
constexpr uint32_t EVT_C_B_MTE1_M_1 = 7;

constexpr uint32_t EVT_FIX_M_0 = 8;
constexpr uint32_t EVT_FIX_M_1 = 9;
constexpr uint32_t EVT_FIX_M_2 = 10;
constexpr uint32_t EVT_FIX_M_3 = 11;
constexpr uint32_t EVT_A_MTE1_MTE2_GUARD_0 = 12;
constexpr uint32_t EVT_A_MTE1_MTE2_GUARD_1 = 13;
constexpr uint32_t EVT_V_MTE2_0 = 0;
constexpr uint32_t EVT_V_MTE2_1 = 1;

constexpr uint32_t EVT_V_MTE3_0 = EVENT_ID3;
constexpr uint32_t EVT_AIV_2_AIC_0 = 7;

template <typename T>
struct RecastToWorkTypeScale {
    static_assert(sizeof(T) == 0, "Unsupported current Type");
};

template <>
struct RecastToWorkTypeScale<fp8_e8m0_t> {
    using Type = uint16_t;
};

template <>
struct RecastToWorkTypeScale<EmptyType> {
    using Type = EmptyType;
};

enum class TensorDimsOrder : uint8_t { MK, KM, NK, KN, MN, NM };
enum class L1CachingMode : uint8_t { DoubleBuffer, FullCaching, PartialCaching };
enum class L2CachingMode : uint8_t { None, Full };
namespace HiddenSpace {
namespace WorkingScaleTypeSpace {
template <bool HAS_SCALE1, bool HAS_SCALE2, typename MMDescr1, typename MMDescr2>
struct GetWorkingScaleType {
    using Type = uint16_t;
};

template <typename MMDescr1, typename MMDescr2>
struct GetWorkingScaleType<true, false, MMDescr1, MMDescr2> {
    using Type = typename MMDescr1::TargetScaleType;
};

template <typename MMDescr1, typename MMDescr2>
struct GetWorkingScaleType<false, true, MMDescr1, MMDescr2> {
    using Type = typename MMDescr2::TargetScaleType;
};

template <typename MMDescr1, typename MMDescr2>
struct GetWorkingScaleType<false, false, MMDescr1, MMDescr2> {
    using Type = EmptyType;
};
} // namespace WorkingScaleTypeSpace
template <typename MMDescr1, typename MMDescr2>
using WorkingScaleType = typename WorkingScaleTypeSpace::GetWorkingScaleType<MMDescr1::HAS_SCALES, MMDescr2::HAS_SCALES,
    MMDescr1, MMDescr2>::Type;
namespace GetDescriptorByIDSpace {
constexpr uint8_t ID_NUM = 2;
template <uint8_t ID, typename MMDescr1, typename MMDescr2>
struct SelectDescrByID {
    using Descriptor = EmptyType;
};

template <typename MMDescr1, typename MMDescr2>
struct SelectDescrByID<0, MMDescr1, MMDescr2> {
    using Descriptor = MMDescr1;
};
template <typename MMDescr1, typename MMDescr2>
struct SelectDescrByID<1, MMDescr1, MMDescr2> {
    using Descriptor = MMDescr2;
};
} // namespace GetDescriptorByIDSpace
template <uint8_t ID, typename MMDescr1, typename MMDescr2>
using GetDescriptorByID = typename GetDescriptorByIDSpace::SelectDescrByID<ID, MMDescr1, MMDescr2>::Descriptor;

namespace LoadDataConfigSpace {
static constexpr uint8_t A_MAT = 0;
static constexpr uint8_t B_MAT = 1;
static constexpr uint8_t A_SCALE_MAT = 2;
static constexpr uint8_t B_SCALE_MAT = 3;
template <uint8_t MAT_TYPE, TensorDimsOrder DST_ORDER, TensorDimsOrder SRC_ORDER>
struct CheckOnValidCfg {
    template <uint8_t EXPECTED_MAT_TYPE, TensorDimsOrder EXPECTED_DST_ORDER, TensorDimsOrder EXPECTED_SRC_ORDER>
    struct CheckOnValue {
        static constexpr bool VALUE =
            (MAT_TYPE == EXPECTED_MAT_TYPE) && (EXPECTED_DST_ORDER == DST_ORDER) && (EXPECTED_SRC_ORDER == SRC_ORDER);
    };

    static constexpr bool VALUE = CheckOnValue<A_MAT, TensorDimsOrder::MK, TensorDimsOrder::MK>::VALUE ||
                                  CheckOnValue<A_MAT, TensorDimsOrder::MK, TensorDimsOrder::KM>::VALUE ||
                                  CheckOnValue<B_MAT, TensorDimsOrder::NK, TensorDimsOrder::NK>::VALUE ||
                                  CheckOnValue<B_MAT, TensorDimsOrder::NK, TensorDimsOrder::KN>::VALUE;
};

template <uint8_t MAT_TYPE, TensorDimsOrder DST_ORDER_, TensorDimsOrder SRC_ORDER_>
struct LoadDataConfig {
    static constexpr TensorDimsOrder SRC_ORDER = SRC_ORDER_;
    static constexpr TensorDimsOrder DST_ORDER = DST_ORDER_;
    static constexpr bool IS_VALID_CFG = CheckOnValidCfg<MAT_TYPE, DST_ORDER_, SRC_ORDER_>::VALUE;
    static constexpr bool USE_TRANSPOSE = (SRC_ORDER_ != DST_ORDER_);
};
} // namespace LoadDataConfigSpace
template <uint8_t MAT_TYPE, TensorDimsOrder DST_ORDER, TensorDimsOrder SRC_ORDER>
using GetLoadDataConfig = typename LoadDataConfigSpace::LoadDataConfig<MAT_TYPE, DST_ORDER, SRC_ORDER>;
} // namespace HiddenSpace

template <typename InputType, TensorDimsOrder INPUT_ORDER = TensorDimsOrder::MK,
    TensorDataFormat INPUT_FORMAT = TensorDataFormat::ND, L1CachingMode L1_MODE = L1CachingMode::DoubleBuffer,
    L2CachingMode L2_MODE = L2CachingMode::Full>
struct MatriceDescriptor {
    using Type = InputType;
    static constexpr TensorDimsOrder ORDER = INPUT_ORDER;
    static constexpr TensorDataFormat FORMAT = INPUT_FORMAT;
    static constexpr L1CachingMode L1_CACHING_MODE = L1_MODE;
    static constexpr L2CachingMode L2_CACHING_MODE = L2_MODE;
};

using EmptyMatriceDescriptor = MatriceDescriptor<EmptyType>;

template <typename ADescr, typename BDescr, typename AScaleDescr = EmptyMatriceDescriptor,
    typename BScaleDescr = EmptyMatriceDescriptor>
struct MatmulDescriptor {
    using A = ADescr;
    using B = BDescr;
    // TODO: Need support cases when A::Type and B::Type has conflicts
    using TargetType = typename A::Type;
    using AScale = AScaleDescr;
    using BScale = BScaleDescr;
    // TODO: Need support cases when AScale::Type and BScale::Type has conflicts
    using TargetScaleType = typename RecastToWorkTypeScale<typename AScaleDescr::Type>::Type;
    static constexpr bool HAS_SCALES = !(AscendC::IsSameType<typename AScale::Type, EmptyType>::value ||
                                         AscendC::IsSameType<typename BScale::Type, EmptyType>::value);
};

template <typename SrcType1, typename SrcType2>
struct WorkingType {
    using Type = uint8_t;
};

static constexpr uint8_t A_MAT = 0;
static constexpr uint8_t B_MAT = 1;
static constexpr uint8_t A_SCALE_MAT = 2;
static constexpr uint8_t B_SCALE_MAT = 3;

template <uint8_t KERNEL_MODE, typename MMDescr1, typename MMDescr2, typename OutDescr>
struct Mx4UpDescriptor {
    using GlobTargetType = typename WorkingType<typename MMDescr1::TargetType, typename MMDescr2::TargetType>::Type;
    using GlobalScaleType = HiddenSpace::WorkingScaleType<MMDescr1, MMDescr2>;

    template <uint8_t DescrID>
    using MMDescr = typename HiddenSpace::GetDescriptorByID<DescrID, MMDescr1, MMDescr2>;
    template <uint8_t DescrID>
    using ALoadDataConfig =
        typename HiddenSpace::GetLoadDataConfig<A_MAT, TensorDimsOrder::MK, MMDescr<DescrID>::A::ORDER>;
    template <uint8_t DescrID>
    using BLoadDataConfig =
        typename HiddenSpace::GetLoadDataConfig<B_MAT, TensorDimsOrder::NK, MMDescr<DescrID>::B::ORDER>;
    using OutputDescr = OutDescr;
    using OutputType = typename OutputDescr::Type;
    static constexpr uint8_t kernelMode = KERNEL_MODE;
};
static constexpr uint8_t NOT_FUSED_MODE = 0;
static constexpr uint8_t FUSED_MODE = 1;
} // namespace Mx4UpMatmulUtils
#endif // M_X_4_U_P_MATMUL_COMMON_H
