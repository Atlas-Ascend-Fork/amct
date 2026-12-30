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
 * \file dp_matmul_prefill.h
 * \brief
 */

#ifndef D_P_MATMUL_PREFILL_H
#define D_P_MATMUL_PREFILL_H

#include "dp_matmul_common.h"
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"

namespace DPQMatmulPrefill {
using namespace AscendC;
using namespace DownProjectionUtils;

#define DPQ_TYPENAMES_INITIALISATION typename Descr
#define DPQ_TYPENAMES_USE DPMatmul<Descr>

template <DPQ_TYPENAMES_INITIALISATION>
class DPMatmul {
private:
    using AType = typename Descr::AMatriceDescriptor::DType;
    using BType = typename Descr::BMatriceDescriptor::DType;
    using CType = typename Descr::CMatriceDescriptor::DType;
    using Quantiser = typename Descr::QuantDescriptor::Quantizer;

public:
    __aicore__ inline DPMatmul(TPipe *pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(__gm__ uint8_t *a, __gm__ uint8_t *b, __gm__ uint8_t *c, __gm__ uint8_t *quantedA,
        __gm__ uint8_t *scaledA, __gm__ uint8_t *workspace, const DPMatmulTilingData *tilingData) {
        nSize = tilingData->nSize;
        kSize = tilingData->kSize;
        bL1CacheBlockSize = nSize * K_L1_BLOCK_SIZE * sizeof(AType);
        bL1CacheBlocksNum = (NUM_WEIGHTS_BLOCKS * MAX_L1_LOADED_BLOCK) / bL1CacheBlockSize;
        if ASCEND_IS_AIV {
            subBlockIdx = GetSubBlockIdx();
        }
        kBlocksOffset = 0;
        kBlocksNum = CeilAlign<K_L1_BLOCK_SIZE>(kSize) / K_L1_BLOCK_SIZE;
        kShiftIterValue = Min(bL1CacheBlocksNum, kBlocksNum);
        l1Size = tilingData->l1Size;
        l0ASize = tilingData->l0ASize;
        l0BSize = tilingData->l0BSize;
        l0CSize = tilingData->l0CSize;
        mOffset = 0;
        mGlobalSize = 0;
        aGm.SetGlobalBuffer((__gm__ AType *)a);
        aGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        bGm.SetGlobalBuffer((__gm__ BType *)b);

        if constexpr (Descr::WEIGHTS_CACHING_RULE == WeightsCachingRule::FullL1Caching) {
            bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        cGm.SetGlobalBuffer((__gm__ CType *)c, tilingData->mSize * tilingData->nSize);
        cGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
            quantedAGm.SetGlobalBuffer((__gm__ uint8_t *)quantedA, tilingData->mSize * tilingData->kSize / 2);
            scaledAGm.SetGlobalBuffer((__gm__ uint16_t *)scaledA);
        }
        pipe_->InitBuffer(l1Buf, tilingData->l1Size);
        pipe_->InitBuffer(l0ABuf, tilingData->l0ASize);
        pipe_->InitBuffer(l0BBuf, tilingData->l0BSize);
        pipe_->InitBuffer(l0CBuf, tilingData->l0CSize);
        pipe_->InitBuffer(ubBuf, 248 * 1024);
    }

    __aicore__ inline void Process(const uint64_t mBegin, const uint64_t mEnd, const uint64_t mGlobalSize_) {
        uint32_t mSize = static_cast<uint32_t>(mEnd - mBegin);
        mOffset = mBegin;
        mGlobalSize = mGlobalSize_;
        AllocTensors(mSize);
        ppCubeVecFactor = 0;
        SetAtomicNone();
        if ASCEND_IS_AIC {
            InitDPMatmulCube();
            ProcessImplCube(mSize);
            FinaliseDPMatmulCube();
        } else {
            InitDPMatmulVec();
            ProcessImplVec(mSize);
            FinaliseDPMatmulVec();
        }
    }

private:
    static constexpr uint16_t L2_CACHE_LINE_SIZE = 256;
    static constexpr uint16_t L2_CACHE_LINE_SIZE_BY_A = L2_CACHE_LINE_SIZE / sizeof(AType);
    static constexpr uint16_t L2_CACHE_LINE_SIZE_BY_B = L2_CACHE_LINE_SIZE / sizeof(BType);
    static constexpr uint16_t L2_CACHE_LINE_SIZE_BY_C = L2_CACHE_LINE_SIZE / sizeof(CType);
    static constexpr uint32_t MAX_L1_LOADED_BLOCK = 64 * 1024;
    static constexpr uint16_t TARGET_M_L0_BLOCK_SIZE = 128;
    static constexpr uint16_t TARGET_N_L0_BLOCK_SIZE = 128;
    static constexpr uint32_t L1_SIZE = 512 * 1024;
    static constexpr uint16_t M0_FACTOR32 = 16;
    static constexpr uint16_t N0_FACTOR32 = 16;
    static constexpr uint16_t K0_FACTOR32 = 32 / sizeof(AType);
    static constexpr uint16_t M_L1_BLOCK_SIZE = 2 * TARGET_M_L0_BLOCK_SIZE;
    static constexpr uint16_t K_L1_BLOCK_SIZE =
        (((MAX_L1_LOADED_BLOCK / sizeof(AType)) / M_L1_BLOCK_SIZE) / K0_FACTOR32) * K0_FACTOR32;
    static constexpr uint16_t NUM_ACTIVATIONS_BLOCKS = 2;
    static constexpr uint16_t NUM_WEIGHTS_BLOCKS =
        (L1_SIZE - NUM_ACTIVATIONS_BLOCKS * MAX_L1_LOADED_BLOCK) / MAX_L1_LOADED_BLOCK;

private:
    __aicore__ inline void AllocTensors(const uint32_t mSize);

    __aicore__ inline void ProcessImplCube(const uint32_t mSize);

    __aicore__ inline void ProcessImplCubeFullL1Cached(const uint32_t mSize);

    __aicore__ inline void ProcessImplCubePartialL1Caching(const uint32_t mSize);

    __aicore__ inline void ProcessImplVec(const uint32_t mSize);

    __aicore__ inline void ProcessImplVecPrefill(const uint32_t mSize);

    __aicore__ inline void CallKLoopSingleATensorVec(const uint32_t mLocalBegin, const uint32_t mLocalSize);

    __aicore__ inline void CallKLoopTwoATensorsVec(const uint32_t mLocalBegin1, const uint32_t mLocalSize1,
        const uint32_t mLocalBegin2, const uint32_t mLocalSize2);

    template <bool IS_TAIL_BLOCK>
    __aicore__ inline void CallKLoopSingleATensor(const uint32_t mLocalBegin, const uint32_t mLocalSize);

    template <bool IS_THREE_BLOCKS>
    __aicore__ inline void CallKLoopTwoATensors(const uint32_t mLocalBegin1, const uint32_t mLocalSize1,
        const uint32_t mLocalBegin2, const uint32_t mLocalSize2);

    __aicore__ inline void GetAL1Tensor(const LocalTensor<AType> &aL1Tensor, const uint32_t mLocalBegin,
        const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize);

    __aicore__ inline auto GetBL1Tensor(const uint32_t kLocalBegin, const uint32_t kLocalSize);

    __aicore__ inline auto GetBL1Tensor(
        const uint32_t kLocalBegin, const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize);

    __aicore__ inline void LoadBL1Tensor(const LocalTensor<AType> &bL1Tensor, const uint32_t kLocalBegin,
        const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize);

    __aicore__ inline void QuantCalc(
        const uint32_t mLocalBegin, const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize);

    __aicore__ inline void Calculate4x1Matmuls(const LocalTensor<AType> &aL1Tensor1,
        const LocalTensor<AType> &aL1Tensor2, const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalBegin1,
        const uint32_t mLocalSize1, const uint32_t mLocalBegin2, const uint32_t mLocalSize2, const uint32_t kLocalBegin,
        const uint32_t kLocalSize, const bool kIsFirstIter, const bool kIsLastIter);

    __aicore__ inline void Calculate3x1Matmuls(const LocalTensor<AType> &aL1Tensor1,
        const LocalTensor<AType> &aL1Tensor2, const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalBegin1,
        const uint32_t mLocalSize1, const uint32_t mLocalBegin2, const uint32_t mLocalSize2, const uint32_t kLocalBegin,
        const uint32_t kLocalSize, const bool kIsFirstIter, const bool kIsLastIter);

    __aicore__ inline void Calculate2x1Matmuls(const LocalTensor<AType> &aL1Tensor, const LocalTensor<AType> &bL1Tensor,
        const uint32_t mLocalBegin, const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize,
        const bool kIsFirstIter, const bool kIsLastIter, const uint32_t evtAMte2);

    __aicore__ inline void Calculate1x1Matmuls(const LocalTensor<AType> &aL1Tensor, const LocalTensor<AType> &bL1Tensor,
        const uint32_t mLocalBegin, const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize,
        const bool kIsFirstIter, const bool kIsLastIter, const uint32_t evtAMte2);

    __aicore__ inline void LoadBToL0B(const LocalTensor<AType> &bL0BTensor, const LocalTensor<AType> &bL1Tensor,
        const uint32_t kLocalBegin, const uint32_t kLocalSize);

    __aicore__ inline void LoadBToL0B(const LocalTensor<AType> &bL0BTensor, const LocalTensor<AType> &bL1Tensor,
        const uint32_t kLocalBegin, const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize,
        const uint32_t kL1Size, const uint32_t nL1Size);

    __aicore__ inline void LoadAToL0A(const LocalTensor<AType> &a1L0ATensor, const LocalTensor<AType> &aL1Tensor1,
        const uint32_t mL0Begin, const uint32_t mL0Size, const uint32_t kLocalSize, const uint32_t mL1LocalSize);

    __aicore__ inline void LoadAToL0A(const LocalTensor<AType> &aL0ATensor, const LocalTensor<AType> &aL1Tensor,
        const uint32_t mL0Begin, const uint32_t mL0Size, const uint32_t kLocalBegin, const uint32_t kLocalSize,
        const uint32_t mL1LocalSize);

    __aicore__ inline void MmadCall(const LocalTensor<float> &cL0CTensor4, const LocalTensor<AType> &aL0ATensor2,
        const LocalTensor<AType> &bL0BTensor, const uint32_t mL0Size, const uint32_t kL0Size, const bool isZeroInit);

    __aicore__ inline void MmadCall(const LocalTensor<float> &cL0CTensor, const LocalTensor<AType> &aL0ATensor,
        const LocalTensor<AType> &bL0BTensor, const uint32_t mL0Size, const uint32_t kL0Size, const uint32_t nL0Size,
        const bool isZeroInit);

    __aicore__ inline void StoreResultNew(
        const LocalTensor<float> &cL0CTensor, const uint32_t mL0Begin, const uint32_t mL0Size);

    __aicore__ inline void StoreResultNew(const LocalTensor<float> &cL0CTensor, const uint32_t mL0Begin,
        const uint32_t mL0Size, const uint32_t nL0Begin, const uint32_t nL0Size);

    __aicore__ inline void InitDPMatmulCube();

    __aicore__ inline void FinaliseDPMatmulCube();

    __aicore__ inline void InitDPMatmulVec();

    __aicore__ inline void FinaliseDPMatmulVec();

    __aicore__ inline void SendAToUB(const LocalTensor<AType> &aL1Tensor, const uint32_t mLocalBegin,
        const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize);

private:
    TPipe *pipe_;
    GlobalTensor<AType> aGm;
    GlobalTensor<BType> bGm;
    GlobalTensor<CType> cGm;
    GlobalTensor<uint8_t> quantedAGm;
    GlobalTensor<uint16_t> scaledAGm;
    GlobalTensor<float> partialCAGm;
    LocalTensor<AType> a1L1Tensor, a2L1Tensor, bL1Cache, a1UBTensor, a2UBTensor, b1L1Tensor, b2L1Tensor;
    LocalTensor<uint8_t> qA1UBTensor, qA2UBTensor;
    LocalTensor<uint16_t> sA1UBTensor, sA2UBTensor;
    LocalTensor<AType> a1L0ATensor, a2L0ATensor, b1L0BTensor, b2L0BTensor;
    LocalTensor<float> c1L0CTensor, c2L0CTensor, c3L0CTensor, c4L0CTensor, c1234L0CTensor;
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0ABuf;
    TBuf<TPosition::B2> l0BBuf;
    TBuf<TPosition::CO1> l0CBuf;
    TBuf<TPosition::VECCALC> ubBuf;
    Quantiser quantiser;

    uint32_t nSize, kSize, kExtendedSizeM0;
    uint32_t l1Size, l0ASize, l0BSize, l0CSize;
    uint32_t ppAL1Factor, ppCL0CFactor, ppMFactor, ppBL1Factor, ppAMFactor, ppBMFactor, ppCubeVecFactor, kBlocksNum,
        kBlocksOffset, kShiftIterValue;
    bool isWeightsFullL1Cached, isLoadingBMode;
    uint32_t b1L1Size, b2L1Size, bL1Size, a1L1Size, a2L1Size, aL1Size;
    uint32_t mL1BlocksNum, mL1BlockSize, mL1TailSize, aKL1Size, a1KL1Size, a2KL1Size, a12L0ASize, b12L0BSize,
        c1234L0CSize, bL1CacheBlockSize, bL1CacheBlocksNum, bL1CacheIdx, bL1CacheCounter, subBlockIdx;
    uint32_t nCoreIdx, nCoreNum, kCoreIdx, kCoreNum, kCoreBlocksNum, nCoreBlocksNum;
    uint64_t mOffset, mGlobalSize;
};

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplCube(const uint32_t mSize) {
    if constexpr (Descr::WEIGHTS_CACHING_RULE == WeightsCachingRule::FullL1Caching) {
        ProcessImplCubeFullL1Cached(mSize);
    } else if constexpr (Descr::WEIGHTS_CACHING_RULE == WeightsCachingRule::PartialL1Caching) {
        ProcessImplCubePartialL1Caching(mSize);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplVec(const uint32_t mSize) {
    if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
        ProcessImplVecPrefill(mSize);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplVecPrefill(const uint32_t mSize) {
    constexpr uint32_t WIDE_M_L1_BLOCK_SIZE = 4 * TARGET_M_L0_BLOCK_SIZE;
    const uint32_t mTotalL1NumBlocks = CeilAlign<TARGET_M_L0_BLOCK_SIZE>(mSize) / TARGET_M_L0_BLOCK_SIZE;
    const uint32_t nonTailMSize = ((mTotalL1NumBlocks >> 2) << 2) * TARGET_M_L0_BLOCK_SIZE;
    const uint32_t nonTailTotalMSize = Min(nonTailMSize, mSize);
    const uint32_t tailML1NumBlocks = mTotalL1NumBlocks % 4;
    for (uint32_t mLocalBeginIdx = 0; mLocalBeginIdx < nonTailTotalMSize; mLocalBeginIdx += WIDE_M_L1_BLOCK_SIZE) {
        const uint32_t mLocalBegin1 = mLocalBeginIdx;
        const uint32_t mLocalEnd1 = mLocalBegin1 + M_L1_BLOCK_SIZE;
        const uint32_t mLocalBegin2 = mLocalEnd1;
        const uint32_t mLocalEnd2 = Min(mLocalBegin2 + M_L1_BLOCK_SIZE, mSize);
        const uint16_t mLocalSize1 = static_cast<uint16_t>(mLocalEnd1 - mLocalBegin1);
        const uint16_t mLocalSize2 = static_cast<uint16_t>(mLocalEnd2 - mLocalBegin2);
        CallKLoopTwoATensorsVec(mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2);
        kBlocksOffset = (kBlocksNum + kBlocksOffset - kShiftIterValue) % kBlocksNum;
    }
    if (tailML1NumBlocks != 0) {
        if (tailML1NumBlocks == 3) {
            uint32_t mLocalBegin = nonTailTotalMSize;
            uint32_t mLocalEnd = mSize;
            const uint32_t mLocalBegin1 = nonTailTotalMSize;
            const uint32_t mLocalEnd1 = mLocalBegin1 + M_L1_BLOCK_SIZE;
            const uint32_t mLocalBegin2 = mLocalEnd1;
            const uint32_t mLocalEnd2 = mSize;
            const uint16_t mLocalSize1 = static_cast<uint16_t>(mLocalEnd1 - mLocalBegin1);
            const uint16_t mLocalSize2 = static_cast<uint16_t>(mLocalEnd2 - mLocalBegin2);
            CallKLoopTwoATensorsVec(mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2);
        } else {
            const uint32_t mLocalBegin = nonTailTotalMSize;
            const uint32_t mLocalEnd = mSize;
            const uint16_t mLocalSize = static_cast<uint16_t>(mLocalEnd - mLocalBegin);
            CallKLoopSingleATensorVec(mLocalBegin, mLocalSize);
        }
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplCubeFullL1Cached(const uint32_t mSize) {
    constexpr uint32_t WIDE_M_L1_BLOCK_SIZE = 4 * TARGET_M_L0_BLOCK_SIZE;
    const uint32_t mTotalL1NumBlocks = CeilAlign<TARGET_M_L0_BLOCK_SIZE>(mSize) / TARGET_M_L0_BLOCK_SIZE;
    const uint32_t nonTailMSize = ((mTotalL1NumBlocks >> 2) << 2) * TARGET_M_L0_BLOCK_SIZE;
    const uint32_t nonTailTotalMSize = Min(nonTailMSize, mSize);
    const uint32_t tailML1NumBlocks = mTotalL1NumBlocks % 4;
    isLoadingBMode = true;
    for (uint32_t mLocalBeginIdx = 0; mLocalBeginIdx < nonTailTotalMSize; mLocalBeginIdx += WIDE_M_L1_BLOCK_SIZE) {
        const uint32_t mLocalBegin1 = mLocalBeginIdx;
        const uint32_t mLocalEnd1 = mLocalBegin1 + M_L1_BLOCK_SIZE;
        const uint32_t mLocalBegin2 = mLocalEnd1;
        const uint32_t mLocalEnd2 = Min(mLocalBegin2 + M_L1_BLOCK_SIZE, mSize);
        const uint16_t mLocalSize1 = static_cast<uint16_t>(mLocalEnd1 - mLocalBegin1);
        const uint16_t mLocalSize2 = static_cast<uint16_t>(mLocalEnd2 - mLocalBegin2);

        CallKLoopTwoATensors<false>(mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2);
        isLoadingBMode = false;
    }
    if (tailML1NumBlocks != 0) {
        if (tailML1NumBlocks == 3) {
            uint32_t mLocalBegin = nonTailTotalMSize;
            uint32_t mLocalEnd = mSize;
            const uint32_t mLocalBegin1 = nonTailTotalMSize;
            const uint32_t mLocalEnd1 = mLocalBegin1 + M_L1_BLOCK_SIZE;
            const uint32_t mLocalBegin2 = mLocalEnd1;
            const uint32_t mLocalEnd2 = mSize;
            const uint16_t mLocalSize1 = static_cast<uint16_t>(mLocalEnd1 - mLocalBegin1);
            const uint16_t mLocalSize2 = static_cast<uint16_t>(mLocalEnd2 - mLocalBegin2);
            CallKLoopTwoATensors<true>(mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2);
        } else {
            const uint32_t mLocalBegin = nonTailTotalMSize;
            const uint32_t mLocalEnd = mSize;
            const uint16_t mLocalSize = static_cast<uint16_t>(mLocalEnd - mLocalBegin);
            if (tailML1NumBlocks == 2) {
                CallKLoopSingleATensor<false>(mLocalBegin, mLocalSize);
            } else {
                CallKLoopSingleATensor<true>(mLocalBegin, mLocalSize);
            }
        }
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplCubePartialL1Caching(const uint32_t mSize) {
    constexpr uint32_t WIDE_M_L1_BLOCK_SIZE = 4 * TARGET_M_L0_BLOCK_SIZE;
    const uint32_t mTotalL1NumBlocks = CeilAlign<TARGET_M_L0_BLOCK_SIZE>(mSize) / TARGET_M_L0_BLOCK_SIZE;
    const uint32_t nonTailMSize = ((mTotalL1NumBlocks >> 2) << 2) * TARGET_M_L0_BLOCK_SIZE;
    const uint32_t nonTailTotalMSize = Min(nonTailMSize, mSize);
    const uint32_t tailML1NumBlocks = mTotalL1NumBlocks % 4;
    bL1CacheCounter = 0;
    bL1CacheIdx = 0;

    for (uint32_t mLocalBeginIdx = 0; mLocalBeginIdx < nonTailTotalMSize; mLocalBeginIdx += WIDE_M_L1_BLOCK_SIZE) {
        const uint32_t mLocalBegin1 = mLocalBeginIdx;
        const uint32_t mLocalEnd1 = mLocalBegin1 + M_L1_BLOCK_SIZE;
        const uint32_t mLocalBegin2 = mLocalEnd1;
        const uint32_t mLocalEnd2 = Min(mLocalBegin2 + M_L1_BLOCK_SIZE, mSize);
        const uint16_t mLocalSize1 = static_cast<uint16_t>(mLocalEnd1 - mLocalBegin1);
        const uint16_t mLocalSize2 = static_cast<uint16_t>(mLocalEnd2 - mLocalBegin2);
        CallKLoopTwoATensors<false>(mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2);
        kBlocksOffset = (kBlocksNum + kBlocksOffset - kShiftIterValue) % kBlocksNum;
        bL1CacheIdx = (bL1CacheBlocksNum + bL1CacheIdx - kShiftIterValue) % bL1CacheBlocksNum;
        bL1CacheCounter = kShiftIterValue;
    }
    if (tailML1NumBlocks != 0) {
        if (tailML1NumBlocks == 3) {
            uint32_t mLocalBegin = nonTailTotalMSize;
            uint32_t mLocalEnd = mSize;
            const uint32_t mLocalBegin1 = nonTailTotalMSize;
            const uint32_t mLocalEnd1 = mLocalBegin1 + M_L1_BLOCK_SIZE;
            const uint32_t mLocalBegin2 = mLocalEnd1;
            const uint32_t mLocalEnd2 = mSize;
            const uint16_t mLocalSize1 = static_cast<uint16_t>(mLocalEnd1 - mLocalBegin1);
            const uint16_t mLocalSize2 = static_cast<uint16_t>(mLocalEnd2 - mLocalBegin2);
            CallKLoopTwoATensors<true>(mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2);
        } else {
            const uint32_t mLocalBegin = nonTailTotalMSize;
            const uint32_t mLocalEnd = mSize;
            const uint16_t mLocalSize = static_cast<uint16_t>(mLocalEnd - mLocalBegin);
            if (tailML1NumBlocks == 2) {
                CallKLoopSingleATensor<false>(mLocalBegin, mLocalSize);
            } else {
                CallKLoopSingleATensor<true>(mLocalBegin, mLocalSize);
            }
        }
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::QuantCalc(
    const uint32_t mLocalBegin, const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize) {
    const uint32_t targetSrcBlockId = ppCubeVecFactor / 2;
    const uint32_t targetSubBlock = ppCubeVecFactor % 2;
    using QADescr = typename Descr::QuantDescriptor::QAMatriceDescriptor;
    using SADescr = typename Descr::QuantDescriptor::SAMatriceDescriptor;
    using DstQAType = typename QADescr::DType;
    using DstSAType = typename SADescr::DType;
    static_assert(IsSameType<DstQAType, fp4x2_e2m1_t>::value,
        "Does not support another Quant output type for exception fp4x2_e2m1_t!!!");
    static_assert(IsSameType<DstSAType, fp8_e8m0_t>::value,
        "Does not support another Scale output type for exception fp8_e8m0_t!!!");
    using DstQWType = uint8_t;
    using DstSWType = uint16_t;
    static_assert(
        QADescr::ORDER == DimOrder::MN, "Incorrect DimOrder for QuantedA destination tensor! Support only MN!");
    static_assert(
        SADescr::ORDER == DimOrder::MN, "Incorrect DimOrder for ScaledA destination tensor! Support only MN!");
    if (subBlockIdx == targetSubBlock) {
        const uint32_t evtVMTe3 = EVT_V_MTE3_0 + targetSrcBlockId;
        LocalTensor<AType> &aUBTensor = (targetSrcBlockId == 0) ? a1UBTensor : a2UBTensor;
        LocalTensor<DstQWType> &qAUBTensor = (targetSrcBlockId == 0) ? qA1UBTensor : qA2UBTensor;
        LocalTensor<DstSWType> &sAUBTensor = (targetSrcBlockId == 0) ? sA1UBTensor : sA2UBTensor;
        LocalTensor<uint8_t> sAUBTensorU8 = sAUBTensor.ReinterpretCast<uint8_t>();
        wait_intra_block(PIPE_V, EVT_AIC_2_AIV_0 + targetSrcBlockId);
        WaitFlag<HardEvent::MTE3_V>(evtVMTe3);
        const uint16_t mLocalSizeAligned = CeilAlignByFactor<M0_FACTOR32>(mLocalSize);
        quantiser.QuantizeB16NzToB4Nz(aUBTensor, qAUBTensor, sAUBTensorU8, mLocalSizeAligned, kLocalSize);
        set_intra_block(PIPE_V, EVT_AIV_2_AIC_0 + targetSrcBlockId);
        SetFlag<HardEvent::V_MTE3>(evtVMTe3);
        WaitFlag<HardEvent::V_MTE3>(evtVMTe3);
        uint32_t dstKSize = kLocalSize;
        uint32_t dstKGmSize = kSize;
        uint32_t dstKBegin = kLocalBegin;
        if constexpr (IsSameType<DstQAType, fp4x2_e2m1_t>::value) {
            dstKSize = (dstKSize + 1) / 2;
            dstKGmSize = (dstKGmSize + 1) / 2;
            dstKBegin = dstKBegin / 2;
        }
        constexpr uint16_t K0_QA_TENSOR = 32 / sizeof(DstQWType);
        const uint32_t dstKSizeAligned = CeilAlignByFactor<K0_QA_TENSOR>(dstKSize);
        if constexpr (QADescr::FORMAT == TensorDataFormat::ND) {
            const uint64_t dstGmOffset = (mLocalBegin + mOffset) * dstKGmSize + dstKBegin;
            DataCopyParams dcp = {static_cast<uint16_t>(mLocalSize),
                static_cast<uint16_t>(dstKSize * sizeof(DstQWType) / 32), 0,
                static_cast<uint16_t>((dstKGmSize - dstKSize) * sizeof(DstQWType) / 32)};
            DataCopy(quantedAGm[dstGmOffset], qAUBTensor, dcp);
        } else if constexpr (QADescr::FORMAT == TensorDataFormat::NZ) {
            const uint16_t numBlocks = dstKSize / K0_QA_TENSOR;
            const uint64_t dstGmOffset =
                (dstKBegin / K0_QA_TENSOR) * (mGlobalSize * K0_QA_TENSOR) + (mLocalBegin + mOffset) * K0_QA_TENSOR;
            // DataCopyParams strides are 16-bit (in 32-byte units): the NZ inter-block GM
            // stride (mGlobalSize - mLocalSize) overflows uint16_t once the total row count
            // (batchSize * M) exceeds 65535 + mLocalSize. DataCopyPad takes the GM stride in
            // bytes with a 64-bit field, keeping the single multi-burst copy (UB stride stays
            // in 32-byte units and is tiny).
            DataCopyExtParams dcpPad;
            dcpPad.blockCount = numBlocks;
            dcpPad.blockLen = mLocalSize * K0_QA_TENSOR * sizeof(DstQWType);
            dcpPad.srcStride = (mLocalSizeAligned - mLocalSize) * K0_QA_TENSOR * sizeof(DstQWType) / 32;
            dcpPad.dstStride = (mGlobalSize - mLocalSize) * K0_QA_TENSOR * sizeof(DstQWType);
            DataCopyPad(quantedAGm[dstGmOffset], qAUBTensor, dcpPad);
            if (dstKSize != dstKSizeAligned) {
                const uint16_t kTailSize = dstKSize % K0_QA_TENSOR;
                DataCopyExtParams dcpTail;
                dcpTail.blockCount = mLocalSize;
                dcpTail.blockLen = kTailSize * sizeof(DstQWType);
                dcpTail.srcStride = 0;
                dcpTail.dstStride = (dstKSizeAligned - dstKSize) * sizeof(DstQWType);
                const uint64_t dstGmTailOffset =
                    ((dstKBegin + dstKSize) / K0_QA_TENSOR) * (mGlobalSize * K0_QA_TENSOR) +
                    (mLocalBegin + mOffset) * K0_QA_TENSOR;
                DataCopyPad(quantedAGm[dstGmTailOffset],
                    qAUBTensor[(dstKSize / K0_QA_TENSOR) * mLocalSizeAligned * K0_QA_TENSOR], dcpTail);
            }
        }
        if constexpr (SADescr::FORMAT == TensorDataFormat::Custom) {
            DataCopyExtParams dcpScales;
            dcpScales.blockCount = CeilDivUpByFactor<K0_QA_TENSOR>(dstKSize);
            dcpScales.blockLen = mLocalSize * sizeof(DstSWType);
            dcpScales.srcStride = 0;
            dcpScales.dstStride = (mGlobalSize - mLocalSize) * sizeof(DstSWType);
            DataCopyPad(
                scaledAGm[(dstKBegin / K0_QA_TENSOR) * mGlobalSize + mLocalBegin + mOffset], sAUBTensor, dcpScales);
        } else {
            static_assert(SADescr::FORMAT == TensorDataFormat::Custom,
                "Unsupported Tensor format of A scales, for exception Custom!");
        }
        // TODO Scales saving
        SetFlag<HardEvent::MTE3_V>(evtVMTe3);
    }
    ppCubeVecFactor = (ppCubeVecFactor + 1) % 4;
}

template <DPQ_TYPENAMES_INITIALISATION>
template <bool IS_SINGLE_BLOCK>
__aicore__ inline void DPQ_TYPENAMES_USE::CallKLoopSingleATensor(
    const uint32_t mLocalBegin, const uint32_t mLocalSize) {
    for (uint32_t kBlockIdx = 0; kBlockIdx < kBlocksNum; kBlockIdx++) {
        const uint32_t kFinalyIdx = (kBlockIdx + kBlocksOffset) % kBlocksNum;
        const uint32_t kLocalBegin = kFinalyIdx * K_L1_BLOCK_SIZE;
        const uint32_t kLocalEnd = Min(kLocalBegin + K_L1_BLOCK_SIZE, kSize);
        const uint32_t kLocalSize = static_cast<uint16_t>(kLocalEnd - kLocalBegin);
        const bool kIsFirstIter = kBlockIdx == 0;
        const bool kIsLastIter = ((kBlocksNum - 1) == kBlockIdx);
        const uint32_t evtAMte2 = EVT_A_MTE1_MTE2_0 + ppAL1Factor;
        LocalTensor<AType> &aL1Tensor = (ppAL1Factor == 0) ? a1L1Tensor : a2L1Tensor;
        if constexpr (Descr::WEIGHTS_CACHING_RULE == WeightsCachingRule::PartialL1Caching) {
            isLoadingBMode = bL1CacheCounter == 0;
        }
        if (isLoadingBMode) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }
        LocalTensor<AType> bL1Tensor = GetBL1Tensor(kLocalBegin, kLocalSize);
        if (isLoadingBMode) {
            SetFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(evtAMte2);
        GetAL1Tensor(aL1Tensor, mLocalBegin, mLocalSize, kLocalBegin, kLocalSize);
        SetFlag<HardEvent::MTE2_MTE1>(evtAMte2);
        if constexpr (IS_SINGLE_BLOCK) {
            Calculate1x1Matmuls(aL1Tensor, bL1Tensor, mLocalBegin, mLocalSize, kLocalBegin, kLocalSize, kIsFirstIter,
                kIsLastIter, evtAMte2);
        } else {
            Calculate2x1Matmuls(aL1Tensor, bL1Tensor, mLocalBegin, mLocalSize, kLocalBegin, kLocalSize, kIsFirstIter,
                kIsLastIter, evtAMte2);
        }
        ppAL1Factor = 1 - ppAL1Factor;
        ppBL1Factor = 1 - ppBL1Factor;
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::CallKLoopSingleATensorVec(
    const uint32_t mLocalBegin, const uint32_t mLocalSize) {
    for (uint32_t kBlockIdx = 0; kBlockIdx < kBlocksNum; kBlockIdx++) {
        const uint32_t kFinalyIdx = (kBlockIdx + kBlocksOffset) % kBlocksNum;
        const uint32_t kLocalBegin = kFinalyIdx * K_L1_BLOCK_SIZE;
        const uint32_t kLocalEnd = Min(kLocalBegin + K_L1_BLOCK_SIZE, kSize);
        const uint32_t kLocalSize = static_cast<uint16_t>(kLocalEnd - kLocalBegin);
        const bool kIsFirstIter = kBlockIdx == 0;
        const bool kIsLastIter = ((kBlocksNum - 1) == kBlockIdx);
        QuantCalc(mLocalBegin, mLocalSize, kLocalBegin, kLocalSize);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
template <bool IS_THREE_BLOCKS>
__aicore__ inline void DPQ_TYPENAMES_USE::CallKLoopTwoATensors(
    const uint32_t mLocalBegin1, const uint32_t mLocalSize1, const uint32_t mLocalBegin2, const uint32_t mLocalSize2) {
    for (uint32_t kBlockIdx = 0; kBlockIdx < kBlocksNum; kBlockIdx++) {
        const uint32_t kFinalyIdx = (kBlockIdx + kBlocksOffset) % kBlocksNum;
        const uint32_t kLocalBegin = kFinalyIdx * K_L1_BLOCK_SIZE;
        const uint32_t kLocalEnd = Min(kLocalBegin + K_L1_BLOCK_SIZE, kSize);
        const uint32_t kLocalSize = static_cast<uint16_t>(kLocalEnd - kLocalBegin);
        const bool kIsFirstIter = kBlockIdx == 0;
        const bool kIsLastIter = ((kBlocksNum - 1) == kBlockIdx);
        if constexpr (Descr::WEIGHTS_CACHING_RULE == WeightsCachingRule::PartialL1Caching) {
            isLoadingBMode = bL1CacheCounter == 0;
        }
        if (isLoadingBMode) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }
        LocalTensor<AType> bL1Tensor = GetBL1Tensor(kLocalBegin, kLocalSize);
        if (isLoadingBMode) {
            SetFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_0);
        GetAL1Tensor(a1L1Tensor, mLocalBegin1, mLocalSize1, kLocalBegin, kLocalSize);
        SetFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_1);
        GetAL1Tensor(a2L1Tensor, mLocalBegin2, mLocalSize2, kLocalBegin, kLocalSize);
        SetFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_1);
        if constexpr (IS_THREE_BLOCKS) {
            Calculate3x1Matmuls(a1L1Tensor, a2L1Tensor, bL1Tensor, mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2,
                kLocalBegin, kLocalSize, kIsFirstIter, kIsLastIter);
        } else {
            Calculate4x1Matmuls(a1L1Tensor, a2L1Tensor, bL1Tensor, mLocalBegin1, mLocalSize1, mLocalBegin2, mLocalSize2,
                kLocalBegin, kLocalSize, kIsFirstIter, kIsLastIter);
        }
        ppBL1Factor = 1 - ppBL1Factor;
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::CallKLoopTwoATensorsVec(
    const uint32_t mLocalBegin1, const uint32_t mLocalSize1, const uint32_t mLocalBegin2, const uint32_t mLocalSize2) {
    for (uint32_t kBlockIdx = 0; kBlockIdx < kBlocksNum; kBlockIdx++) {
        const uint32_t kFinalyIdx = (kBlockIdx + kBlocksOffset) % kBlocksNum;
        const uint32_t kLocalBegin = kFinalyIdx * K_L1_BLOCK_SIZE;
        const uint32_t kLocalEnd = Min(kLocalBegin + K_L1_BLOCK_SIZE, kSize);
        const uint32_t kLocalSize = static_cast<uint16_t>(kLocalEnd - kLocalBegin);
        const bool kIsFirstIter = kBlockIdx == 0;
        const bool kIsLastIter = ((kBlocksNum - 1) == kBlockIdx);
        QuantCalc(mLocalBegin1, mLocalSize1, kLocalBegin, kLocalSize);
        QuantCalc(mLocalBegin2, mLocalSize2, kLocalBegin, kLocalSize);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::AllocTensors(const uint32_t mSize) {
    const uint64_t weightsSize = nSize * kSize * sizeof(BType);
    const uint64_t maxL1CacheSizeForWeights = NUM_WEIGHTS_BLOCKS * MAX_L1_LOADED_BLOCK;
    isWeightsFullL1Cached = maxL1CacheSizeForWeights >= weightsSize;

    uint32_t offsetPtr = 0;

    a1L1Tensor = l1Buf.GetWithOffset<AType>(MAX_L1_LOADED_BLOCK / sizeof(AType), offsetPtr);
    offsetPtr += MAX_L1_LOADED_BLOCK;

    a2L1Tensor = l1Buf.GetWithOffset<AType>(MAX_L1_LOADED_BLOCK / sizeof(AType), offsetPtr);
    offsetPtr += MAX_L1_LOADED_BLOCK;

    bL1Cache = l1Buf.GetWithOffset<AType>(NUM_WEIGHTS_BLOCKS * MAX_L1_LOADED_BLOCK / sizeof(AType), offsetPtr);
    offsetPtr += NUM_WEIGHTS_BLOCKS * MAX_L1_LOADED_BLOCK;
    if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
        offsetPtr = 0;
        a1UBTensor = ubBuf.GetWithOffset<AType>(MAX_L1_LOADED_BLOCK / sizeof(AType), offsetPtr);
        offsetPtr += MAX_L1_LOADED_BLOCK;
        a2UBTensor = ubBuf.GetWithOffset<AType>(MAX_L1_LOADED_BLOCK / sizeof(AType), offsetPtr);
        offsetPtr += MAX_L1_LOADED_BLOCK;
        qA1UBTensor = ubBuf.GetWithOffset<uint8_t>(MAX_L1_LOADED_BLOCK / 4, offsetPtr);
        offsetPtr += MAX_L1_LOADED_BLOCK / 4;
        qA2UBTensor = ubBuf.GetWithOffset<uint8_t>(MAX_L1_LOADED_BLOCK / 4, offsetPtr);
        offsetPtr += MAX_L1_LOADED_BLOCK / 4;
        constexpr uint32_t SCALES_BUFFER_SIZE = M_L1_BLOCK_SIZE * (K_L1_BLOCK_SIZE / 32) * sizeof(uint16_t);

        sA1UBTensor = ubBuf.GetWithOffset<uint16_t>(SCALES_BUFFER_SIZE / sizeof(uint16_t), offsetPtr);
        offsetPtr += SCALES_BUFFER_SIZE;
        sA2UBTensor = ubBuf.GetWithOffset<uint16_t>(SCALES_BUFFER_SIZE / sizeof(uint16_t), offsetPtr);
        offsetPtr += SCALES_BUFFER_SIZE;
    }

    a12L0ASize = l0ASize / 2;
    b12L0BSize = l0BSize / 2;
    c1234L0CSize = l0CSize / 4;
    offsetPtr = 0;

    a1L0ATensor = l0ABuf.GetWithOffset<AType>(a12L0ASize / sizeof(AType), offsetPtr);
    offsetPtr += a12L0ASize;

    a2L0ATensor = l0ABuf.GetWithOffset<AType>(a12L0ASize / sizeof(AType), offsetPtr);
    offsetPtr += a12L0ASize;

    offsetPtr = 0;

    b1L0BTensor = l0BBuf.GetWithOffset<BType>(b12L0BSize / sizeof(BType), offsetPtr);
    offsetPtr += b12L0BSize;

    b2L0BTensor = l0BBuf.GetWithOffset<BType>(b12L0BSize / sizeof(BType), offsetPtr);
    offsetPtr += b12L0BSize;

    offsetPtr = 0;
    c1234L0CTensor = l0CBuf.GetWithOffset<float>(l0CSize / sizeof(float), 0);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::InitDPMatmulCube() {
    SetFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_0);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_1);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_1);
    SetFlag<HardEvent::M_MTE1>(EVT_A_MTE1_M_0);
    SetFlag<HardEvent::M_MTE1>(EVT_A_MTE1_M_1);
    SetFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0);
    SetFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_1);
    SetFlag<HardEvent::FIX_M>(EVT_FIX_M_0);
    SetFlag<HardEvent::FIX_M>(EVT_FIX_M_1);
    SetFlag<HardEvent::FIX_M>(EVT_FIX_M_2);
    SetFlag<HardEvent::FIX_M>(EVT_FIX_M_3);

    ppAL1Factor = 0;
    ppBL1Factor = 0;
    ppBMFactor = 0;
    ppAMFactor = 0;
    ppCL0CFactor = 0;

    ppMFactor = 0;
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::InitDPMatmulVec() {
    if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
        SetFlag<HardEvent::MTE3_V>(EVT_V_MTE3_0);
        SetFlag<HardEvent::MTE3_V>(EVT_V_MTE3_1);
        set_intra_block(PIPE_V, EVT_AIV_2_AIC_0);
        set_intra_block(PIPE_V, EVT_AIV_2_AIC_1);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::FinaliseDPMatmulVec() {
    if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
        WaitFlag<HardEvent::MTE3_V>(EVT_V_MTE3_0);
        WaitFlag<HardEvent::MTE3_V>(EVT_V_MTE3_1);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::FinaliseDPMatmulCube() {
    WaitFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_1);
    WaitFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_1);
    WaitFlag<HardEvent::M_MTE1>(EVT_A_MTE1_M_0);
    WaitFlag<HardEvent::M_MTE1>(EVT_A_MTE1_M_1);
    WaitFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0);
    WaitFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_1);
    WaitFlag<HardEvent::FIX_M>(EVT_FIX_M_0);
    WaitFlag<HardEvent::FIX_M>(EVT_FIX_M_1);
    WaitFlag<HardEvent::FIX_M>(EVT_FIX_M_2);
    WaitFlag<HardEvent::FIX_M>(EVT_FIX_M_3);
    if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
        wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC_0);
        wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC_1);
        wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC_0 + 16);
        wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC_1 + 16);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::GetAL1Tensor(const LocalTensor<AType> &aL1Tensor, const uint32_t mLocalBegin,
    const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize) {
    using ADescr = typename Descr::AMatriceDescriptor;
    static_assert(!(ADescr::ORDER == DimOrder::KM), "DownProjection does not support Amatrice in KM format!!!");
    if constexpr (ADescr::FORMAT == TensorDataFormat::ND) {
        uint64_t gmOffset = (mLocalBegin + mOffset) * kSize + kLocalBegin;
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = mLocalSize;
        nd2nzParams.dValue = kLocalSize;
        nd2nzParams.srcDValue = kSize;
        nd2nzParams.dstNzC0Stride = CeilAlignByFactor<M0_FACTOR32>(mLocalSize);
        nd2nzParams.dstNzNStride = 1;
        DataCopy(aL1Tensor, aGm[gmOffset], nd2nzParams);
    } else {
        static_assert(!(ADescr::ORDER == DimOrder::MK && ADescr::FORMAT == TensorDataFormat::NZ),
            "GetAL1Tensor::Case for A temdor MK NZ is not implemented!!!");
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline auto DPQ_TYPENAMES_USE::GetBL1Tensor(const uint32_t kLocalBegin, const uint32_t kLocalSize) {
    return GetBL1Tensor(kLocalBegin, kLocalSize, 0, nSize);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline auto DPQ_TYPENAMES_USE::GetBL1Tensor(
    const uint32_t kLocalBegin, const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize) {
    if constexpr (Descr::WEIGHTS_CACHING_RULE == WeightsCachingRule::FullL1Caching) {
        const uint32_t kL1NumBlockedOffset = kLocalBegin / K_L1_BLOCK_SIZE;
        const uint32_t bL1CacheOffset = bL1CacheBlockSize * kL1NumBlockedOffset / sizeof(AType);
        LocalTensor<AType> bL1Tensor = bL1Cache[bL1CacheOffset];
        if (isLoadingBMode) {
            LoadBL1Tensor(bL1Tensor, kLocalBegin, kLocalSize, nLocalBegin, nLocalSize);
        }
        return bL1Tensor;
    } else {
        LocalTensor<AType> bL1Tensor = bL1Cache[bL1CacheIdx * bL1CacheBlockSize / sizeof(AType)];
        if (bL1CacheCounter == 0) {
            LoadBL1Tensor(bL1Tensor, kLocalBegin, kLocalSize, nLocalBegin, nLocalSize);
        } else {
            bL1CacheCounter--;
        }
        bL1CacheIdx = (bL1CacheIdx + 1) % bL1CacheBlocksNum;
        return bL1Tensor;
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::LoadBL1Tensor(const LocalTensor<AType> &bL1Tensor, const uint32_t kLocalBegin,
    const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize) {
    using BDescr = typename Descr::BMatriceDescriptor;
    if constexpr (BDescr::ORDER == DimOrder::NK) {
        if constexpr (BDescr::FORMAT == TensorDataFormat::ND) {
            Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = nLocalSize;
            nd2nzParams.dValue = kLocalSize;
            nd2nzParams.srcDValue = kSize;
            nd2nzParams.dstNzC0Stride = CeilAlignByFactor<N0_FACTOR32>(nLocalSize);
            nd2nzParams.dstNzNStride = 1;
            DataCopy(bL1Tensor, bGm[nLocalBegin * kSize + kLocalBegin], nd2nzParams);
        } else {
            // K1NK0
            uint32_t kBeginNew = kLocalBegin / K0_FACTOR32;
            uint64_t offsetGM = kBeginNew * (nSize * K0_FACTOR32) + nLocalBegin * K0_FACTOR32;
            const uint16_t nNumBlocks = CeilAlignByFactor<K0_FACTOR32>(kLocalSize) / K0_FACTOR32;
            const uint16_t blockLen = nLocalSize * K0_FACTOR32 * sizeof(AType) / 32;
            const uint16_t srcStride = (nSize - nLocalSize) * K0_FACTOR32 * sizeof(AType) / 32;
            const uint16_t dstStride =
                (CeilAlignByFactor<N0_FACTOR32>(nLocalSize) - nLocalSize) * K0_FACTOR32 * sizeof(AType) / 32;
            DataCopyParams dcp = {nNumBlocks, blockLen, srcStride, dstStride};
            DataCopy(bL1Tensor, bGm[offsetGM], dcp);
        }
    } else {
        if constexpr (BDescr::FORMAT == TensorDataFormat::ND) {
            uint64_t offsetGm = kLocalBegin * nSize + nLocalBegin;
            Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = kLocalSize;
            nd2nzParams.dValue = nLocalSize;
            nd2nzParams.srcDValue = nSize;
            nd2nzParams.dstNzC0Stride = CeilAlignByFactor<N0_FACTOR32>(kLocalSize);
            nd2nzParams.dstNzNStride = 1;
            DataCopy(bL1Tensor, bGm[offsetGm], nd2nzParams);
        } else {
            uint64_t offsetGm = kLocalBegin * K0_FACTOR32 + (nLocalBegin / K0_FACTOR32) * kSize * K0_FACTOR32;
            const uint16_t nNumBlocks = CeilAlignByFactor<K0_FACTOR32>(nLocalSize) / K0_FACTOR32;
            const uint16_t blockLen = kLocalSize * K0_FACTOR32 * sizeof(AType) / 32;
            const uint16_t srcStride = (kSize - kLocalSize) * K0_FACTOR32 * sizeof(AType) / 32;
            const uint16_t dstStride =
                (CeilAlignByFactor<N0_FACTOR32>(kLocalSize) - kLocalSize) * K0_FACTOR32 * sizeof(AType) / 32;
            DataCopyParams dcp = {nNumBlocks, blockLen, srcStride, dstStride};
            DataCopy(bL1Tensor, bGm[offsetGm], dcp);
        }
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::Calculate4x1Matmuls(const LocalTensor<AType> &aL1Tensor1,
    const LocalTensor<AType> &aL1Tensor2, const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalBegin1,
    const uint32_t mLocalSize1, const uint32_t mLocalBegin2, const uint32_t mLocalSize2, const uint32_t kLocalBegin,
    const uint32_t kLocalSize, const bool kIsFirstIter, const bool kIsLastIter) {
    const uint32_t mL0Begin1_0 = mLocalBegin1;
    constexpr uint32_t mL0Size1_0 = TARGET_M_L0_BLOCK_SIZE;
    const uint32_t mL0Begin1_1 = mL0Begin1_0 + mL0Size1_0;
    const uint32_t mL0Size1_1 = mLocalSize1 - mL0Size1_0;
    const uint32_t mL0Begin2_0 = mLocalBegin2;
    const uint32_t mL0Size2_0 = TARGET_M_L0_BLOCK_SIZE;
    const uint32_t mL0Begin2_1 = mL0Begin2_0 + mL0Size2_0;
    const uint32_t mL0Size2_1 = mLocalSize2 - TARGET_M_L0_BLOCK_SIZE;
    LocalTensor<AType> &bL0BTensor = (ppBMFactor == 0) ? b1L0BTensor : b2L0BTensor;
    volatile uint32_t evtAM0 = EVT_A_MTE1_M_0 + ppAMFactor;
    volatile uint32_t evtAM1 = EVT_A_MTE1_M_0 + (ppAMFactor + 1) % 2;
    const uint32_t evtCFixM0 = EVT_FIX_M_0 + ppCL0CFactor;
    const uint32_t evtCFixM1 = EVT_FIX_M_0 + (ppCL0CFactor + 1) % 4;
    const uint32_t evtCFixM2 = EVT_FIX_M_0 + (ppCL0CFactor + 2) % 4;
    const uint32_t evtCFixM3 = EVT_FIX_M_0 + (ppCL0CFactor + 3) % 4;
    const uint32_t locTensorSize = c1234L0CSize / sizeof(float);
    LocalTensor<float> cL0CTensor1 = c1234L0CTensor[ppCL0CFactor * locTensorSize];
    LocalTensor<float> cL0CTensor2 = c1234L0CTensor[((ppCL0CFactor + 1) % 4) * locTensorSize];
    LocalTensor<float> cL0CTensor3 = c1234L0CTensor[((ppCL0CFactor + 2) % 4) * locTensorSize];
    LocalTensor<float> cL0CTensor4 = c1234L0CTensor[((ppCL0CFactor + 3) % 4) * locTensorSize];
    LocalTensor<AType> &aL0ATensor1 = (ppAMFactor == 0) ? a1L0ATensor : a2L0ATensor;
    LocalTensor<AType> &aL0ATensor2 = (ppAMFactor == 0) ? a2L0ATensor : a1L0ATensor;
    // #phase 1
    if (isLoadingBMode) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    LoadBToL0B(bL0BTensor, bL1Tensor, 0, kLocalSize);
    if (isLoadingBMode) {
        SetFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_0);
    SendAToUB(aL1Tensor1, mLocalBegin1, mLocalSize1, kLocalBegin, kLocalSize);
    WaitFlag<HardEvent::M_MTE1>(evtAM0);

    LoadAToL0A(aL0ATensor1, aL1Tensor1, 0, mL0Size1_0, kLocalSize, mLocalSize1);
    SetFlag<HardEvent::MTE1_M>(evtAM0);

    WaitFlag<HardEvent::MTE1_M>(evtAM0);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    MmadCall(cL0CTensor1, aL0ATensor1, bL0BTensor, mL0Size1_0, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(evtAM0);
    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM0);
        WaitFlag<HardEvent::M_FIX>(evtCFixM0);
        StoreResultNew(cL0CTensor1, mL0Begin1_0, mL0Size1_0);
        SetFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    // //#phase 2
    WaitFlag<HardEvent::M_MTE1>(evtAM1);
    LoadAToL0A(aL0ATensor2, aL1Tensor1, mL0Size1_0, mL0Size1_1, kLocalSize, mLocalSize1);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_0);
    SetFlag<HardEvent::MTE1_M>(evtAM1);
    WaitFlag<HardEvent::MTE1_M>(evtAM1);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM1);
    }
    MmadCall(cL0CTensor2, aL0ATensor2, bL0BTensor, mL0Size1_1, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(evtAM1);

    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM1);
        WaitFlag<HardEvent::M_FIX>(evtCFixM1);
        StoreResultNew(cL0CTensor2, mL0Begin1_1, mL0Size1_1);
        SetFlag<HardEvent::FIX_M>(evtCFixM1);
    }

    // #phase 3
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_1);
    SendAToUB(aL1Tensor2, mLocalBegin2, mLocalSize2, kLocalBegin, kLocalSize);
    WaitFlag<HardEvent::M_MTE1>(evtAM0);

    LoadAToL0A(aL0ATensor1, aL1Tensor2, 0, mL0Size2_0, kLocalSize, mLocalSize2);
    SetFlag<HardEvent::MTE1_M>(evtAM0);
    WaitFlag<HardEvent::MTE1_M>(evtAM0);

    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM2);
    }
    MmadCall(cL0CTensor3, aL0ATensor1, bL0BTensor, mL0Size2_0, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(evtAM0);
    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM2);
        WaitFlag<HardEvent::M_FIX>(evtCFixM2);
        StoreResultNew(cL0CTensor3, mL0Begin2_0, mL0Size2_0);
        SetFlag<HardEvent::FIX_M>(evtCFixM2);
    }
    // //#phase 4
    WaitFlag<HardEvent::M_MTE1>(evtAM1);
    LoadAToL0A(aL0ATensor2, aL1Tensor2, mL0Size2_0, mL0Size2_1, kLocalSize, mLocalSize2);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_1);
    SetFlag<HardEvent::MTE1_M>(evtAM1);
    WaitFlag<HardEvent::MTE1_M>(evtAM1);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM3);
    }
    MmadCall(cL0CTensor4, aL0ATensor2, bL0BTensor, mL0Size2_1, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    SetFlag<HardEvent::M_MTE1>(evtAM1);
    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM3);
        WaitFlag<HardEvent::M_FIX>(evtCFixM3);
        StoreResultNew(cL0CTensor4, mL0Begin2_1, mL0Size2_1);
        SetFlag<HardEvent::FIX_M>(evtCFixM3);
    }
    ppBMFactor = 1 - ppBMFactor;
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::Calculate3x1Matmuls(const LocalTensor<AType> &aL1Tensor1,
    const LocalTensor<AType> &aL1Tensor2, const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalBegin1,
    const uint32_t mLocalSize1, const uint32_t mLocalBegin2, const uint32_t mLocalSize2, const uint32_t kLocalBegin,
    const uint32_t kLocalSize, const bool kIsFirstIter, const bool kIsLastIter) {
    const uint32_t mL0Begin1_0 = mLocalBegin1;
    constexpr uint32_t mL0Size1_0 = TARGET_M_L0_BLOCK_SIZE;
    const uint32_t mL0Begin1_1 = mL0Begin1_0 + mL0Size1_0;
    const uint32_t mL0Size1_1 = mLocalSize1 - mL0Size1_0;
    const bool skipLastBlock = true;
    const uint32_t mL0Begin2_0 = mLocalBegin2;
    const uint32_t mL0Size2_0 = mLocalSize2;
    LocalTensor<AType> &bL0BTensor = (ppBMFactor == 0) ? b1L0BTensor : b2L0BTensor;
    const uint32_t evtAM0 = EVT_A_MTE1_M_0 + ppAMFactor;
    const uint32_t evtAM1 = EVT_A_MTE1_M_0 + (ppAMFactor + 1) % 2;
    const uint32_t evtCFixM0 = EVT_FIX_M_0 + ppCL0CFactor;
    const uint32_t evtCFixM1 = EVT_FIX_M_0 + (ppCL0CFactor + 1) % 4;
    const uint32_t evtCFixM2 = EVT_FIX_M_0 + (ppCL0CFactor + 2) % 4;
    const uint32_t locTensorSize = c1234L0CSize / sizeof(float);
    LocalTensor<float> cL0CTensor1 = c1234L0CTensor[ppCL0CFactor * locTensorSize];
    LocalTensor<float> cL0CTensor2 = c1234L0CTensor[((ppCL0CFactor + 1) % 4) * locTensorSize];
    LocalTensor<float> cL0CTensor3 = c1234L0CTensor[((ppCL0CFactor + 2) % 4) * locTensorSize];
    LocalTensor<float> cL0CTensor4 = c1234L0CTensor[((ppCL0CFactor + 3) % 4) * locTensorSize];
    LocalTensor<AType> &aL0ATensor1 = (ppAMFactor == 0) ? a1L0ATensor : a2L0ATensor;
    LocalTensor<AType> &aL0ATensor2 = (ppAMFactor == 0) ? a2L0ATensor : a1L0ATensor;
    // #phase 1
    if (isLoadingBMode) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    LoadBToL0B(bL0BTensor, bL1Tensor, 0, kLocalSize);
    if (isLoadingBMode) {
        SetFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_0);
    SendAToUB(aL1Tensor1, mLocalBegin1, mLocalSize1, kLocalBegin, kLocalSize);
    WaitFlag<HardEvent::M_MTE1>(evtAM0);

    LoadAToL0A(aL0ATensor1, aL1Tensor1, 0, mL0Size1_0, kLocalSize, mLocalSize1);
    SetFlag<HardEvent::MTE1_M>(evtAM0);

    WaitFlag<HardEvent::MTE1_M>(evtAM0);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    MmadCall(cL0CTensor1, aL0ATensor1, bL0BTensor, mL0Size1_0, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(evtAM0);
    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM0);
        WaitFlag<HardEvent::M_FIX>(evtCFixM0);
        StoreResultNew(cL0CTensor1, mL0Begin1_0, mL0Size1_0);
        SetFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    // #phase 2
    WaitFlag<HardEvent::M_MTE1>(evtAM1);
    LoadAToL0A(aL0ATensor2, aL1Tensor1, mL0Size1_0, mL0Size1_1, kLocalSize, mLocalSize1);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_0);
    SetFlag<HardEvent::MTE1_M>(evtAM1);
    WaitFlag<HardEvent::MTE1_M>(evtAM1);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM1);
    }
    MmadCall(cL0CTensor2, aL0ATensor2, bL0BTensor, mL0Size1_1, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(evtAM1);

    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM1);
        WaitFlag<HardEvent::M_FIX>(evtCFixM1);
        StoreResultNew(cL0CTensor2, mL0Begin1_1, mL0Size1_1);
        SetFlag<HardEvent::FIX_M>(evtCFixM1);
    }

    // #phase 3
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_1);
    SendAToUB(aL1Tensor2, mLocalBegin2, mLocalSize2, kLocalBegin, kLocalSize);
    WaitFlag<HardEvent::M_MTE1>(evtAM0);
    LoadAToL0A(aL0ATensor1, aL1Tensor2, 0, mL0Size2_0, kLocalSize, mLocalSize2);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_1);
    SetFlag<HardEvent::MTE1_M>(evtAM0);
    WaitFlag<HardEvent::MTE1_M>(evtAM0);

    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM2);
    }
    MmadCall(cL0CTensor3, aL0ATensor1, bL0BTensor, mL0Size2_0, kLocalSize, kIsFirstIter);

    SetFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    SetFlag<HardEvent::M_MTE1>(evtAM0);
    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM2);
        WaitFlag<HardEvent::M_FIX>(evtCFixM2);
        StoreResultNew(cL0CTensor3, mL0Begin2_0, mL0Size2_0);
        SetFlag<HardEvent::FIX_M>(evtCFixM2);
    }
    ppAMFactor = 1 - ppAMFactor;
    ppBMFactor = 1 - ppBMFactor;
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::Calculate2x1Matmuls(const LocalTensor<AType> &aL1Tensor,
    const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalBegin, const uint32_t mLocalSize,
    const uint32_t kLocalBegin, const uint32_t kLocalSize, const bool kIsFirstIter, const bool kIsLastIter,
    const uint32_t evtAMte2) {
    const uint32_t mL0Begin1 = mLocalBegin;
    constexpr uint32_t mL0Size1 = TARGET_M_L0_BLOCK_SIZE;
    const uint32_t mL0Begin2 = mL0Begin1 + mL0Size1;
    const uint32_t mL0Size2 = mLocalSize - mL0Size1;
    LocalTensor<AType> &bL0BTensor = (ppBMFactor == 0) ? b1L0BTensor : b2L0BTensor;
    const uint32_t evtAM0 = EVT_A_MTE1_M_0 + ppAMFactor;
    const uint32_t evtAM1 = EVT_A_MTE1_M_0 + (ppAMFactor + 1) % 2;
    const uint32_t evtCFixM0 = EVT_FIX_M_0 + ppCL0CFactor;
    const uint32_t evtCFixM1 = EVT_FIX_M_0 + (ppCL0CFactor + 1) % 4;
    const uint32_t locTensorSize = c1234L0CSize / sizeof(float);
    LocalTensor<float> cL0CTensor1 = c1234L0CTensor[ppCL0CFactor * locTensorSize];
    LocalTensor<float> cL0CTensor2 = c1234L0CTensor[((ppCL0CFactor + 1) % 4) * locTensorSize];
    LocalTensor<AType> &aL0ATensor1 = (ppAMFactor == 0) ? a1L0ATensor : a2L0ATensor;
    LocalTensor<AType> &aL0ATensor2 = (ppAMFactor == 0) ? a2L0ATensor : a1L0ATensor;
    // #phase 1
    if (isLoadingBMode) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    LoadBToL0B(bL0BTensor, bL1Tensor, 0, kLocalSize);
    if (isLoadingBMode) {
        SetFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(evtAMte2);
    SendAToUB(aL1Tensor, mLocalBegin, mLocalSize, kLocalBegin, kLocalSize);
    WaitFlag<HardEvent::M_MTE1>(evtAM0);

    LoadAToL0A(aL0ATensor1, aL1Tensor, 0, mL0Size1, kLocalSize, mLocalSize);
    SetFlag<HardEvent::MTE1_M>(evtAM0);

    WaitFlag<HardEvent::MTE1_M>(evtAM0);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    MmadCall(cL0CTensor1, aL0ATensor1, bL0BTensor, mL0Size1, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(evtAM0);
    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM0);
        WaitFlag<HardEvent::M_FIX>(evtCFixM0);
        StoreResultNew(cL0CTensor1, mL0Begin1, mL0Size1);
        SetFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    // #phase 2
    WaitFlag<HardEvent::M_MTE1>(evtAM1);
    LoadAToL0A(aL0ATensor2, aL1Tensor, mL0Size1, mL0Size2, kLocalSize, mLocalSize);
    SetFlag<HardEvent::MTE1_MTE2>(evtAMte2);
    SetFlag<HardEvent::MTE1_M>(evtAM1);
    WaitFlag<HardEvent::MTE1_M>(evtAM1);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM1);
    }
    MmadCall(cL0CTensor2, aL0ATensor2, bL0BTensor, mL0Size2, kLocalSize, kIsFirstIter);
    SetFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    SetFlag<HardEvent::M_MTE1>(evtAM1);

    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM1);
        WaitFlag<HardEvent::M_FIX>(evtCFixM1);
        StoreResultNew(cL0CTensor2, mL0Begin2, mL0Size2);
        SetFlag<HardEvent::FIX_M>(evtCFixM1);
    }
    ppBMFactor = 1 - ppBMFactor;
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::Calculate1x1Matmuls(const LocalTensor<AType> &aL1Tensor,
    const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalBegin, const uint32_t mLocalSize,
    const uint32_t kLocalBegin, const uint32_t kLocalSize, const bool kIsFirstIter, const bool kIsLastIter,
    const uint32_t evtAMte2) {
    const uint32_t mL0Begin1 = mLocalBegin;
    const uint32_t mL0Size1 = mLocalSize;
    LocalTensor<AType> &bL0BTensor = (ppBMFactor == 0) ? b1L0BTensor : b2L0BTensor;
    const uint32_t evtAM0 = EVT_A_MTE1_M_0 + ppAMFactor;
    const uint32_t evtCFixM0 = EVT_FIX_M_0 + ppCL0CFactor;
    const uint32_t locTensorSize = c1234L0CSize / sizeof(float);
    LocalTensor<float> cL0CTensor1 = c1234L0CTensor[ppCL0CFactor * locTensorSize];
    LocalTensor<AType> &aL0ATensor1 = (ppAMFactor == 0) ? a1L0ATensor : a2L0ATensor;
    // #phase 1
    if (isLoadingBMode) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    LoadBToL0B(bL0BTensor, bL1Tensor, 0, kLocalSize);
    if (isLoadingBMode) {
        SetFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(evtAMte2);
    SendAToUB(aL1Tensor, mLocalBegin, mLocalSize, kLocalBegin, kLocalSize);
    WaitFlag<HardEvent::M_MTE1>(evtAM0);

    LoadAToL0A(aL0ATensor1, aL1Tensor, 0, mL0Size1, kLocalSize, mLocalSize);
    SetFlag<HardEvent::MTE1_MTE2>(evtAMte2);
    SetFlag<HardEvent::MTE1_M>(evtAM0);

    WaitFlag<HardEvent::MTE1_M>(evtAM0);
    if (kIsFirstIter) {
        WaitFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    MmadCall(cL0CTensor1, aL0ATensor1, bL0BTensor, mL0Size1, kLocalSize, kIsFirstIter);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppBMFactor);
    SetFlag<HardEvent::M_MTE1>(evtAM0);
    if (kIsLastIter) {
        SetFlag<HardEvent::M_FIX>(evtCFixM0);
        WaitFlag<HardEvent::M_FIX>(evtCFixM0);
        StoreResultNew(cL0CTensor1, mL0Begin1, mL0Size1);
        SetFlag<HardEvent::FIX_M>(evtCFixM0);
    }
    ppAMFactor = 1 - ppAMFactor;
    ppBMFactor = 1 - ppBMFactor;
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::SendAToUB(const LocalTensor<AType> &aL1Tensor, const uint32_t mLocalBegin,
    const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize) {
    if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
        const uint32_t targetDataBlockID = ppCubeVecFactor / 2;
        const uint32_t targetSubBlockID = ppCubeVecFactor % 2;
        wait_intra_block(PIPE_MTE1, EVT_AIV_2_AIC_0 + targetSubBlockID * 16 + targetDataBlockID);
        // sending
        LocalTensor<AType> &aUBTensor = (targetDataBlockID == 0) ? a1UBTensor : a2UBTensor;
        if constexpr (!Descr::QuantDescriptor::CONVERT_TO_ND) {
            const uint16_t srcStride =
                (CeilAlignByFactor<M0_FACTOR32>(mLocalSize) - mLocalSize) * K0_FACTOR32 * sizeof(AType) / 32;
            const uint16_t dstStride = srcStride;
            copy_cbuf_to_ubuf((__ubuf__ AType *)aUBTensor.GetPhyAddr(), (__cbuf__ AType *)aL1Tensor.GetPhyAddr(),
                static_cast<bool>(targetSubBlockID), 1,
                static_cast<uint16_t>(CeilAlignByFactor<M0_FACTOR32>(mLocalSize) *
                                      CeilAlignByFactor<K0_FACTOR32>(kLocalSize) * sizeof(AType) / 32),
                0, 0);
        } else {
            if constexpr (Descr::AMatriceDescriptor::ORDER == DimOrder::MK) {
                const uint32_t kLocalSizeAligned = CeilAlignByFactor<K0_FACTOR32>(kLocalSize);
                const uint32_t kBlocksNum = kLocalSizeAligned / K0_FACTOR32;
                __ubuf__ AType *dstAddr = (__ubuf__ AType *)aUBTensor.GetPhyAddr();
                __cbuf__ AType *srcAddr = (__cbuf__ AType *)aL1Tensor.GetPhyAddr();
                const uint16_t dstStride =
                    static_cast<uint16_t>((kLocalSizeAligned - K0_FACTOR32) * sizeof(AType) / 32);
                uint64_t srcOffset = 0;
                uint64_t dstOffset = 0;
                for (uint32_t kBlockOffset = 0; kBlockOffset < kBlocksNum; ++kBlockOffset) {
                    copy_cbuf_to_ubuf(dstAddr + dstOffset, srcAddr + srcOffset, static_cast<bool>(targetSubBlockID),
                        mLocalSize, 1, 0, dstStride);
                    srcOffset += mLocalSize * K0_FACTOR32;
                    dstOffset += K0_FACTOR32;
                }
            } else {
                static_assert(!(Descr::QuantDescriptor::HAS_VEC_QUANTIZER && Descr::ADescr::ORDER == DimOrder::KM),
                    "SendAToUB for DimOrder::KM is not implemented!!!");
            }
        }
        set_intra_block(PIPE_MTE1, EVT_AIC_2_AIV_0 + targetSubBlockID * 16 + targetDataBlockID);
        ppCubeVecFactor = (ppCubeVecFactor + 1) % 4;
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::LoadBToL0B(const LocalTensor<AType> &bL0BTensor,
    const LocalTensor<AType> &bL1Tensor, const uint32_t kLocalBegin, const uint32_t kLocalSize) {
    LoadBToL0B(bL0BTensor, bL1Tensor, kLocalBegin, kLocalSize, 0, nSize, kLocalSize, nSize);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::LoadBToL0B(const LocalTensor<AType> &bL0BTensor,
    const LocalTensor<AType> &bL1Tensor, const uint32_t kLocalBegin, const uint32_t kLocalSize,
    const uint32_t nLocalBegin, const uint32_t nLocalSize, const uint32_t kL1Size, const uint32_t nL1Size) {
    using BDescr = typename Descr::BMatriceDescriptor;
    if constexpr (BDescr::ORDER == DimOrder::NK) {
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = nLocalBegin / N0_FACTOR32;
        loadDataParams.kStartPosition = kLocalBegin / K0_FACTOR32;
        loadDataParams.mStep = CeilDivUpByFactor<N0_FACTOR32>(nLocalSize);
        loadDataParams.kStep = CeilDivUpByFactor<K0_FACTOR32>(kLocalSize);
        loadDataParams.srcStride = CeilDivUpByFactor<N0_FACTOR32>(nL1Size);
        loadDataParams.dstStride = CeilDivUpByFactor<N0_FACTOR32>(nLocalSize);
        loadDataParams.sid = 0;
        loadDataParams.ifTranspose = false;
        LoadData(bL0BTensor, bL1Tensor, loadDataParams);
    } else {
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = kLocalBegin / N0_FACTOR32;
        loadDataParams.kStartPosition = nLocalBegin / K0_FACTOR32;
        loadDataParams.mStep = CeilDivUpByFactor<N0_FACTOR32>(kLocalSize);
        loadDataParams.kStep = CeilDivUpByFactor<K0_FACTOR32>(nLocalSize);
        loadDataParams.srcStride = CeilDivUpByFactor<N0_FACTOR32>(kL1Size);
        loadDataParams.dstStride = CeilDivUpByFactor<N0_FACTOR32>(nLocalSize);
        loadDataParams.sid = 0;
        loadDataParams.ifTranspose = true;
        LoadData(bL0BTensor, bL1Tensor, loadDataParams);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::LoadAToL0A(const LocalTensor<AType> &aL0ATensor,
    const LocalTensor<AType> &aL1Tensor, const uint32_t mL0Begin, const uint32_t mL0Size, const uint32_t kLocalSize,
    const uint32_t mL1LocalSize) {
    LoadAToL0A(aL0ATensor, aL1Tensor, mL0Begin, mL0Size, 0, kLocalSize, mL1LocalSize);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::LoadAToL0A(const LocalTensor<AType> &aL0ATensor,
    const LocalTensor<AType> &aL1Tensor, const uint32_t mL0Begin, const uint32_t mL0Size, const uint32_t kLocalBegin,
    const uint32_t kLocalSize, const uint32_t mL1LocalSize) {
    using ADescr = typename Descr::AMatriceDescriptor;
    if constexpr (ADescr::ORDER == DimOrder::MK) {
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = mL0Begin / M0_FACTOR32;
        loadDataParams.kStartPosition = kLocalBegin / K0_FACTOR32;
        loadDataParams.mStep = CeilDivUpByFactor<M0_FACTOR32>(mL0Size);
        loadDataParams.kStep = CeilDivUpByFactor<K0_FACTOR32>(kLocalSize);
        loadDataParams.srcStride = CeilDivUpByFactor<M0_FACTOR32>(mL1LocalSize);
        loadDataParams.dstStride = CeilDivUpByFactor<M0_FACTOR32>(mL0Size);
        loadDataParams.sid = 0;
        loadDataParams.ifTranspose = false;
        LoadData(aL0ATensor, aL1Tensor, loadDataParams);
    } else {
        static_assert(!(ADescr::ORDER == DimOrder::KM), "LoadAToL0A::Case for A tensor KM is not implemented!!!");
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::MmadCall(const LocalTensor<float> &cL0CTensor,
    const LocalTensor<AType> &aL0ATensor, const LocalTensor<AType> &bL0BTensor, const uint32_t mL0Size,
    const uint32_t kL0Size, const bool isZeroInit) {
    MmadCall(cL0CTensor, aL0ATensor, bL0BTensor, mL0Size, kL0Size, nSize, isZeroInit);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::MmadCall(const LocalTensor<float> &cL0CTensor,
    const LocalTensor<AType> &aL0ATensor, const LocalTensor<AType> &bL0BTensor, const uint32_t mL0Size,
    const uint32_t kL0Size, const uint32_t nL0Size, const bool isZeroInit) {
    MmadParams mmParams;
    mmParams.m = CeilAlignByFactor<M0_FACTOR32>(mL0Size);
    mmParams.k = kL0Size;
    mmParams.n = CeilAlignByFactor<N0_FACTOR32>(nL0Size);
    mmParams.unitFlag = 0;
    mmParams.cmatrixInitVal = isZeroInit;
    mmParams.cmatrixSource = false;
    Mmad(cL0CTensor, aL0ATensor, bL0BTensor, mmParams);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::StoreResultNew(
    const LocalTensor<float> &cL0CTensor, const uint32_t mL0Begin, const uint32_t mL0Size) {
    StoreResultNew(cL0CTensor, mL0Begin, mL0Size, 0, nSize);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::StoreResultNew(const LocalTensor<float> &cL0CTensor, const uint32_t mL0Begin,
    const uint32_t mL0Size, const uint32_t nL0Begin, const uint32_t nL0Size) {
    using CDescr = typename Descr::CMatriceDescriptor;
    if constexpr (CDescr::ORDER == DimOrder::MN) {
        if constexpr (CDescr::FORMAT == TensorDataFormat::ND) {
            uint64_t offsetGM = (mL0Begin + mOffset) * nSize + nL0Begin;

            static constexpr CO2Layout layout = {CO2Layout::ROW_MAJOR};
            FixpipeParamsC310<layout> fixParams;
            fixParams.nSize = nL0Size;
            fixParams.dstStride = nSize;
            fixParams.mSize = mL0Size;
            fixParams.unitFlag = 0;
            fixParams.srcStride = CeilAlignByFactor<M0_FACTOR32>(mL0Size);
            fixParams.params.ndNum = 1;

            if constexpr (IsSameType<CType, bfloat16_t>::value) {
                fixParams.quantPre = QuantMode_t::F322BF16;
            }
            static constexpr FixpipeConfig gg = {layout, false};
            Fixpipe<CType, float, gg>(cGm[offsetGM], cL0CTensor, fixParams);
        } else {
        }
    } else {
        if constexpr (CDescr::FORMAT == TensorDataFormat::ND) {
            static_assert(!(CDescr::ORDER == DimOrder::NM && CDescr::FORMAT == TensorDataFormat::ND),
                "StoreResultNew::Case for C tensor NM ND is not implemented!!!");
        } else {
            static_assert(!(CDescr::ORDER == DimOrder::NM && CDescr::FORMAT == TensorDataFormat::NZ),
                "StoreResultNew::Case for C tensor NM NZ is not implemented!!!");
        }
    }
}
} // namespace DPQMatmulPrefill
#undef DPQ_TYPENAMES_INITIALISATION
#undef DPQ_TYPENAMES_USE
#endif // D_P_MATMUL_PREFILL_H
