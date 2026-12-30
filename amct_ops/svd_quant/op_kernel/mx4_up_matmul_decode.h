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
 * \file mx4_up_matmul_decode.h
 * \brief
 */

#ifndef M_X_4_U_P_MATMUL_DECODE_H
#define M_X_4_U_P_MATMUL_DECODE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l1_matmul_cache.h"
#include "mx4_up_matmul_common.h"
#include <typeinfo>

namespace Mx4UpMatmulDecode {

using namespace AscendC;
using namespace Mx4UpMatmulUtils;

#define MX4_UP_MATMUL_TEMPLATES_INIT typename DESCR, bool USE_UNIT_FLAG_3, bool EN_ATOMIC_ADD
#define MX4_UP_MATMUL_TEMPLATE_VALUES MX4UpMatmulBase<DESCR, USE_UNIT_FLAG_3, EN_ATOMIC_ADD>

constexpr uint8_t STORE_ORDER_NZ2ND = 0;

template <MX4_UP_MATMUL_TEMPLATES_INIT>
class MX4UpMatmulBase {
private:
    using AType = typename DESCR::GlobTargetType;
    using AScaleType = typename DESCR::GlobalScaleType;
    using CType = typename DESCR::OutputType;
    template <uint8_t ID>
    using MMDescr = typename DESCR::template MMDescr<ID>;

public:
    __aicore__ inline MX4UpMatmulBase(TPipe *pipe) {
        static_assert(MMDescr<1>::A::L1_CACHING_MODE == L1CachingMode::FullCaching,
            "UpA Tensor support only L1_CACHING_MODE = L1CachingMode::FullCaching!!!");
        static_assert(MMDescr<1>::B::L1_CACHING_MODE == L1CachingMode::DoubleBuffer,
            "UpB Tensor support only L1_CACHING_MODE = L1CachingMode::DoubleBuffer!!!");
        static_assert(MMDescr<0>::B::L1_CACHING_MODE == L1CachingMode::DoubleBuffer,
            "B Tensor support only L1_CACHING_MODE = L1CachingMode::DoubleBuffer!!!");
        static_assert(MMDescr<0>::BScale::L1_CACHING_MODE == L1CachingMode::DoubleBuffer,
            "BScale Tensor support only L1_CACHING_MODE = L1CachingMode::DoubleBuffer!!!");
        pipe_ = pipe;
    }

    __aicore__ inline void Init(__gm__ uint8_t *a, __gm__ uint8_t *b, __gm__ uint8_t *asc, __gm__ uint8_t *bsc,
        __gm__ uint8_t *upA, __gm__ uint8_t *upB, __gm__ uint8_t *c, const MX4UpMatmulTilingData *tilingData) {
        nSize = tilingData->nSize;
        if constexpr (KERNEL_MODE == NOT_FUSED_MODE) {
            kSizeStage0 =
                (tilingData->kSizeStage1 * sizeof(typename DESCR::template MMDescr<0>::TargetType)) / sizeof(AType);
            scaleKSize = CeilUpDivByFactor<K0_FACTOR32<AType>>(kSizeStage0);
            kSizeStage1 =
                (tilingData->kSizeStage2 * sizeof(typename DESCR::template MMDescr<1>::TargetType)) / sizeof(AType);
            uint16_t numAL1CacheBlocks = CeilUpDivByFactor<K_L1_BLOCK>(kSizeStage0);
            aHasSmallL1CacheSize = numAL1CacheBlocks < 2;
        } else {
            kGSize = tilingData->kSize;
            scaleKSize = CeilUpDivByFactor<K0_FACTOR32<AType>>(kGSize);
            uint16_t numAL1CacheBlocks = CeilUpDivByFactor<K_L1_BLOCK>(kGSize);
            aHasSmallL1CacheSize = numAL1CacheBlocks < 3;
        }
        l1Size = tilingData->l1Size;
        l0ASize = tilingData->l0ASize;
        l0BSize = tilingData->l0BSize;
        l0CSize = tilingData->l0CSize;
        upBatchVal = tilingData->upBatch;
        mOffset = 0;
        nOffset = 0;
        mGlobalSize = 0;

        if constexpr (LOAD_FIRST_PACK) {
            aGm.SetGlobalBuffer((__gm__ AType *)a);
            aScalesGm.SetGlobalBuffer((__gm__ AScaleType *)asc);
            bGm.SetGlobalBuffer((__gm__ AType *)b);
            bScalesGm.SetGlobalBuffer((__gm__ AScaleType *)bsc);
            bScalesGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (LOAD_SECOND_PACK) {
            upAGm.SetGlobalBuffer((__gm__ AType *)upA);
            upBGm.SetGlobalBuffer((__gm__ AType *)upB);
            notReducedDp.SetGlobalBuffer((__gm__ float *)upA);
        }
        cGm.SetGlobalBuffer((__gm__ CType *)c);
        cGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        pipe_->InitBuffer(l1Buf, tilingData->l1Size);
        pipe_->InitBuffer(l0ABuf, tilingData->l0ASize);
        pipe_->InitBuffer(l0BBuf, tilingData->l0BSize);
        pipe_->InitBuffer(l0CBuf, tilingData->l0CSize);
        pipe_->InitBuffer(ubBuf, tilingData->ubSize);
    }

    __aicore__ inline void Process(
        const uint64_t mBegin, const uint64_t mEnd, const uint64_t mGlobalSize_, const uint32_t upBatch_) {
        uint32_t nGlobBegin = 0;
        uint32_t nGlobSize = 0;
        bool isSignleBlockMode = false;
        uint16_t kL1Size = 0, nL1Size = 0;
        if (!CalculateBlocksParams(nGlobBegin, nGlobSize, isSignleBlockMode, nL1Size, kL1Size)) {
            return;
        }

        uint32_t mSize = static_cast<uint32_t>(mEnd - mBegin);
        AllocTensors();
        if ASCEND_IS_AIC {
            ppAL1Factor = 0;
            ppBL1Factor = 0;
            ppMAFactor = 0;
            ppMBFactor = 0;
            ppCL0CFactor = 0;

            mOffset = 0;
            nOffset = nGlobBegin;
            mGlobalSize = mGlobalSize_;

            ProcessImpl(mSize, nGlobSize, isSignleBlockMode, kL1Size, nL1Size);
        }
        if ASCEND_IS_AIV {
            ReduceDpProjection(mSize, upBatch_);
        }
    }

private:
    static constexpr uint16_t L2_CACHE_LINE_SIZE = 256;
    static constexpr uint32_t L1_BLOCK_SIZE = 65536;
    static constexpr uint32_t L0_BLOCK_SIZE = 32 * 1024;
    static constexpr uint16_t M0_FACTOR32 = 16;
    static constexpr uint16_t N0_FACTOR32 = 16;

    template <typename T>
    static constexpr uint16_t K0_FACTOR32 = 32 / sizeof(T);

    static constexpr uint16_t K0_SCALE_FACTOR32 = 1;
    static constexpr uint16_t M_L1_BLOCK = 256;
    static constexpr uint16_t N_L1_BLOCK = 256;
    static constexpr uint16_t K_L1_BLOCK =
        CalculateKL1BlockSize<K0_FACTOR32<AType>, AType>(M_L1_BLOCK, N_L1_BLOCK, L1_BLOCK_SIZE);
    static constexpr uint16_t M_L0_BLOCK = M_L1_BLOCK >> 1;
    static constexpr uint16_t N_L0_BLOCK = N_L1_BLOCK >> 1;
    static constexpr uint16_t K_L0_BLOCK = K_L1_BLOCK;
    static constexpr uint32_t A_L1_ROWS_CAPACITY_BYTES = 256 * 1024;
    static constexpr uint32_t A_L1_ROWS_CAPACITY_ELEMENTS = A_L1_ROWS_CAPACITY_BYTES / sizeof(AType);
    static constexpr uint32_t A_L1_ROWS_SCALES_CAPACITY_BYTES = A_L1_ROWS_CAPACITY_BYTES / 16;
    static constexpr uint32_t A_L1_ROWS_SCALES_CAPACITY_ELEMENTS = A_L1_ROWS_SCALES_CAPACITY_BYTES / sizeof(AScaleType);
    static constexpr uint32_t A_L1_TENSOR_ELEMENT_SIZE = M_L1_BLOCK * K_L1_BLOCK;
    static constexpr uint32_t B_L1_TENSOR_ELEMENT_SIZE = N_L1_BLOCK * K_L1_BLOCK;
    static constexpr uint32_t A_SCALE_L1_TENSOR_ELEMENT_SIZE =
        M_L1_BLOCK * (K_L1_BLOCK / K0_FACTOR32<AType>)*K0_SCALE_FACTOR32;
    static constexpr uint32_t B_SCALE_L1_TENSOR_ELEMENT_SIZE =
        N_L1_BLOCK * (K_L1_BLOCK / K0_FACTOR32<AType>)*K0_SCALE_FACTOR32;
    static constexpr uint32_t A_SCALE_L1_TENSOR_BYTE_SIZE = A_SCALE_L1_TENSOR_ELEMENT_SIZE * sizeof(AScaleType);
    static constexpr uint32_t B_L1_TENSOR_BYTE_SIZE = B_L1_TENSOR_ELEMENT_SIZE * sizeof(AType);
    static constexpr uint32_t B_SCALE_L1_TENSOR_BYTE_SIZE = B_SCALE_L1_TENSOR_ELEMENT_SIZE * sizeof(AScaleType);
    static constexpr bool LOAD_FIRST_PACK = 1;
    static constexpr bool LOAD_SECOND_PACK = 1;
    static constexpr uint8_t KERNEL_MODE = DESCR::kernelMode;

private:
    __aicore__ inline void AllocTensors();

    __aicore__ inline void ProcessImpl(const uint32_t mSize, const uint32_t nSize, const bool isSingleMode,
        const uint32_t kLocalSize, const uint32_t nLocalSize);

    __aicore__ inline bool CalculateBlocksParams(
        uint32_t &nGlobBegin, uint32_t &nGlobSize, bool &isSingleMode, uint16_t &nLocalSize, uint16_t &kLocalSize);

    template <uint8_t STORE_ORDER>
    __aicore__ inline void StoreResult(const LocalTensor<float> &cL0CTensor, const uint64_t mL0CBegin,
        const uint64_t mL0CSize, const uint64_t nL0CBegin, const uint64_t nL0CSize);

    template <uint8_t STAGE>
    __aicore__ inline void LoadBTensorToL1(const LocalTensor<AType> &bL1Tensor, const uint32_t kL1Begin,
        const uint32_t kL1Size, const uint32_t nL1Begin, const uint32_t nL1Size, const uint32_t kGlobalTensorSize);

    template <uint8_t STAGE>
    __aicore__ inline void LoadATensorToL1(const LocalTensor<AType> &aL1Tensor, const uint64_t mL1Begin,
        const uint64_t mL1Size, const uint32_t kL1Begin, const uint32_t kL1Size, const uint32_t kGlobalTensorSize);

    template <uint8_t STAGE>
    __aicore__ inline void LoadBScalesTensorToL1(const LocalTensor<AScaleType> &bL1Tensor, const uint32_t kL1Begin,
        const uint32_t kL1Size, const uint32_t nL1Begin, const uint32_t nL1Size);

    template <uint8_t STAGE>
    __aicore__ inline void LoadAScalesTensorToL1(const LocalTensor<AScaleType> &aL1Tensor, const uint64_t mL1Begin,
        const uint64_t mL1Size, const uint32_t kL1Begin, const uint32_t kL1Size);

    template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
    __aicore__ inline void CallKLoopDecode1x1(const uint32_t mSize, const uint32_t nL1Begin, const uint16_t nL1Size,
        const uint16_t kL1SizeA, const uint16_t kL1SizeB);

    template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
    __aicore__ inline void CallKLoopDecode1xN(const uint32_t mSize, const uint32_t nGBegin, const uint16_t nGSize,
        const uint16_t nLocalSize, const uint32_t kL1SizeB, const uint32_t kL1SizeA);

    template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
    __aicore__ inline void CalculateMatmul1x1Decode(const LocalTensor<float> &cL0CTensor,
        const LocalTensor<AType> &aL1Tensor, const LocalTensor<AType> &bL1Tensor,
        const LocalTensor<AScaleType> &aScalesL1Tensor, const LocalTensor<AScaleType> &bScalesL1Tensor,
        const uint32_t mSize, const uint32_t kL1Offset, const uint32_t kL1ASize, const uint32_t kL1BSize,
        const uint32_t nL1Begin, const uint32_t nL1Size, const bool isNeedToFreeATensor, const bool isKBFirstIter,
        const bool isKBLastIter);

    template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
    __aicore__ inline void CalculateMatmul1xNDecode(const LocalTensor<float> &cL0CTensor,
        const LocalTensor<AType> &aL1Tensor, const LocalTensor<AType> &bL1Tensor,
        const LocalTensor<AScaleType> &aScaleL1Tensor, const LocalTensor<AScaleType> &bScaleL1Tensor,
        const uint32_t mSize, const uint32_t nL1Begin, const uint32_t nL1Size, const uint32_t kL1Offset,
        const uint32_t kL1ASize, const uint32_t kL1BSize, const bool isKBFirstIter, const bool isKBLastIter);

    template <uint8_t STAGE>
    __aicore__ inline void LoadAToL0AWithScales(const LocalTensor<AType> &aL0ATensor,
        const LocalTensor<AType> &aL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor, const uint16_t mL0Begin,
        const uint16_t mL0Size, const uint16_t kL0Begin, const uint16_t kL0Size, const uint32_t mL1LocalSize,
        const uint32_t kL1LocalSize);

    template <uint8_t STAGE>
    __aicore__ inline void LoadBToL0BWithScales(const LocalTensor<AType> &bL0BTensor,
        const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t kL0Begin,
        const uint16_t kL0Size, const uint16_t nL0Begin, const uint16_t nL0Size, const uint32_t kL1Size,
        const uint32_t nL1Size);

    template <uint8_t STAGE>
    __aicore__ inline void MMadCall(const LocalTensor<float> &cL0CTensor, const LocalTensor<AType> &aL0ATensor,
        const LocalTensor<AType> &bL0BTensor, const uint16_t mL0Size, const uint16_t kL0Size, const uint16_t nL0Size,
        const bool isInitL0CZero, const bool storeToFixpipe);

    __aicore__ inline void ReduceDpProjection(const uint32_t mSize, const uint32_t upBatchVal);

    template <typename DstType>
    __aicore__ inline void ReducePartialResultsOpt(const LocalTensor<float> &result,
        const LocalTensor<float> &inputTensor, const uint16_t tensBatch, const uint32_t tensorSize,
        const bool isFirstBlock, const bool isLastBlock);

    template <typename DstType, uint32_t MAX_UB_BLOCK_SIZE>
    __aicore__ inline void ReduceDpForDecode(const LocalTensor<float> &dstTensor, LocalTensor<float> &tmpTensor1,
        LocalTensor<float> &tmpTensor2, const GlobalTensor<float> &srcGmTensor, const uint64_t mSize,
        const uint32_t rank, const uint32_t upBatch);

private:
private:
    TPipe *pipe_;
    GlobalTensor<AType> aGm;
    GlobalTensor<AScaleType> aScalesGm;
    GlobalTensor<AType> upAGm;
    GlobalTensor<float> notReducedDp;
    GlobalTensor<AType> bGm;
    GlobalTensor<AScaleType> bScalesGm;
    GlobalTensor<AType> upBGm;
    GlobalTensor<CType> cGm;
    LocalTensor<AType> aL1Row, b1L1Tensor, b2L1Tensor, aUpL1Tensor;
    LocalTensor<AScaleType> aL1ScalesRow, b1ScaleL1Tensor, b2ScaleL1Tensor;
    LocalTensor<AType> a1L0ATensorR, a2L0ATensorR, b1L0BTensorR, b2L0BTensorR;
    LocalTensor<float> c1L0CTensorR, c2L0CTensorR, c3L0CTensorR, c4L0CTensorR, c1234L0CTensor, a1UBTensor, a2UBTensor,
        upActivationInUb;
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0ABuf;
    TBuf<TPosition::B2> l0BBuf;
    TBuf<TPosition::CO1> l0CBuf;
    TBuf<TPosition::VECCALC> ubBuf;
    L1MatmulCache::L1MemCache<AType> aL1QuantCache;
    L1MatmulCache::L1MemCache<AScaleType> aL1ScaleCache;
    uint32_t kGSize, kSizeStage0, kSizeStage1;
    uint32_t nSize, scaleKSize;
    uint32_t l1Size, l0ASize, l0BSize, l0CSize;
    uint32_t ppAL1Factor, ppBL1Factor, ppCL0CFactor, ppMAFactor, ppMBFactor;
    bool isLoadARow, upAWasLoaded;
    bool aHasSmallL1CacheSize;
    uint32_t a12L0ASize, b12L0BSize, c1234L0CSize, upBatchVal;
    uint64_t mOffset, nOffset, mGlobalSize;
};

template <MX4_UP_MATMUL_TEMPLATES_INIT>
__aicore__ inline bool MX4_UP_MATMUL_TEMPLATE_VALUES::CalculateBlocksParams(
    uint32_t &nGlobBegin, uint32_t &nGlobSize, bool &isSingleMode, uint16_t &nLocalSize, uint16_t &kLocalSize) {
    const uint16_t aiCoreIdx = (g_coreType == AscendC::AIC) ? (GetBlockIdxImpl()) : (GetBlockIdxImpl() >> 1);
    const uint64_t numCores = GetBlockNum();

    uint64_t nLSize = nSize / numCores;
    uint64_t nTailNum = nSize % numCores;
    bool hasTailVal = aiCoreIdx < nTailNum;
    uint32_t nTailBeginOffset = (hasTailVal) ? aiCoreIdx : nTailNum;
    uint64_t nLocalSizeWithTail = nLSize + static_cast<uint32_t>(!!hasTailVal);
    nGlobBegin = aiCoreIdx * nLSize + nTailBeginOffset;
    nGlobSize = nLocalSizeWithTail;
    if (nLocalSizeWithTail == 0) {
        return false;
    }
    isSingleMode = nGlobSize <= (2 * N_L0_BLOCK);
    if (isSingleMode) {
        nLocalSize = nGlobSize;
        kLocalSize = L1_BLOCK_SIZE / CeilAlignByFactor<N0_FACTOR32>(nLocalSize);
        kLocalSize = CeilDownAlignByFactor<K0_FACTOR32<AType>>(kLocalSize);
        return true;
    }
    const uint32_t kGlobSize = Max(kSizeStage0, kSizeStage1);
    const uint32_t nCoreFractalBlocks = CeilUpDivByFactor<N0_FACTOR32>(nGlobSize);
    const uint32_t kCoreFractalBlocks = CeilUpDivByFactor<K0_FACTOR32<AType>>(kGlobSize);
    const uint32_t maxL1FractalBlocks = L1_BLOCK_SIZE / N0_FACTOR32 / K0_FACTOR32<AType>;
    const uint32_t maxPossibleNFractalBlocksInL1Tensor = Min(maxL1FractalBlocks, nCoreFractalBlocks);
    const uint32_t minPossibleNFractalBlocksInL1Tensor = 3;
    uint32_t minL1Blocks = nCoreFractalBlocks * kCoreFractalBlocks;
    uint32_t nFractalBlocksInL1 = 1;
    uint32_t kFractalBlocksInL1 = 1;
    for (uint32_t numNFractalBlocksInL1 = minPossibleNFractalBlocksInL1Tensor;
         numNFractalBlocksInL1 <= maxPossibleNFractalBlocksInL1Tensor; ++numNFractalBlocksInL1) {
        uint32_t numKFractalBlocksInL1 = maxL1FractalBlocks / numNFractalBlocksInL1;
        const uint32_t currentL1BlocksByN = (nCoreFractalBlocks + numNFractalBlocksInL1 - 1) / numNFractalBlocksInL1;
        const uint32_t currentL1BlocksByK = (kCoreFractalBlocks + numKFractalBlocksInL1 - 1) / numKFractalBlocksInL1;
        const uint32_t currentL1BlocksByCore = currentL1BlocksByN * currentL1BlocksByK;
        if (minL1Blocks > currentL1BlocksByCore) {
            minL1Blocks = currentL1BlocksByCore;
            nFractalBlocksInL1 = numNFractalBlocksInL1;
            kFractalBlocksInL1 = numKFractalBlocksInL1;
        } else if (minL1Blocks == currentL1BlocksByCore) {
            constexpr int32_t FRACTAL_BLOCKS_IN_N = N_L1_BLOCK / N0_FACTOR32;
            const int diffOld = static_cast<int32_t>(nFractalBlocksInL1) - FRACTAL_BLOCKS_IN_N;
            const int diffNew = static_cast<int32_t>(numNFractalBlocksInL1) - FRACTAL_BLOCKS_IN_N;
            const uint32_t absDiffOld = static_cast<uint32_t>(Abs(diffOld));
            const uint32_t absDiffNew = static_cast<uint32_t>(Abs(diffNew));
            if (absDiffNew < absDiffOld) {
                nFractalBlocksInL1 = numNFractalBlocksInL1;
                kFractalBlocksInL1 = numKFractalBlocksInL1;
            }
        }
    }
    nLocalSize = Min(nFractalBlocksInL1 * N0_FACTOR32, nGlobSize);
    kLocalSize = Min(kFractalBlocksInL1 * K0_FACTOR32<AType>, kGlobSize);
    return true;
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::ProcessImpl(const uint32_t mSize, const uint32_t nGlobSize,
    const bool isSingleMode, const uint32_t kLocalSizeB, const uint32_t nLocalSize) {
    // Calculating kLocalSize for ATensor
    upAWasLoaded = false;
    uint16_t kLocalSizeA = 0;
    {
        const uint16_t blocksInL1 = L1_BLOCK_SIZE / M0_FACTOR32 / K0_FACTOR32<AType>;

        const uint16_t maxKBlocksInL1ATensor = blocksInL1 / (CeilAlignByFactor<M0_FACTOR32>(mSize) / M0_FACTOR32);
        const uint16_t numKBlocksInL1BTensor = CeilAlignByFactor<K0_FACTOR32<AType>>(kLocalSizeB) / K0_FACTOR32<AType>;
        uint32_t numKBlocksInL1ATensor = (maxKBlocksInL1ATensor / numKBlocksInL1BTensor) * numKBlocksInL1BTensor;
        numKBlocksInL1ATensor = Min(numKBlocksInL1ATensor, Max(kSizeStage0, kSizeStage1));
        kLocalSizeA = numKBlocksInL1ATensor * K0_FACTOR32<AType>;
        kLocalSizeA = Min(kLocalSizeA, Max(kSizeStage0, kSizeStage1));
    }

    if (likely(isSingleMode)) {
        CallKLoopDecode1x1<0, true, false>(mSize, 0, nLocalSize, kLocalSizeA, kLocalSizeB);
        CallKLoopDecode1x1<1, false, true>(mSize, 0, nLocalSize, kLocalSizeA, kLocalSizeB);
    } else {
        const uint32_t maxAllowedNSizeForSingleK =
            CeilDownAlignByFactor<N0_FACTOR32>(l0CSize / sizeof(float) / CeilAlignByFactor<M0_FACTOR32>(mSize));
        for (uint32_t nGBegin = 0; nGBegin < nGlobSize; nGBegin += maxAllowedNSizeForSingleK) {
            const uint32_t nGSize = Min(maxAllowedNSizeForSingleK, nGlobSize - nGBegin);
            CallKLoopDecode1xN<0, true, false>(mSize, nGBegin, nGSize, nLocalSize, kLocalSizeB, kLocalSizeA);
            PipeBarrier<PIPE_M>();
            CallKLoopDecode1xN<1, false, true>(mSize, nGBegin, nGSize, nLocalSize, kLocalSizeB, kLocalSizeA);
        }
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CalculateMatmul1x1Decode(const LocalTensor<float> &cL0CTensor,
    const LocalTensor<AType> &aL1Tensor, const LocalTensor<AType> &bL1Tensor,
    const LocalTensor<AScaleType> &aScalesL1Tensor, const LocalTensor<AScaleType> &bScalesL1Tensor,
    const uint32_t mSize, const uint32_t kL1Offset, const uint32_t kL1ASize, const uint32_t kL1BSize,
    const uint32_t nL1Begin, const uint32_t nL1Size, const bool isNeedToFreeATensor, const bool isKBFirstIter,
    const bool isKBLastIter) {
    constexpr uint16_t MAX_K_VALUE = 2016;
    const uint32_t kAL0BlockSize = a12L0ASize / sizeof(AType) / CeilAlignByFactor<M0_FACTOR32>(mSize);
    const uint32_t kBL0BlockSize = b12L0BSize / sizeof(AType) / CeilAlignByFactor<N0_FACTOR32>(nL1Size);
    uint32_t kL0BlockSize = Min(kAL0BlockSize, kBL0BlockSize);
    kL0BlockSize = Min(kL0BlockSize, kL1BSize);
    kL0BlockSize = Min(kL0BlockSize, MAX_K_VALUE);
    kL0BlockSize = (kL0BlockSize / K0_FACTOR32<AType>)*K0_FACTOR32<AType>;
    const bool initZeroBuffer = isKBFirstIter;
    for (uint32_t kL0Begin = 0; kL0Begin < kL1BSize; kL0Begin += kL0BlockSize) {
        const uint16_t kL0Size = Min(kL0BlockSize, kL1BSize - kL0Begin);

        LocalTensor<AType> &bL0BTensor = (ppMBFactor == 0) ? b1L0BTensorR : b2L0BTensorR;
        LocalTensor<AType> &aL0ATensor = (ppMAFactor == 0) ? a1L0ATensorR : a2L0ATensorR;
        const bool isLastL0Iter = (kL1BSize - kL0Begin) <= kL0BlockSize;
        const bool isLastKIter = isKBLastIter && isLastL0Iter;
        const bool isFirstL0Iter = kL0Begin == 0;
        GetBuffImpl<PIPE_MTE1, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);
        if (isFirstL0Iter) {
            GetBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }

        LoadBToL0BWithScales<STAGE>(
            bL0BTensor, bL1Tensor, bScalesL1Tensor, kL0Begin, kL0Size, 0, nL1Size, kL1BSize, nL1Size);

        if (isLastL0Iter) {
            ReleaseBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);

        GetBuffImpl<PIPE_MTE1, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);
        if constexpr (STAGE == 0) {
            GetBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
        } else {
            if (unlikely(!upAWasLoaded)) {
                wait_intra_block(PIPE_MTE1, EVT_AIV_2_AIC_0);
                upAWasLoaded = true;
            }
        }
        LoadAToL0AWithScales<STAGE>(
            aL0ATensor, aL1Tensor, aScalesL1Tensor, 0, mSize, kL0Begin + kL1Offset, kL0Size, mSize, kL1ASize);
        if constexpr (STAGE == 0) {
            ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
        }
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);

        GetBuffImpl<PIPE_M, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);
        GetBuffImpl<PIPE_M, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);
        GetBuffImpl<PIPE_M, false>(EVT_FIX_M_0 + ppCL0CFactor);
        MMadCall<STAGE>(cL0CTensor, aL0ATensor, bL0BTensor, CeilAlignByFactor<M0_FACTOR32>(mSize),
            CeilAlignByFactor<K0_FACTOR32<AType>>(kL0Size), CeilAlignByFactor<N0_FACTOR32>(nL1Size),
            INIT_L0C && isFirstL0Iter && initZeroBuffer, false);
        ReleaseBuffImpl<PIPE_M, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);
        ReleaseBuffImpl<PIPE_M, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);
        ReleaseBuffImpl<PIPE_M, false>(EVT_FIX_M_0 + ppCL0CFactor);

        if constexpr (STORE_LOC) {
            if (isLastKIter) {
                GetBuffImpl<PIPE_FIX, false>(EVT_FIX_M_0 + ppCL0CFactor);
                StoreResult<STORE_ORDER_NZ2ND>(cL0CTensor, 0, mSize, nL1Begin, nL1Size);
                ReleaseBuffImpl<PIPE_FIX, false>(EVT_FIX_M_0 + ppCL0CFactor);
            }
        }
        ppMBFactor = 1 - ppMBFactor;
        ppMAFactor = 1 - ppMAFactor;
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CalculateMatmul1xNDecode(const LocalTensor<float> &cL0CTensor,
    const LocalTensor<AType> &aL1Tensor, const LocalTensor<AType> &bL1Tensor,
    const LocalTensor<AScaleType> &aScalesL1Tensor, const LocalTensor<AScaleType> &bScalesL1Tensor,
    const uint32_t mSize, const uint32_t nL1Begin, const uint32_t nL1Size, const uint32_t kL1Offset,
    const uint32_t kL1ASize, const uint32_t kL1BSize, const bool isKBFirstIter, const bool isKBLastIter) {
    const uint32_t maxAllowedNL0 = CeilDownAlignByFactor<N0_FACTOR32>(L0_BLOCK_SIZE / kL1BSize);
    const uint32_t numMultiBlocks = (nL1Size + maxAllowedNL0 - 1) / maxAllowedNL0;
    const uint32_t alignedMSize = CeilAlignByFactor<M0_FACTOR32>(mSize);
    LocalTensor<AType> &aL0ATensor = (ppMAFactor == 0) ? a1L0ATensorR : a2L0ATensorR;
    if constexpr (STAGE == 0) {
        GetBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    } else {
        if (unlikely(!upAWasLoaded)) {
            wait_intra_block(PIPE_MTE1, EVT_AIV_2_AIC_0);
            upAWasLoaded = true;
        }
    }
    GetBuffImpl<PIPE_MTE1, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);
    LoadAToL0AWithScales<STAGE>(aL0ATensor, aL1Tensor, aScalesL1Tensor, 0, mSize, kL1Offset, kL1BSize, mSize, kL1ASize);
    if constexpr (STAGE == 0) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    ReleaseBuffImpl<PIPE_MTE1, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);
    for (uint32_t nL0Begin = 0; nL0Begin < nL1Size; nL0Begin += maxAllowedNL0) {
        const uint16_t nL0Size = Min(maxAllowedNL0, nL1Size - nL0Begin);
        LocalTensor<AType> &bL0ATensor = (ppMBFactor == 0) ? b1L0BTensorR : b2L0BTensorR;
        GetBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        GetBuffImpl<PIPE_MTE1, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);
        LoadBToL0BWithScales<STAGE>(
            bL0ATensor, bL1Tensor, bScalesL1Tensor, 0, kL1BSize, nL0Begin, nL0Size, kL1BSize, nL1Size);
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);

        GetBuffImpl<PIPE_M, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);
        GetBuffImpl<PIPE_M, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);
        GetBuffImpl<PIPE_M, false>(EVT_FIX_M_0 + ppCL0CFactor);
        MMadCall<STAGE>(cL0CTensor[alignedMSize * nL0Begin], aL0ATensor, bL0ATensor, alignedMSize,
            CeilAlignByFactor<K0_FACTOR32<AType>>(kL1BSize), CeilAlignByFactor<N0_FACTOR32>(nL0Size),
            INIT_L0C && isKBFirstIter, STORE_LOC && isKBLastIter);
        ReleaseBuffImpl<PIPE_M, false>(EVT_C_A_MTE1_M_0 + ppMAFactor);
        ReleaseBuffImpl<PIPE_M, false>(EVT_C_B_MTE1_M_0 + ppMBFactor);
        ReleaseBuffImpl<PIPE_M, false>(EVT_FIX_M_0 + ppCL0CFactor);
        if constexpr (STORE_LOC) {
            if (isKBLastIter) {
                GetBuffImpl<PIPE_FIX, false>(EVT_FIX_M_0 + ppCL0CFactor);
                StoreResult<STORE_ORDER_NZ2ND>(
                    cL0CTensor[alignedMSize * nL0Begin], 0, mSize, nL1Begin + nL0Begin, nL0Size);
                ReleaseBuffImpl<PIPE_FIX, false>(EVT_FIX_M_0 + ppCL0CFactor);
            }
        }
        ppCL0CFactor = (ppCL0CFactor + 1) % 4;
        ppMBFactor = 1 - ppMBFactor;
    }
    ppMAFactor = 1 - ppMAFactor;
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CallKLoopDecode1x1(const uint32_t mSize, const uint32_t nL1Begin,
    const uint16_t nL1Size, const uint16_t kL1SizeA, const uint16_t kL1SizeB) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    uint32_t kL1ANext = 0;
    uint32_t kL1ASize = 0;
    uint32_t kL1ABegin = 0;
    const uint32_t kSizeByStage = (STAGE == 0) ? kSizeStage0 : kSizeStage1;
    LocalTensor<AType> aL1Tensor;
    LocalTensor<AScaleType> aScaleL1Tensor;
    if constexpr (STAGE == 1) {
        aL1Tensor = aUpL1Tensor;
    }
    LocalTensor<float> cL0CTensor = c1234L0CTensor;
    for (uint32_t kL1BBegin = 0; kL1BBegin < kSizeByStage; kL1BBegin += kL1SizeB) {
        const bool isKBFirstIter = (kL1BBegin == 0);
        const bool isKBLastIter = (kSizeByStage - kL1BBegin) <= kL1SizeB;
        LocalTensor<AType> &bL1Tensor = (ppBL1Factor == 0) ? b1L1Tensor : b2L1Tensor;
        LocalTensor<AScaleType> &bScaleL1Tensor = (ppBL1Factor == 0) ? b1ScaleL1Tensor : b2ScaleL1Tensor;
        const uint32_t kL1BSize = Min(kL1SizeB, kSizeByStage - kL1BBegin);
        GetBuffImpl<PIPE_MTE2, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        LoadBTensorToL1<STAGE>(bL1Tensor, kL1BBegin, kL1BSize, nL1Begin, nL1Size, kSizeByStage);
        if constexpr (CurrentMatmulDescriptor::HAS_SCALES) {
            LoadBScalesTensorToL1<STAGE>(bScaleL1Tensor, kL1BBegin, kL1BSize, nL1Begin, nL1Size);
        }
        ReleaseBuffImpl<PIPE_MTE2, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        if (kL1ANext == kL1BBegin) {
            kL1ABegin = kL1ANext;
            kL1ANext = Min(kL1ABegin + kL1SizeA, kSizeByStage);
            kL1ASize = kL1ANext - kL1ABegin;
            if constexpr (STAGE == 0) {
                GetBuffImpl<PIPE_MTE2, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
                if constexpr (STAGE == 0) {
                    aL1Tensor = aL1Row[ppAL1Factor * L1_BLOCK_SIZE];
                    aScaleL1Tensor = aL1ScalesRow[ppAL1Factor * L1_BLOCK_SIZE / 32];
                }

                LoadATensorToL1<STAGE>(aL1Tensor, 0, mSize, kL1ABegin, kL1ASize, kSizeByStage);
                if constexpr (CurrentMatmulDescriptor::HAS_SCALES) {
                    LoadAScalesTensorToL1<STAGE>(aScaleL1Tensor, 0, mSize, kL1ABegin, kL1ASize);
                }
                ReleaseBuffImpl<PIPE_MTE2, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
                isLoadARow = true;
            }
        }
        const uint16_t kL1Offset = kL1BBegin - kL1ABegin;
        const bool isNeedToFreeATensor = (STAGE == 0) ? ((kL1ANext - kL1BBegin) <= kL1BSize) : false;
        CalculateMatmul1x1Decode<STAGE, INIT_L0C, STORE_LOC>(cL0CTensor, aL1Tensor, bL1Tensor, aScaleL1Tensor,
            bScaleL1Tensor, mSize, kL1Offset, kL1ASize, kL1BSize, nL1Begin, nL1Size, isNeedToFreeATensor, isKBFirstIter,
            isKBLastIter);

        ppBL1Factor = 1 - ppBL1Factor;
        if (isNeedToFreeATensor) {
            ppAL1Factor = 1 - ppAL1Factor;
        }
        isLoadARow = false;
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CallKLoopDecode1xN(const uint32_t mSize, const uint32_t nGBegin,
    const uint16_t nGSize, const uint16_t nLocalSize, const uint32_t kL1SizeB, const uint32_t kL1SizeA) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    uint32_t kL1ANext = 0;
    uint32_t kL1ASize = 0;
    uint32_t kL1ABegin = 0;
    const uint32_t kSizeByStage = (STAGE == 0) ? kSizeStage0 : kSizeStage1;
    LocalTensor<AType> aL1Tensor;
    LocalTensor<AScaleType> aScaleL1Tensor;

    if constexpr (STAGE == 1) {
        aL1Tensor = aUpL1Tensor;
    }
    LocalTensor<float> cL0CTensor = c1234L0CTensor;
    const uint32_t nGEnd = nGBegin + nGSize;
    const uint32_t mSizeAligned = CeilAlignByFactor<M0_FACTOR32>(mSize);
    for (uint32_t kL1BBegin = 0; kL1BBegin < kSizeByStage; kL1BBegin += kL1SizeB) {
        const bool isKBFirstIter = (kL1BBegin == 0);
        const bool isKBLastIter = (kSizeByStage - kL1BBegin) <= kL1SizeB;
        const uint32_t kL1BSize = Min(kL1SizeB, kSizeByStage - kL1BBegin);
        ppCL0CFactor = 0;
        for (uint32_t nL1Begin = nGBegin; nL1Begin < nGEnd; nL1Begin += nLocalSize) {
            const uint32_t nL1Size = Min(nLocalSize, nGSize - (nL1Begin - nGBegin));
            LocalTensor<AType> &bL1Tensor = (ppBL1Factor == 0) ? b1L1Tensor : b2L1Tensor;
            LocalTensor<AScaleType> &bScaleL1Tensor = (ppBL1Factor == 0) ? b1ScaleL1Tensor : b2ScaleL1Tensor;

            LocalTensor<float> cL0CTensor = c1234L0CTensor[mSizeAligned * (nL1Begin - nGBegin)];
            GetBuffImpl<PIPE_MTE2, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
            LoadBTensorToL1<STAGE>(bL1Tensor, kL1BBegin, kL1BSize, nL1Begin, nL1Size, kSizeByStage);
            if constexpr (CurrentMatmulDescriptor::HAS_SCALES) {
                LoadBScalesTensorToL1<STAGE>(bScaleL1Tensor, kL1BBegin, kL1BSize, nL1Begin, nL1Size);
            }
            ReleaseBuffImpl<PIPE_MTE2, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);

            if ((nL1Begin == nGBegin) && (kL1ANext == kL1BBegin)) {
                kL1ABegin = kL1ANext;
                kL1ANext = Min(kL1ABegin + kL1SizeA, kSizeByStage);
                kL1ASize = kL1ANext - kL1ABegin;
                if constexpr (STAGE == 0) {
                    aL1Tensor = aL1Row[ppAL1Factor * L1_BLOCK_SIZE];
                    aScaleL1Tensor = aL1ScalesRow[ppAL1Factor * L1_BLOCK_SIZE / 32];
                    GetBuffImpl<PIPE_MTE2, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
                    LoadATensorToL1<STAGE>(aL1Tensor, 0, mSize, kL1ABegin, kL1ASize, kSizeByStage);
                    if constexpr (CurrentMatmulDescriptor::HAS_SCALES) {
                        LoadAScalesTensorToL1<STAGE>(aScaleL1Tensor, 0, mSize, kL1ABegin, kL1ASize);
                    }
                    ReleaseBuffImpl<PIPE_MTE2, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
                    isLoadARow = true;
                }
            }
            CalculateMatmul1xNDecode<STAGE, INIT_L0C, STORE_LOC>(cL0CTensor, aL1Tensor, bL1Tensor, aScaleL1Tensor,
                bScaleL1Tensor, mSize, nL1Begin, nL1Size, kL1BBegin - kL1ABegin, kL1ASize, kL1BSize, isKBFirstIter,
                isKBLastIter);
            ppBL1Factor = 1 - ppBL1Factor;
            if constexpr (STAGE == 0) {
                if (isLoadARow) {
                    ppAL1Factor = 1 - ppAL1Factor;
                    isLoadARow = false;
                }
            }
        }
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::AllocTensors() {
    uint32_t l1OffsetPtr = 0;
    aUpL1Tensor = l1Buf.GetWithOffset<AType>(M_L1_BLOCK * K_L1_BLOCK, l1OffsetPtr);
    l1OffsetPtr += M_L1_BLOCK * K_L1_BLOCK * sizeof(AType);

    aL1Row = l1Buf.GetWithOffset<AType>(A_L1_ROWS_CAPACITY_ELEMENTS, l1OffsetPtr);
    l1OffsetPtr += A_L1_ROWS_CAPACITY_BYTES;

    b1L1Tensor = l1Buf.GetWithOffset<AType>(B_L1_TENSOR_ELEMENT_SIZE, l1OffsetPtr);
    l1OffsetPtr += B_L1_TENSOR_BYTE_SIZE;

    b2L1Tensor = l1Buf.GetWithOffset<AType>(B_L1_TENSOR_ELEMENT_SIZE, l1OffsetPtr);
    l1OffsetPtr += B_L1_TENSOR_BYTE_SIZE;

    aL1ScalesRow = l1Buf.GetWithOffset<AScaleType>(A_L1_ROWS_SCALES_CAPACITY_ELEMENTS, l1OffsetPtr);
    l1OffsetPtr += A_L1_ROWS_SCALES_CAPACITY_BYTES;

    b1ScaleL1Tensor = l1Buf.GetWithOffset<AScaleType>(B_SCALE_L1_TENSOR_ELEMENT_SIZE, l1OffsetPtr);
    l1OffsetPtr += B_SCALE_L1_TENSOR_BYTE_SIZE;

    b2ScaleL1Tensor = l1Buf.GetWithOffset<AScaleType>(B_SCALE_L1_TENSOR_ELEMENT_SIZE, l1OffsetPtr);
    l1OffsetPtr += B_SCALE_L1_TENSOR_BYTE_SIZE;

    a12L0ASize = l0ASize / 2;
    b12L0BSize = l0BSize / 2;
    c1234L0CSize = l0CSize / 4;
    a1L0ATensorR = l0ABuf.GetWithOffset<AType>(a12L0ASize / sizeof(AType), 0);

    a2L0ATensorR = l0ABuf.GetWithOffset<AType>(a12L0ASize / sizeof(AType), a12L0ASize);

    b1L0BTensorR = l0BBuf.GetWithOffset<AType>(b12L0BSize / sizeof(AType), 0);

    b2L0BTensorR = l0BBuf.GetWithOffset<AType>(b12L0BSize / sizeof(AType), b12L0BSize);
    uint32_t l0COffsetPtr = 0;
    c1L0CTensorR = l0CBuf.GetWithOffset<float>(c1234L0CSize / sizeof(float), l0COffsetPtr);
    c1234L0CTensor = l0CBuf.GetWithOffset<float>(l0CSize / sizeof(float), 0);
    l0COffsetPtr += c1234L0CSize;

    c2L0CTensorR = l0CBuf.GetWithOffset<float>(c1234L0CSize / sizeof(float), l0COffsetPtr);
    l0COffsetPtr += c1234L0CSize;

    c3L0CTensorR = l0CBuf.GetWithOffset<float>(c1234L0CSize / sizeof(float), l0COffsetPtr);
    l0COffsetPtr += c1234L0CSize;

    c4L0CTensorR = l0CBuf.GetWithOffset<float>(c1234L0CSize / sizeof(float), l0COffsetPtr);
    l0COffsetPtr += c1234L0CSize;

    uint32_t ubOffset = 0;
    a1UBTensor = ubBuf.GetWithOffset<float>(L1_BLOCK_SIZE / sizeof(float), ubOffset);
    ubOffset += L1_BLOCK_SIZE;
    a2UBTensor = ubBuf.GetWithOffset<float>(L1_BLOCK_SIZE / sizeof(float), ubOffset);
    ubOffset += L1_BLOCK_SIZE;

    upActivationInUb = ubBuf.GetWithOffset<float>(L1_BLOCK_SIZE / sizeof(float), ubOffset);
    ubOffset += L1_BLOCK_SIZE;

    aL1QuantCache.Init(aL1Row, A_L1_ROWS_CAPACITY_ELEMENTS, M_L1_BLOCK, K_L1_BLOCK);
    aL1ScaleCache.Init(aL1ScalesRow, A_L1_ROWS_SCALES_CAPACITY_ELEMENTS, M_L1_BLOCK, K_L1_BLOCK / 32);
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::LoadATensorToL1(const LocalTensor<AType> &aL1Tensor,
    const uint64_t mL1Begin, const uint64_t mL1Size, const uint32_t kL1Begin, const uint32_t kL1Size,
    const uint32_t kGlobalTensorSize) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    using ADescr = typename CurrentMatmulDescriptor::A;
    GlobalTensor<AType> &gmSrc = (STAGE == 0) ? aGm : upAGm;
    static_assert(ADescr::ORDER != TensorDimsOrder::KM, "A Tensor has only MK ORDER!!!");
    if constexpr (ADescr::ORDER == TensorDimsOrder::MK) {
        if constexpr (ADescr::FORMAT == TensorDataFormat::ND) {
            Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = mL1Size;
            nd2nzParams.dstNzC0Stride = CeilAlignByFactor<M0_FACTOR32>(mL1Size);
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dValue = kL1Size;
            nd2nzParams.srcDValue = kGlobalTensorSize;
            uint64_t gmOffset = (mL1Begin + mOffset) * kGlobalTensorSize + kL1Begin;
            DataCopy(aL1Tensor, gmSrc[gmOffset], nd2nzParams);
        } else {
            // K1MK0
            const uint32_t k1Begin = kL1Begin / K0_FACTOR32<AType>;
            uint64_t gmOffset = k1Begin * mGlobalSize * K0_FACTOR32<AType> + (mL1Begin + mOffset) * K0_FACTOR32<AType>;
            DataCopyParams dcp;
            const uint32_t mL1SizeAligned = CeilAlignByFactor<M0_FACTOR32>(mL1Size);
            dcp.blockCount = CeilDivByFactor<K0_FACTOR32<AType>>(kL1Size);
            dcp.blockLen = mL1Size * K0_FACTOR32<AType> * sizeof(AType) / 32;
            dcp.srcStride = (mGlobalSize - mL1Size) * K0_FACTOR32<AType> * sizeof(AType) / 32;
            dcp.dstStride = (mL1SizeAligned - mL1Size) * K0_FACTOR32<AType> * sizeof(AType) / 32;

            if (dcp.blockCount != 0) {
                dcp.blockLen = mL1Size * K0_FACTOR32<AType> * sizeof(AType) / 32;
                dcp.srcStride = (mGlobalSize - mL1Size) * K0_FACTOR32<AType> * sizeof(AType) / 32;
                dcp.dstStride =
                    (CeilAlignByFactor<M0_FACTOR32>(mL1Size) - mL1Size) * K0_FACTOR32<AType> * sizeof(AType) / 32;
                DataCopy(aL1Tensor, gmSrc[gmOffset], dcp);
            }
            if ((kL1Size % K0_FACTOR32<AType>) != 0) {
                const uint16_t tailSize = kL1Size % K0_FACTOR32<AType>;
                DataCopyExtParams dcpt;
                dcpt.blockCount = mL1Size;
                dcpt.blockLen = tailSize * sizeof(AType);
                dcpt.srcStride = (K0_FACTOR32<AType> - tailSize) * sizeof(AType);
                dcpt.dstStride = 0;
                const uint64_t gmSrcTail =
                    ((kL1Begin + kL1Size) / K0_FACTOR32<AType>)*mGlobalSize * K0_FACTOR32<AType> +
                    (mL1Begin + mOffset) * K0_FACTOR32<AType>;
                DataCopyPad(aL1Tensor[(kL1Size / K0_FACTOR32<AType>)*mL1SizeAligned * K0_FACTOR32<AType>],
                    gmSrc[gmSrcTail], dcpt, {true, 0, static_cast<uint8_t>(K0_FACTOR32<AType> - tailSize), 0});
            }
        }
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::LoadBTensorToL1(const LocalTensor<AType> &bL1Tensor,
    const uint32_t kL1Begin, const uint32_t kL1Size, const uint32_t nL1Begin, const uint32_t nL1Size,
    const uint32_t kGlobalTensorSize) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    using BDescr = typename CurrentMatmulDescriptor::B;
    GlobalTensor<AType> &gmSrc = (STAGE == 0) ? bGm : upBGm;
    if constexpr (BDescr::ORDER == TensorDimsOrder::NK) {
        if constexpr (BDescr::FORMAT == TensorDataFormat::ND) {
            Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = nL1Size;
            nd2nzParams.dstNzC0Stride = CeilAlignByFactor<N0_FACTOR32>(nL1Size);
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dValue = kL1Size;
            nd2nzParams.srcDValue = kGlobalTensorSize;
            DataCopy(bL1Tensor, gmSrc[(nL1Begin + nOffset) * kGlobalTensorSize + kL1Begin], nd2nzParams);
        }
    } else //// KN order
    {
        using OriType = typename BDescr::Type;
        constexpr uint16_t LOCAL_N0_FACTOR32 = K0_FACTOR32<OriType>;
        constexpr uint16_t LOCAL_K0_FACTOR32 = N0_FACTOR32;
        uint32_t kL1SizeOri = kL1Size * sizeof(AType) / sizeof(OriType);
        uint32_t kL1SizeOriAligned = CeilAlignByFactor<LOCAL_K0_FACTOR32>(kL1SizeOri);
        uint32_t kL1BeginOri = kL1Begin * sizeof(AType) / sizeof(OriType);
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = kL1SizeOri;
        nd2nzParams.dValue = nL1Size;
        nd2nzParams.srcNdMatrixStride = 0;
        nd2nzParams.srcDValue = nSize;
        nd2nzParams.dstNzC0Stride = kL1SizeOriAligned;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 0;
        DataCopy(bL1Tensor.template ReinterpretCast<OriType>(),
            gmSrc.template ReinterpretCast<OriType>()[kL1BeginOri * nSize + (nL1Begin + nOffset)], nd2nzParams);
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::LoadAScalesTensorToL1(const LocalTensor<AScaleType> &aL1Tensor,
    const uint64_t mL1Begin, const uint64_t mL1Size, const uint32_t kL1Begin, const uint32_t kL1Size) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    using ADescr = typename CurrentMatmulDescriptor::AScale;
    static_assert(ADescr::ORDER != TensorDimsOrder::KM, "A ScalesTensor has only MK ORDER!!!");
    uint32_t stepScaleK = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL1Size);
    uint32_t scaleOffset = CeilDivByFactor<K0_FACTOR32<AType>>(kL1Begin);
    if constexpr (ADescr::FORMAT == TensorDataFormat::ND) {
        AscendC::Dn2NzParams dn2nzParams;
        dn2nzParams.dnNum = 1;
        dn2nzParams.dValue = mL1Size;
        dn2nzParams.nValue = stepScaleK;
        dn2nzParams.srcDnMatrixStride = 0;
        dn2nzParams.srcDValue = scaleKSize;
        dn2nzParams.dstNzC0Stride = stepScaleK;
        dn2nzParams.dstNzNStride = 1;
        dn2nzParams.dstNzMatrixStride = 0;
        DataCopy(aL1Tensor, aScalesGm[scaleOffset + (mL1Begin + mOffset) * scaleKSize], dn2nzParams);
    } else {
        const uint32_t mL1SizeAligned = CeilAlignByFactor<M0_FACTOR32>(mL1Size);
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = stepScaleK;
        nd2nzParams.dstNzC0Stride = stepScaleK;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dValue = mL1Size;
        nd2nzParams.srcDValue = mGlobalSize;

        DataCopy(aL1Tensor, aScalesGm[scaleOffset * mGlobalSize + (mL1Begin + mOffset)], nd2nzParams);
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::LoadBScalesTensorToL1(const LocalTensor<AScaleType> &bL1Tensor,
    const uint32_t kL1Begin, const uint32_t kL1Size, const uint32_t nL1Begin, const uint32_t nL1Size) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    using BDescr = typename CurrentMatmulDescriptor::BScale;
    if constexpr (BDescr::FORMAT == TensorDataFormat::ND) {
        uint32_t curN = nL1Size;
        uint32_t stepScaleK = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL1Size);
        uint32_t scaleOffset = CeilDivByFactor<K0_FACTOR32<AType>>(kL1Begin);
        AscendC::Dn2NzParams dn2nzParams;
        dn2nzParams.dnNum = 1;
        dn2nzParams.dValue = curN;
        dn2nzParams.nValue = stepScaleK;
        dn2nzParams.srcDnMatrixStride = 0;
        dn2nzParams.srcDValue = scaleKSize;
        dn2nzParams.dstNzC0Stride = stepScaleK;
        dn2nzParams.dstNzNStride = 1;
        dn2nzParams.dstNzMatrixStride = 0;
        DataCopy(bL1Tensor, bScalesGm[scaleOffset + (nL1Begin + nOffset) * scaleKSize], dn2nzParams);
    } else {
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::LoadBToL0BWithScales(const LocalTensor<AType> &bL0BTensor,
    const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t kL0Begin,
    const uint16_t kL0Size, const uint16_t nL0Begin, const uint16_t nL0Size, const uint32_t kL1Size,
    const uint32_t nL1Size) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    using InferBType = typename CurrentMatmulDescriptor::B::Type;
    using LoadDataCfg = typename DESCR::template BLoadDataConfig<STAGE>;
    LoadData2DParamsV2 loadDataParams;
    if constexpr (!LoadDataCfg::USE_TRANSPOSE) {
        const uint16_t nAlign = CeilUpDivByFactor<N0_FACTOR32>(nL0Size);
        uint16_t kAlign = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL0Size);
        loadDataParams.mStartPosition = nL0Begin / N0_FACTOR32;
        loadDataParams.kStartPosition = kL0Begin / K0_FACTOR32<AType>;
        loadDataParams.mStep = nAlign;
        loadDataParams.kStep = kAlign;
        loadDataParams.srcStride = CeilUpDivByFactor<N0_FACTOR32>(nL1Size);
        loadDataParams.dstStride = CeilUpDivByFactor<N0_FACTOR32>(nL0Size);
        loadDataParams.sid = 0;
        loadDataParams.ifTranspose = false;
    } else {
        constexpr uint16_t LOCAL_N0_FACTOR32 = K0_FACTOR32<InferBType>;
        constexpr uint16_t LOCAL_K0_FACTOR32 = N0_FACTOR32;
        const uint32_t kL1SizeOri = kL1Size * sizeof(AType) / sizeof(InferBType);
        const uint32_t kL1SizeOriAligned = CeilAlignByFactor<LOCAL_K0_FACTOR32>(kL1SizeOri);
        const uint32_t kL0BeginOri = kL0Begin * sizeof(AType) / sizeof(InferBType);
        const uint32_t kL0SizeOri = kL0Size * sizeof(AType) / sizeof(InferBType);
        loadDataParams.mStartPosition = kL0BeginOri / LOCAL_K0_FACTOR32;
        loadDataParams.kStartPosition = nL0Begin / LOCAL_N0_FACTOR32;
        loadDataParams.mStep = CeilUpDivByFactor<LOCAL_K0_FACTOR32>(kL0SizeOri);
        loadDataParams.kStep = CeilUpDivByFactor<LOCAL_N0_FACTOR32>(nL0Size);
        loadDataParams.srcStride = CeilUpDivByFactor<LOCAL_K0_FACTOR32>(kL1SizeOri);
        loadDataParams.dstStride = CeilUpDivByFactor<LOCAL_N0_FACTOR32>(nL0Size);
        loadDataParams.sid = 0;
        loadDataParams.ifTranspose = true;
    }

    if constexpr (CurrentMatmulDescriptor::HAS_SCALES) {
        using InferBScaleType = typename CurrentMatmulDescriptor::BScale::Type;
        LoadData2DMxParams loadMxDataParams;
        loadMxDataParams.xStartPosition = nL0Begin / N0_FACTOR32;
        loadMxDataParams.yStartPosition = kL0Begin / K0_FACTOR32<AType>;
        loadMxDataParams.xStep = CeilUpDivByFactor<N0_FACTOR32>(nL0Size);
        loadMxDataParams.yStep = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL0Size);
        loadMxDataParams.srcStride = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL1Size);
        loadMxDataParams.dstStride = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL0Size);
        LoadData2DL12L0BCal((__cb__ InferBType *)bL0BTensor.GetPhyAddr(), (__cbuf__ InferBType *)bL1Tensor.GetPhyAddr(),
            (__cbuf__ InferBScaleType *)bScalesL1Tensor.GetPhyAddr(), loadDataParams, loadMxDataParams);
    } else {
        LoadData2DL12L0BCal((__cb__ InferBType *)bL0BTensor.GetPhyAddr(), (__cbuf__ InferBType *)bL1Tensor.GetPhyAddr(),
            loadDataParams);
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::LoadAToL0AWithScales(const LocalTensor<AType> &aL0ATensor,
    const LocalTensor<AType> &aL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor, const uint16_t mL0Begin,
    const uint16_t mL0Size, const uint16_t kL0Begin, const uint16_t kL0Size, const uint32_t mL1LocalSize,
    const uint32_t kL1LocalSize) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    using InferAType = typename CurrentMatmulDescriptor::A::Type;
    LoadData2DParamsV2 loadDataParams;
    loadDataParams.mStartPosition = mL0Begin / M0_FACTOR32;
    loadDataParams.kStartPosition = kL0Begin / K0_FACTOR32<AType>;
    loadDataParams.mStep = CeilUpDivByFactor<M0_FACTOR32>(mL0Size);
    loadDataParams.kStep = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL0Size);
    loadDataParams.srcStride = CeilUpDivByFactor<M0_FACTOR32>(mL1LocalSize);
    loadDataParams.dstStride = CeilUpDivByFactor<M0_FACTOR32>(mL0Size);
    loadDataParams.sid = 0;
    loadDataParams.ifTranspose = false;
    if constexpr (CurrentMatmulDescriptor::HAS_SCALES) {
        using InferAScaleType = typename CurrentMatmulDescriptor::AScale::Type;
        LoadData2DMxParams loadMxDataParams;
        loadMxDataParams.xStartPosition = mL0Begin / M0_FACTOR32;
        loadMxDataParams.yStartPosition = kL0Begin / K0_FACTOR32<AType>;
        loadMxDataParams.xStep = CeilUpDivByFactor<M0_FACTOR32>(mL0Size);
        loadMxDataParams.yStep = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL0Size);
        loadMxDataParams.srcStride = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL1LocalSize);
        loadMxDataParams.dstStride = CeilUpDivByFactor<K0_FACTOR32<AType>>(kL0Size);
        LoadData2DL12L0ACal((__ca__ InferAType *)aL0ATensor.GetPhyAddr(), (__cbuf__ InferAType *)aL1Tensor.GetPhyAddr(),
            (__cbuf__ InferAScaleType *)aScalesL1Tensor.GetPhyAddr(), loadDataParams, loadMxDataParams);
    } else {
        LoadData2DL12L0ACal((__ca__ InferAType *)aL0ATensor.GetPhyAddr(), (__cbuf__ InferAType *)aL1Tensor.GetPhyAddr(),
            loadDataParams);
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::MMadCall(const LocalTensor<float> &cL0CTensor,
    const LocalTensor<AType> &aL0ATensor, const LocalTensor<AType> &bL0BTensor, const uint16_t mL0Size,
    const uint16_t kL0Size, const uint16_t nL0Size, const bool isInitL0CZero, const bool storeToFixpipe) {
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    using InferAType = typename CurrentMatmulDescriptor::A::Type;
    using InferBType = typename CurrentMatmulDescriptor::B::Type;
    MmadParams mmParams;
    mmParams.m = mL0Size;

    if constexpr (IsSameType<InferAType, fp4x2_e1m2_t>::value || IsSameType<InferAType, fp4x2_e2m1_t>::value) {
        mmParams.k = 2 * (kL0Size * sizeof(AType)) / sizeof(InferAType);
    } else {
        mmParams.k = (kL0Size * sizeof(AType)) / sizeof(InferAType);
    }

    mmParams.n = nL0Size;
    mmParams.cmatrixInitVal = isInitL0CZero;
    mmParams.cmatrixSource = false;
    if constexpr (USE_UNIT_FLAG_3) {
        mmParams.unitFlag = (storeToFixpipe) ? 3 : 0;
    } else {
        mmParams.unitFlag = 0;
    }
    MmadCal((__cc__ float *)cL0CTensor.GetPhyAddr(), (__ca__ InferAType *)aL0ATensor.GetPhyAddr(),
        (__cb__ InferAType *)bL0BTensor.GetPhyAddr(), mmParams);
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STORE_ORDER>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::StoreResult(const LocalTensor<float> &cL0CTensor,
    const uint64_t mL0CBegin, const uint64_t mL0CSize, const uint64_t nL0CBegin, const uint64_t nL0CSize) {
    if constexpr (STORE_ORDER == STORE_ORDER_NZ2ND) {
        uint64_t offsetGM = (mL0CBegin + mOffset) * nSize + nL0CBegin + nOffset;
        static constexpr CO2Layout layout = {CO2Layout::ROW_MAJOR};
        FixpipeParamsC310<layout> fixParams;
        fixParams.nSize = nL0CSize;
        fixParams.dstStride = nSize;
        fixParams.mSize = mL0CSize;
        fixParams.srcStride = CeilAlignByFactor<M0_FACTOR32>(mL0CSize);
        if constexpr (USE_UNIT_FLAG_3) {
            fixParams.unitFlag = 3;
        } else {
            fixParams.unitFlag = 0;
        }
        fixParams.params.ndNum = 1;
        if constexpr (IsSameType<CType, half>::value) {
            fixParams.quantPre = QuantMode_t::F322F16;
        }
        if constexpr (IsSameType<CType, bfloat16_t>::value) {
            fixParams.quantPre = QuantMode_t::F322BF16;
        }
        static constexpr FixpipeConfig gg = {layout, false};
        if constexpr (EN_ATOMIC_ADD) {
            SetAtomicAdd<CType>();
        }
        Fixpipe<CType, float, gg>(cGm[offsetGM], cL0CTensor, fixParams);
        if constexpr (EN_ATOMIC_ADD) {
            SetAtomicNone();
        }
    }
}

#define INIT_ZERO_DST(IDX) MicroAPI::Duplicate(dstReg##IDX, 0.f, mask)
#define LOAD_DST_VALUE(IDX) MicroAPI::DataCopy(dstReg##IDX, dstPtr + (regOffset + IDX) * REG_SIZE_FP32)
#define LOAD_SRC_VALUE(IDX) \
    MicroAPI::DataCopy(srcReg##IDX, srcPtr + batchIdx * tensorSize + (regOffset + IDX) * REG_SIZE_FP32)
#define UPDATE_DST_VALUE(IDX) MicroAPI::Add(dstReg##IDX, dstReg##IDX, srcReg##IDX, mask)
#define STORE_DST(IDX)  \
    MicroAPI::DataCopy( \
        dstCastedPtr + (regOffset + IDX) * REG_SIZE_FP32, (MicroAPI::RegTensor<DstType> &)dstReg##IDX, maskDst)
#define STORE_DST_AS_FP32(IDX) MicroAPI::DataCopy(dstPtr + (regOffset + IDX) * REG_SIZE_FP32, dstReg##IDX, mask)

#define CAST_TO_DST_TYPE(IDX)                                                                                         \
    MicroAPI::Cast<DstType, float, castTraitB322B16>((MicroAPI::RegTensor<DstType> &)dstReg##IDX, dstReg##IDX, mask); \
    MicroAPI::Pack((MicroAPI::RegTensor<uint16_t> &)dstReg##IDX, (MicroAPI::RegTensor<uint32_t> &)dstReg##IDX)
#define BROAD_CAST_16(F) \
    F(0);                \
    F(1);                \
    F(2);                \
    F(3);                \
    F(4);                \
    F(5);                \
    F(6);                \
    F(7);                \
    F(8);                \
    F(9);                \
    F(10);               \
    F(11);               \
    F(12);               \
    F(13);               \
    F(14);               \
    F(15)
#define BROAD_CAST_8(F) \
    F(0);               \
    F(1);               \
    F(2);               \
    F(3);               \
    F(4);               \
    F(5);               \
    F(6);               \
    F(7)
#define BROAD_CAST_4(F) \
    F(0);               \
    F(1);               \
    F(2);               \
    F(3)
#define BROAD_CAST_2(F) \
    F(0);               \
    F(1)
#define BROAD_CAST_1(F) F(0)

#define RUN_FOR_FIRST_BATCH(BROADCAST_POWER)          \
    uint32_t batchIdx = 0;                            \
    if (isFirstBlock) {                               \
        BROAD_CAST_##BROADCAST_POWER(INIT_ZERO_DST);  \
    } else {                                          \
        BROAD_CAST_##BROADCAST_POWER(LOAD_DST_VALUE); \
    }                                                 \
    BROAD_CAST_##BROADCAST_POWER(LOAD_SRC_VALUE);     \
    BROAD_CAST_##BROADCAST_POWER(UPDATE_DST_VALUE);

#define FINALISE_IF_BATCH_ONE(BROADCAST_POWER)                                          \
    BROAD_CAST_##BROADCAST_POWER(CAST_TO_DST_TYPE);                                     \
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>(); \
    BROAD_CAST_##BROADCAST_POWER(STORE_DST);                                            \
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();

#define BLOCK_UPDATE(BROADCAST_POWER)               \
    BROAD_CAST_##BROADCAST_POWER(LOAD_SRC_VALUE);   \
    BROAD_CAST_##BROADCAST_POWER(UPDATE_DST_VALUE); \
    batchIdx++;

#define MULTI_BATCH_UPDATE(BROADCAST_POWER)             \
    batchIdx++;                                         \
    for (uint16_t bIdx = 1; bIdx < batchNeg1; ++bIdx) { \
        BLOCK_UPDATE(BROADCAST_POWER);                  \
    }

#define FINALISE_IF_BATCH_NOT_ONE(BROADCAST_POWER)       \
    if (!isLastBlock) {                                  \
        BROAD_CAST_##BROADCAST_POWER(STORE_DST_AS_FP32); \
    } else {                                             \
        BROAD_CAST_##BROADCAST_POWER(CAST_TO_DST_TYPE);  \
        BROAD_CAST_##BROADCAST_POWER(STORE_DST);         \
    }

#define REDUCE_BY_REGS_BLOCK(BLOCKS_NUM)       \
    RUN_FOR_FIRST_BATCH(BLOCKS_NUM);           \
    if (batchNeg1 != 0) {                      \
        MULTI_BATCH_UPDATE(BLOCKS_NUM);        \
        BLOCK_UPDATE(BLOCKS_NUM);              \
        FINALISE_IF_BATCH_NOT_ONE(BLOCKS_NUM); \
    } else {                                   \
        FINALISE_IF_BATCH_ONE(BLOCKS_NUM);     \
    }

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <typename DstType>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::ReducePartialResultsOpt(const LocalTensor<float> &result,
    const LocalTensor<float> &inputTensor, const uint16_t tensBatch, const uint32_t tensorSize, const bool isFirstBlock,
    const bool isLastBlock) {
    constexpr uint16_t REG_SIZE_FP32 = 256 / sizeof(float);
    const uint32_t tensorSizeAlignedByReg = CeilAlignByFactor<REG_SIZE_FP32>(tensorSize);
    const uint16_t numFullRegistersInResult = tensorSizeAlignedByReg / REG_SIZE_FP32;
    __local_mem__ float *dstPtr = reinterpret_cast<__local_mem__ float *>(result.GetPhyAddr());
    __local_mem__ float *dstPtrDebug = dstPtr + tensorSizeAlignedByReg;
    __local_mem__ float *srcPtr = reinterpret_cast<__local_mem__ float *>(inputTensor.GetPhyAddr());
    __local_mem__ DstType *dstCastedPtr = reinterpret_cast<__local_mem__ DstType *>(result.GetPhyAddr());
    const uint16_t batchNeg1 = static_cast<uint16_t>(tensBatch) - 1;

    __VEC_SCOPE__ {
        constexpr static MicroAPI::CastTrait castTraitB322B16 = {
            MicroAPI::RegLayout::ZERO,
            MicroAPI::SatMode::NO_SAT,
            MicroAPI::MaskMergeMode::ZEROING,
            RoundMode::CAST_RINT,
        };
        MicroAPI::RegTensor<float> dstReg0, dstReg1, dstReg2, dstReg3, dstReg4, dstReg5, dstReg6, dstReg7;
        MicroAPI::RegTensor<float> srcReg0, srcReg1, srcReg2, srcReg3, srcReg4, srcReg5, srcReg6, srcReg7;
        MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskDst = MicroAPI::CreateMask<DstType, MicroAPI::MaskPattern::ALL>();
        uint16_t regOffset = 0;
        constexpr uint16_t NUM_REGS_IN_BLOCK8 = 8;
        uint16_t numRegBlocks = numFullRegistersInResult / NUM_REGS_IN_BLOCK8;
        for (uint16_t tensRegIdx = 0; tensRegIdx < numRegBlocks; ++tensRegIdx) {
            REDUCE_BY_REGS_BLOCK(8);
            regOffset += NUM_REGS_IN_BLOCK8;
        }
        if (numFullRegistersInResult & 4) {
            REDUCE_BY_REGS_BLOCK(4);
            regOffset += 4;
        }

        if (numFullRegistersInResult & 2) {
            REDUCE_BY_REGS_BLOCK(2);
            regOffset += 2;
        }

        if (numFullRegistersInResult & 1) {
            REDUCE_BY_REGS_BLOCK(1);
            regOffset += 1;
        }
    }
}
#undef INIT_ZERO_DST
#undef LOAD_DST_VALUE
#undef LOAD_SRC_VALUE
#undef UPDATE_DST_VALUE
#undef STORE_DST
#undef STORE_DST_AS_FP32

#undef CAST_TO_DST_TYPE
#undef BROAD_CAST_16
#undef BROAD_CAST_8
#undef BROAD_CAST_4
#undef BROAD_CAST_2
#undef BROAD_CAST_1

#undef RUN_FOR_FIRST_BATCH
#undef FINALISE_IF_BATCH_ONE
#undef BLOCK_UPDATE
#undef MULTI_BATCH_UPDATE
#undef FINALISE_IF_BATCH_NOT_ONE
#undef REDUCE_BY_REGS_BLOCK

template <MX4_UP_MATMUL_TEMPLATES_INIT>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::ReduceDpProjection(
    const uint32_t mSize, const uint32_t upBatchVal) {
    if (GetSubBlockIdx() != 0) {
        return;
    }
    SetFlag<HardEvent::MTE3_MTE2>(EVT_V_MTE3_0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVT_V_MTE3_0);

    using DstType = typename MMDescr<1>::A::Type;
    const uint32_t rank = kSizeStage1 / sizeof(AType) / sizeof(DstType);
    ReduceDpForDecode<DstType, L1_BLOCK_SIZE>(
        upActivationInUb, a1UBTensor, a2UBTensor, notReducedDp, mSize, rank, upBatchVal);
    SetFlag<HardEvent::V_MTE3>(EVT_V_MTE3_0);
    WaitFlag<HardEvent::V_MTE3>(EVT_V_MTE3_0);
    LocalTensor<AType> resultCasted = upActivationInUb.ReinterpretCast<AType>();
    const uint16_t numBlocks = kSizeStage1 / K0_FACTOR32<AType>;
    const uint16_t blockLen = mSize * K0_FACTOR32<AType> * sizeof(AType) / 32;
    const uint16_t srcStride = 0;
    const uint16_t dstStride =
        (CeilAlignByFactor<M0_FACTOR32>(mSize) - mSize) * K0_FACTOR32<AType> * sizeof(AType) / 32;
    DataCopy(aUpL1Tensor, resultCasted, {numBlocks, blockLen, srcStride, dstStride});
    set_intra_block(PIPE_MTE3, EVT_AIV_2_AIC_0);
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <typename DstType, uint32_t MAX_UB_BLOCK_SIZE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::ReduceDpForDecode(const LocalTensor<float> &dstTensor,
    LocalTensor<float> &tmpTensor1, LocalTensor<float> &tmpTensor2, const GlobalTensor<float> &srcGmTensor,
    const uint64_t mSize, const uint32_t rank, const uint32_t upBatch) {
    const uint32_t dstTensorSizeByElems = mSize * rank;
    const uint32_t batchBlock = dstTensorSizeByElems * sizeof(float);
    uint32_t kBatchInUbBlock = MAX_UB_BLOCK_SIZE / batchBlock;
    kBatchInUbBlock = Min(kBatchInUbBlock, upBatch);
    uint32_t ppUbFactor = 0;
    for (uint16_t kBatchBlockBegin = 0; kBatchBlockBegin < upBatch; kBatchBlockBegin += kBatchInUbBlock) {
        const uint32_t currKBatchInUbBlock = Min(kBatchInUbBlock, upBatch - kBatchBlockBegin);
        bool isLastBlock = (kBatchBlockBegin + currKBatchInUbBlock) == upBatch;
        LocalTensor<float> &workingUbBlock = (ppUbFactor == 0) ? tmpTensor1 : tmpTensor2;
        GetBuffImpl<PIPE_MTE2, false>(EVT_V_MTE2_0 + ppUbFactor);
        DataCopy(workingUbBlock, srcGmTensor[kBatchBlockBegin * dstTensorSizeByElems],
            {1, static_cast<uint16_t>((currKBatchInUbBlock * dstTensorSizeByElems * sizeof(float)) / 32), 0, 0});
        ReleaseBuffImpl<PIPE_MTE2, false>(EVT_V_MTE2_0 + ppUbFactor);

        GetBuffImpl<PIPE_V, false>(EVT_V_MTE2_0 + ppUbFactor);
        ReducePartialResultsOpt<DstType>(dstTensor, workingUbBlock, static_cast<uint16_t>(currKBatchInUbBlock),
            dstTensorSizeByElems, kBatchBlockBegin == 0, isLastBlock);
        ReleaseBuffImpl<PIPE_V, false>(EVT_V_MTE2_0 + ppUbFactor);
        ppUbFactor = 1 - ppUbFactor;
    }
}
} // namespace Mx4UpMatmulDecode

#undef MX4_UP_MATMUL_TEMPLATES_INIT
#undef MX4_UP_MATMUL_TEMPLATE_VALUES
#endif // M_X_4_U_P_MATMUL_DECODE_H
