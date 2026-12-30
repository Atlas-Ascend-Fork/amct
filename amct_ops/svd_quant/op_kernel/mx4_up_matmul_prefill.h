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
 * \file mx4_up_matmul_prefill.h
 * \brief
 */

#ifndef M_X_4_U_P_MATMUL_PREFILL_H
#define M_X_4_U_P_MATMUL_PREFILL_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l1_matmul_cache.h"
#include "mx4_up_matmul_common.h"
#include <typeinfo>

namespace Mx4UpMatmulPrefill {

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
        mOffset = 0;
        mGlobalSize = 0;

        if constexpr (LOAD_FIRST_PACK) {
            aGm.SetGlobalBuffer((__gm__ AType *)a);
            aScalesGm.SetGlobalBuffer((__gm__ AScaleType *)asc);
            bGm.SetGlobalBuffer((__gm__ AType *)b);
            bScalesGm.SetGlobalBuffer((__gm__ AScaleType *)bsc);
            if constexpr (MMDescr<0>::AScale::L1_CACHING_MODE == L1CachingMode::FullCaching) {
                aScalesGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if constexpr (MMDescr<0>::A::L1_CACHING_MODE == L1CachingMode::FullCaching) {
                aGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
        }
        if constexpr (LOAD_SECOND_PACK) {
            upAGm.SetGlobalBuffer((__gm__ AType *)upA);
            upAGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            upBGm.SetGlobalBuffer((__gm__ AType *)upB);
        }
        cGm.SetGlobalBuffer((__gm__ CType *)c);
        cGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        pipe_->InitBuffer(l1Buf, tilingData->l1Size);
        pipe_->InitBuffer(l0ABuf, tilingData->l0ASize);
        pipe_->InitBuffer(l0BBuf, tilingData->l0BSize);
        pipe_->InitBuffer(l0CBuf, tilingData->l0CSize);
    }

    __aicore__ inline void Process(const uint64_t mBegin, const uint64_t mEnd, const uint64_t mGlobalSize_) {
        if ASCEND_IS_AIC {
            ppAL1Factor = 0;
            ppBL1Factor = 0;
            ppMAFactor = 0;
            ppMBFactor = 0;
            ppCL0CFactor = 0;
            if (aHasSmallL1CacheSize) {
                ppAL1GuardLockFactor = 0;
                ppAL1GuardUnlockFactor = 0;
            }
            uint32_t mSize = static_cast<uint32_t>(mEnd - mBegin);
            mOffset = mBegin;
            mGlobalSize = mGlobalSize_;

            AllocTensors(mSize);
            ProcessImpl(mSize);
        }
    }

private:
    static constexpr uint32_t L1_BLOCK_SIZE = 65536;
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
    static constexpr uint32_t B_L1_TENSOR_BYTE_SIZE = B_L1_TENSOR_ELEMENT_SIZE * sizeof(AType);
    static constexpr uint32_t A_SCALE_L1_TENSOR_BYTE_SIZE = A_SCALE_L1_TENSOR_ELEMENT_SIZE * sizeof(AScaleType);
    static constexpr uint32_t B_SCALE_L1_TENSOR_BYTE_SIZE = B_SCALE_L1_TENSOR_ELEMENT_SIZE * sizeof(AScaleType);
    static constexpr bool LOAD_FIRST_PACK = 1;
    static constexpr bool LOAD_SECOND_PACK = 1;
    static constexpr bool IS_FULL_A_AND_SCALES_CACHING =
        (MMDescr<0>::A::L1_CACHING_MODE == L1CachingMode::FullCaching) &&
        (MMDescr<0>::AScale::L1_CACHING_MODE == L1CachingMode::FullCaching) &&
        (MMDescr<1>::A::L1_CACHING_MODE == L1CachingMode::FullCaching);
    static constexpr uint8_t KERNEL_MODE = DESCR::kernelMode;
    static constexpr uint8_t K_LOOP_TYPE_BLK_2x2 = 0;
    static constexpr uint8_t K_LOOP_TYPE_BLK_2x1 = 1;
    static constexpr uint8_t K_LOOP_TYPE_BLK_1x2 = 2;
    static constexpr uint8_t K_LOOP_TYPE_BLK_1x1 = 3;

private:
    __aicore__ inline void AllocTensors(const uint32_t mSize);

    __aicore__ inline void ProcessImpl(const uint32_t mSize);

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

    template <uint8_t K_LOOP_TYPE, uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
    __aicore__ inline void CallKLoop(const uint32_t mL1Begin, const uint32_t mL1Size, const uint32_t nL1Begin,
        const uint32_t nL1Size, const uint32_t kStageSize, const bool isLastNIter);

    template <uint8_t STAGE>
    __aicore__ inline void CalculateMatmul2X2Blocks(const LocalTensor<AType> &aL1Tensor,
        const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
        const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
        const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
        const bool isLastKIter, const bool isLastNIter);

    template <uint8_t STAGE>
    __aicore__ inline void CalculateMatmul2X1Blocks(const LocalTensor<AType> &aL1Tensor,
        const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
        const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
        const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
        const bool isLastKIter, const bool isLastNIter);

    template <uint8_t STAGE>
    __aicore__ inline void CalculateMatmul1X2Blocks(const LocalTensor<AType> &aL1Tensor,
        const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
        const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
        const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
        const bool isLastKIter, const bool isLastNIter);

    template <uint8_t STAGE>
    __aicore__ inline void CalculateMatmul1X1Blocks(const LocalTensor<AType> &aL1Tensor,
        const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
        const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
        const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
        const bool isLastKIter, const bool isLastNIter);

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

    template <uint8_t STAGE>
    __aicore__ inline bool GetLoadingARowStatus();

    template <uint8_t STAGE>
    __aicore__ inline void GetATensors(LocalTensor<AType> &aL1Tensor, LocalTensor<AScaleType> &aScaleL1Tensor,
        const uint32_t mL1Begin, const uint32_t mL1Size, const uint32_t kL1Begin, const uint32_t kL1Size);

private:
private:
    TPipe *pipe_;
    GlobalTensor<AType> aGm;
    GlobalTensor<AScaleType> aScalesGm;
    GlobalTensor<AType> upAGm;
    GlobalTensor<AType> bGm;
    GlobalTensor<AScaleType> bScalesGm;
    GlobalTensor<AType> upBGm;
    GlobalTensor<CType> cGm;
    LocalTensor<AType> aL1Row, b1L1Tensor, b2L1Tensor, aUpL1Tensor;
    LocalTensor<AScaleType> aL1ScalesRow, b1ScaleL1Tensor, b2ScaleL1Tensor;
    LocalTensor<AType> a1L0ATensor, a2L0ATensor, a1L0ATensorR, a2L0ATensorR, b1L0BTensor, b2L0BTensor, b1L0BTensorR,
        b2L0BTensorR;
    LocalTensor<float> c1L0CTensor, c2L0CTensor, c3L0CTensor, c4L0CTensor, c1L0CTensorR, c2L0CTensorR, c3L0CTensorR,
        c4L0CTensorR, c1234L0CTensor;
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0ABuf;
    TBuf<TPosition::B2> l0BBuf;
    TBuf<TPosition::CO1> l0CBuf;
    L1MatmulCache::L1MemCache<AType> aL1QuantCache;
    L1MatmulCache::L1MemCache<AScaleType> aL1ScaleCache;
    uint32_t kGSize, kSizeStage0, kSizeStage1;
    uint32_t nSize, scaleKSize;
    uint32_t l1Size, l0ASize, l0BSize, l0CSize;
    uint32_t ppAL1Factor, ppBL1Factor, ppCL0CFactor, ppMAFactor, ppMBFactor, ppAL1GuardLockFactor,
        ppAL1GuardUnlockFactor, kL1BlockOffsetIdx;
    bool isLoadARow, isLoadARow2;
    bool aHasSmallL1CacheSize;
    uint32_t a12L0ASize, b12L0BSize, c1234L0CSize;
    uint64_t mOffset, mGlobalSize;
};

template <MX4_UP_MATMUL_TEMPLATES_INIT>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::ProcessImpl(const uint32_t mSize) {
    uint32_t bScaleSizeTensor = B_SCALE_L1_TENSOR_BYTE_SIZE;
    uint32_t aScaleSizeTensor = A_SCALE_L1_TENSOR_BYTE_SIZE;
    kL1BlockOffsetIdx = 0;
    isLoadARow = false;
    isLoadARow2 = false;
    const uint16_t numML0Blocks = CeilUpDivByFactor<M_L0_BLOCK>(mSize);
    uint32_t mSizeAlignedUpByML1Block = ((numML0Blocks >> 1) * (M_L1_BLOCK));

    if (mSizeAlignedUpByML1Block > mSize) {
        mSizeAlignedUpByML1Block = mSize;
    }
    const uint16_t numNL0Blocks = CeilUpDivByFactor<N_L0_BLOCK>(nSize);
    uint32_t nSizeAlignedUpByNL1Block = ((numNL0Blocks >> 1) * (N_L1_BLOCK));
    if (nSizeAlignedUpByNL1Block > nSize) {
        nSizeAlignedUpByNL1Block = nSize;
    }
    const bool hasNTail = nSizeAlignedUpByNL1Block != nSize;
    for (uint32_t mL1Begin = 0; mL1Begin < mSizeAlignedUpByML1Block; mL1Begin += M_L1_BLOCK) {
        aL1QuantCache.FreeBuff();
        aL1ScaleCache.FreeBuff();
        kL1BlockOffsetIdx = 0;
        const uint32_t mL1Size = Min(M_L1_BLOCK, mSize - mL1Begin);
        isLoadARow = true;
        if (nSizeAlignedUpByNL1Block != 0) {
            c1L0CTensor = (ppCL0CFactor == 0) ? c1L0CTensorR : c3L0CTensorR;
            c2L0CTensor = (ppCL0CFactor == 0) ? c2L0CTensorR : c4L0CTensorR;
            c3L0CTensor = (ppCL0CFactor == 0) ? c3L0CTensorR : c1L0CTensorR;
            c4L0CTensor = (ppCL0CFactor == 0) ? c4L0CTensorR : c2L0CTensorR;
            a1L0ATensor = (ppMAFactor == 0) ? a1L0ATensorR : a2L0ATensorR;
            a2L0ATensor = (ppMAFactor == 0) ? a2L0ATensorR : a1L0ATensorR;
            b1L0BTensor = (ppMBFactor == 0) ? b1L0BTensorR : b2L0BTensorR;
            b2L0BTensor = (ppMBFactor == 0) ? b2L0BTensorR : b1L0BTensorR;
        }
        for (uint32_t nL1Begin = 0; nL1Begin < nSizeAlignedUpByNL1Block; nL1Begin += N_L1_BLOCK) {
            const uint32_t nL1Size = Min(N_L1_BLOCK, nSize - nL1Begin);
            const bool isLastNIter = !hasNTail && ((nL1Begin + nL1Size) == nSize);
            CallKLoop<K_LOOP_TYPE_BLK_2x2, 1, true, false>(
                mL1Begin, mL1Size, nL1Begin, nL1Size, kSizeStage1, isLastNIter);
            CallKLoop<K_LOOP_TYPE_BLK_2x2, 0, false, true>(
                mL1Begin, mL1Size, nL1Begin, nL1Size, kSizeStage0, isLastNIter);
            isLoadARow = false;
        }
        if (nSizeAlignedUpByNL1Block != nSize) {
            const uint32_t nL1Size = nSize - nSizeAlignedUpByNL1Block;

            c1L0CTensor = (ppCL0CFactor == 0) ? c1L0CTensorR : c3L0CTensorR;
            c2L0CTensor = (ppCL0CFactor == 0) ? c2L0CTensorR : c4L0CTensorR;
            a1L0ATensor = (ppMAFactor == 0) ? a1L0ATensorR : a2L0ATensorR;
            a2L0ATensor = (ppMAFactor == 0) ? a2L0ATensorR : a1L0ATensorR;
            CallKLoop<K_LOOP_TYPE_BLK_2x1, 1, true, false>(
                mL1Begin, mL1Size, nSizeAlignedUpByNL1Block, nL1Size, kSizeStage1, true);
            CallKLoop<K_LOOP_TYPE_BLK_2x1, 0, false, true>(
                mL1Begin, mL1Size, nSizeAlignedUpByNL1Block, nL1Size, kSizeStage0, true);
            isLoadARow = false;
            ppCL0CFactor = 1 - ppCL0CFactor;
        }
    }
    if (unlikely(mSizeAlignedUpByML1Block != mSize)) {
        aL1QuantCache.FreeBuff();
        aL1ScaleCache.FreeBuff();
        kL1BlockOffsetIdx = 0;
        isLoadARow = true;
        const uint32_t mL1Size = mSize - mSizeAlignedUpByML1Block;
        if (nSizeAlignedUpByNL1Block != 0) {
            b1L0BTensor = (ppMBFactor == 0) ? b1L0BTensorR : b2L0BTensorR;
            b2L0BTensor = (ppMBFactor == 0) ? b2L0BTensorR : b1L0BTensorR;
        }
        for (uint32_t nL1Begin = 0; nL1Begin < nSizeAlignedUpByNL1Block; nL1Begin += N_L1_BLOCK) {
            const uint32_t nL1Size = Min(N_L1_BLOCK, nSize - nL1Begin);
            c1L0CTensor = (ppCL0CFactor == 0) ? c1L0CTensorR : c3L0CTensorR;
            c2L0CTensor = (ppCL0CFactor == 0) ? c2L0CTensorR : c4L0CTensorR;

            const bool isLastNIter = !hasNTail && ((nL1Begin + nL1Size) == nSize);
            CallKLoop<K_LOOP_TYPE_BLK_1x2, 1, true, false>(
                mSizeAlignedUpByML1Block, mL1Size, nL1Begin, nL1Size, kSizeStage1, isLastNIter);
            CallKLoop<K_LOOP_TYPE_BLK_1x2, 0, false, true>(
                mSizeAlignedUpByML1Block, mL1Size, nL1Begin, nL1Size, kSizeStage0, isLastNIter);

            ppCL0CFactor = 1 - ppCL0CFactor;
            isLoadARow = false;
        }

        if (nSizeAlignedUpByNL1Block != nSize) {
            const uint32_t nL1Size = nSize - nSizeAlignedUpByNL1Block;

            c1L0CTensor = (ppCL0CFactor == 0) ? c1L0CTensorR : c3L0CTensorR;

            CallKLoop<K_LOOP_TYPE_BLK_1x1, 1, true, false>(
                mSizeAlignedUpByML1Block, mL1Size, nSizeAlignedUpByNL1Block, nL1Size, kSizeStage1, true);
            CallKLoop<K_LOOP_TYPE_BLK_1x1, 0, false, true>(
                mSizeAlignedUpByML1Block, mL1Size, nSizeAlignedUpByNL1Block, nL1Size, kSizeStage0, true);
            isLoadARow = false;
            ppCL0CFactor = 1 - ppCL0CFactor;
        }
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::AllocTensors(const uint32_t mSize) {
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
            const uint32_t mL1SizeAligned = CeilAlignByFactor<M0_FACTOR32>(mL1Size);
            const uint32_t numBlocks = CeilDivByFactor<K0_FACTOR32<AType>>(kL1Size);

            // DataCopyParams strides are 16-bit (in 32-byte units): the NZ inter-block GM
            // stride (mGlobalSize - mL1Size) overflows uint16_t once the total row count
            // (batchSize * M) exceeds 65535 + mL1Size. DataCopyPad takes the GM stride in
            // bytes with a 64-bit field, keeping the single multi-burst copy (L1 stride stays
            // in 32-byte units and is tiny).
            if (numBlocks != 0) {
                DataCopyExtParams dcpPad;
                dcpPad.blockCount = numBlocks;
                dcpPad.blockLen = mL1Size * K0_FACTOR32<AType> * sizeof(AType);
                dcpPad.srcStride = (mGlobalSize - mL1Size) * K0_FACTOR32<AType> * sizeof(AType);
                dcpPad.dstStride = (mL1SizeAligned - mL1Size) * K0_FACTOR32<AType> * sizeof(AType) / 32;
                DataCopyPad(aL1Tensor, gmSrc[gmOffset], dcpPad, {false, 0, 0, 0});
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
            DataCopy(bL1Tensor, gmSrc[nL1Begin * kGlobalTensorSize + kL1Begin], nd2nzParams);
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
            gmSrc.template ReinterpretCast<OriType>()[kL1BeginOri * nSize + nL1Begin], nd2nzParams);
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
        DataCopy(bL1Tensor, bScalesGm[scaleOffset + nL1Begin * scaleKSize], dn2nzParams);
    } else {
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t K_LOOP_TYPE, uint8_t STAGE, bool INIT_L0C, bool STORE_LOC>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CallKLoop(const uint32_t mL1Begin, const uint32_t mL1Size,
    const uint32_t nL1Begin, const uint32_t nL1Size, const uint32_t kStageSize, const bool isLastNIter) {
    /* TODO: Need to support Deswc 2*/
    using CurrentMatmulDescriptor = typename DESCR::template MMDescr<STAGE>;
    const uint32_t kL1BlocksNum = (kStageSize + K_L1_BLOCK - 1) / K_L1_BLOCK;
    for (uint32_t kL1BeginIdx = 0; kL1BeginIdx < kL1BlocksNum; ++kL1BeginIdx) {
        const uint32_t kL1Begin = (STAGE == 0) ? (((kL1BeginIdx + kL1BlockOffsetIdx) % kL1BlocksNum) * K_L1_BLOCK) :
                                                 (kL1BeginIdx * K_L1_BLOCK);
        const uint32_t kL1Size = Min(K_L1_BLOCK, kStageSize - kL1Begin);
        LocalTensor<AType> &bL1Tensor = (ppBL1Factor == 0) ? b1L1Tensor : b2L1Tensor;
        LocalTensor<AScaleType> &bScaleL1Tensor = (ppBL1Factor == 0) ? b1ScaleL1Tensor : b2ScaleL1Tensor;
        LocalTensor<AType> aL1Tensor;
        LocalTensor<AScaleType> aScaleL1Tensor;
        if constexpr ((K_LOOP_TYPE == K_LOOP_TYPE_BLK_2x1) || (K_LOOP_TYPE == K_LOOP_TYPE_BLK_1x1)) {
            b1L0BTensor = (ppMBFactor == 0) ? b1L0BTensorR : b2L0BTensorR;
        }
        if constexpr ((K_LOOP_TYPE == K_LOOP_TYPE_BLK_1x2) || (K_LOOP_TYPE == K_LOOP_TYPE_BLK_1x1)) {
            a1L0ATensor = (ppMAFactor == 0) ? a1L0ATensorR : a2L0ATensorR;
        }
        GetATensors<STAGE>(aL1Tensor, aScaleL1Tensor, mL1Begin, mL1Size, kL1Begin, kL1Size);
        GetBuffImpl<PIPE_MTE2, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        LoadBTensorToL1<STAGE>(bL1Tensor, kL1Begin, kL1Size, nL1Begin, nL1Size, kStageSize);
        if constexpr (CurrentMatmulDescriptor::HAS_SCALES) {
            LoadBScalesTensorToL1<STAGE>(bScaleL1Tensor, kL1Begin, kL1Size, nL1Begin, nL1Size);
        }
        ReleaseBuffImpl<PIPE_MTE2, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        const bool isInitL0C = INIT_L0C && (kL1BeginIdx == 0);
        const bool isStoreOutput = STORE_LOC && (kL1BlocksNum == (kL1BeginIdx + 1));
        if constexpr (K_LOOP_TYPE == K_LOOP_TYPE_BLK_2x2) {
            CalculateMatmul2X2Blocks<STAGE>(aL1Tensor, bL1Tensor, aScaleL1Tensor, bScaleL1Tensor, mL1Begin, mL1Size,
                kL1Size, nL1Begin, nL1Size, isInitL0C, isStoreOutput, isLastNIter);
        } else if constexpr (K_LOOP_TYPE == K_LOOP_TYPE_BLK_2x1) {
            CalculateMatmul2X1Blocks<STAGE>(aL1Tensor, bL1Tensor, aScaleL1Tensor, bScaleL1Tensor, mL1Begin, mL1Size,
                kL1Size, nL1Begin, nL1Size, isInitL0C, isStoreOutput, isLastNIter);
        } else if constexpr (K_LOOP_TYPE == K_LOOP_TYPE_BLK_1x2) {
            CalculateMatmul1X2Blocks<STAGE>(aL1Tensor, bL1Tensor, aScaleL1Tensor, bScaleL1Tensor, mL1Begin, mL1Size,
                kL1Size, nL1Begin, nL1Size, isInitL0C, isStoreOutput, isLastNIter);
        } else if constexpr (K_LOOP_TYPE == K_LOOP_TYPE_BLK_1x1) {
            CalculateMatmul1X1Blocks<STAGE>(aL1Tensor, bL1Tensor, aScaleL1Tensor, bScaleL1Tensor, mL1Begin, mL1Size,
                kL1Size, nL1Begin, nL1Size, isInitL0C, isStoreOutput, isLastNIter);
        }
        ppBL1Factor = 1 - ppBL1Factor;
        if (GetLoadingARowStatus<STAGE>()) {
            ppAL1Factor = 1 - ppAL1Factor;
        }
    }
    if constexpr (STAGE == 0) {
        kL1BlockOffsetIdx = (kL1BlockOffsetIdx + kL1BlocksNum - aL1QuantCache.GetMemberBlocks()) % kL1BlocksNum;
    }
}
template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CalculateMatmul2X2Blocks(const LocalTensor<AType> &aL1Tensor,
    const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
    const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
    const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
    const bool isLastKIter, const bool isLastNIter) {
    uint16_t kL0BlockSize = 0;
    {
        const uint16_t kL0ASize = (a12L0ASize / sizeof(AType)) / M_L0_BLOCK;
        const uint16_t kL0BSize = (b12L0BSize / sizeof(AType)) / N_L0_BLOCK;
        kL0BlockSize = Min(kL0ASize, kL0BSize);
        kL0BlockSize = Min(kL0BlockSize, kL1Size);
        kL0BlockSize = CeilAlignByFactor<K0_FACTOR32<AType>>(kL0BlockSize);
    }
    constexpr uint16_t nL0BlockSizeLeft = N_L0_BLOCK;
    constexpr uint16_t mL0BlockSizeLeft = M_L0_BLOCK;
    const uint16_t nL0BlockSizeRight = nL1Size - N_L0_BLOCK;
    const uint16_t mL0BlockSizeRight = mL1Size - M_L0_BLOCK;

    const uint32_t evtFixMP1 = EVT_FIX_M_0 + ppCL0CFactor * 2;
    const uint32_t evtFixMP2 = EVT_FIX_M_0 + ((ppCL0CFactor + 1) % 2) * 2;
    const uint32_t evtAL01 = EVT_C_A_MTE1_M_0 + ppMAFactor;
    const uint32_t evtAL02 = EVT_C_A_MTE1_M_0 + (ppMAFactor + 1) % 2;
    const uint32_t evtBL01 = EVT_C_B_MTE1_M_0 + ppMBFactor;
    const uint32_t evtBL02 = EVT_C_B_MTE1_M_0 + (ppMBFactor + 1) % 2;

    GetBuffImpl<PIPE_MTE1, false>(evtAL01);
    if (GetLoadingARowStatus<STAGE>()) {
        GetBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    LoadAToL0AWithScales<STAGE>(
        a1L0ATensor, aL1Tensor, aScalesL1Tensor, 0, mL0BlockSizeLeft, 0, kL0BlockSize, mL1Size, kL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtAL01);

    GetBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    GetBuffImpl<PIPE_MTE1, false>(evtBL01);
    LoadBToL0BWithScales<STAGE>(
        b1L0BTensor, bL1Tensor, bScalesL1Tensor, 0, kL0BlockSize, 0, nL0BlockSizeLeft, kL1Size, nL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtBL01);

    GetBuffImpl<PIPE_M, false>(evtAL01);
    GetBuffImpl<PIPE_M, false>(evtBL01);
    GetBuffImpl<PIPE_M, false>(evtFixMP1);
    MMadCall<STAGE>(c1L0CTensor, a1L0ATensor, b1L0BTensor, mL0BlockSizeLeft, kL0BlockSize, nL0BlockSizeLeft,
        isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP1);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP1);
        StoreResult<STORE_ORDER_NZ2ND>(c1L0CTensor, mL1Begin, mL0BlockSizeLeft, nL1Begin, nL0BlockSizeLeft);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP1);
    }

    GetBuffImpl<PIPE_MTE1, false>(evtAL02);
    LoadAToL0AWithScales<STAGE>(a2L0ATensor, aL1Tensor, aScalesL1Tensor, mL0BlockSizeLeft, mL0BlockSizeRight, 0,
        kL0BlockSize, mL1Size, kL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtAL02);
    if (GetLoadingARowStatus<STAGE>()) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    if (aHasSmallL1CacheSize && isLastNIter) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_GUARD_0 + ppAL1GuardUnlockFactor);
        ppAL1GuardUnlockFactor = 1 - ppAL1GuardUnlockFactor;
    }
    GetBuffImpl<PIPE_MTE1, false>(evtBL02);
    LoadBToL0BWithScales<STAGE>(b2L0BTensor, bL1Tensor, bScalesL1Tensor, 0, kL0BlockSize, nL0BlockSizeLeft,
        nL0BlockSizeRight, kL1Size, nL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtBL02);

    GetBuffImpl<PIPE_M, false>(evtAL02);
    GetBuffImpl<PIPE_M, false>(evtBL02);
    GetBuffImpl<PIPE_M, false>(evtFixMP1 + 1);
    MMadCall<STAGE>(c2L0CTensor, a1L0ATensor, b2L0BTensor, mL0BlockSizeLeft, kL0BlockSize,
        CeilAlignByFactor<N0_FACTOR32>(nL0BlockSizeRight), isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtAL01);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP1 + 1);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP1 + 1);
        StoreResult<STORE_ORDER_NZ2ND>(
            c2L0CTensor, mL1Begin, mL0BlockSizeLeft, nL1Begin + nL0BlockSizeLeft, nL0BlockSizeRight);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP1 + 1);
    }

    GetBuffImpl<PIPE_M, false>(evtFixMP2);
    MMadCall<STAGE>(c3L0CTensor, a2L0ATensor, b1L0BTensor, CeilAlignByFactor<M0_FACTOR32>(mL0BlockSizeRight),
        kL0BlockSize, nL0BlockSizeLeft, isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtBL01);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP2);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP2);
        StoreResult<STORE_ORDER_NZ2ND>(
            c3L0CTensor, mL1Begin + mL0BlockSizeLeft, mL0BlockSizeRight, nL1Begin, nL0BlockSizeLeft);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP2);
    }

    GetBuffImpl<PIPE_M, false>(evtFixMP2 + 1);
    MMadCall<STAGE>(c4L0CTensor, a2L0ATensor, b2L0BTensor, CeilAlignByFactor<M0_FACTOR32>(mL0BlockSizeRight),
        kL0BlockSize, CeilAlignByFactor<N0_FACTOR32>(nL0BlockSizeRight), isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtAL02);
    ReleaseBuffImpl<PIPE_M, false>(evtBL02);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP2 + 1);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP2 + 1);
        StoreResult<STORE_ORDER_NZ2ND>(c4L0CTensor, mL1Begin + mL0BlockSizeLeft, mL0BlockSizeRight,
            nL1Begin + nL0BlockSizeLeft, nL0BlockSizeRight);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP2 + 1);
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CalculateMatmul2X1Blocks(const LocalTensor<AType> &aL1Tensor,
    const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
    const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
    const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
    const bool isLastKIter, const bool isLastNIter) {
    uint16_t kL0BlockSize = 0;
    {
        const uint16_t kL0ASize = (a12L0ASize / sizeof(AType)) / M_L0_BLOCK;
        const uint16_t kL0BSize = (b12L0BSize / sizeof(AType)) / N_L0_BLOCK;
        kL0BlockSize = Min(kL0ASize, kL0BSize);
        kL0BlockSize = Min(kL0BlockSize, kL1Size);
        kL0BlockSize = CeilAlignByFactor<K0_FACTOR32<AType>>(kL0BlockSize);
    }
    const uint16_t nL0BlockSizeLeft = nL1Size;
    constexpr uint16_t mL0BlockSizeLeft = M_L0_BLOCK;
    const uint16_t mL0BlockSizeRight = mL1Size - M_L0_BLOCK;

    const uint32_t evtFixMP1 = EVT_FIX_M_0 + ppCL0CFactor * 2;
    const uint32_t evtAL01 = EVT_C_A_MTE1_M_0 + ppMAFactor;
    const uint32_t evtAL02 = EVT_C_A_MTE1_M_0 + (ppMAFactor + 1) % 2;
    const uint32_t evtBL01 = EVT_C_B_MTE1_M_0 + ppMBFactor;

    GetBuffImpl<PIPE_MTE1, false>(evtAL01);
    if (GetLoadingARowStatus<STAGE>()) {
        GetBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    LoadAToL0AWithScales<STAGE>(
        a1L0ATensor, aL1Tensor, aScalesL1Tensor, 0, mL0BlockSizeLeft, 0, kL0BlockSize, mL1Size, kL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtAL01);

    GetBuffImpl<PIPE_MTE1, false>(evtBL01);
    GetBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    LoadBToL0BWithScales<STAGE>(
        b1L0BTensor, bL1Tensor, bScalesL1Tensor, 0, kL0BlockSize, 0, nL0BlockSizeLeft, kL1Size, nL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtBL01);
    ReleaseBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);

    GetBuffImpl<PIPE_M, false>(evtAL01);
    GetBuffImpl<PIPE_M, false>(evtBL01);
    GetBuffImpl<PIPE_M, false>(evtFixMP1);
    MMadCall<STAGE>(c1L0CTensor, a1L0ATensor, b1L0BTensor, mL0BlockSizeLeft, kL0BlockSize,
        CeilAlignByFactor<N0_FACTOR32>(nL0BlockSizeLeft), isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtAL01);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP1);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP1);
        StoreResult<STORE_ORDER_NZ2ND>(c1L0CTensor, mL1Begin, mL0BlockSizeLeft, nL1Begin, nL0BlockSizeLeft);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP1);
    }

    GetBuffImpl<PIPE_MTE1, false>(evtAL02);
    LoadAToL0AWithScales<STAGE>(a2L0ATensor, aL1Tensor, aScalesL1Tensor, mL0BlockSizeLeft, mL0BlockSizeRight, 0,
        kL0BlockSize, mL1Size, kL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtAL02);

    if (GetLoadingARowStatus<STAGE>()) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    if (aHasSmallL1CacheSize && isLastNIter) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_GUARD_0 + ppAL1GuardUnlockFactor);
        ppAL1GuardUnlockFactor = 1 - ppAL1GuardUnlockFactor;
    }
    GetBuffImpl<PIPE_M, false>(evtAL02);
    GetBuffImpl<PIPE_M, false>(evtFixMP1 + 1);
    MMadCall<STAGE>(c2L0CTensor, a2L0ATensor, b1L0BTensor, CeilAlignByFactor<M0_FACTOR32>(mL0BlockSizeRight),
        kL0BlockSize, CeilAlignByFactor<N0_FACTOR32>(nL0BlockSizeLeft), isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtBL01);
    ReleaseBuffImpl<PIPE_M, false>(evtAL02);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP1 + 1);

    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP1 + 1);
        StoreResult<STORE_ORDER_NZ2ND>(
            c2L0CTensor, mL1Begin + mL0BlockSizeLeft, mL0BlockSizeRight, nL1Begin, nL0BlockSizeLeft);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP1 + 1);
    }
    ppMBFactor = 1 - ppMBFactor;
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CalculateMatmul1X2Blocks(const LocalTensor<AType> &aL1Tensor,
    const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
    const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
    const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
    const bool isLastKIter, const bool isLastNIter) {
    uint16_t kL0BlockSize = 0;
    {
        const uint16_t kL0ASize = (a12L0ASize / sizeof(AType)) / M_L0_BLOCK;
        const uint16_t kL0BSize = (b12L0BSize / sizeof(AType)) / N_L0_BLOCK;
        kL0BlockSize = Min(kL0ASize, kL0BSize);
        kL0BlockSize = Min(kL0BlockSize, kL1Size);
        kL0BlockSize = CeilAlignByFactor<K0_FACTOR32<AType>>(kL0BlockSize);
    }
    constexpr uint16_t nL0BlockSizeLeft = N_L0_BLOCK;
    const uint16_t mL0BlockSizeLeft = mL1Size;
    const uint16_t nL0BlockSizeRight = nL1Size - N_L0_BLOCK;

    const uint32_t evtFixMP1 = EVT_FIX_M_0 + ppCL0CFactor * 2;
    const uint32_t evtAL01 = EVT_C_A_MTE1_M_0 + ppMAFactor;
    const uint32_t evtBL01 = EVT_C_B_MTE1_M_0 + ppMBFactor;
    const uint32_t evtBL02 = EVT_C_B_MTE1_M_0 + (ppMBFactor + 1) % 2;
    GetBuffImpl<PIPE_MTE1, false>(evtAL01);
    if (GetLoadingARowStatus<STAGE>()) {
        GetBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    LoadAToL0AWithScales<STAGE>(
        a1L0ATensor, aL1Tensor, aScalesL1Tensor, 0, mL0BlockSizeLeft, 0, kL0BlockSize, mL1Size, kL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtAL01);
    if (GetLoadingARowStatus<STAGE>()) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    if (aHasSmallL1CacheSize && isLastNIter) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_GUARD_0 + ppAL1GuardUnlockFactor);
        ppAL1GuardUnlockFactor = 1 - ppAL1GuardUnlockFactor;
    }
    GetBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    GetBuffImpl<PIPE_MTE1, false>(evtBL01);
    LoadBToL0BWithScales<STAGE>(
        b1L0BTensor, bL1Tensor, bScalesL1Tensor, 0, kL0BlockSize, 0, nL0BlockSizeLeft, kL1Size, nL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtBL01);
    GetBuffImpl<PIPE_M, false>(evtBL01);
    GetBuffImpl<PIPE_M, false>(evtAL01);
    GetBuffImpl<PIPE_M, false>(evtFixMP1);
    MMadCall<STAGE>(c1L0CTensor, a1L0ATensor, b1L0BTensor, CeilAlignByFactor<M0_FACTOR32>(mL0BlockSizeLeft),
        kL0BlockSize, nL0BlockSizeLeft, isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtBL01);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP1);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP1);
        StoreResult<STORE_ORDER_NZ2ND>(c1L0CTensor, mL1Begin, mL0BlockSizeLeft, nL1Begin, nL0BlockSizeLeft);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP1);
    }

    GetBuffImpl<PIPE_MTE1, false>(evtBL02);
    LoadBToL0BWithScales<STAGE>(b2L0BTensor, bL1Tensor, bScalesL1Tensor, 0, kL0BlockSize, nL0BlockSizeLeft,
        nL0BlockSizeRight, kL1Size, nL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtBL02);
    ReleaseBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);

    GetBuffImpl<PIPE_M, false>(evtBL02);
    GetBuffImpl<PIPE_M, false>(evtFixMP1 + 1);
    MMadCall<STAGE>(c2L0CTensor, a1L0ATensor, b2L0BTensor, CeilAlignByFactor<M0_FACTOR32>(mL0BlockSizeLeft),
        kL0BlockSize, CeilAlignByFactor<N0_FACTOR32>(nL0BlockSizeRight), isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtAL01);
    ReleaseBuffImpl<PIPE_M, false>(evtBL02);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP1 + 1);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP1 + 1);
        StoreResult<STORE_ORDER_NZ2ND>(
            c2L0CTensor, mL1Begin, mL0BlockSizeLeft, nL1Begin + nL0BlockSizeLeft, nL0BlockSizeRight);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP1 + 1);
    }
    ppMAFactor = 1 - ppMAFactor;
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::CalculateMatmul1X1Blocks(const LocalTensor<AType> &aL1Tensor,
    const LocalTensor<AType> &bL1Tensor, const LocalTensor<AScaleType> &aScalesL1Tensor,
    const LocalTensor<AScaleType> &bScalesL1Tensor, const uint16_t mL1Begin, const uint16_t mL1Size,
    const uint16_t kL1Size, const uint16_t nL1Begin, const uint16_t nL1Size, const bool isFirstKIter,
    const bool isLastKIter, const bool isLastNIter) {
    uint16_t kL0BlockSize = 0;
    {
        const uint16_t kL0ASize = (a12L0ASize / sizeof(AType)) / M_L0_BLOCK;
        const uint16_t kL0BSize = (b12L0BSize / sizeof(AType)) / N_L0_BLOCK;
        kL0BlockSize = Min(kL0ASize, kL0BSize);
        kL0BlockSize = Min(kL0BlockSize, kL1Size);
        kL0BlockSize = CeilAlignByFactor<K0_FACTOR32<AType>>(kL0BlockSize);
    }
    const uint16_t nL0BlockSizeLeft = nL1Size;
    const uint16_t mL0BlockSizeLeft = mL1Size;

    const uint32_t evtFixMP1 = EVT_FIX_M_0 + ppCL0CFactor * 2;
    const uint32_t evtAL01 = EVT_C_A_MTE1_M_0 + ppMAFactor;
    const uint32_t evtBL01 = EVT_C_B_MTE1_M_0 + ppMBFactor;

    GetBuffImpl<PIPE_MTE1, false>(evtAL01);
    if (GetLoadingARowStatus<STAGE>()) {
        GetBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    LoadAToL0AWithScales<STAGE>(
        a1L0ATensor, aL1Tensor, aScalesL1Tensor, 0, mL0BlockSizeLeft, 0, kL0BlockSize, mL1Size, kL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtAL01);
    if (GetLoadingARowStatus<STAGE>()) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
    if (aHasSmallL1CacheSize && isLastNIter) {
        ReleaseBuffImpl<PIPE_MTE1, false>(EVT_A_MTE1_MTE2_GUARD_0 + ppAL1GuardUnlockFactor);
        ppAL1GuardUnlockFactor = 1 - ppAL1GuardUnlockFactor;
    }
    GetBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    GetBuffImpl<PIPE_MTE1, false>(evtBL01);
    LoadBToL0BWithScales<STAGE>(
        b1L0BTensor, bL1Tensor, bScalesL1Tensor, 0, kL0BlockSize, 0, nL0BlockSizeLeft, kL1Size, nL1Size);
    ReleaseBuffImpl<PIPE_MTE1, false>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
    ReleaseBuffImpl<PIPE_MTE1, false>(evtBL01);
    GetBuffImpl<PIPE_M, false>(evtBL01);
    GetBuffImpl<PIPE_M, false>(evtAL01);
    GetBuffImpl<PIPE_M, false>(evtFixMP1);
    MMadCall<STAGE>(c1L0CTensor, a1L0ATensor, b1L0BTensor, CeilAlignByFactor<M0_FACTOR32>(mL0BlockSizeLeft),
        kL0BlockSize, CeilAlignByFactor<N0_FACTOR32>(nL0BlockSizeLeft), isFirstKIter, isLastKIter);
    ReleaseBuffImpl<PIPE_M, false>(evtBL01);
    ReleaseBuffImpl<PIPE_M, false>(evtAL01);
    ReleaseBuffImpl<PIPE_M, false>(evtFixMP1);
    if (isLastKIter) {
        GetBuffImpl<PIPE_FIX, false>(evtFixMP1);
        StoreResult<STORE_ORDER_NZ2ND>(c1L0CTensor, mL1Begin, mL0BlockSizeLeft, nL1Begin, nL0BlockSizeLeft);
        ReleaseBuffImpl<PIPE_FIX, false>(evtFixMP1);
    }
    ppMAFactor = 1 - ppMAFactor;
    ppMBFactor = 1 - ppMBFactor;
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
        loadMxDataParams.xStartPosition = nL0Begin / M0_FACTOR32;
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
        uint64_t offsetGM = (mL0CBegin + mOffset) * nSize + nL0CBegin;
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

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline bool MX4_UP_MATMUL_TEMPLATE_VALUES::GetLoadingARowStatus() {
    if constexpr ((STAGE == 1) || (STAGE == 0) && IS_FULL_A_AND_SCALES_CACHING) {
        return isLoadARow;
    } else {
        return isLoadARow2;
    }
}

template <MX4_UP_MATMUL_TEMPLATES_INIT>
template <uint8_t STAGE>
__aicore__ inline void MX4_UP_MATMUL_TEMPLATE_VALUES::GetATensors(LocalTensor<AType> &aL1Tensor,
    LocalTensor<AScaleType> &aScaleL1Tensor, const uint32_t mL1Begin, const uint32_t mL1Size, const uint32_t kL1Begin,
    const uint32_t kL1Size) {
    bool needLoadA = false, needLoadAScale = false;
    const uint32_t kGlobSize = (STAGE == 0) ? kSizeStage0 : kSizeStage1;
    if constexpr (STAGE == 0) {
        aL1QuantCache.GetTensor(aL1Tensor, needLoadA, mL1Begin, mL1Size, kL1Begin, kL1Size, kGlobSize);
        aL1ScaleCache.GetTensor(aScaleL1Tensor, needLoadAScale, mL1Begin, mL1Size, CeilUpDivByFactor<32>(kL1Begin),
            CeilUpDivByFactor<32>(kL1Size), CeilUpDivByFactor<32>(kGlobSize));
    } else {
        aL1Tensor = aUpL1Tensor;
        aScaleL1Tensor = aL1ScalesRow[0];
    }

    if constexpr (!IS_FULL_A_AND_SCALES_CACHING) {
        isLoadARow2 = needLoadA || needLoadAScale;
    }
    if (GetLoadingARowStatus<STAGE>()) {
        GetBuffImpl<PIPE_MTE2, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
        if (aHasSmallL1CacheSize) {
            GetBuffImpl<PIPE_MTE2, false>(EVT_A_MTE1_MTE2_GUARD_0 + ppAL1GuardLockFactor);
            ppAL1GuardLockFactor = 1 - ppAL1GuardLockFactor;
        }
        LoadATensorToL1<STAGE>(aL1Tensor, mL1Begin, mL1Size, kL1Begin, kL1Size, kGlobSize);
        if constexpr (MMDescr<STAGE>::HAS_SCALES) {
            LoadAScalesTensorToL1<STAGE>(aScaleL1Tensor, mL1Begin, mL1Size, kL1Begin, kL1Size);
        }
        ReleaseBuffImpl<PIPE_MTE2, false>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
    }
}
} // namespace Mx4UpMatmulPrefill

#undef MX4_UP_MATMUL_TEMPLATES_INIT
#undef MX4_UP_MATMUL_TEMPLATE_VALUES
#endif // M_X_4_U_P_MATMUL_PREFILL_H
