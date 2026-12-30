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
 * \file dp_matmul_decode.h
 * \brief
 */

#ifndef D_P_MATMUL_DECODE_H
#define D_P_MATMUL_DECODE_H

#include "dp_matmul_common.h"
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"

namespace DPQMatmulDecode {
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
        kCoreBlocksNum = tilingData->kNumBlocksByNonTailCore;
        nCoreBlocksNum = tilingData->nNumBlocksByNonTailCore;
        nCoreNum = tilingData->nCoresNum;
        kCoreNum = tilingData->kCoresNum;
        nCoresWithTailBlock = tilingData->nCoresNumTail;
        kCoresWithTailBlock = tilingData->kCoresNumTail;
        aGm.SetGlobalBuffer((__gm__ AType *)a);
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

        const uint16_t numCores = GetBlockNum();
        partialCAGm.SetGlobalBuffer((__gm__ float *)workspace, numCores * tilingData->mSize * nSize);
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

    __aicore__ inline void DecodePostProcess(const uint64_t mSize);

    template <typename DstType, uint32_t MAX_UB_BLOCK_SIZE>
    __aicore__ inline void ReduceDpForDecode(const LocalTensor<float> &dstTensor, const LocalTensor<float> &tmpTensor1,
        const LocalTensor<float> &tmpTensor2, const GlobalTensor<float> &srcGmTensor, const uint64_t mSize,
        const uint32_t rank, const uint32_t upBatch);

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
    static constexpr uint16_t TARGET_M_L0_BLOCK_SIZE_DECODE = 16;

private:
    __aicore__ inline void AllocTensors(const uint32_t mSize);

    __aicore__ inline void ProcessImplCube(const uint32_t mSize);

    __aicore__ inline void ProcessImplCubeDecode(const uint32_t mSize);

    __aicore__ inline void ProcessImplVec(const uint32_t mSize);

    __aicore__ inline void ProcessImplVecDecode(const uint32_t mSize);

    __aicore__ inline void CallKLoopCubeDecode(const uint32_t mDecodeBegin, const uint32_t mDecodeSize,
        const uint32_t kDecodeBegin, const uint32_t kDecodeSize, const uint32_t nDecodeBegin,
        const uint32_t nDecodeSize);

    __aicore__ inline void CallKLoopVecDecode(const uint32_t mDecodeBegin, const uint32_t mDecodeSize,
        const uint32_t kDecodeBegin, const uint32_t kDecodeSize, const uint32_t nDecodeBegin,
        const uint32_t nDecodeSize);

    __aicore__ inline void GetAL1Tensor(const LocalTensor<AType> &aL1Tensor, const uint32_t mLocalBegin,
        const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize);

    __aicore__ inline auto GetBL1Tensor(const uint32_t kLocalBegin, const uint32_t kLocalSize);

    __aicore__ inline auto GetBL1Tensor(
        const uint32_t kLocalBegin, const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize);

    __aicore__ inline void LoadBL1Tensor(const LocalTensor<AType> &bL1Tensor, const uint32_t kLocalBegin,
        const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize);

    __aicore__ inline void QuantCalc(
        const uint32_t mLocalBegin, const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize);

    __aicore__ inline void CalculateMatmulsForCubeDecode(const LocalTensor<AType> &aL1Tensor,
        const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalSize, const uint32_t kLocalSizeA,
        const uint32_t kLocalBeginB, const uint32_t kLocalSizeB, const uint32_t nLocalBegin, const uint32_t nLocalSize,
        const bool isFirstBIter, const bool isLastBIter, const bool isZeroInit);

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

    __aicore__ inline void StoreDecodeResult(const LocalTensor<float> &cL0CTensor, const uint32_t mL0Begin,
        const uint32_t mL0Size, const uint32_t nL0Begin, const uint32_t nL0Size);

    __aicore__ inline void InitDPMatmulCube();

    __aicore__ inline void FinaliseDPMatmulCube();

    __aicore__ inline void InitDPMatmulVec();

    __aicore__ inline void FinaliseDPMatmulVec();

    __aicore__ inline void SendAToUB(const LocalTensor<AType> &aL1Tensor, const uint32_t mLocalBegin,
        const uint32_t mLocalSize, const uint32_t kLocalBegin, const uint32_t kLocalSize);

    template <typename DstType>
    __aicore__ inline void ReducePartialResults(const LocalTensor<float> &result, const LocalTensor<float> &inputTensor,
        const uint16_t tensBatch, const uint32_t tensorSize, const bool isLastBlock);

    template <typename DstType>
    __aicore__ inline void ReducePartialResultsOpt(const LocalTensor<float> &result,
        const LocalTensor<float> &inputTensor, const uint16_t tensBatch, const uint32_t tensorSize,
        const bool isFirstBlock, const bool isLastBlock);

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
    LocalTensor<float> postProcessDecodeResult;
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
    uint32_t nCoreIdx, nCoreNum, kCoreIdx, kCoreNum, kCoreBlocksNum, nCoreBlocksNum, kCoresWithTailBlock,
        nCoresWithTailBlock;
    uint64_t mOffset, mGlobalSize;
};

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplCube(const uint32_t mSize) {
    ProcessImplCubeDecode(mSize);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplVec(const uint32_t mSize) {
    if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
        ProcessImplVecDecode(mSize);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::CallKLoopVecDecode(const uint32_t mDecodeBegin, const uint32_t mDecodeSize,
    const uint32_t kDecodeBegin, const uint32_t kDecodeSize, const uint32_t nDecodeBegin, const uint32_t nDecodeSize) {
    using QADescr = typename Descr::QuantDescriptor::QAMatriceDescriptor;
    using SADescr = typename Descr::QuantDescriptor::SAMatriceDescriptor;
    using DstQAType = typename QADescr::DType;
    using DstSAType = typename SADescr::DType;
    static_assert(IsSameType<DstQAType, fp4x2_e2m1_t>::value,
        "Does not support another Quant output type for exception fp4x2_e2m1_t!!!");
    static_assert(IsSameType<DstSAType, fp8_e8m0_t>::value,
        "Does not support another Scale output type for exception fp8_e8m0_t!!!");
    const uint16_t K0_QUANT_FACTOR = K0_FACTOR32 * 4;
    uint32_t kBlockSizeA = MAX_L1_LOADED_BLOCK / TARGET_M_L0_BLOCK_SIZE_DECODE / sizeof(AType);

    uint32_t kBlockSizeB = MAX_L1_LOADED_BLOCK / nDecodeSize / sizeof(AType);

    kBlockSizeB = CeilDownAlign<K0_QUANT_FACTOR>(kBlockSizeB);

    kBlockSizeB = Min(kBlockSizeB, kDecodeSize);
    kBlockSizeA = Min(kBlockSizeA, kDecodeSize);
    kBlockSizeA = (kBlockSizeA / kBlockSizeB) * kBlockSizeB;
    const uint32_t kBlocksANum = (kDecodeSize + kBlockSizeA - 1) / kBlockSizeA;
    const uint32_t kBlocksBNum = (kDecodeSize + kBlockSizeB - 1) / kBlockSizeB;
    uint32_t kBlocksBOffset = 0;
    uint32_t kBlockAOffset = 0;
    uint32_t kBlockBOffsetInBlockA = ((kBlocksBOffset * kBlockSizeB) - (kBlockAOffset * kBlockSizeA)) / kBlockSizeB;
    bool isZeroInit = true;
    for (uint32_t kBlockIdxA = 0; kBlockIdxA < kBlocksANum; kBlockIdxA++) {
        const uint32_t kBlockIdxAWithOffset = (kBlockIdxA + kBlockAOffset) % kBlocksANum;
        const uint32_t kLocalBeginA = kBlockIdxAWithOffset * kBlockSizeA;
        const uint32_t kLocalEndA = Min(kLocalBeginA + kBlockSizeA, kDecodeSize);
        const uint32_t kLocalSizeA = kLocalEndA - kLocalBeginA;
        QuantCalc(0, mDecodeSize, kDecodeBegin + kLocalBeginA, kLocalSizeA);
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplVecDecode(const uint32_t mSize) {
    using QADescr = typename Descr::QuantDescriptor::QAMatriceDescriptor;
    using SADescr = typename Descr::QuantDescriptor::SAMatriceDescriptor;
    using DstQAType = typename QADescr::DType;
    using DstSAType = typename SADescr::DType;
    static_assert(IsSameType<DstQAType, fp4x2_e2m1_t>::value,
        "Does not support another Quant output type for exception fp4x2_e2m1_t!!!");
    static_assert(IsSameType<DstSAType, fp8_e8m0_t>::value,
        "Does not support another Scale output type for exception fp8_e8m0_t!!!");
    constexpr uint16_t K0_PARA_FACTOR = K0_FACTOR32 * 4;
    const uint16_t aICoreIdx = GetBlockIdxImpl() >> 1;
    nCoreIdx = aICoreIdx / kCoreNum;
    kCoreIdx = aICoreIdx % kCoreNum;

    if ((nCoreIdx >= nCoreNum) || (kCoreIdx >= kCoreNum)) {
        return;
    }
    const bool isTailedKCore = kCoreIdx < kCoresWithTailBlock;
    const bool isTailedNCore = nCoreIdx < nCoresWithTailBlock;
    const uint32_t kGlobBlkBegin =
        (isTailedKCore) ? ((kCoreBlocksNum + 1) * kCoreIdx) : (kCoresWithTailBlock + kCoreIdx * kCoreBlocksNum);
    const uint32_t kGlobBlkEnd =
        (isTailedKCore) ? (kGlobBlkBegin + kCoreBlocksNum + 1) : (kGlobBlkBegin + kCoreBlocksNum);
    const uint32_t nGlobBlkBegin =
        (isTailedNCore) ? ((nCoreBlocksNum + 1) * nCoreIdx) : (nCoresWithTailBlock + nCoreIdx * nCoreBlocksNum);
    const uint32_t nGlobBlkEnd =
        (isTailedNCore) ? (nGlobBlkBegin + nCoreBlocksNum + 1) : (nGlobBlkBegin + nCoreBlocksNum);
    const uint32_t kGlobalBegin = kGlobBlkBegin * K0_PARA_FACTOR;
    const uint32_t kGlobalEnd = Min(kGlobBlkEnd * K0_PARA_FACTOR, kSize);
    const uint32_t nGlobalBegin = nGlobBlkBegin * N0_FACTOR32;
    const uint32_t nGlobalEnd = Min(nGlobBlkEnd * N0_FACTOR32, nSize);
    const uint32_t kGlobalSize = kGlobalEnd - kGlobalBegin;
    const uint32_t nGlobalSize = nGlobalEnd - nGlobalBegin;
    CallKLoopVecDecode(0, mSize, kGlobalBegin, kGlobalSize, nGlobalBegin, nGlobalSize);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::ProcessImplCubeDecode(const uint32_t mSize) {
    using QADescr = typename Descr::QuantDescriptor::QAMatriceDescriptor;
    using SADescr = typename Descr::QuantDescriptor::SAMatriceDescriptor;
    using DstQAType = typename QADescr::DType;
    using DstSAType = typename SADescr::DType;
    static_assert(IsSameType<DstQAType, fp4x2_e2m1_t>::value,
        "Does not support another Quant output type for exception fp4x2_e2m1_t!!!");
    static_assert(IsSameType<DstSAType, fp8_e8m0_t>::value,
        "Does not support another Scale output type for exception fp8_e8m0_t!!!");

    constexpr uint16_t K0_PARA_FACTOR = K0_FACTOR32 * 4;
    const uint16_t aICoreIdx = GetBlockIdxImpl();

    nCoreIdx = aICoreIdx / kCoreNum;
    kCoreIdx = aICoreIdx % kCoreNum;

    if ((nCoreIdx >= nCoreNum) || (kCoreIdx >= kCoreNum)) {
        return;
    }
    const bool isTailedKCore = kCoreIdx < kCoresWithTailBlock;
    const bool isTailedNCore = nCoreIdx < nCoresWithTailBlock;
    const uint32_t kGlobBlkBegin =
        (isTailedKCore) ? ((kCoreBlocksNum + 1) * kCoreIdx) : (kCoresWithTailBlock + kCoreIdx * kCoreBlocksNum);
    const uint32_t kGlobBlkEnd =
        (isTailedKCore) ? (kGlobBlkBegin + kCoreBlocksNum + 1) : (kGlobBlkBegin + kCoreBlocksNum);
    const uint32_t nGlobBlkBegin =
        (isTailedNCore) ? ((nCoreBlocksNum + 1) * nCoreIdx) : (nCoresWithTailBlock + nCoreIdx * nCoreBlocksNum);
    const uint32_t nGlobBlkEnd =
        (isTailedNCore) ? (nGlobBlkBegin + nCoreBlocksNum + 1) : (nGlobBlkBegin + nCoreBlocksNum);
    const uint32_t kGlobalBegin = kGlobBlkBegin * K0_PARA_FACTOR;
    const uint32_t kGlobalEnd = Min(kGlobBlkEnd * K0_PARA_FACTOR, kSize);
    const uint32_t nGlobalBegin = nGlobBlkBegin * N0_FACTOR32;
    const uint32_t nGlobalEnd = Min(nGlobBlkEnd * N0_FACTOR32, nSize);
    const uint32_t kGlobalSize = kGlobalEnd - kGlobalBegin;
    const uint32_t nGlobalSize = nGlobalEnd - nGlobalBegin;

    CallKLoopCubeDecode(0, mSize, kGlobalBegin, kGlobalSize, nGlobalBegin, nGlobalSize);

    SetFlag<HardEvent::M_FIX>(EVT_FIX_M_0);
    WaitFlag<HardEvent::M_FIX>(EVT_FIX_M_0);

    mOffset = mSize * kCoreIdx;
    StoreDecodeResult(c1L0CTensor, 0, mSize, nGlobalBegin, nGlobalSize);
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
        if (nCoreIdx == 0) {
            if constexpr (QADescr::FORMAT == TensorDataFormat::ND) {
                const uint64_t dstGmOffset = (mLocalBegin + mOffset) * dstKGmSize + dstKBegin;
                DataCopyParams dcp = {static_cast<uint16_t>(mLocalSize),
                    static_cast<uint16_t>(dstKSize * sizeof(DstQWType) / 32), 0,
                    static_cast<uint16_t>((dstKGmSize - dstKSize) * sizeof(DstQWType) / 32)};
                DataCopy(quantedAGm[dstGmOffset], qAUBTensor, dcp);
            } else if constexpr (QADescr::FORMAT == TensorDataFormat::NZ) {
                const uint16_t blockLen = static_cast<uint16_t>(mLocalSize * K0_QA_TENSOR * sizeof(DstQWType) / 32);
                const uint16_t numBlocks = dstKSize / K0_QA_TENSOR;
                const uint16_t srcStride = (mLocalSizeAligned - mLocalSize) * K0_QA_TENSOR * sizeof(DstQWType) / 32;
                const uint16_t dstStride =
                    static_cast<uint16_t>((mGlobalSize - mLocalSize) * K0_QA_TENSOR * sizeof(DstQWType) / 32);
                DataCopyParams dcp = {numBlocks, blockLen, srcStride, dstStride};
                const uint64_t dstGmOffset =
                    (dstKBegin / K0_QA_TENSOR) * (mGlobalSize * K0_QA_TENSOR) + (mLocalBegin + mOffset) * K0_QA_TENSOR;
                DataCopy(quantedAGm[dstGmOffset], qAUBTensor, dcp);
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
        }
        // TODO Scales saving
        SetFlag<HardEvent::MTE3_V>(evtVMTe3);
    }
    ppCubeVecFactor = (ppCubeVecFactor + 1) % 4;
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::CallKLoopCubeDecode(const uint32_t mDecodeBegin, const uint32_t mDecodeSize,
    const uint32_t kDecodeBegin, const uint32_t kDecodeSize, const uint32_t nDecodeBegin, const uint32_t nDecodeSize) {
    using QADescr = typename Descr::QuantDescriptor::QAMatriceDescriptor;
    using SADescr = typename Descr::QuantDescriptor::SAMatriceDescriptor;
    using DstQAType = typename QADescr::DType;
    using DstSAType = typename SADescr::DType;
    static_assert(IsSameType<DstQAType, fp4x2_e2m1_t>::value,
        "Does not support another Quant output type for exception fp4x2_e2m1_t!!!");
    static_assert(IsSameType<DstSAType, fp8_e8m0_t>::value,
        "Does not support another Scale output type for exception fp8_e8m0_t!!!");
    const uint16_t K0_QUANT_FACTOR = K0_FACTOR32 * 4;
    uint32_t kBlockSizeA = MAX_L1_LOADED_BLOCK / TARGET_M_L0_BLOCK_SIZE_DECODE / sizeof(AType);

    uint32_t kBlockSizeB = MAX_L1_LOADED_BLOCK / nDecodeSize / sizeof(AType);

    kBlockSizeB = CeilDownAlign<K0_QUANT_FACTOR>(kBlockSizeB);

    kBlockSizeB = Min(kBlockSizeB, kDecodeSize);
    kBlockSizeA = Min(kBlockSizeA, kDecodeSize);
    kBlockSizeA = (kBlockSizeA / kBlockSizeB) * kBlockSizeB;
    const uint32_t kBlocksANum = (kDecodeSize + kBlockSizeA - 1) / kBlockSizeA;
    const uint32_t kBlocksBNum = (kDecodeSize + kBlockSizeB - 1) / kBlockSizeB;
    uint32_t kBlocksBOffset = 0;
    uint32_t kBlockAOffset = 0;
    uint32_t kBlockBOffsetInBlockA = ((kBlocksBOffset * kBlockSizeB) - (kBlockAOffset * kBlockSizeA)) / kBlockSizeB;
    bool isZeroInit = true;
    for (uint32_t kBlockIdxA = 0; kBlockIdxA < kBlocksANum; kBlockIdxA++) {
        const uint32_t kBlockIdxAWithOffset = (kBlockIdxA + kBlockAOffset) % kBlocksANum;
        const uint32_t kLocalBeginA = kBlockIdxAWithOffset * kBlockSizeA;
        const uint32_t kLocalEndA = Min(kLocalBeginA + kBlockSizeA, kDecodeSize);
        const uint32_t kLocalSizeA = kLocalEndA - kLocalBeginA;
        const uint32_t kBlocksBInANum = (kLocalSizeA + kBlockSizeB - 1) / kBlockSizeB;
        LocalTensor<AType> &aL1Tensor = (ppAL1Factor == 0) ? a1L1Tensor : a2L1Tensor;
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
        GetAL1Tensor(aL1Tensor, mDecodeBegin, mDecodeSize, kLocalBeginA + kDecodeBegin, kLocalSizeA);
        SetFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
        if constexpr (Descr::QuantDescriptor::HAS_VEC_QUANTIZER) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
            SendAToUB(aL1Tensor, mDecodeBegin, mDecodeSize, kDecodeBegin + kLocalBeginA, kLocalSizeA);
        }
        for (uint32_t kBlockIdxB = 0; kBlockIdxB < kBlocksBInANum; ++kBlockIdxB) {
            const uint32_t kBlockIdxBWithOffset = (kBlockIdxB + kBlockBOffsetInBlockA) % kBlocksBInANum;
            const uint32_t kLocalBeginB = kBlockIdxBWithOffset * kBlockSizeB;
            const uint32_t kLocalEndB = Min(kLocalBeginB + kBlockSizeB, kLocalEndA - kLocalBeginA);
            const uint32_t kLocalSizeB = kLocalEndB - kLocalBeginB;
            const bool isFirstBIter = kBlockIdxB == 0;
            const bool isLastBIter = (kBlockIdxB == (kBlocksBInANum - 1));
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
            LocalTensor<AType> bL1Tensor =
                GetBL1Tensor(kLocalBeginA + kLocalBeginB + kDecodeBegin, kLocalSizeB, nDecodeBegin, nDecodeSize);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
            CalculateMatmulsForCubeDecode(aL1Tensor, bL1Tensor, mDecodeSize, kLocalSizeA, kLocalBeginB, kLocalSizeB,
                nDecodeBegin, nDecodeSize, isFirstBIter, isLastBIter, isZeroInit);

            ppBL1Factor = 1 - ppBL1Factor;
            isZeroInit = false;
        }
        ppAL1Factor = 1 - ppAL1Factor;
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
    b1L1Tensor = l1Buf.GetWithOffset<AType>(MAX_L1_LOADED_BLOCK / sizeof(AType), offsetPtr);
    offsetPtr += MAX_L1_LOADED_BLOCK;

    b2L1Tensor = l1Buf.GetWithOffset<AType>(MAX_L1_LOADED_BLOCK / sizeof(AType), offsetPtr);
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
        // CSize should be aligned by Vector Regiset size, and 64 is num float values in VecRegisters
        const uint32_t cSize = CeilAlignByFactor<64>(CeilAlignByFactor<M0_FACTOR32>(mSize) * nSize);
        postProcessDecodeResult = ubBuf.GetWithOffset<float>(cSize, offsetPtr);
        offsetPtr += cSize * sizeof(float);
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
    uint32_t cL0CTensorSize = CeilAlignByFactor<M0_FACTOR32>(mSize) * CeilAlignByFactor<N0_FACTOR32>(nSize);
    c1L0CTensor = l0CBuf.GetWithOffset<float>(cL0CTensorSize, 0);
    offsetPtr += cL0CTensorSize * sizeof(float);
    c2L0CTensor = l0CBuf.GetWithOffset<float>(cL0CTensorSize, offsetPtr);
    offsetPtr += cL0CTensorSize * sizeof(float);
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
    const bool isGemvMode = mLocalSize == 1; // GemvMode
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
            "GetAL1Tensor::Case for A temdor MK NZ is not implemented for Decode mode!!!");
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline auto DPQ_TYPENAMES_USE::GetBL1Tensor(const uint32_t kLocalBegin, const uint32_t kLocalSize) {
    return GetBL1Tensor(kLocalBegin, kLocalSize, 0, nSize);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline auto DPQ_TYPENAMES_USE::GetBL1Tensor(
    const uint32_t kLocalBegin, const uint32_t kLocalSize, const uint32_t nLocalBegin, const uint32_t nLocalSize) {
    LocalTensor<AType> &bL1Tensor = (ppBL1Factor) ? b1L1Tensor : b2L1Tensor;
    LoadBL1Tensor(bL1Tensor, kLocalBegin, kLocalSize, nLocalBegin, nLocalSize);
    return bL1Tensor;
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
__aicore__ inline void DPQ_TYPENAMES_USE::CalculateMatmulsForCubeDecode(const LocalTensor<AType> &aL1Tensor,
    const LocalTensor<AType> &bL1Tensor, const uint32_t mLocalSize, const uint32_t kLocalSizeA,
    const uint32_t kLocalBeginB, const uint32_t kLocalSizeB, const uint32_t nLocalBegin, const uint32_t nLocalSize,
    const bool isFirstBIter, const bool isLastBIter, const bool isZeroInit) {
    uint16_t maxKL0ASize = l0ASize / 2 / sizeof(AType) / TARGET_M_L0_BLOCK_SIZE_DECODE;
    maxKL0ASize = (maxKL0ASize / K0_FACTOR32) * K0_FACTOR32;
    uint16_t maxKL0BSize = l0BSize / 2 / sizeof(AType) / CeilAlignByFactor<N0_FACTOR32>(nLocalSize);
    maxKL0BSize = (maxKL0BSize / K0_FACTOR32) * K0_FACTOR32;
    uint16_t kL0BlockSize = Min(maxKL0ASize, maxKL0BSize);
    kL0BlockSize = Min(kL0BlockSize, kLocalSizeB);
    kL0BlockSize = CeilAlignByFactor<K0_FACTOR32>(kL0BlockSize);
    uint32_t kL0BlocksNum = (kLocalSizeB + kL0BlockSize - 1) / kL0BlockSize;
    bool zeroInit = isZeroInit;
    const uint16_t nSize1 = CeilAlignByFactor<N0_FACTOR32>(nLocalSize);
    for (uint16_t kL0Idx = 0; kL0Idx < kL0BlocksNum; ++kL0Idx) {
        const uint16_t kL0Begin = kL0Idx * kL0BlockSize;
        const uint16_t kL0End = Min(kL0Begin + kL0BlockSize, kLocalSizeB);
        const uint16_t kL0Size = kL0End - kL0Begin;
        const bool isFirstL0 = kL0Idx == 0;
        const bool isLastL0 = kL0Idx == (kL0BlocksNum - 1);
        LocalTensor<AType> &aL0ATensor = (ppAMFactor == 0) ? a1L0ATensor : a2L0ATensor;
        LocalTensor<AType> &bL0BTensor = (ppAMFactor == 0) ? b1L0BTensor : b2L0BTensor;
        WaitFlag<HardEvent::M_MTE1>(EVT_A_MTE1_M_0 + ppAMFactor);

        LoadAToL0A(aL0ATensor, aL1Tensor, 0, mLocalSize, kLocalBeginB + kL0Begin, kL0Size, mLocalSize);
        if (isLastBIter && isLastL0) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_A_MTE1_MTE2_0 + ppAL1Factor);
        }
        WaitFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppAMFactor);
        if (isFirstL0) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }
        LoadBToL0B(bL0BTensor, bL1Tensor, kL0Begin, kL0Size, 0, nLocalSize, kLocalSizeB, nLocalSize);
        if (isLastL0) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_B_MTE1_MTE2_0 + ppBL1Factor);
        }
        SetFlag<HardEvent::MTE1_M>(EVT_B_MTE1_M_0 + ppAMFactor);
        WaitFlag<HardEvent::MTE1_M>(EVT_B_MTE1_M_0 + ppAMFactor);

        MmadCall(c1L0CTensor, aL0ATensor, bL0BTensor, mLocalSize, kL0Size, nLocalSize, zeroInit);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(EVT_A_MTE1_M_0 + ppAMFactor);
        SetFlag<HardEvent::M_MTE1>(EVT_B_MTE1_M_0 + ppAMFactor);

        ppAMFactor = 1 - ppAMFactor;
        zeroInit = false;
    }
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
    mmParams.k = CeilAlignByFactor<K0_FACTOR32>(kL0Size);
    mmParams.n = CeilAlignByFactor<N0_FACTOR32>(nL0Size);
    mmParams.unitFlag = 0;
    mmParams.cmatrixInitVal = isZeroInit;
    mmParams.cmatrixSource = false;
    Mmad(cL0CTensor, aL0ATensor, bL0BTensor, mmParams);
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::StoreDecodeResult(const LocalTensor<float> &cL0CTensor,
    const uint32_t mL0Begin, const uint32_t mL0Size, const uint32_t nL0Begin, const uint32_t nL0Size) {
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
            fixParams.quantPre = QuantMode_t::NoQuant;
            static constexpr FixpipeConfig gg = {layout, false};
            Fixpipe<float, float, gg>(partialCAGm[offsetGM], cL0CTensor, fixParams);
        } else {
            const uint32_t N0_DST_FACTOR32 = 32 / sizeof(CType);
            uint64_t mTensorOffset = mOffset * nSize;
            uint64_t nLocalOffset = (nL0Begin / N0_DST_FACTOR32) * mL0Size * N0_DST_FACTOR32;
            uint64_t offsetGM = mTensorOffset + nLocalOffset;
            static constexpr CO2Layout layout = {CO2Layout::NZ};
            FixpipeParamsC310<layout> fixParams;
            fixParams.nSize = nL0Size;
            fixParams.dstStride = mL0Size * N0_DST_FACTOR32;
            fixParams.mSize = mL0Size;
            fixParams.unitFlag = 0;
            fixParams.srcStride = CeilAlignByFactor<M0_FACTOR32>(mL0Size);
            fixParams.quantPre = QuantMode_t::NoQuant;
            static constexpr FixpipeConfig gg = {layout, false};
            Fixpipe<float, float, gg>(partialCAGm[offsetGM], cL0CTensor, fixParams);
        }
    } else {
        if constexpr (CDescr::FORMAT == TensorDataFormat::ND) {
            static_assert(!(CDescr::ORDER == DimOrder::NM && CDescr::FORMAT == TensorDataFormat::ND),
                "StoreDecodeResult::Case for C tensor NM ND is not implemented!!!");
        } else {
            static_assert(!(CDescr::ORDER == DimOrder::NM && CDescr::FORMAT == TensorDataFormat::NZ),
                "StoreDecodeResult::Case for C tensor NM NZ is not implemented!!!");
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

template <DPQ_TYPENAMES_INITIALISATION>
template <typename DstType>
__aicore__ inline void DPQ_TYPENAMES_USE::ReducePartialResultsOpt(const LocalTensor<float> &result,
    const LocalTensor<float> &inputTensor, const uint16_t tensBatch, const uint32_t tensorSize, const bool isFirstBlock,
    const bool isLastBlock) {
    constexpr uint16_t REG_SIZE_FP32 = 256 / sizeof(float);
    const uint32_t tensorSizeAlignedByReg = CeilAlignByFactor<REG_SIZE_FP32>(tensorSize);
    const uint16_t numFullRegistersInResult = tensorSizeAlignedByReg / REG_SIZE_FP32;
    __local_mem__ float *dstPtr = reinterpret_cast<__local_mem__ float *>(result.GetPhyAddr());
    __local_mem__ float *srcPtr = reinterpret_cast<__local_mem__ float *>(inputTensor.GetPhyAddr());
    __local_mem__ DstType *dstCastedPtr = reinterpret_cast<__local_mem__ CType *>(result.GetPhyAddr());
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

template <DPQ_TYPENAMES_INITIALISATION>
template <typename DstType>
__aicore__ inline void DPQ_TYPENAMES_USE::ReducePartialResults(const LocalTensor<float> &result,
    const LocalTensor<float> &inputTensor, const uint16_t tensBatch, const uint32_t tensorSize,
    const bool isLastBlock) {
    constexpr uint16_t REG_SIZE_FP32 = 256 / sizeof(float);
    const uint32_t tensorSizeAlignedByReg = CeilAlignByFactor<REG_SIZE_FP32>(tensorSize);
    const uint16_t numFullRegistersInResult = tensorSizeAlignedByReg / REG_SIZE_FP32;
    __local_mem__ float *dstPtr = reinterpret_cast<__local_mem__ float *>(result.GetPhyAddr());
    __local_mem__ float *srcPtr = reinterpret_cast<__local_mem__ float *>(inputTensor.GetPhyAddr());
    __local_mem__ DstType *dstCastedPtr = reinterpret_cast<__local_mem__ CType *>(result.GetPhyAddr());
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t bIdx = 0; bIdx < tensBatch; ++bIdx) {
            for (uint16_t tensRegIdx = 0; tensRegIdx < numFullRegistersInResult; ++tensRegIdx) {
                MicroAPI::RegTensor<float> dstReg, srcReg;

                MicroAPI::DataCopy(dstReg, dstPtr + tensRegIdx * REG_SIZE_FP32);
                MicroAPI::DataCopy(srcReg, srcPtr + bIdx * tensorSize + tensRegIdx * REG_SIZE_FP32);
                MicroAPI::Add(dstReg, dstReg, srcReg, mask);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
                MicroAPI::DataCopy(dstPtr + tensRegIdx * REG_SIZE_FP32, dstReg, mask);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
            }
        }
        if (isLastBlock) {
            constexpr static MicroAPI::CastTrait castTraitB322B16 = {
                MicroAPI::RegLayout::ZERO,
                MicroAPI::SatMode::NO_SAT,
                MicroAPI::MaskMergeMode::ZEROING,
                RoundMode::CAST_RINT,
            };
            MicroAPI::MaskReg maskDst = MicroAPI::CreateMask<CType, MicroAPI::MaskPattern::ALL>();

            for (uint16_t tensRegIdx = 0; tensRegIdx < numFullRegistersInResult; ++tensRegIdx) {
                MicroAPI::RegTensor<float> srcReg;
                MicroAPI::DataCopy(srcReg, dstPtr + tensRegIdx * REG_SIZE_FP32);
                MicroAPI::Cast<DstType, float, castTraitB322B16>((MicroAPI::RegTensor<DstType> &)srcReg, srcReg, mask);
                MicroAPI::Pack((MicroAPI::RegTensor<uint16_t> &)srcReg, (MicroAPI::RegTensor<uint32_t> &)srcReg);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
                MicroAPI::DataCopy(
                    dstCastedPtr + tensRegIdx * REG_SIZE_FP32, (MicroAPI::RegTensor<DstType> &)srcReg, maskDst);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
            }
        }
    }
}

template <DPQ_TYPENAMES_INITIALISATION>
__aicore__ inline void DPQ_TYPENAMES_USE::DecodePostProcess(const uint64_t mSize) {
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<0x0, PIPE_FIX>(0x0);
        CrossCoreWaitFlag(0x0);
        set_intra_block(PIPE_FIX, EVT_AIC_2_AIV_2);
        return;
    }
    if (subBlockIdx == 1) {
        return;
    }
    if (GetBlockIdxImpl() != 0) {
        return;
    }
    PipeBarrier<PIPE_ALL>();
    wait_intra_block(PIPE_MTE2, EVT_AIC_2_AIV_2);
    LocalTensor<float> tmpTensor1 = a1UBTensor.template ReinterpretCast<float>();
    LocalTensor<float> tmpTensor2 = a2UBTensor.template ReinterpretCast<float>();
    ReduceDpForDecode<CType, MAX_L1_LOADED_BLOCK>(
        postProcessDecodeResult, tmpTensor1, tmpTensor2, partialCAGm, mSize, nSize, kCoreNum);
    SetFlag<HardEvent::V_MTE3>(EVT_V_MTE3_0);
    WaitFlag<HardEvent::V_MTE3>(EVT_V_MTE3_0);
    LocalTensor<CType> resultCasted = postProcessDecodeResult.ReinterpretCast<CType>();
    DataCopy(cGm, resultCasted, {1, static_cast<uint16_t>((mSize * nSize) * sizeof(CType) / 32), 0, 0});
}

template <DPQ_TYPENAMES_INITIALISATION>
template <typename DstType, uint32_t MAX_UB_BLOCK_SIZE>
__aicore__ inline void DPQ_TYPENAMES_USE::ReduceDpForDecode(const LocalTensor<float> &dstTensor,
    const LocalTensor<float> &tmpTensor1, const LocalTensor<float> &tmpTensor2, const GlobalTensor<float> &srcGmTensor,
    const uint64_t mSize, const uint32_t rank, const uint32_t upBatch) {
    const uint32_t dstTensorSizeByElems = mSize * rank;
    const uint32_t batchBlock = dstTensorSizeByElems * sizeof(float);
    uint32_t kBatchInUbBlock = MAX_UB_BLOCK_SIZE / batchBlock;
    kBatchInUbBlock = Min(kBatchInUbBlock, upBatch);
    uint32_t ppUbFactor = 0;
    SetFlag<HardEvent::V_MTE2>(EVT_V_MTE2_0);
    SetFlag<HardEvent::V_MTE2>(EVT_V_MTE2_1);
    for (uint16_t kBatchBlockBegin = 0; kBatchBlockBegin < upBatch; kBatchBlockBegin += kBatchInUbBlock) {
        const uint32_t currKBatchInUbBlock = Min(kBatchInUbBlock, upBatch - kBatchBlockBegin);
        bool isLastBlock = (kBatchBlockBegin + currKBatchInUbBlock) == upBatch;
        LocalTensor<float> workingUbBlock = (ppUbFactor == 0) ? tmpTensor1 : tmpTensor2;
        WaitFlag<HardEvent::V_MTE2>(EVT_V_MTE2_0 + ppUbFactor);
        DataCopy(workingUbBlock, srcGmTensor[kBatchBlockBegin * dstTensorSizeByElems],
            {1, static_cast<uint16_t>(currKBatchInUbBlock * dstTensorSizeByElems * sizeof(float) / 32), 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVT_V_MTE2_0 + ppUbFactor);
        WaitFlag<HardEvent::MTE2_V>(EVT_V_MTE2_0 + ppUbFactor);
        ReducePartialResultsOpt<DstType>(dstTensor, workingUbBlock, static_cast<uint16_t>(currKBatchInUbBlock),
            dstTensorSizeByElems, kBatchBlockBegin == 0, isLastBlock);
        SetFlag<HardEvent::V_MTE2>(EVT_V_MTE2_0 + ppUbFactor);
        ppUbFactor = 1 - ppUbFactor;
    }
    WaitFlag<HardEvent::V_MTE2>(EVT_V_MTE2_0);
    WaitFlag<HardEvent::V_MTE2>(EVT_V_MTE2_1);
}
} // namespace DPQMatmulDecode
#undef DPQ_TYPENAMES_INITIALISATION
#undef DPQ_TYPENAMES_USE
#endif // D_P_MATMUL_DECODE_H
