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
 * \file svd_quant.cpp
 * \brief
 */

#include "vf_quantize.h"
#include <cmath>

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#define SPLIT_CORE_CUBE
#define ASCENDC_CUBE_ONLY
#include "dp_matmul_decode.h"
#include "dp_matmul_prefill.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "mx4_up_matmul_decode.h"
#include "mx4_up_matmul_prefill.h"

using namespace AscendC;

__aicore__ inline constexpr MatmulConfig GetCustomMDLCFG_DP() {
    auto mmCfg = CFG_MDL;
    mmCfg.enUnitFlag = true;
    return mmCfg;
}

__aicore__ inline constexpr MatmulConfig GetCustomMDLCFG_UP() {
    auto mmCfg = CFG_MDL;
    mmCfg.enUnitFlag = true;
    mmCfg.doMTE2Preload = 1;
    return mmCfg;
}

enum class MmStage : int32_t { DP = 0, UP = 1 };

using MmTilingType = decltype(SvdQuantTilingData::downProjectionTilingData);

template <typename T, MmStage Stage>
struct MmStageSpec;

// Down Projection
template <typename T>
struct MmStageSpec<T, MmStage::DP> {
    constexpr static MatmulConfig CUSTOM_CFG_MDL = GetCustomMDLCFG_DP();
    using MatmulT = MatmulImpl<MatmulType<TPosition::GM, CubeFormat::ND, T, false>,
        MatmulType<TPosition::GM, CubeFormat::ND, T, false>, MatmulType<TPosition::GM, CubeFormat::ND, T, false>,
        MatmulType<TPosition::GM, CubeFormat::ND, T>, CUSTOM_CFG_MDL>;

    __aicore__ static inline void GetDims(const SvdQuantTilingData &td, int32_t &m, int32_t &k, int32_t &n) {
        m = td.M;
        k = td.K;
        n = td.R;
    }

    __aicore__ static inline const MmTilingType &GetTiling(const SvdQuantTilingData &td) {
        return td.downProjectionTilingData;
    }

    __aicore__ static inline uint32_t GetGBufElemCount(const SvdQuantTilingData &td, int32_t k, int32_t n) {
        return static_cast<uint32_t>(static_cast<int64_t>(td.batchSize) * k * n);
    }

    __aicore__ static inline uint32_t GetBatchA(const SvdQuantTilingData &td) { return td.batchSize; }

    __aicore__ static inline uint32_t GetBatchB(const SvdQuantTilingData &td) { return td.batchSize; }

    __aicore__ static inline uint32_t isTransA() { return false; }

    __aicore__ static inline uint32_t isTransB() { return false; }

    template <typename ALocal, typename BLocal>
    __aicore__ static inline void BindInputs(MatmulT &mm, ALocal aLocal, BLocal bLocal) {
        mm.SetTensorA(aLocal);
        mm.SetTensorB(bLocal);
    }
};

// Up Projection
template <typename T>
struct MmStageSpec<T, MmStage::UP> {
    constexpr static MatmulConfig CUSTOM_CFG_MDL = GetCustomMDLCFG_UP();
    using MatmulT = MatmulImpl<MatmulType<TPosition::GM, CubeFormat::ND, T, false>,
        MatmulType<TPosition::GM, CubeFormat::ND, T, false>, MatmulType<TPosition::GM, CubeFormat::ND, T, false>,
        MatmulType<TPosition::GM, CubeFormat::ND, T>, CUSTOM_CFG_MDL>;

    __aicore__ static inline void GetDims(const SvdQuantTilingData &td, int32_t &m, int32_t &k, int32_t &n) {
        m = td.M;
        k = td.R;
        n = td.N;
    }

    __aicore__ static inline const MmTilingType &GetTiling(const SvdQuantTilingData &td) {
        return td.upProjectionTilingData;
    }

    __aicore__ static inline uint32_t GetGBufElemCount(const SvdQuantTilingData &td, int64_t k, int64_t n) {
        return static_cast<uint32_t>(static_cast<int64_t>(td.batchSize) * k * n);
    }

    __aicore__ static inline uint32_t GetBatchA(const SvdQuantTilingData &td) { return td.batchSize; }
    __aicore__ static inline uint32_t GetBatchB(const SvdQuantTilingData &td) { return td.batchSize; }
    __aicore__ static inline uint32_t isTransA() { return false; }
    __aicore__ static inline uint32_t isTransB() { return false; }

    template <typename ALocal, typename BLocal>
    __aicore__ static inline void BindInputs(MatmulT &mm, ALocal aLocal, BLocal bLocal) {
        mm.SetTensorA(aLocal);
        mm.SetTensorB(bLocal);
    }
};

template <typename T, MmStage Stage>
class SvdMatmulStageKernel {
public:
    using Spec = MmStageSpec<T, Stage>;
    using MatmulT = typename Spec::MatmulT;

public:
    __aicore__ inline SvdMatmulStageKernel() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, const SvdQuantTilingData &tilingData, TPipe *tpipe) {
        tiling_ = tilingData;
        pipe_ = tpipe;
        batchSize_ = tilingData.batchSize;

        Spec::GetDims(tilingData, m_, k_, n_);

        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(a), static_cast<int64_t>(batchSize_) * m_ * k_);
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(b), static_cast<int64_t>(k_) * n_);
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(c), static_cast<int64_t>(batchSize_) * m_ * n_);
    }

    __aicore__ inline void Process() {
        if ASCEND_IS_AIC {
            const auto &t = Spec::GetTiling(tiling_);

            if (GetBlockIdx() >= t.usedCoreNum) {
                return;
            }

            size_t offsetA = 0;
            size_t offsetB = 0;
            size_t offsetC = 0;
            bool isTransA = false;
            bool isTransB = false;

            size_t tailM = 0;
            size_t tailN = 0;
            CalcOffset(GetBlockIdx(), t, offsetA, offsetB, offsetC, tailM, tailN, Spec::isTransA(), Spec::isTransB());

            auto aLocal = aGlobal_[offsetA];
            auto bLocal = bGlobal_[offsetB];
            auto cLocal = cGlobal_[offsetC];

            mm_.SetSubBlockIdx(0);
            mm_.Init(&t, pipe_);
            mm_.SetSingleShape(tailM, tailN, t.Ka);

            for (int32_t batch = 0; batch < batchSize_; batch++) {
                Spec::BindInputs(mm_, aLocal[static_cast<int64_t>(batch) * m_ * k_], bLocal);
                mm_.IterateAll(cLocal[static_cast<int64_t>(batch) * m_ * n_]);
            }

            mm_.End();
        }
    }

private:
    __aicore__ inline void CalcOffset(int blockIdx, const TCubeTiling &tiling, size_t &offsetA, size_t &offsetB,
        size_t &offsetC, size_t &tailM, size_t &tailN, bool isTransA, bool isTransB) {
        size_t mSingleBlocks = tiling.M / tiling.singleCoreM;
        size_t nSingleBlocks = tiling.N / tiling.singleCoreN;
        size_t mCoreIndx = blockIdx % mSingleBlocks;
        size_t nCoreIndx = blockIdx / mSingleBlocks;

        offsetA = mCoreIndx * tiling.Ka * tiling.singleCoreM;
        if (isTransA) {
            offsetA = mCoreIndx * tiling.singleCoreM;
        }
        offsetB = nCoreIndx * tiling.singleCoreN;
        if (isTransB) {
            offsetB = nCoreIndx * tiling.Kb * tiling.singleCoreN;
        }
        offsetC = mCoreIndx * tiling.N * tiling.singleCoreM + nCoreIndx * tiling.singleCoreN;

        tailM =
            mCoreIndx == (mSingleBlocks - 1) ? tiling.M - (mSingleBlocks - 1) * tiling.singleCoreM : tiling.singleCoreM;
        tailN =
            nCoreIndx == (nSingleBlocks - 1) ? tiling.N - (nSingleBlocks - 1) * tiling.singleCoreN : tiling.singleCoreN;
    }

private:
    GlobalTensor<T> aGlobal_;
    GlobalTensor<T> bGlobal_;
    GlobalTensor<T> cGlobal_;

    int32_t m_ = 0;
    int32_t k_ = 0;
    int32_t n_ = 0;
    int32_t r_ = 0;
    int32_t batchSize_ = 1;

    SvdQuantTilingData tiling_;
    TPipe *pipe_ = nullptr;
    MatmulT mm_;
};

static constexpr uint32_t SCALE_CEIL_NUMBER = 64;
static constexpr uint32_t SCALE_NUMBER = 2;

class Fp4MatmulKernel {
public:
    __aicore__ inline Fp4MatmulKernel(){};

    using aType = MatmulTypeWithScale<TPosition::GM, TPosition::GM, CubeFormat::ND, fp4x2_e2m1_t, false>;
    using bType = MatmulTypeWithScale<TPosition::GM, TPosition::GM, CubeFormat::ND, fp4x2_e2m1_t, true>;
    using cType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    constexpr static MatmulConfig CUSTOM_CFG_MDL = GetCustomMDLCFG_DP();

    AscendC::Matmul<aType, bType, cType, cType, CUSTOM_CFG_MDL, AscendC::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::MatmulWithScalePolicy>
        matmulObj;

    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR as, GM_ADDR bs, GM_ADDR c, const TCubeTiling &tiling, int32_t batchSize) {
        this->tiling = tiling;
        batchSize_ = batchSize;
        kM = tiling.M;
        kN = tiling.N;
        kK = tiling.Ka;
        kScaleK = (tiling.Ka + SCALE_CEIL_NUMBER - 1) / SCALE_CEIL_NUMBER * SCALE_NUMBER;
        kSingleM = tiling.singleCoreM;
        kSingleN = tiling.singleCoreN;
        kScaleNumber = SCALE_NUMBER;
        kCoreBlocksM = tiling.M / tiling.singleCoreM;
        kCoreNum = tiling.usedCoreNum;

        aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ fp4x2_e2m1_t *>(a), batchSize_ * kM * kK);
        bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ fp4x2_e2m1_t *>(b), kK * kN);
        cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(c), batchSize_ * kM * kN);
        asGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e8m0_t *>(as), batchSize_ * kM * kScaleK);
        bsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e8m0_t *>(bs), kScaleK * kN);

        int32_t offsetA = 0;
        int32_t offsetB = 0;
        int32_t offsetC = 0;
        int32_t offsetAscale = 0;
        int32_t offsetBscale = 0;
        CalcOffset(GetBlockIdx(), offsetA, offsetB, offsetAscale, offsetBscale, offsetC);

        aGlobal = aGlobal[offsetA];
        bGlobal = bGlobal[offsetB];
        cGlobal = cGlobal[offsetC];
        asGlobal = asGlobal[offsetAscale];
        bsGlobal = bsGlobal[offsetBscale];

        if (GetSysWorkSpacePtr() == nullptr) {
            return;
        }
    }

    __aicore__ inline void Process(AscendC::TPipe *pipe) {
        if ASCEND_IS_AIC {
            if (GetBlockIdx() >= kCoreNum) {
                return;
            }

            matmulObj.Init(&this->tiling, pipe);

            int32_t mSingleBlocks = tiling.M / tiling.singleCoreM;
            int32_t nSingleBlocks = tiling.N / tiling.singleCoreN;
            int32_t tailM = mCoreIndex == (mSingleBlocks - 1) ? tiling.M - (mSingleBlocks - 1) * tiling.singleCoreM :
                                                                tiling.singleCoreM;
            int32_t tailN = nCoreIndex == (nSingleBlocks - 1) ? tiling.N - (nSingleBlocks - 1) * tiling.singleCoreN :
                                                                tiling.singleCoreN;
            matmulObj.SetSingleShape(tailM, tailN, kK);
            matmulObj.SetTensorB(bGlobal, true);
            matmulObj.SetTensorScaleB(bsGlobal, true);
            for (int32_t batch = 0; batch < batchSize_; batch++) {
                matmulObj.SetTensorA(aGlobal[static_cast<int64_t>(batch) * kM * kK], false);
                matmulObj.SetTensorScaleA(asGlobal[static_cast<int64_t>(batch) * kM * kScaleK], false);
                matmulObj.IterateAll(cGlobal[static_cast<int64_t>(batch) * kM * kN], 1);
            }
            matmulObj.End();
        }
    }

private:
    uint32_t kM;
    uint32_t kN;
    uint32_t kK;
    uint32_t kScaleK;
    uint32_t kSingleM;
    uint32_t kSingleN;
    uint32_t kScaleNumber;
    uint32_t kCoreBlocksM;
    uint32_t kCoreNum;
    int32_t batchSize_;

    __aicore__ inline void CalcOffset(int32_t blockIdx, int32_t &offsetA, int32_t &offsetB, int32_t &offsetAscale,
        int32_t &offsetBscale, int32_t &offsetC) {
        mCoreIndex = blockIdx % kCoreBlocksM;
        nCoreIndex = blockIdx / kCoreBlocksM;
        offsetA = mCoreIndex * kK * kSingleM;
        offsetB = nCoreIndex * kK * kSingleN;
        offsetAscale = mCoreIndex * kScaleK * kSingleM;
        offsetBscale = nCoreIndex * kSingleN * kScaleK;
        offsetC = mCoreIndex * kN * kSingleM + nCoreIndex * kSingleN;
    }

    GlobalTensor<fp4x2_e2m1_t> aGlobal;
    GlobalTensor<fp4x2_e2m1_t> bGlobal;
    GlobalTensor<bfloat16_t> cGlobal;
    AscendC::GlobalTensor<AscendC::fp8_e8m0_t> asGlobal;
    AscendC::GlobalTensor<AscendC::fp8_e8m0_t> bsGlobal;
    TCubeTiling tiling;
    int32_t mCoreIndex;
    int32_t nCoreIndex;
};

constexpr uint64_t USING_DPQ_SUBKERNEL_MASK = 0b10;
constexpr uint64_t DPQ_IS_DECODE_MASK = 0b1;
constexpr uint64_t USING_MX4_UP_SUBKERNEL_MASK = 0b10000;
constexpr uint64_t MX4_UP_L1_CACHING_MASK = 0b100;
constexpr uint64_t MX4_UP_IS_DECODE_MASK = 0b1000;
constexpr uint64_t ROUND_MODE_MASK = 0b1100000;
constexpr uint32_t EVT_AIV_2_AIC = 6;
constexpr uint32_t EVT_AIC_2_AIV = 6;

template <uint8_t TILING_KEY, uint8_t ROUND_MODE, typename TilngStruct>
__aicore__ inline void CallDownProjectionWithQuantise(GM_ADDR srcActivation, GM_ADDR srcDPWeights,
    GM_ADDR dstDPResultPtr, GM_ADDR dstQuantOutput, GM_ADDR dstScaleOutput, TilngStruct &tilingData,
    AscendC::TPipe &pipe) {
    constexpr bool USE_DPQ_SUBKERNEL = static_cast<bool>((USING_DPQ_SUBKERNEL_MASK & TILING_KEY) >> 1);
    if constexpr (!USE_DPQ_SUBKERNEL) {
        if ASCEND_IS_AIV {
            // Default DPQ
            const int32_t inputSize = tilingData.batchSize * tilingData.M * tilingData.K;
            QuantizeFP4<bfloat16_t, ROUND_MODE> quantOp;
            quantOp.Init(srcActivation, dstQuantOutput, dstScaleOutput, static_cast<uint32_t>(inputSize), &pipe);
            quantOp.Process();
            pipe.Reset();
        }

        // Down Projection
        {
            SvdMatmulStageKernel<bfloat16_t, MmStage::DP> mmDP;
            mmDP.Init(srcActivation, srcDPWeights, dstDPResultPtr, tilingData, &pipe);
            mmDP.Process();
        }

        if ASCEND_IS_AIC {
            CrossCoreSetFlag<0x0, PIPE_FIX>(0x0);
            CrossCoreWaitFlag(0x0);
        }
    } else {
        using namespace DownProjectionUtils;
        constexpr bool IS_DECODE_MODE = static_cast<bool>((TILING_KEY & DPQ_IS_DECODE_MASK));
        using ADescr = MatriceDescriptor<bfloat16_t, DimOrder::MK, TensorDataFormat::ND>;
        using BDescr = MatriceDescriptor<bfloat16_t, DimOrder::KN, TensorDataFormat::ND>;
        constexpr TensorDataFormat OUT_FORMAT = (IS_DECODE_MODE) ? TensorDataFormat::NZ : TensorDataFormat::ND;
        using CDescr = MatriceDescriptor<bfloat16_t, DimOrder::MN, OUT_FORMAT>;
        using QADescr = MatriceDescriptor<fp4x2_e2m1_t, DimOrder::MN, TensorDataFormat::NZ>;
        using SADescr = MatriceDescriptor<fp8_e8m0_t, DimOrder::MN, TensorDataFormat::Custom>;
        using QuantDescr =
            QuantizeDescriptor<QuantizeFP4<typename ADescr::DType, ROUND_MODE>, TensorDataFormat::NZ, QADescr, SADescr>;
        constexpr WeightsCachingRule WEIGHTS_CACHING_RULE =
            (IS_DECODE_MODE) ? WeightsCachingRule::NoCaching : WeightsCachingRule::PartialL1Caching;
        using Descriptor = DownProjectionDescriptor<ADescr, BDescr, CDescr, WEIGHTS_CACHING_RULE, QuantDescr>;

        uint64_t mSize = tilingData.dpqMatmulTilingData.mSize * tilingData.batchSize;
        if constexpr (!IS_DECODE_MODE) {
            DPQMatmulPrefill::DPMatmul<Descriptor> op(&pipe);
            op.Init(srcActivation, srcDPWeights, dstDPResultPtr, dstQuantOutput, dstScaleOutput, nullptr,
                &tilingData.dpqMatmulTilingData);

            uint64_t aiCoreIdx = GetBlockIdxImpl();
            if ASCEND_IS_AIV {
                aiCoreIdx = aiCoreIdx >> 1;
            }
            uint64_t numBlocks = GetBlockNum();
            uint64_t mLocalSize = mSize / numBlocks;
            uint64_t mTailSize = mSize % numBlocks;
            bool hasTailVal = aiCoreIdx < mTailSize;
            uint32_t mTailBeginOffset = (hasTailVal) ? aiCoreIdx : mTailSize;
            uint64_t mLocalSizeWithTail = mLocalSize + static_cast<uint32_t>(!!hasTailVal);
            uint64_t mBegin = aiCoreIdx * mLocalSize + mTailBeginOffset;
            uint64_t mEnd = mBegin + mLocalSizeWithTail;
            op.Process(mBegin, mEnd, mSize);

            if ASCEND_IS_AIC {
                CrossCoreSetFlag<0x0, PIPE_FIX>(0x0);
                CrossCoreWaitFlag(0x0);
            }
            if ASCEND_IS_AIV {
                set_intra_block(PIPE_MTE3, EVT_AIV_2_AIC);
            }
        } else {
            DPQMatmulDecode::DPMatmul<Descriptor> op(&pipe);
            op.Init(srcActivation, srcDPWeights, dstDPResultPtr, dstQuantOutput, dstScaleOutput, dstDPResultPtr,
                &tilingData.dpqMatmulTilingData);
            op.Process(0, mSize, mSize);
            if ASCEND_IS_AIC {
                CrossCoreSetFlag<0x0, PIPE_FIX>(0x0);
                CrossCoreWaitFlag(0x0);
                set_intra_block(PIPE_FIX, EVT_AIV_2_AIC);
            }
            if ASCEND_IS_AIV {
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
                set_intra_block(PIPE_MTE3, EVT_AIC_2_AIV);
            }
        }
    }
}

template <uint8_t TILING_KEY, typename TilngStruct>
__aicore__ inline void CallMx4WithUpProjection(GM_ADDR srcUPActivation, GM_ADDR srcUPWeights,
    GM_ADDR srcQuantedActivation, GM_ADDR srcQuantedWeights, GM_ADDR srcScaledActivation, GM_ADDR srcScaledWeights,
    GM_ADDR dstResult, TilngStruct &tilingData, AscendC::TPipe &pipe) {
    constexpr bool USE_MX4_UP_SUBKERNEL = static_cast<bool>((USING_MX4_UP_SUBKERNEL_MASK & TILING_KEY) >> 4);
    constexpr bool USED_DPQ_SUBKERNEL = static_cast<bool>((USING_DPQ_SUBKERNEL_MASK & TILING_KEY) >> 1);
    if constexpr (!USE_MX4_UP_SUBKERNEL) {
        //  Up Projection
        {
            SvdMatmulStageKernel<bfloat16_t, MmStage::UP> mmUP;
            mmUP.Init(srcUPActivation, srcUPWeights, dstResult, tilingData, &pipe);
            mmUP.Process();
        }

        SyncAll<false>();
        int32_t batchSize = tilingData.batchSize;
        Fp4MatmulKernel mmFP4;
        mmFP4.Init(srcQuantedActivation, srcQuantedWeights, srcScaledActivation, srcScaledWeights, dstResult,
            tilingData.fp4MMTilingData, batchSize);
        mmFP4.Process(&pipe);
    } else {
        using namespace Mx4UpMatmulUtils;
        constexpr bool IS_DECODE_MODE = static_cast<bool>((TILING_KEY & MX4_UP_IS_DECODE_MASK) >> 3);
        constexpr bool USING_PREFILL_BRANCH = !IS_DECODE_MODE || (IS_DECODE_MODE && !USED_DPQ_SUBKERNEL);
        constexpr bool IS_SMALL_A_QUANT =
            USING_PREFILL_BRANCH && (static_cast<bool>(TILING_KEY & MX4_UP_L1_CACHING_MASK) >> 2);

        constexpr L1CachingMode QUANT_L1_CACHE_MODE =
            (IS_SMALL_A_QUANT) ? L1CachingMode::FullCaching : L1CachingMode::PartialCaching;
        constexpr TensorDataFormat A_FORMAT = (USED_DPQ_SUBKERNEL) ? TensorDataFormat::NZ : TensorDataFormat::ND;

        using AMM1MatriceDescr = MatriceDescriptor<fp4x2_e2m1_t, TensorDimsOrder::MK, A_FORMAT, QUANT_L1_CACHE_MODE>;
        using BMM1MatriceDescr = MatriceDescriptor<fp4x2_e2m1_t, TensorDimsOrder::NK, TensorDataFormat::ND>;
        using AScaleMM1MatriceDescr = MatriceDescriptor<fp8_e8m0_t, TensorDimsOrder::MK, A_FORMAT, QUANT_L1_CACHE_MODE>;
        using BScaleMM1MatriceDescr = MatriceDescriptor<fp8_e8m0_t, TensorDimsOrder::NK, TensorDataFormat::ND>;
        using MM1Descr =
            MatmulDescriptor<AMM1MatriceDescr, BMM1MatriceDescr, AScaleMM1MatriceDescr, BScaleMM1MatriceDescr>;
        using AMM2MatriceDescr =
            MatriceDescriptor<bfloat16_t, TensorDimsOrder::MK, TensorDataFormat::ND, L1CachingMode::FullCaching>;
        using BMM2MatriceDescr = MatriceDescriptor<bfloat16_t, TensorDimsOrder::KN, TensorDataFormat::ND>;
        using MM2Descr = MatmulDescriptor<AMM2MatriceDescr, BMM2MatriceDescr>;
        using OutDescr = MatriceDescriptor<bfloat16_t, TensorDimsOrder::MN, TensorDataFormat::ND>;
        using KernelDescriptor = Mx4UpDescriptor<NOT_FUSED_MODE, MM1Descr, MM2Descr, OutDescr>;

        uint32_t batchSize = tilingData.batchSize;
        uint64_t mSize = tilingData.mx4UpMatmulTilingData.mSize * batchSize;
        if constexpr (USING_PREFILL_BRANCH) {
            uint64_t aiCoreIdx = GetBlockIdxImpl();
            uint64_t numBlocks = GetBlockNum();
            uint64_t mLocalSize = mSize / numBlocks;
            uint64_t mTailSize = mSize % numBlocks;
            bool hasTailVal = aiCoreIdx < mTailSize;
            uint32_t mTailBeginOffset = (hasTailVal) ? aiCoreIdx : mTailSize;
            uint64_t mLocalSizeWithTail = mLocalSize + static_cast<uint32_t>(!!hasTailVal);
            uint64_t mBegin = aiCoreIdx * mLocalSize + mTailBeginOffset;
            uint64_t mEnd = mBegin + mLocalSizeWithTail;

            if constexpr (USED_DPQ_SUBKERNEL) {
                SetFlag<HardEvent::FIX_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID3);
                if ASCEND_IS_AIC {
                    wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC);
                    wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC + 16);
                }
            } else {
                SyncAll<false>();
            }
            PipeBarrier<PIPE_ALL>();
            pipe.Reset();
            Mx4UpMatmulPrefill::MX4UpMatmulBase<KernelDescriptor, false, false> op(&pipe);

            op.Init(srcQuantedActivation, srcQuantedWeights, srcScaledActivation, srcScaledWeights, srcUPActivation,
                srcUPWeights, dstResult, &tilingData.mx4UpMatmulTilingData);
            op.Process(mBegin, mEnd, mSize);
        } else {
            if constexpr (USED_DPQ_SUBKERNEL) {
                if ASCEND_IS_AIC {
                    wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC);
                    wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC + 16);
                }
                if ASCEND_IS_AIV {
                    if (GetSubBlockIdx() == 0) {
                        wait_intra_block(PIPE_MTE2, EVT_AIV_2_AIC);
                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            pipe.Reset();
            Mx4UpMatmulDecode::MX4UpMatmulBase<KernelDescriptor, false, false> op(&pipe);
            op.Init(srcQuantedActivation, srcQuantedWeights, srcScaledActivation, srcScaledWeights, srcUPActivation,
                srcUPWeights, dstResult, &tilingData.mx4UpMatmulTilingData);
            op.Process(0, mSize, mSize, tilingData.dpqMatmulTilingData.kCoresNum);
        }
    }
}

template <uint64_t TILING_KEY_VALUE, typename TilngStruct>
__aicore__ inline void CallSvdQuant(GM_ADDR A, GM_ADDR W, GM_ADDR SC, GM_ADDR DP, GM_ADDR UP, GM_ADDR O,
    GM_ADDR workspace, TilngStruct &tilingData, AscendC::TPipe &pipe) {
    constexpr uint8_t ROUND_MODE = ((TILING_KEY_VALUE & ROUND_MODE_MASK) >> 5) + 1;
    constexpr bool DPQ_IS_DECODE_BRANCH =
        ((TILING_KEY_VALUE & USING_DPQ_SUBKERNEL_MASK) != 0) && ((TILING_KEY_VALUE & DPQ_IS_DECODE_MASK) != 0);
    const uint64_t dpResultSize =
        (DPQ_IS_DECODE_BRANCH) ? (static_cast<uint64_t>(tilingData.dpqMatmulTilingData.kCoresNum) *
                                     static_cast<uint64_t>(tilingData.batchSize) * static_cast<uint64_t>(tilingData.M) *
                                     static_cast<uint64_t>(tilingData.R) * sizeof(float)) :
                                 (static_cast<uint64_t>(tilingData.batchSize) * static_cast<uint64_t>(tilingData.M) *
                                     static_cast<uint64_t>(tilingData.R) * sizeof(bfloat16_t));
    GM_ADDR dpResultPtr = workspace;
    const int64_t inputSize = static_cast<int64_t>(tilingData.batchSize) * tilingData.M * tilingData.K;
    GM_ADDR quantOutputPtr = workspace + dpResultSize;
    GM_ADDR scaleOutputPtr = quantOutputPtr + (inputSize / 2);

    CallDownProjectionWithQuantise<TILING_KEY_VALUE, ROUND_MODE>(
        A, DP, dpResultPtr, quantOutputPtr, scaleOutputPtr, tilingData, pipe);

    CallMx4WithUpProjection<TILING_KEY_VALUE>(
        dpResultPtr, UP, quantOutputPtr, W, scaleOutputPtr, SC, O, tilingData, pipe);
}

#define CALL_TILING_KEY(T_K)                                                     \
    if (TILING_KEY_IS(T_K)) {                                                    \
        CallSvdQuant<T_K>(A, W, SC, DP, UP, O, userWorkspace, tilingData, pipe); \
    }

extern "C" __global__ __aicore__ void svd_quant(
    GM_ADDR A, GM_ADDR W, GM_ADDR SC, GM_ADDR DP, GM_ADDR UP, GM_ADDR O, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    GM_ADDR userWorkspace = GetUserWorkspace(workspace);
    AscendC::TPipe pipe;

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // Reduce number tiling key
    //  DPQ cannoy use without Mx4UpMatmul
    CALL_TILING_KEY(0)
    else                         // 0b0000000
        CALL_TILING_KEY(16) else // 0b0010000
        CALL_TILING_KEY(18) else // 0b0010010
        CALL_TILING_KEY(19) else // 0b0010011
        CALL_TILING_KEY(20) else // 0b0010100
        CALL_TILING_KEY(22) else // 0b0010110
        CALL_TILING_KEY(23) else // 0b0010111
        CALL_TILING_KEY(24) else // 0b0011000

        CALL_TILING_KEY(26) else // 0b0011010
        CALL_TILING_KEY(27) else // 0b0011011

        CALL_TILING_KEY(28) else // 0b0011100
        CALL_TILING_KEY(30) else // 0b0011110
        CALL_TILING_KEY(31) else // 0b0011111
        CALL_TILING_KEY(32) else // 0b0100000
        CALL_TILING_KEY(48) else // 0b0110000
        CALL_TILING_KEY(50) else // 0b0110010
        CALL_TILING_KEY(51) else // 0b0110011
        CALL_TILING_KEY(52) else // 0b0110100
        CALL_TILING_KEY(54) else // 0b0110110
        CALL_TILING_KEY(55) else // 0b0110111
        CALL_TILING_KEY(56) else // 0b0111000

        CALL_TILING_KEY(58) else // 0b0111010
        CALL_TILING_KEY(59) else // 0b0111011

        CALL_TILING_KEY(60) else // 0b0111100
        CALL_TILING_KEY(62) else // 0b0111110
        CALL_TILING_KEY(63)      // 0b0111111
}
