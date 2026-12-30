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
 * \file vf_quantize.h
 * \brief
 */

#ifndef VF_QUANTIZE_H_
#define VF_QUANTIZE_H_

#include "kernel_operator.h"

using namespace AscendC;

template <typename Tx, typename Ty>
static constexpr __aicore__ inline auto AlignDown(Tx x, Ty y) {
    return (x / y) * y;
}

template <typename Tx, typename Ty>
static constexpr __aicore__ inline auto CeilDiv(Tx x, Ty y) {
    return (x + y - 1) / y;
}

static constexpr int32_t BUFFER_NUM = 2;
static constexpr uint16_t MAX_EXP_BF16 = 0x7F80;
static constexpr int16_t BF16_MANTISSA_LEN = 7;
static constexpr uint16_t MAX_CLIP_VAL = 0x7F00;
static constexpr uint16_t MIN_CLIP_VAL = 0x0100;

static constexpr uint16_t BF16_EVEN_M_ROUND = 0x001F; // (1 << (MBITS_BF16 - MBITS_E2M1 - 1)) - 1
static constexpr uint32_t DIGIT_TWO = 2;

static constexpr int32_t FLOOR_MODE = 1;
static constexpr int32_t EVEN_MODE = 2;

static constexpr MicroAPI::CastTrait castTraitBF16ToFP4 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

template <typename T, int32_t ROUNDING_MODE>
class QuantizeFP4 {
public:
    __aicore__ inline QuantizeFP4() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, GM_ADDR scale, uint32_t inputSize, TPipe *pipe);
    __aicore__ inline void Process();
    __aicore__ inline void QuantizeB16NzToB4Nz(const LocalTensor<T> &inputTensor,
        const LocalTensor<uint8_t> &outputTensor, const LocalTensor<uint8_t> &scaleOutput, int32_t mSize,
        int32_t kSize);

private:
    TQue<TPosition::VECIN, BUFFER_NUM> inQue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQue_, scaleQue_;

    GlobalTensor<T> inputGm_;
    GlobalTensor<uint8_t> outGm_, scaleGm_;

    TPipe *tpipe_;
    uint32_t groupSize_ = 32;
    uint32_t coreBlocks_ = 0;
    uint32_t ubElements_ = 0;
    uint32_t numIters_ = 0;
    uint32_t ubBlocks_ = 0;

    struct VecRegisters {
        MicroAPI::UnalignReg u0;
        MicroAPI::RegTensor<T> inReg;
        MicroAPI::RegTensor<uint16_t> infReg;
        MicroAPI::RegTensor<uint16_t> maxAbsReg;
        MicroAPI::RegTensor<uint16_t> outScaleReg;
        MicroAPI::RegTensor<uint16_t> maxReg;
        MicroAPI::RegTensor<uint16_t> minReg;
        MicroAPI::RegTensor<uint16_t> realScaleReg;
        MicroAPI::RegTensor<uint8_t> outReg;
        MicroAPI::RegTensor<int16_t> idxReg;
        MicroAPI::RegTensor<int16_t> evenIdxReg;
        MicroAPI::RegTensor<int16_t> oddIdxReg;
        MicroAPI::RegTensor<uint16_t> evenMaxReg;
        MicroAPI::RegTensor<uint16_t> oddMaxReg;

        MicroAPI::MaskReg mask;
        MicroAPI::MaskReg scaleMask;
        MicroAPI::MaskReg outMask;
    };

    struct VecRegistersNz {
        MicroAPI::UnalignReg u0;

        MicroAPI::RegTensor<uint16_t> infReg;
        MicroAPI::RegTensor<uint16_t> minReg;
        MicroAPI::RegTensor<uint16_t> maxReg;
        MicroAPI::RegTensor<uint16_t> idxReg;
        MicroAPI::RegTensor<uint8_t> outIdxReg;

        MicroAPI::RegTensor<T> inReg1;
        MicroAPI::RegTensor<T> inReg2;
        MicroAPI::RegTensor<T> inReg3;
        MicroAPI::RegTensor<T> inReg4;

        MicroAPI::RegTensor<uint16_t> maxAbsReg1;
        MicroAPI::RegTensor<uint16_t> maxAbsReg2;
        MicroAPI::RegTensor<uint16_t> maxAbsReg3;
        MicroAPI::RegTensor<uint16_t> maxAbsReg4;

        MicroAPI::MaskReg mask;
        MicroAPI::MaskReg b8Mask;
        MicroAPI::MaskReg cmpMask1;
        MicroAPI::MaskReg cmpMask2;
        MicroAPI::MaskReg cmpMask3;
        MicroAPI::MaskReg cmpMask4;
    };

    __aicore__ inline void CopyIn(uint32_t blockCount, uint32_t offset);
    __aicore__ inline void Compute(uint32_t blockCount);
    __aicore__ inline void CopyOut(uint32_t blockCount, uint32_t outOffset, uint32_t scaleOffset);

    __aicore__ inline void VFCompute(__local_mem__ T *inUb, __local_mem__ uint8_t *outUb,
        __local_mem__ uint8_t *scaleUb, uint16_t vecLen, uint16_t size, uint16_t loopCount, uint16_t outSize,
        uint16_t scaleNum);
    __aicore__ inline void InitConstants(VecRegisters &regs, uint32_t sreg2);
    __aicore__ inline void ProcessFourGroupsNz(__local_mem__ T *inUb, VecRegistersNz &regs,
        MicroAPI::RegTensor<T> &inReg1, MicroAPI::RegTensor<T> &inReg2, MicroAPI::RegTensor<uint16_t> &maxAbsReg1,
        MicroAPI::RegTensor<uint16_t> &maxAbsReg2, MicroAPI::MaskReg &cmpMask1, MicroAPI::MaskReg &cmpMask2,
        uint16_t inOffset1, uint16_t inOffset2);
    __aicore__ inline void InitConstantsNz(VecRegistersNz &regs);
};

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::Init(
    GM_ADDR input, GM_ADDR output, GM_ADDR scale, uint32_t inputSize, TPipe *pipe) {
    SetAtomicNone();
    tpipe_ = pipe;
    uint32_t numCores = static_cast<uint32_t>(GetBlockNum() * GetSubBlockNum());
    uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
    uint32_t numBlocks = inputSize / groupSize_;
    if (coreId >= numBlocks) {
        return;
    }
    coreBlocks_ = numBlocks / numCores;
    uint32_t tailBlocks = numBlocks % numCores;
    uint32_t inOffset = 0;
    uint32_t outOffset = 0;
    uint32_t scaleOffset = 0;
    if (coreId < tailBlocks) {
        coreBlocks_++;
        scaleOffset = coreId * coreBlocks_;
        inOffset = scaleOffset * groupSize_;
        outOffset = inOffset / DIGIT_TWO;
    } else {
        scaleOffset = tailBlocks * (coreBlocks_ + 1) + (coreId - tailBlocks) * coreBlocks_;
        inOffset = scaleOffset * groupSize_;
        outOffset = inOffset / DIGIT_TWO;
    }

    uint32_t numElements = coreBlocks_ * groupSize_;
    inputGm_.SetGlobalBuffer((__gm__ T *)input + inOffset, numElements);
    outGm_.SetGlobalBuffer((__gm__ uint8_t *)output + outOffset, numElements / DIGIT_TWO);
    scaleGm_.SetGlobalBuffer((__gm__ uint8_t *)scale + scaleOffset, coreBlocks_);

    outGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    scaleGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    uint32_t bufCoeff = groupSize_ * static_cast<uint32_t>(sizeof(T)) * BUFFER_NUM + groupSize_ + DIGIT_TWO;
    ubBlocks_ = AlignDown((TOTAL_UB_SIZE / bufCoeff), ONE_BLOCK_SIZE);
    ubElements_ = ubBlocks_ * groupSize_;
    tpipe_->InitBuffer(inQue_, BUFFER_NUM, ubElements_ * sizeof(T));
    tpipe_->InitBuffer(outQue_, BUFFER_NUM, ubElements_ / DIGIT_TWO);
    tpipe_->InitBuffer(scaleQue_, BUFFER_NUM, ubBlocks_);
    numIters_ = CeilDiv(coreBlocks_, ubBlocks_);
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::Process() {
    for (uint32_t iter = 0; iter < numIters_; iter++, coreBlocks_ -= ubBlocks_) {
        uint32_t procBlocks = ubBlocks_ < coreBlocks_ ? ubBlocks_ : coreBlocks_;
        uint32_t inOffset = ubElements_ * iter;
        uint32_t outOffset = inOffset / DIGIT_TWO;
        uint32_t scaleOffset = ubBlocks_ * iter;
        CopyIn(procBlocks, inOffset);
        Compute(procBlocks);
        CopyOut(procBlocks, outOffset, scaleOffset);
    }
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::InitConstantsNz(VecRegistersNz &regs) {
    regs.mask = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    regs.b8Mask = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    MicroAPI::Duplicate(regs.infReg, MAX_EXP_BF16);
    MicroAPI::Duplicate(regs.minReg, MIN_CLIP_VAL);
    MicroAPI::Duplicate(regs.maxReg, MAX_CLIP_VAL);

    MicroAPI::Arange((MicroAPI::RegTensor<int16_t> &)regs.idxReg, (int16_t)0);
    MicroAPI::ShiftRights(regs.idxReg, regs.idxReg, (int16_t)4, regs.mask); // (x // 16)

    MicroAPI::Arange((MicroAPI::RegTensor<int8_t> &)regs.maxAbsReg1, (int8_t)0);
    MicroAPI::Duplicate((MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg2, (uint8_t)7); // x % 8
    MicroAPI::And(regs.outIdxReg, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg1,
        (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg2, regs.b8Mask);
    MicroAPI::ShiftRights((MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3,
        (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg1, (int16_t)5, regs.b8Mask); // (x // 32)
    MicroAPI::ShiftLefts((MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3,
        (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3, (int16_t)3, regs.b8Mask); // (x * 8)
    MicroAPI::Add(regs.outIdxReg, regs.outIdxReg, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3, regs.b8Mask);

    MicroAPI::ShiftRights((MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3,
        (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg1, (int16_t)3, regs.b8Mask);    // (x // 8)
    MicroAPI::Duplicate((MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg2, (uint8_t)3); // x % 4
    MicroAPI::And((MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3,
        (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg2, regs.b8Mask);

    MicroAPI::CompareScalar<uint8_t, CMPMODE::NE>(
        regs.cmpMask1, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3, (uint8_t)0, regs.b8Mask);
    MicroAPI::CompareScalar<uint8_t, CMPMODE::NE>(
        regs.cmpMask2, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3, (uint8_t)1, regs.b8Mask);
    MicroAPI::CompareScalar<uint8_t, CMPMODE::NE>(
        regs.cmpMask3, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3, (uint8_t)2, regs.b8Mask);
    MicroAPI::CompareScalar<uint8_t, CMPMODE::NE>(
        regs.cmpMask4, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg3, (uint8_t)3, regs.b8Mask);
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::ProcessFourGroupsNz(__local_mem__ T *inUb, VecRegistersNz &regs,
    MicroAPI::RegTensor<T> &inReg1, MicroAPI::RegTensor<T> &inReg2, MicroAPI::RegTensor<uint16_t> &maxAbsReg1,
    MicroAPI::RegTensor<uint16_t> &maxAbsReg2, MicroAPI::MaskReg &cmpMask1, MicroAPI::MaskReg &cmpMask2,
    uint16_t inOffset1, uint16_t inOffset2) {
    // Read data
    MicroAPI::DataCopy(inReg1, inUb + inOffset1);
    MicroAPI::DataCopy(inReg2, inUb + inOffset2);

    // Abs
    if constexpr (ROUNDING_MODE == EVEN_MODE) {
        MicroAPI::Adds(maxAbsReg1, (MicroAPI::RegTensor<uint16_t> &)(inReg1), BF16_EVEN_M_ROUND, regs.mask);
        MicroAPI::Adds(maxAbsReg2, (MicroAPI::RegTensor<uint16_t> &)(inReg2), BF16_EVEN_M_ROUND, regs.mask);
        MicroAPI::And(maxAbsReg1, maxAbsReg1, regs.infReg, regs.mask);
        MicroAPI::And(maxAbsReg2, maxAbsReg2, regs.infReg, regs.mask);
    } else {
        MicroAPI::And(maxAbsReg1, (MicroAPI::RegTensor<uint16_t> &)(inReg1), regs.infReg, regs.mask);
        MicroAPI::And(maxAbsReg2, (MicroAPI::RegTensor<uint16_t> &)(inReg2), regs.infReg, regs.mask);
    }

    // MaxAbs and Clip
    MicroAPI::Max(maxAbsReg1, maxAbsReg1, maxAbsReg2, regs.mask);
    MicroAPI::ReduceMaxWithDataBlock(maxAbsReg1, maxAbsReg1, regs.mask);
    MicroAPI::Max(maxAbsReg1, maxAbsReg1, regs.minReg, regs.mask);
    MicroAPI::Min(maxAbsReg1, maxAbsReg1, regs.maxReg, regs.mask);

    // Store original scale values in MaxAbsReg1
    MicroAPI::Sub(maxAbsReg1, maxAbsReg1, regs.minReg, regs.mask);
    MicroAPI::Sub(maxAbsReg2, regs.maxReg, maxAbsReg1, regs.mask);
    MicroAPI::Gather(maxAbsReg2, maxAbsReg2, regs.idxReg);

    // Quantize
    MicroAPI::Mul(inReg1, inReg1, (MicroAPI::RegTensor<T> &)maxAbsReg2, regs.mask);
    MicroAPI::Mul(inReg2, inReg2, (MicroAPI::RegTensor<T> &)maxAbsReg2, regs.mask);
    MicroAPI::Cast<fp4x2_e2m1_t, T, castTraitBF16ToFP4>((MicroAPI::RegTensor<fp4x2_e2m1_t> &)inReg1, inReg1, regs.mask);
    MicroAPI::Cast<fp4x2_e2m1_t, T, castTraitBF16ToFP4>((MicroAPI::RegTensor<fp4x2_e2m1_t> &)inReg2, inReg2, regs.mask);
    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
        (MicroAPI::RegTensor<uint16_t> &)inReg1, (MicroAPI::RegTensor<uint32_t> &)inReg1);
    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
        (MicroAPI::RegTensor<uint16_t> &)inReg2, (MicroAPI::RegTensor<uint32_t> &)inReg2);
    MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(
        (MicroAPI::RegTensor<uint8_t> &)inReg1, (MicroAPI::RegTensor<uint16_t> &)inReg1);
    MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(
        (MicroAPI::RegTensor<uint8_t> &)inReg2, (MicroAPI::RegTensor<uint16_t> &)inReg2);

    // Prepare to store activations from b16 NZ to b4 NZ
    MicroAPI::Gather((MicroAPI::RegTensor<uint8_t> &)inReg1, (MicroAPI::RegTensor<uint8_t> &)inReg1, regs.outIdxReg);
    MicroAPI::Gather((MicroAPI::RegTensor<uint8_t> &)inReg2, (MicroAPI::RegTensor<uint8_t> &)inReg2, regs.outIdxReg);
    MicroAPI::Duplicate<uint8_t, MicroAPI::MaskMergeMode::MERGING>(
        (MicroAPI::RegTensor<uint8_t> &)inReg1, (uint8_t)0, cmpMask1);
    MicroAPI::Duplicate<uint8_t, MicroAPI::MaskMergeMode::MERGING>(
        (MicroAPI::RegTensor<uint8_t> &)inReg2, (uint8_t)0, cmpMask2);
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::QuantizeB16NzToB4Nz(const LocalTensor<T> &inputTensor,
    const LocalTensor<uint8_t> &outputTensor, const LocalTensor<uint8_t> &scaleOutput, int32_t mSize, int32_t kSize) {
    __local_mem__ T *inUb = (__local_mem__ T *)inputTensor.GetPhyAddr();
    __local_mem__ uint8_t *outUb = (__local_mem__ uint8_t *)outputTensor.GetPhyAddr();
    __local_mem__ uint8_t *scaleUb = (__local_mem__ uint8_t *)scaleOutput.GetPhyAddr();

    uint16_t vecLen = static_cast<uint16_t>(VECTOR_REG_WIDTH / sizeof(T));
    uint16_t b16FractalSize = 16;
    uint16_t b4FractalSize = 64;
    uint16_t numProcessedNzRows = 4;
    uint16_t numProcessedNzCols = vecLen / b16FractalSize;

    uint16_t b16M = static_cast<uint16_t>(mSize);
    uint16_t b16K = static_cast<uint16_t>(kSize);
    uint16_t kLoop = static_cast<uint16_t>(kSize) / (b16FractalSize * numProcessedNzRows);
    uint16_t kTail = static_cast<uint16_t>(kSize / b16FractalSize) % numProcessedNzRows;
    uint16_t b16NzM = b16M * b16FractalSize;
    uint16_t mLoop = CeilDiv(b16NzM, vecLen);
    __VEC_SCOPE__ {
        VecRegistersNz regs;
        InitConstantsNz(regs);
        for (uint16_t kIdx = 0; kIdx < kLoop; kIdx++) {
            uint32_t sreg1 = static_cast<uint32_t>(b16NzM);
            uint32_t sreg2 = sreg1 * 2;
            for (uint16_t mIdx = 0; mIdx < mLoop; mIdx++) {
                // Read Data
                uint16_t startInOffset = mIdx * vecLen;
                uint32_t scaleOutNum = sreg1 >= 128 ? 16 : (sreg1 * 4) / 32;
                regs.mask = MicroAPI::UpdateMask<uint16_t>(sreg1);
                regs.b8Mask = MicroAPI::UpdateMask<uint8_t>(sreg2);
                uint16_t inOffset1 = startInOffset + kIdx * numProcessedNzRows * b16NzM;
                uint16_t inOffset2 = startInOffset + (kIdx * numProcessedNzRows + 1) * b16NzM;
                uint16_t inOffset3 = startInOffset + (kIdx * numProcessedNzRows + 2) * b16NzM;
                uint16_t inOffset4 = startInOffset + (kIdx * numProcessedNzRows + 3) * b16NzM;

                ProcessFourGroupsNz(inUb, regs, regs.inReg1, regs.inReg2, regs.maxAbsReg1, regs.maxAbsReg2,
                    regs.cmpMask1, regs.cmpMask2, inOffset1, inOffset2);
                ProcessFourGroupsNz(inUb, regs, regs.inReg3, regs.inReg4, regs.maxAbsReg3, regs.maxAbsReg4,
                    regs.cmpMask3, regs.cmpMask4, inOffset3, inOffset4);

                // Store activations from b16 NZ to b4 NZ
                MicroAPI::Or((MicroAPI::RegTensor<uint8_t> &)regs.inReg4, (MicroAPI::RegTensor<uint8_t> &)regs.inReg4,
                    (MicroAPI::RegTensor<uint8_t> &)regs.inReg1, regs.b8Mask);
                MicroAPI::Or((MicroAPI::RegTensor<uint8_t> &)regs.inReg4, (MicroAPI::RegTensor<uint8_t> &)regs.inReg4,
                    (MicroAPI::RegTensor<uint8_t> &)regs.inReg2, regs.b8Mask);
                MicroAPI::Or((MicroAPI::RegTensor<uint8_t> &)regs.inReg4, (MicroAPI::RegTensor<uint8_t> &)regs.inReg4,
                    (MicroAPI::RegTensor<uint8_t> &)regs.inReg3, regs.b8Mask);

                // Store scales from b16 NZ to b4 NZ
                MicroAPI::ShiftLefts(regs.maxAbsReg3, regs.maxAbsReg3, (int16_t)1, regs.mask);
                MicroAPI::ShiftRights(regs.maxAbsReg1, regs.maxAbsReg1, BF16_MANTISSA_LEN, regs.mask);
                MicroAPI::Or(
                    regs.maxAbsReg1, regs.maxAbsReg1, regs.maxAbsReg3, regs.mask); // b4 NZ scales in maxAbsReg1

                uint16_t outOffset = mIdx * 256 + kIdx * static_cast<uint16_t>(mSize) * 32;
                uint16_t scaleOffset = mIdx * 16 + kIdx * static_cast<uint16_t>(mSize) * 2;
                __local_mem__ uint8_t *scaleAddr = scaleUb + scaleOffset;

                MicroAPI::DataCopy(outUb + outOffset, (MicroAPI::RegTensor<uint8_t> &)regs.inReg4, regs.b8Mask);
                MicroAPI::DataCopyUnAlign(
                    scaleAddr, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg1, regs.u0, scaleOutNum);
                MicroAPI::DataCopyUnAlignPost(scaleAddr, regs.u0, 0);
            }
        }
        if (kTail > 0) {
            uint32_t sreg1 = static_cast<uint32_t>(b16NzM);
            uint32_t sreg2 = sreg1 * 2;
            for (uint16_t mIdx = 0; mIdx < mLoop; mIdx++) {
                // Read Data
                uint16_t startInOffset = mIdx * vecLen;
                uint32_t scaleOutNum = sreg1 >= 128 ? 16 : (sreg1 * 4) / 32;
                regs.mask = MicroAPI::UpdateMask<uint16_t>(sreg1);
                regs.b8Mask = MicroAPI::UpdateMask<uint8_t>(sreg2);
                uint16_t inOffset1 = startInOffset + kLoop * numProcessedNzRows * b16NzM;
                uint16_t inOffset2 = startInOffset + (kLoop * numProcessedNzRows + 1) * b16NzM;

                ProcessFourGroupsNz(inUb, regs, regs.inReg1, regs.inReg2, regs.maxAbsReg1, regs.maxAbsReg2,
                    regs.cmpMask1, regs.cmpMask2, inOffset1, inOffset2);

                // Store activations from b16 NZ to b4 NZ with padding values
                MicroAPI::Or((MicroAPI::RegTensor<uint8_t> &)regs.inReg1, (MicroAPI::RegTensor<uint8_t> &)regs.inReg1,
                    (MicroAPI::RegTensor<uint8_t> &)regs.inReg2, regs.b8Mask);

                // Store scales from b16 NZ to b4 NZ with padding values
                MicroAPI::ShiftRights(regs.maxAbsReg1, regs.maxAbsReg1, BF16_MANTISSA_LEN, regs.mask);

                uint16_t outOffset = mIdx * 256 + kLoop * static_cast<uint16_t>(mSize) * 32;
                uint16_t scaleOffset = mIdx * 16 + kLoop * static_cast<uint16_t>(mSize) * 2;
                __local_mem__ uint8_t *scaleAddr = scaleUb + scaleOffset;

                MicroAPI::DataCopy(outUb + outOffset, (MicroAPI::RegTensor<uint8_t> &)regs.inReg1, regs.b8Mask);
                MicroAPI::DataCopyUnAlign(
                    scaleAddr, (MicroAPI::RegTensor<uint8_t> &)regs.maxAbsReg1, regs.u0, scaleOutNum);
                MicroAPI::DataCopyUnAlignPost(scaleAddr, regs.u0, 0);
            }
        }
    }
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::CopyIn(uint32_t blockCount, uint32_t offset) {
    LocalTensor<T> inTensor = inQue_.AllocTensor<T>();
    DataCopy(inTensor, inputGm_[offset], blockCount * groupSize_);
    inQue_.EnQue(inTensor);
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::Compute(uint32_t blockCount) {
    LocalTensor<T> inTensor = inQue_.DeQue<T>();
    LocalTensor<uint8_t> outTensor = outQue_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> scaleTensor = scaleQue_.AllocTensor<uint8_t>();

    __local_mem__ T *inUb = (__local_mem__ T *)inTensor.GetPhyAddr();
    __local_mem__ uint8_t *outUb = (__local_mem__ uint8_t *)outTensor.GetPhyAddr();
    __local_mem__ uint8_t *scaleUb = (__local_mem__ uint8_t *)scaleTensor.GetPhyAddr();

    uint16_t vecLen = static_cast<uint16_t>(VECTOR_REG_WIDTH / sizeof(T));
    uint16_t size = static_cast<uint16_t>(blockCount * groupSize_);
    uint16_t loopCount = CeilDiv(size, vecLen);
    uint16_t outSize = vecLen / static_cast<uint16_t>(DIGIT_TWO);
    uint16_t scaleNum = vecLen / static_cast<uint16_t>(groupSize_);

    VFCompute(inUb, outUb, scaleUb, vecLen, size, loopCount, outSize, scaleNum);

    inQue_.FreeTensor(inTensor);
    outQue_.EnQue(outTensor);
    scaleQue_.EnQue(scaleTensor);
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::CopyOut(
    uint32_t blockCount, uint32_t outOffset, uint32_t scaleOffset) {
    LocalTensor<uint8_t> outTensor = outQue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> scaleTensor = scaleQue_.DeQue<uint8_t>();
    DataCopyParams copyOutParams = {1, static_cast<uint16_t>(blockCount * groupSize_ / DIGIT_TWO), 0, 0};
    DataCopyParams copyScaleParams = {1, static_cast<uint16_t>(blockCount), 0, 0};
    DataCopyPad(outGm_[outOffset], outTensor, copyOutParams);
    DataCopyPad(scaleGm_[scaleOffset], scaleTensor, copyScaleParams);

    outQue_.FreeTensor(outTensor);
    scaleQue_.FreeTensor(scaleTensor);
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::VFCompute(__local_mem__ T *inUb, __local_mem__ uint8_t *outUb,
    __local_mem__ uint8_t *scaleUb, uint16_t vecLen, uint16_t size, uint16_t loopCount, uint16_t outSize,
    uint16_t scaleNum) {
    __VEC_SCOPE__ {
        uint32_t sreg1 = static_cast<uint32_t>(size);
        uint32_t sreg2 = static_cast<uint32_t>(scaleNum);
        VecRegisters regs;
        InitConstants(regs, sreg2);
        for (uint16_t i = 0; i < loopCount; i++) {
            regs.mask = MicroAPI::UpdateMask<uint16_t>(sreg1);
            MicroAPI::DataCopy(regs.inReg, inUb + i * vecLen);
            if constexpr (ROUNDING_MODE == EVEN_MODE) {
                MicroAPI::Adds(
                    regs.maxAbsReg, (MicroAPI::RegTensor<uint16_t> &)(regs.inReg), BF16_EVEN_M_ROUND, regs.mask);
                MicroAPI::And(regs.maxAbsReg, regs.maxAbsReg, regs.infReg, regs.mask);
            } else {
                MicroAPI::And(regs.maxAbsReg, (MicroAPI::RegTensor<uint16_t> &)(regs.inReg), regs.infReg, regs.mask);
            }
            MicroAPI::ReduceMaxWithDataBlock(regs.maxAbsReg, regs.maxAbsReg, regs.mask);
            MicroAPI::Gather(regs.evenMaxReg, regs.maxAbsReg, (MicroAPI::RegTensor<uint16_t> &)regs.evenIdxReg);
            MicroAPI::Gather(regs.oddMaxReg, regs.maxAbsReg, (MicroAPI::RegTensor<uint16_t> &)regs.oddIdxReg);
            MicroAPI::Max(regs.maxAbsReg, regs.evenMaxReg, regs.oddMaxReg, regs.mask);

            MicroAPI::Max(regs.maxAbsReg, regs.maxAbsReg, regs.minReg, regs.mask);
            MicroAPI::Min(regs.maxAbsReg, regs.maxAbsReg, regs.maxReg, regs.mask);

            MicroAPI::Sub(regs.maxAbsReg, regs.maxAbsReg, regs.minReg, regs.mask);

            MicroAPI::ShiftRights(regs.outScaleReg, regs.maxAbsReg, BF16_MANTISSA_LEN, regs.mask);
            MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(
                (MicroAPI::RegTensor<uint8_t> &)regs.outScaleReg, regs.outScaleReg);

            MicroAPI::Sub(regs.maxAbsReg, regs.maxReg, regs.maxAbsReg, regs.mask);
            MicroAPI::Gather(regs.realScaleReg, regs.maxAbsReg, (MicroAPI::RegTensor<uint16_t> &)regs.idxReg);
            MicroAPI::Mul(regs.inReg, regs.inReg, (MicroAPI::RegTensor<T> &)regs.realScaleReg, regs.mask);
            MicroAPI::Cast<fp4x2_e2m1_t, T, castTraitBF16ToFP4>(
                (MicroAPI::RegTensor<fp4x2_e2m1_t> &)regs.outReg, regs.inReg, regs.mask);

            __local_mem__ uint8_t *scaleAddr = scaleUb + i * scaleNum;
            MicroAPI::DataCopyUnAlign(
                scaleAddr, (MicroAPI::RegTensor<uint8_t> &)regs.outScaleReg, regs.u0, (uint32_t)scaleNum);
            MicroAPI::DataCopyUnAlignPost(scaleAddr, regs.u0, 0);
            MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
                outUb + i * outSize, regs.outReg, regs.outMask);
        }
    }
}

template <typename T, int32_t ROUNDING_MODE>
inline __aicore__ void QuantizeFP4<T, ROUNDING_MODE>::InitConstants(VecRegisters &regs, uint32_t sreg2) {
    MicroAPI::MaskReg tmpMask = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    regs.outMask = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    regs.scaleMask = MicroAPI::UpdateMask<uint16_t>(sreg2);

    MicroAPI::Duplicate(regs.infReg, MAX_EXP_BF16);
    MicroAPI::Duplicate(regs.minReg, MIN_CLIP_VAL);
    MicroAPI::Duplicate(regs.maxReg, MAX_CLIP_VAL);

    MicroAPI::Arange(regs.idxReg, (int16_t)0);                            // 0 1 2 3
    MicroAPI::ShiftRights(regs.idxReg, regs.idxReg, (int16_t)5, tmpMask); // (x // 32)

    MicroAPI::Arange(regs.evenIdxReg, (int16_t)0);
    MicroAPI::Muls(regs.evenIdxReg, regs.evenIdxReg, (int16_t)2, regs.scaleMask);
    MicroAPI::Adds(regs.oddIdxReg, regs.evenIdxReg, (int16_t)1, regs.scaleMask);
}

#endif // VF_QUANTIZE_H_
