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
 * \file mx4_tiling_builder.cpp
 * \brief
 */

#include "mx4_up_tiling_builder.h"
#include "dp_matmul_tiling_builder.h"
#include "op_common/log/log.h"

using namespace AscendC;

#define RETURN_ON_ERROR(X, ...)               \
    do {                                      \
        if (X) {                              \
            OP_LOGE("SvdQuant", __VA_ARGS__); \
            return ge::GRAPH_FAILED;          \
        }                                     \
    } while (0)
#define RETURN_IF_FAILED(X)      \
    if (X == ge::GRAPH_FAILED) { \
        return ge::GRAPH_FAILED; \
    }
using std::map;
using std::string;

constexpr uint8_t A_IDX = 0;
constexpr uint8_t B_IDX = 1;
constexpr uint8_t UP_A_IDX = 4;
constexpr uint8_t UP_B_IDX = 5;
constexpr uint8_t C_IDX = 6;
// internal offsets
constexpr uint64_t A_DIM_FACTOR_OFFSET = 3;
constexpr uint64_t B_DIM_FACTOR_OFFSET = 2;

constexpr uint64_t MATMUL_DIM_FACTOR_OFFSET = 4;
// external offsets
constexpr uint64_t FIRST_MATMUL_BLOCK_DIM_FACTOR_OFFSET = 1;
constexpr uint64_t SECOND_MATMUL_BLOCK_DIM_FACTOR_OFFSET = 0;

constexpr uint64_t GetMatmulDimFactorOffsets(uint64_t externalOffset, uint64_t internalOffset) {
    return externalOffset * MATMUL_DIM_FACTOR_OFFSET + internalOffset;
}
namespace optiling {

ge::graphStatus MX4UpTilingStruct::SetMode(const uint32_t mode_, const uint32_t fusedUpRank_, const uint32_t upBatch_) {
    tilingWasInit = false;
    mode = mode_;
    fusedUpRank = fusedUpRank_;
    upBatch = upBatch_;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus MX4UpTilingStruct::SetAMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx) {
    tilingWasInit = false;
    auto it = shapeContexts.find(A_IDX);
    if (it == shapeContexts.end()) {
        shapeContexts[A_IDX] = Mx4UpShapeContext();
    }
    Mx4UpShapeContext &tmp = shapeContexts[A_IDX];
    tmp.dtype = shapeCtx.dtype;
    tmp.shape = shapeCtx.shape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::SetBMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx) {
    tilingWasInit = false;
    auto it = shapeContexts.find(B_IDX);
    if (it == shapeContexts.end()) {
        shapeContexts[B_IDX] = Mx4UpShapeContext();
    }
    Mx4UpShapeContext &tmp = shapeContexts[B_IDX];
    tmp.dtype = shapeCtx.dtype;
    tmp.shape = shapeCtx.shape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::SetUpAMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx) {
    tilingWasInit = false;
    if (mode == 0) {
        auto it = shapeContexts.find(UP_A_IDX);
        if (it == shapeContexts.end()) {
            shapeContexts[UP_A_IDX] = Mx4UpShapeContext();
        }
        Mx4UpShapeContext &tmp = shapeContexts[UP_A_IDX];
        tmp.dtype = shapeCtx.dtype;
        tmp.shape = shapeCtx.shape;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::SetUpBMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx) {
    tilingWasInit = false;
    if (mode == 0) {
        auto it = shapeContexts.find(UP_B_IDX);
        if (it == shapeContexts.end()) {
            shapeContexts[UP_B_IDX] = Mx4UpShapeContext();
        }
        Mx4UpShapeContext &tmp = shapeContexts[UP_B_IDX];
        tmp.dtype = shapeCtx.dtype;
        tmp.shape = shapeCtx.shape;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::SetCMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx) {
    tilingWasInit = false;
    auto it = shapeContexts.find(C_IDX);
    if (it == shapeContexts.end()) {
        shapeContexts[C_IDX] = Mx4UpShapeContext();
    }
    Mx4UpShapeContext &tmp = shapeContexts[C_IDX];
    tmp.dtype = shapeCtx.dtype;
    tmp.shape = shapeCtx.shape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::InitAInput() {
    auto it = shapeContexts.find(A_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for AInput was not init, because MX4UpTilingStruct::SetAMx4UpShapeContext was not called before!!!");
    Mx4UpShapeContext &aCtx = shapeContexts[A_IDX];
    size_t aRank = aCtx.shape.size();
    if (mode == 0) {
        constexpr uint64_t DIM_FACTOR_POSITION =
            GetMatmulDimFactorOffsets(FIRST_MATMUL_BLOCK_DIM_FACTOR_OFFSET, A_DIM_FACTOR_OFFSET);
        constexpr uint64_t DIM_FACTOR_MASK = 1 << DIM_FACTOR_POSITION;
        uint64_t transposeFactor = (fusedUpRank & DIM_FACTOR_MASK) >> DIM_FACTOR_POSITION;
        int mPos = 0;
        int kPos = 0;
        // MK order
        if (transposeFactor == 0) {
            mPos = -2;
            kPos = -1;
        } else // KM order
        {
            RETURN_ON_ERROR(true, "Cases when matrice A has shapes (..., K, M) were not supported now!!!");
            mPos = -1;
            kPos = -2;
        }
        mSize = aCtx.shape[aRank + mPos];
        kSizeStage1 = aCtx.shape[aRank + kPos];
        isDecodeMode = mSize <= MAX_M_FOR_DECODE;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::InitBInput() {
    auto it = shapeContexts.find(B_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for BInput was not init, because MX4UpTilingStruct::SetBMx4UpShapeContext was not called before!!!");
    Mx4UpShapeContext &bCtx = shapeContexts[B_IDX];
    size_t bRank = bCtx.shape.size();
    nSize = bCtx.shape[bRank - 2];
    if (mode == 0) {
        constexpr uint64_t DIM_FACTOR_POSITION =
            GetMatmulDimFactorOffsets(FIRST_MATMUL_BLOCK_DIM_FACTOR_OFFSET, B_DIM_FACTOR_OFFSET);
        constexpr uint64_t DIM_FACTOR_MASK = 1 << DIM_FACTOR_POSITION;
        uint64_t transposeFactor = (fusedUpRank & DIM_FACTOR_MASK) >> DIM_FACTOR_POSITION;
        int nPos = 0;
        int kPos = 0;
        // NK order
        if (transposeFactor == 0) {
            nPos = -2;
            kPos = -1;
            bIsNK = true;
        } else // KN order
        {
            RETURN_ON_ERROR(true, "Cases when matrice B has shapes (..., K, N) were not supported now!!!");
            nPos = -1;
            kPos = -2;
            bIsNK = false;
        }

        nSize = bCtx.shape[bRank + nPos];
        uint32_t kBSize = bCtx.shape[bRank + kPos];
        RETURN_ON_ERROR(kBSize != kSizeStage1,
            "Matrice A and Matrice B have different kSizes!!! kSizeA is %i, kSizeB is %i", kSizeStage1, kBSize);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::InitUpAInput() {
    if (mode != 0) {
        return ge::GRAPH_SUCCESS;
    }

    auto it = shapeContexts.find(UP_A_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for UpAInput was not init, because MX4UpTilingStruct::SetAMx4UpShapeContext was not "
        "called before!!!");
    Mx4UpShapeContext &aCtx = shapeContexts[UP_A_IDX];
    size_t aRank = aCtx.shape.size();
    if (mode == 0) {
        constexpr uint64_t DIM_FACTOR_POSITION =
            GetMatmulDimFactorOffsets(SECOND_MATMUL_BLOCK_DIM_FACTOR_OFFSET, A_DIM_FACTOR_OFFSET);
        constexpr uint64_t DIM_FACTOR_MASK = 1 << DIM_FACTOR_POSITION;
        uint64_t transposeFactor = (fusedUpRank & DIM_FACTOR_MASK) >> DIM_FACTOR_POSITION;
        int mPos = 0;
        int kPos = 0;
        int batchUpPos = 0;
        if (transposeFactor == 0) {
            mPos = -2;
            kPos = -1;
            if (isDecodeMode) {
                batchUpPos = -3;
            }
        } else // KN order
        {
            RETURN_ON_ERROR(true, "Cases when matrice A has shapes (..., K, M) were not supported now!!!");
            mPos = -1;
            kPos = -2;
        }
        uint32_t mASize = aCtx.shape[aRank + mPos];
        kSizeStage2 = aCtx.shape[aRank + kPos];
        RETURN_ON_ERROR(mASize != mSize,
            "First matrice A and second matrice A have different mSizes!!!"
            " mSize for First matrice is %i, and mSize for second matrice is %i",
            mSize, mASize);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::InitUpBInput() {
    if (mode != 0) {
        return ge::GRAPH_SUCCESS;
    }
    auto it = shapeContexts.find(UP_B_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for UpBInput was not init, because MX4UpTilingStruct::SetBMx4UpShapeContext was not "
        "called before!!!");
    Mx4UpShapeContext &bCtx = shapeContexts[UP_B_IDX];
    size_t bRank = bCtx.shape.size();

    if (mode == 0) {
        constexpr uint64_t DIM_FACTOR_POSITION =
            GetMatmulDimFactorOffsets(SECOND_MATMUL_BLOCK_DIM_FACTOR_OFFSET, B_DIM_FACTOR_OFFSET);
        constexpr uint64_t DIM_FACTOR_MASK = 1 << DIM_FACTOR_POSITION;
        uint64_t transposeFactor = (fusedUpRank & DIM_FACTOR_MASK) >> DIM_FACTOR_POSITION;
        int nPos = 0;
        int kPos = 0;
        // NK order
        if (transposeFactor == 0) {
            nPos = -2;
            kPos = -1;
            upBIsNK = true;
        } else // KN order
        {
            nPos = -1;
            kPos = -2;
            upBIsNK = false;
        }

        uint32_t nBSize = bCtx.shape[bRank + nPos];
        uint32_t kBSize = bCtx.shape[bRank + kPos];
        RETURN_ON_ERROR(nBSize != nSize,
            "First matrice B and second matrice B have different nSizes!!!"
            " nSize for first matrice is %i, and nSize for second matrice is %i",
            nSize, nBSize);
        RETURN_ON_ERROR(kBSize != kSizeStage2,
            "Second matrice A and second Matrice B nave different kSizes!!! kSize for A is %i, kSize for B is %i",
            kSizeStage2, kBSize);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::InitCOutput() {
    auto it = shapeContexts.find(C_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for COutput was not init, because MX4UpTilingStruct::SetCMx4UpShapeContext was not "
        "called before!!!");
    Mx4UpShapeContext &cCtx = shapeContexts[C_IDX];
    size_t cRank = cCtx.shape.size();
    uint32_t mCSize = cCtx.shape[cRank - 2];
    uint32_t nCSize = cCtx.shape[cRank - 1];
    RETURN_ON_ERROR((mCSize != mSize) || (nCSize != nSize),
        "Matrice C with shape {..., %i, %i} is not equal with expected shape {..., %i, %i}!!!", mCSize, nCSize, mSize,
        nSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::InitTiling() {
    uint64_t l1Size, l0ASize, l0BSize, l0CSize, l2Size, ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    RETURN_ON_ERROR(
        isDecodeMode && (upBatch > 36), "Incorrect Value UpBatch %i for Decode mode", static_cast<int>(upBatch));
    isSmallQuantK = kSizeStage1 <= 1024;
    tilingRef->set_mSize(mSize);
    tilingRef->set_nSize(nSize);
    if (mode == 0) {
        tilingRef->set_kSizeStage1(kSizeStage1);
        tilingRef->set_kSizeStage2(kSizeStage2);
    } else {
        tilingRef->set_kSize(kSize);
    }
    tilingRef->set_l1Size(l1Size);
    tilingRef->set_l0ASize(l0ASize);
    tilingRef->set_l0BSize(l0BSize);
    tilingRef->set_l0CSize(l0CSize);
    tilingRef->set_ubSize(ubSize);
    tilingRef->set_upBatch(upBatch);
    tilingRef->set_mode(mode);
    tilingRef->set_fusedUpRank(fusedUpRank);
    tilingWasInit = true;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::GetTilingKey(uint64_t &tilingKey) {
    RETURN_ON_ERROR(!tilingWasInit,
        "Cannot generate tilingKey, because tiling was not generate!!! Call MX4UpTilingStruct::DoTiling() method");
    tilingKey = static_cast<int>(isSmallQuantK) + static_cast<int>(!upBIsNK) * 2 + static_cast<int>(!scaleBIsNK) * 4 +
                static_cast<int>(!bIsNK) * 8 + static_cast<int>(isDecodeMode) * 16;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MX4UpTilingStruct::DoTiling(const uint64_t coresNum) {
    RETURN_ON_ERROR(mode == 256, "Mx4Up Mode does not init!!!");
    RETURN_IF_FAILED(InitAInput());
    RETURN_IF_FAILED(InitBInput());
    RETURN_IF_FAILED(InitUpAInput());
    RETURN_IF_FAILED(InitUpBInput());
    RETURN_IF_FAILED(InitCOutput());
    RETURN_IF_FAILED(InitTiling());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
