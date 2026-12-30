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
 * \file dp_matmul_tiling.cpp
 * \brief
 */

#include <algorithm>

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
constexpr uint8_t C_IDX = 2;
constexpr uint8_t AQ_IDX = 3;
namespace optiling {

ge::graphStatus DPMTilingStruct::SetAttributes(const uint64_t roundMode_, const uint64_t orderCfg) {
    srcOrderCfg = orderCfg;
    roundMode = roundMode_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::SetADPQShapeContext(const DPQShapeContext &shapeCtx) {
    auto it = shapeContexts.find(A_IDX);
    if (it == shapeContexts.end()) {
        shapeContexts[A_IDX] = DPQShapeContext();
    }
    DPQShapeContext &tmp = shapeContexts[A_IDX];
    tmp.dtype = shapeCtx.dtype;
    tmp.shape = shapeCtx.shape;
    tmp.dformat = shapeCtx.dformat;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::SetBDPQShapeContext(const DPQShapeContext &shapeCtx) {
    auto it = shapeContexts.find(B_IDX);
    if (it == shapeContexts.end()) {
        shapeContexts[B_IDX] = DPQShapeContext();
    }
    DPQShapeContext &tmp = shapeContexts[B_IDX];
    tmp.dtype = shapeCtx.dtype;
    tmp.shape = shapeCtx.shape;
    tmp.dformat = shapeCtx.dformat;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::SetCDPQShapeContext(const DPQShapeContext &shapeCtx) {
    auto it = shapeContexts.find(C_IDX);
    if (it == shapeContexts.end()) {
        shapeContexts[C_IDX] = DPQShapeContext();
    }
    DPQShapeContext &tmp = shapeContexts[C_IDX];
    tmp.dtype = shapeCtx.dtype;
    tmp.shape = shapeCtx.shape;
    tmp.dformat = shapeCtx.dformat;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::SetAQDPQShapeContext(const DPQShapeContext &shapeCtx) {
    auto it = shapeContexts.find(AQ_IDX);
    if (it == shapeContexts.end()) {
        shapeContexts[AQ_IDX] = DPQShapeContext();
    }
    DPQShapeContext &tmp = shapeContexts[AQ_IDX];
    tmp.dtype = shapeCtx.dtype;
    tmp.shape = shapeCtx.shape;
    tmp.dformat = shapeCtx.dformat;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::InitAInput() {
    auto it = shapeContexts.find(A_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for AInput was not init, because DPMTilingStruct::SetADPQShapeContext was not called before!!!");
    DPQShapeContext &aCtx = shapeContexts[A_IDX];
    size_t aRank = aCtx.shape.size();

    mSize = aCtx.shape[aRank - 2];
    kSize = aCtx.shape[aRank - 1];
    isDecode = mSize <= MAX_M_FOR_DECODE;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::InitBInput() {
    auto it = shapeContexts.find(B_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for BInput was not init, because DPMTilingStruct::SetBDPQShapeContext was not called before!!!");
    DPQShapeContext &bCtx = shapeContexts[B_IDX];
    size_t bRank = bCtx.shape.size();
    uint32_t kBSize = 0;

    if (((srcOrderCfg & IN_ORDER_MASK_B) >> IN_ORDER_MASK_B_OFFSET) == 1) // NK order
    {
        kBSize = bCtx.shape[bRank - 1];
        nSize = bCtx.shape[bRank - 2];
    } else // KN order
    {
        kBSize = bCtx.shape[bRank - 2];
        nSize = bCtx.shape[bRank - 1];
    }
    RETURN_ON_ERROR(kBSize != kSize,
        "Matrice A with shape {..., %i, %i} and Matrice B with shape {..., %i, %i} are incompatible!!!", mSize, kSize,
        kBSize, nSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::InitCOutput() {
    auto it = shapeContexts.find(C_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for COutput was not init, because DPMTilingStruct::SetCDPQShapeContext was not called before!!!");
    DPQShapeContext &cCtx = shapeContexts[C_IDX];
    size_t cRank = cCtx.shape.size();
    uint32_t mCSize = 0;
    uint32_t nCSize = 0;
    if (((srcOrderCfg & IN_ORDER_MASK_C) >> IN_ORDER_MASK_C_OFFSET) == 0) // MN order
    {
        mCSize = cCtx.shape[cRank - 2];
        nCSize = cCtx.shape[cRank - 1];
    } else // NM order
    {
        mCSize = cCtx.shape[cRank - 1];
        nCSize = cCtx.shape[cRank - 2];
    }
    RETURN_ON_ERROR((mCSize != mSize) || (nCSize != nSize),
        "Matrice A with shape {..., %i, %i}, Matrice B with shape {..., %i, %i} and Matrice C with "
        "shape {..., %i, %i} are incompatible!!!",
        mSize, kSize, kSize, nSize, mCSize, nCSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::InitAQOutput() {
    auto it = shapeContexts.find(AQ_IDX);
    RETURN_ON_ERROR(it == shapeContexts.end(),
        "ShapeCtx for AQauntOutput was not init, because DPMTilingStruct::SetCDPQShapeContext was not "
        "called before!!!");
    DPQShapeContext &aqCtx = shapeContexts[AQ_IDX];
    size_t aqRank = aqCtx.shape.size();
    uint32_t mAQSize = 0;
    uint32_t kAQSize = 0;
    mAQSize = aqCtx.shape[aqRank - 2];
    kAQSize = aqCtx.shape[aqRank - 1];
    const uint32_t expectedKAQSize = kSize / 2;

    RETURN_ON_ERROR((mSize != mAQSize) || (expectedKAQSize != kAQSize),
        "Matrice AQuanted with shape {..., %i, %i} is not equal with expected matrice shape {..., %i, %i}!!!", mAQSize,
        kAQSize, mSize, expectedKAQSize);
    kQSize = kAQSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::GetTilingKey(uint64_t &tilingKey) {
    tilingKey = 0;
    const uint64_t aKey = (shapeContexts[A_IDX].dformat == TensorFormat::NZ) ? 1 : 0;
    tilingKey |= aKey << OUT_CFG_A_MASK_OFFSET;

    uint64_t bKey = 0;
    {
        uint64_t bIsNZ = (shapeContexts[B_IDX].dformat == TensorFormat::NZ) ? 1 : 0;
        uint64_t bIsNK = (srcOrderCfg & IN_ORDER_MASK_B) >> IN_ORDER_MASK_B_OFFSET;
        bKey = (bIsNK << 1) | bIsNZ;
    }
    tilingKey |= bKey << OUT_CFG_B_MASK_OFFSET;

    uint64_t cKey = 0;
    {
        uint64_t cIsNZ = (shapeContexts[C_IDX].dformat == TensorFormat::NZ) ? 1 : 0;
        uint64_t cIsNM = (srcOrderCfg & IN_ORDER_MASK_C) >> IN_ORDER_MASK_C_OFFSET;
        cKey = (cIsNM << 1) | cIsNZ;
    }
    tilingKey |= cKey << OUT_CFG_C_MASK_OFFSET;

    tilingKey |= roundMode << OUT_CFG_ROUND_MODE_MASK_OFFSET;

    uint64_t isDecode = (mSize <= MAX_M_FOR_DECODE) ? 1 : 0;
    tilingKey |= isDecode << OUT_CFG_KERNEL_MODE_MASK_OFFSET;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::GetWorkspaceSize(uint64_t &workspaceSize) {
    RETURN_ON_ERROR(!workspaceIsInit, "InitWorkSpace was not called!!!");
    workspaceSize = workspaceSizeNeeded;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::InitWorkSpace(const uint64_t coresNum) {
    if (isDecode) {
        workspaceSizeNeeded = coresNum * mSize * nSize * sizeof(float);
    }
    workspaceIsInit = true;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::InitTiling() {
    uint32_t aTmpSize = 0;
    uint64_t l1Size, l0ASize, l0BSize, l0CSize, ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tilingRef->set_mSize(mSize);
    tilingRef->set_nSize(nSize);
    tilingRef->set_kSize(kSize);
    tilingRef->set_kQSize(kQSize);
    tilingRef->set_l1Size(l1Size);
    tilingRef->set_l0ASize(l0ASize);
    tilingRef->set_l0BSize(l0BSize);
    tilingRef->set_l0CSize(l0CSize);
    tilingRef->set_ubSize(ubSize);

    if (mSize <= MAX_M_FOR_DECODE) {
        tilingRef->set_kCoresNum(kCoresNum);
        tilingRef->set_nCoresNum(nCoresNum);
        tilingRef->set_kCoresNumTail(kCoresTailNum);
        tilingRef->set_nCoresNumTail(nCoresTailNum);
        tilingRef->set_kNumBlocksByNonTailCore(kBlocksByCore);
        tilingRef->set_nNumBlocksByNonTailCore(nBlocksByCore);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::InitSplitsByNKCoresForDecode(const uint64_t coresNum) {
    if (mSize > MAX_M_FOR_DECODE) {
        return ge::GRAPH_SUCCESS;
    }
    constexpr uint16_t K0_FACTOR = 64;
    constexpr uint16_t N0_FACTOR = 16;
    const uint32_t kAlignedBlocks = (kSize + K0_FACTOR - 1) / K0_FACTOR;
    const uint32_t nAlignedBlocks = (nSize + N0_FACTOR - 1) / N0_FACTOR;
    ;
    const uint16_t numAiCores = coresNum;

    const uint16_t maxNCoreNum = std::min<uint32_t>(numAiCores, nAlignedBlocks);
    uint32_t minCoreBlocks = kAlignedBlocks * nAlignedBlocks;
    uint32_t kCoreBlocksNum = kAlignedBlocks;
    uint32_t nCoreBlocksNum = nAlignedBlocks;
    uint32_t nCoreNum = 1;
    uint32_t kCoreNum = 1;
    for (uint16_t nCoreNumIdx = 1; nCoreNumIdx <= maxNCoreNum; ++nCoreNumIdx) {
        uint16_t kCoreNumIdx = numAiCores / nCoreNumIdx;
        kCoreNumIdx = std::min<uint32_t>(kCoreNumIdx, kAlignedBlocks);
        const uint32_t nCoreBlocksCur = nAlignedBlocks / nCoreNumIdx;
        const uint32_t kCoreBlocksCur = kAlignedBlocks / kCoreNumIdx;
        const uint32_t nCoreBlocksCurMax =
            ((nAlignedBlocks % nCoreNumIdx) == 0) ? nCoreBlocksCur : (nCoreBlocksCur + 1);
        const uint32_t kCoreBlocksCurMax =
            ((kAlignedBlocks % kCoreNumIdx) == 0) ? kCoreBlocksCur : (kCoreBlocksCur + 1);
        const uint16_t coreBlocksMax = nCoreBlocksCurMax * kCoreBlocksCurMax;
        if (minCoreBlocks > coreBlocksMax) {
            minCoreBlocks = coreBlocksMax;
            kCoreBlocksNum = kCoreBlocksCur;
            nCoreBlocksNum = nCoreBlocksCur;
            nCoreNum = nCoreNumIdx;
            kCoreNum = kCoreNumIdx;
        } else if ((minCoreBlocks == coreBlocksMax) && (nCoreBlocksCur < nCoreBlocksNum)) {
            kCoreBlocksNum = kCoreBlocksCur;
            nCoreBlocksNum = nCoreBlocksCur;
            nCoreNum = nCoreNumIdx;
            kCoreNum = kCoreNumIdx;
        }
    }
    const uint16_t nCoresWithTailBlock = nAlignedBlocks % nCoreNum;
    const uint16_t kCoresWithTailBlock = kAlignedBlocks % kCoreNum;
    kCoresNum = kCoreNum;
    nCoresNum = nCoreNum;
    kCoresTailNum = kCoresWithTailBlock;
    nCoresTailNum = nCoresWithTailBlock;
    kBlocksByCore = kCoreBlocksNum;
    nBlocksByCore = nCoreBlocksNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DPMTilingStruct::DoTiling(const uint64_t coresNum) {
    RETURN_IF_FAILED(InitAInput());
    RETURN_IF_FAILED(InitBInput());
    RETURN_IF_FAILED(InitCOutput());
    RETURN_IF_FAILED(InitAQOutput());
    RETURN_IF_FAILED(InitWorkSpace(coresNum));
    RETURN_IF_FAILED(InitSplitsByNKCoresForDecode(coresNum));
    RETURN_IF_FAILED(InitTiling());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
