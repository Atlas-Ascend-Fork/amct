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
 * \file dp_matmul_tiling_builder.h
 * \brief
 */

#ifndef D_P_MATMUL_TILING_BUILDER_H_
#define D_P_MATMUL_TILING_BUILDER_H_

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"

namespace optiling {
// ----------- TilingData ---------------

constexpr uint32_t MAX_M_FOR_DECODE = 16;

BEGIN_TILING_DATA_DEF(DPMatmulTilingData)
TILING_DATA_FIELD_DEF(uint32_t, mSize)
TILING_DATA_FIELD_DEF(uint32_t, kSize)
TILING_DATA_FIELD_DEF(uint32_t, nSize)
TILING_DATA_FIELD_DEF(uint32_t, kQSize)
TILING_DATA_FIELD_DEF(uint32_t, roundMode)
TILING_DATA_FIELD_DEF(uint32_t, l1Size)
TILING_DATA_FIELD_DEF(uint32_t, l0ASize)
TILING_DATA_FIELD_DEF(uint32_t, l0BSize)
TILING_DATA_FIELD_DEF(uint32_t, l0CSize)
TILING_DATA_FIELD_DEF(uint32_t, ubSize)
TILING_DATA_FIELD_DEF(uint32_t, kCoresNum)
TILING_DATA_FIELD_DEF(uint32_t, nCoresNum)
TILING_DATA_FIELD_DEF(uint32_t, kCoresNumTail)
TILING_DATA_FIELD_DEF(uint32_t, nCoresNumTail)
TILING_DATA_FIELD_DEF(uint32_t, kNumBlocksByNonTailCore)
TILING_DATA_FIELD_DEF(uint32_t, nNumBlocksByNonTailCore)
END_TILING_DATA_DEF

struct DPMTilingCompileInfo {};

enum class TensorFormat : uint8_t { ND, NZ };
struct DPQShapeContext {
    std::vector<int> shape;
    ge::DataType dtype;
    TensorFormat dformat = TensorFormat::ND;
};
struct DPMTilingStruct {
public:
    explicit DPMTilingStruct(gert::TilingContext *context_, DPMatmulTilingData *tilingRef_)
        : context(context_), tilingRef(tilingRef_) {};
    ge::graphStatus DoTiling(const uint64_t coresNum);
    ge::graphStatus SetAttributes(const uint64_t roundMode, const uint64_t orderCfg);
    ge::graphStatus SetADPQShapeContext(const DPQShapeContext &shapeCtx);
    ge::graphStatus SetBDPQShapeContext(const DPQShapeContext &shapeCtx);
    ge::graphStatus SetCDPQShapeContext(const DPQShapeContext &shapeCtx);
    ge::graphStatus SetAQDPQShapeContext(const DPQShapeContext &shapeCtx);
    ge::graphStatus GetWorkspaceSize(uint64_t &workspaceSize);
    ge::graphStatus GetTilingKey(uint64_t &tilingKey);

private:
    gert::TilingContext *context = nullptr;
    DPMatmulTilingData *tilingRef = nullptr;

    std::map<uint8_t, DPQShapeContext> shapeContexts;
    uint32_t mSize = 0;
    uint32_t nSize = 0;
    uint32_t kSize = 0;
    uint32_t kQSize = 0; // quanted K Size
    uint64_t srcOrderCfg = 0;
    uint64_t roundMode = 0;
    uint64_t workspaceSizeNeeded = 0;
    bool isDecode = false;
    bool workspaceIsInit = false;
    uint32_t kCoresNum = 0;
    uint32_t nCoresNum = 0;
    uint32_t kCoresTailNum = 0;
    uint32_t nCoresTailNum = 0;
    uint32_t nBlocksByCore = 0;
    uint32_t kBlocksByCore = 0;

private:
    static constexpr uint32_t OUT_CFG_A_MASK = 0b11;
    static constexpr uint32_t OUT_CFG_A_MASK_OFFSET = 0;
    static constexpr uint32_t OUT_CFG_B_MASK = 0b1100;
    static constexpr uint32_t OUT_CFG_B_MASK_OFFSET = 2;
    static constexpr uint32_t OUT_CFG_C_MASK = 0b110000;
    static constexpr uint32_t OUT_CFG_C_MASK_OFFSET = 4;
    static constexpr uint32_t OUT_CFG_AQ_MASK = 0b11000000;
    static constexpr uint32_t OUT_CFG_AQ_MASK_OFFSET = 6;
    static constexpr uint32_t OUT_CFG_AS_MASK = 0b1100000000;
    static constexpr uint32_t OUT_CFG_AS_MASK_OFFSET = 8;
    static constexpr uint32_t OUT_CFG_ROUND_MODE_MASK = 0b110000000000;
    static constexpr uint32_t OUT_CFG_ROUND_MODE_MASK_OFFSET = 10;
    static constexpr uint32_t OUT_CFG_KERNEL_MODE_MASK = 0b10000000000000;
    static constexpr uint32_t OUT_CFG_KERNEL_MODE_MASK_OFFSET = 12;
    static constexpr uint32_t IN_ORDER_MASK_B = 0b1;
    static constexpr uint32_t IN_ORDER_MASK_B_OFFSET = 0;
    static constexpr uint32_t IN_ORDER_MASK_C = 0b10;
    static constexpr uint32_t IN_ORDER_MASK_C_OFFSET = 1;

private:
    ge::graphStatus ParseConfig();
    ge::graphStatus InitAInput();
    ge::graphStatus InitBInput();
    ge::graphStatus InitCOutput();
    ge::graphStatus InitAQOutput();
    ge::graphStatus InitWorkSpace(const uint64_t coresNum);
    ge::graphStatus InitSplitsByNKCoresForDecode(const uint64_t coresNum);
    ge::graphStatus InitTiling();
};

} // namespace optiling
#endif // D_P_MATMUL_TILING_H_
