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
 * \file mx4_up_tiling_builder.h
 * \brief
 */

#ifndef MX_4_UP_TILING_BUILDER_H_
#define MX_4_UP_TILING_BUILDER_H_

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"

namespace optiling {
// ----------- TilingData ---------------

BEGIN_TILING_DATA_DEF(MX4UpMatmulTilingData)
TILING_DATA_FIELD_DEF(uint32_t, mSize)
TILING_DATA_FIELD_DEF(uint32_t, kSize)
TILING_DATA_FIELD_DEF(uint32_t, kSizeStage1)
TILING_DATA_FIELD_DEF(uint32_t, kSizeStage2)
TILING_DATA_FIELD_DEF(uint32_t, nSize)
TILING_DATA_FIELD_DEF(uint32_t, l1Size)
TILING_DATA_FIELD_DEF(uint32_t, l0ASize)
TILING_DATA_FIELD_DEF(uint32_t, l0BSize)
TILING_DATA_FIELD_DEF(uint32_t, l0CSize)
TILING_DATA_FIELD_DEF(uint32_t, ubSize)
TILING_DATA_FIELD_DEF(uint32_t, upBatch)
TILING_DATA_FIELD_DEF(uint32_t, mode)
TILING_DATA_FIELD_DEF(uint32_t, fusedUpRank)
END_TILING_DATA_DEF

struct MX4UpTilingCompileInfo {};

struct Mx4UpShapeContext {
    std::vector<int> shape;
    ge::DataType dtype = ge::DT_UNDEFINED;
};

struct MX4UpTilingStruct {
public:
    explicit MX4UpTilingStruct(gert::TilingContext *context_, MX4UpMatmulTilingData *tilingRef_)
        : context(context_), tilingRef(tilingRef_) {};
    ge::graphStatus DoTiling(const uint64_t coresNum);
    ge::graphStatus SetAMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx);
    ge::graphStatus SetBMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx);
    ge::graphStatus SetUpAMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx);
    ge::graphStatus SetUpBMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx);
    ge::graphStatus SetCMx4UpShapeContext(const Mx4UpShapeContext &shapeCtx);
    ge::graphStatus GetTilingKey(uint64_t &tilingKey);
    ge::graphStatus SetMode(const uint32_t mode, const uint32_t fusedUpRank, const uint32_t upBatch);

private:
    gert::TilingContext *context = nullptr;
    MX4UpMatmulTilingData *tilingRef = nullptr;
    std::map<uint8_t, Mx4UpShapeContext> shapeContexts;
    uint32_t mSize = 0;
    uint32_t nSize = 0;
    uint32_t kSize = 0;
    uint32_t kSizeStage1 = 0;
    uint32_t kSizeStage2 = 0;
    bool isSmallQuantK = false;
    bool tilingWasInit = false;
    bool bIsNK = true, upBIsNK = true, scaleBIsNK = true;
    bool isDecodeMode = false;
    uint64_t upBatch = 0;
    uint32_t mode = 0;
    uint32_t fusedUpRank = 0;

private:
    ge::graphStatus InitAInput();
    ge::graphStatus InitBInput();
    ge::graphStatus InitUpAInput();
    ge::graphStatus InitUpBInput();
    // ToDo: Add ge::graphStatus InitAScalesInput() and InitBScalesInput();
    ge::graphStatus InitCOutput();
    ge::graphStatus InitTiling();
};

} // namespace optiling
#endif // MX_4_UP_TILING_BUILDER_H_
