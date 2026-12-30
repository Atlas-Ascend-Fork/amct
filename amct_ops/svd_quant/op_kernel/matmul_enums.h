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
 * \file matmul_enums.h
 * \brief  Shared enums/placeholder types used by both DownProjection and MX4Up projection kernels.
 */

#ifndef M_A_T_M_U_L_E_N_U_M_S_H
#define M_A_T_M_U_L_E_N_U_M_S_H

namespace MatmulShared {
enum class TensorDataFormat : uint8_t { None, ND, NZ, Custom };

struct EmptyType {};
} // namespace MatmulShared

#endif // M_A_T_M_U_L_E_N_U_M_S_H
