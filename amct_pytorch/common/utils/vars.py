# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
import torch

SUPPORT_WEIGHT_QUANT_DTYPE = [
    'int8',
    'int4',
    'hifloat8',
    'float8_e4m3fn',
    'mxfp4_e2m1',
    'float4_e2m1',
    'mxfp8_e4m3fn',
]
SUPPORT_INPUT_QUANT_DTYPE = [
    'int8',
    'int4',
    'hifloat8',
    'float8_e4m3fn',
    'mxfp8_e4m3fn',
]
SUPPORT_QUANT_STRATEGY_WEIGHT = ['tensor', 'channel', 'group']
SUPPORT_QUANT_STRATEGY_INPUT = ['tensor', 'token']
SUPPORT_QUANT_DYNAMIC_INPUT = ['token']
SUPPORT_KVCACHE_QUANT_DTYPE = ['hifloat8']

INT8_MAX = torch.iinfo(torch.int8).max
INT8_MIN = torch.iinfo(torch.int8).min
INT4_MAX = 7
INT4_MIN = -8
INT32_MAX = torch.iinfo(torch.int32).max
INT32_MIN = torch.iinfo(torch.int32).min
INT8 = 'int8'
INT4 = 'int4'
HIFLOAT8 = 'hifloat8'
FLOAT8_E4M3FN = 'float8_e4m3fn'
FLOAT4_E2M1 = 'float4_e2m1'
MXFP8_E4M3FN = 'mxfp8_e4m3fn'
MXFP4_E2M1 = 'mxfp4_e2m1'
FLOAT16 = 'float16'

QUANTILE_EMA_ALPHA = 0.99
QUANTILE_EMA_BETA = 0.01

WTS_ASYMMETRIC_DTYPE = [INT8, INT4]
GROUP_SIZE_SUPPORTED_DTYPE = [INT4, INT8, FLOAT4_E2M1, MXFP4_E2M1, MXFP8_E4M3FN]

GROUP_SIZE_SUPPORTED_MAP = {
    MXFP8_E4M3FN: [32],
    FLOAT4_E2M1: [32, 64, 128, 256],
    MXFP4_E2M1: [32],
}

ALGORITHM_SUPPORTED_QUANT_TYPE_COMB = {
    # ``lwc``/``autoround`` are solved by layerwise only; the CLI still refuses them.
    'int8 int8': [
        'minmax',
        'smoothquant',
        'auto_smooth',
        'lwc',
        'autoround',
        'lac',
        'let',
    ],
    'int8 int4': [
        'minmax',
        'smoothquant',
        'auto_smooth',
        'flatquant',
    ],
    'int4 int4': ['flatquant'],
    # ``lwc`` is listed so a config can name it: the classic path still
    # refuses to calibrate it (its module has no calibration stage) and says
    # so, while the layerwise path trains it with gradients.
    # ``autoround`` is listed for the same reason: it trains the rounding offset
    # with gradients, and its unit stores the rounded weight a reload reads.
    'NOT_QUANTIZE int8': ['minmax', 'awq', 'gptq', 'lwc', 'autoround'],
    'NOT_QUANTIZE int4': ['minmax', 'awq', 'gptq', 'lwc', 'autoround'],
    'hifloat8 hifloat8': ['ofmr', 'cast', 'quantile', 'smoothquant', 'auto_smooth'],
    'hifloat4 hifloat4': ['cast'],
    'float8_e4m3fn float8_e4m3fn': ['ofmr'],
    'mxfp8_e4m3fn mxfp8_e4m3fn': ['mxquant'],
    'float8_e4m3fn float4_e2m1': ['minmax', 'smoothquant', 'auto_smooth'],
    'NOT_QUANTIZE hifloat8': ['ofmr', 'gptq', 'cast', 'quantile'],
    'NOT_QUANTIZE hifloat4': ['cast'],
    'NOT_QUANTIZE float8_e4m3fn': ['ofmr', 'gptq'],
    'NOT_QUANTIZE mxfp4_e2m1': ['awq', 'gptq', 'mxquant'],
    'NOT_QUANTIZE float4_e2m1': ['minmax', 'awq', 'gptq'],
}

ALLOWED_WEIGHT_DTYPES = {
    'NOT_QUANTIZE int4': [torch.float32, torch.bfloat16, torch.float16],
    'NOT_QUANTIZE int8': [torch.bfloat16, torch.float16],
    'int8 int8': [torch.bfloat16, torch.float16],
    # bf16/fp32 are for the flatquant algorithm only (bf16 Qwen3 / fp32 CLIP
    # carriers); other algorithms are rejected on this combination by the
    # algo check in parser._check_layer_constraints, keeping their
    # master behaviour (logw + skip).
    'int8 int4': [torch.float16, torch.bfloat16, torch.float32],
    'int4 int4': [torch.float32, torch.float16, torch.bfloat16],
    'hifloat8 hifloat8': [torch.float32, torch.float16, torch.bfloat16],
    'hifloat4 hifloat4': [torch.float32, torch.float16, torch.bfloat16],
    'float8_e4m3fn float8_e4m3fn': [torch.float32, torch.float16, torch.bfloat16],
    'mxfp8_e4m3fn mxfp8_e4m3fn': [torch.bfloat16],
    'float8_e4m3fn float4_e2m1': [torch.bfloat16],
    'NOT_QUANTIZE hifloat8': [torch.bfloat16, torch.float16],
    'NOT_QUANTIZE hifloat4': [torch.float32, torch.bfloat16, torch.float16],
    'NOT_QUANTIZE float8_e4m3fn': [torch.bfloat16, torch.float16],
    'NOT_QUANTIZE mxfp4_e2m1': [torch.bfloat16, torch.float16],
    'NOT_QUANTIZE float4_e2m1': [torch.bfloat16, torch.float16],
}

WTS_PER_TENSOR_SUPPORT_COMBINATION = [
    'hifloat8 hifloat8',
    'hifloat4 hifloat4',
    'float8_e4m3fn float8_e4m3fn',
    'int8 int8',
    'int8 int4',
    'int4 int4',
    'NOT_QUANTIZE int8',
    'NOT_QUANTIZE int4',
    'NOT_QUANTIZE hifloat8',
    'NOT_QUANTIZE hifloat4',
    'NOT_QUANTIZE float8_e4m3fn',
]
WTS_PER_CHANNEL_SUPPORT_COMBINATION = [
    'hifloat8 hifloat8',
    'hifloat4 hifloat4',
    'float8_e4m3fn float8_e4m3fn',
    'int8 int8',
    'int8 int4',
    'int4 int4',
    'NOT_QUANTIZE int8',
    'NOT_QUANTIZE int4',
    'NOT_QUANTIZE hifloat8',
    'NOT_QUANTIZE hifloat4',
    'NOT_QUANTIZE float8_e4m3fn',
]
WTS_PER_GROUP_SUPPORT_COMBINATION = [
    'mxfp8_e4m3fn mxfp8_e4m3fn',
    'float8_e4m3fn float4_e2m1',
    'NOT_QUANTIZE int4',
    'NOT_QUANTIZE int8',
    'NOT_QUANTIZE mxfp4_e2m1',
    'NOT_QUANTIZE float4_e2m1',
]

ACT_PER_TENSOR_SUPPORT_COMBINATION = [
    'hifloat8 hifloat8',
    'hifloat4 hifloat4',
    'float8_e4m3fn float8_e4m3fn',
    'int8 int8',
    'int8 int4',
    'float8_e4m3fn float4_e2m1',
]
ACT_PER_TOKEN_SUPPORT_COMBINATION = ['int8 int8', 'hifloat8 hifloat8']

# Per-token activation combos only flatquant accepts; other algorithms keep
# rejecting them, mirroring the master behaviour. int8 int8 / hifloat8 hifloat8
# stay in the shared table above, so this only widens the W4A8/W4A4 cases.
FLATQUANT_ACT_PER_TOKEN_EXTRA_COMBINATION = [
    'int8 int4',
    'int4 int4',
]

# Quantization bit width combinations supported by different quantization granularities
WTS_GRANULARITY_SUPPORT_MAP = {
    'tensor': WTS_PER_TENSOR_SUPPORT_COMBINATION,
    'channel': WTS_PER_CHANNEL_SUPPORT_COMBINATION,
    'group': WTS_PER_GROUP_SUPPORT_COMBINATION,
}

ACT_GRANULARITY_SUPPORT_MAP = {
    'tensor': ACT_PER_TENSOR_SUPPORT_COMBINATION,
    'token': ACT_PER_TOKEN_SUPPORT_COMBINATION,
}

ALGORITHM_SUPPORTED_QUANT_TYPE_KV_CACHE = {'hifloat8': ['quantile']}

KVCACHE_OPS = ['DeepseekV3Attention', 'LongcatFlashMLA']
