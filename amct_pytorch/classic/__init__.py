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
__all__ = ['quantize', 'convert', 'sequential_calibrate', 'algorithm_register']
import os

from .quantize import (
    algorithm_register,
    convert,
    quantize,
    _register_quantize_pipeline,
    sequential_calibrate,
)


def _quantize_layerwise(model, config, quant_result_dir):
    """Run the layerwise pipeline with a lazily resolved result directory."""
    from amct_pytorch.classic.quantize_layerwise import (
        quantize_layerwise,
        resolve_quant_result_dir,
    )

    directory = resolve_quant_result_dir(quant_result_dir)
    os.makedirs(directory, exist_ok=True)
    return quantize_layerwise(model, config, directory)


_register_quantize_pipeline('layerwise', _quantize_layerwise)
