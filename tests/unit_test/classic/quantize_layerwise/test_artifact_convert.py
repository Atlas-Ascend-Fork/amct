# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

import pytest
import torch
from torch import nn

from amct_pytorch.classic.quantize_layerwise.artifact_convert import (
    ArtifactConversionError,
    convert_algorithm_export,
)
from amct_pytorch.classic.quantize_op.minmax_module import MinMaxQuant
from amct_pytorch.quantization.dtypes import register_dtype

register_dtype()

HIDDEN = 32
OUT = 16
CONFIG = {
    'batch_num': 2,
    'inputs_cfg': {'enable_quant': False},
    'weights_cfg': {
        'quant_type': 'int8',
        'symmetric': True,
        'strategy': 'channel',
        'group_size': None,
    },
    'algorithm': {'minmax': {}},
}


def _linear():
    torch.manual_seed(0)
    return nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)


def _scale(linear):
    module = MinMaxQuant(linear, 'q_proj', CONFIG)
    return module.scale_w, module.offset_w


def _convert(export, linear=None, config=None, algorithm='minmax'):
    linear = linear or _linear()
    return convert_algorithm_export(
        export, algorithm, linear, 'q_proj', config or CONFIG
    )


def test_a_matching_export_passes_through_unchanged():
    linear = _linear()
    scale_w, offset_w = _scale(linear)
    tensors, non_tensor, module_type = _convert(({'scale_w': scale_w}, {}), linear)
    assert module_type == 'MinMaxQuant'
    assert torch.equal(tensors['scale_w'], scale_w)
    assert non_tensor == {}


def test_an_undeclared_key_is_rejected_before_the_write():
    """``load_quant_params`` refuses undeclared keys, so the unit could never load."""
    linear = _linear()
    scale_w, _ = _scale(linear)
    with pytest.raises(ArtifactConversionError, match='does not declare'):
        _convert(({'scale_w': scale_w, 'not_a_param': scale_w}, {}), linear)


def test_a_wrong_dtype_is_rejected_before_the_write():
    """``convert()`` copies into the tensor it declared, so dtype must match."""
    linear = _linear()
    scale_w, _ = _scale(linear)
    with pytest.raises(ArtifactConversionError, match='dtype'):
        _convert(({'scale_w': scale_w.to(torch.bfloat16)}, {}), linear)


def test_a_wrong_shape_is_rejected_before_the_write():
    linear = _linear()
    scale_w, _ = _scale(linear)
    with pytest.raises(ArtifactConversionError, match='shape'):
        _convert(({'scale_w': scale_w.reshape(-1)}, {}), linear)


def test_a_missing_required_parameter_is_rejected():
    """A unit without ``scale_w`` reloads into a module that has no scale."""
    with pytest.raises(ArtifactConversionError, match='requires them on reload'):
        _convert(({}, {}), _linear())


def test_an_unknown_artifact_algorithm_is_rejected():
    linear = _linear()
    scale_w, _ = _scale(linear)
    with pytest.raises(ArtifactConversionError, match='not registered'):
        _convert(({'scale_w': scale_w}, {}), linear, algorithm='no_such_algorithm')


def test_the_module_type_is_the_class_convert_will_resolve():
    """The manifest records this name and ``convert()`` compares it to the class."""
    linear = _linear()
    scale_w, _ = _scale(linear)
    _, _, module_type = _convert(({'scale_w': scale_w}, {}), linear)
    assert module_type == MinMaxQuant.__name__
    assert module_type != 'MinMax'


def test_a_key_present_as_both_tensor_and_scalar_is_rejected():
    """The reader would have to choose, and it refuses to."""
    linear = _linear()
    scale_w, _ = _scale(linear)
    with pytest.raises(ArtifactConversionError, match='both a tensor and a scalar'):
        _convert(({'scale_w': scale_w}, {'scale_w': 1.0}), linear)
