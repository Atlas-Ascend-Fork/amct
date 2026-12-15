#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Minimal AMCT PyTorch W8/W4 weight per-group quantization example.

The example quantizes a ``torch.nn.Linear`` (exported to ONNX ``MatMul``/``Gemm``)
with per-group weight granularity along the reduce axis K, and produces:

* ``<prefix>_deploy_model.onnx``    : deployment model (INT8/INT4 weight, ATC -> OM)
* ``<prefix>_fake_quant_model.onnx``: fakequant model (evaluated on ONNX Runtime)
* ``<prefix>_record.txt``           : quantization record (scale/offset + group_size)

Supported bit-width schemes: A8W8, A8W4, A16W4 (weight-only).
"""

import argparse
import os

import torch

from amct_pytorch import create_quant_config, quantize_model, save_model

_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs')
_SUPPORTED = ('a8w8', 'a8w4', 'a16w4')


class LinearModel(torch.nn.Module):
    """Single Linear layer, used to demonstrate per-group weight quantization."""

    def __init__(self, in_features=64, out_features=32):
        super().__init__()
        self.fc = torch.nn.Linear(in_features, out_features)

    def forward(self, inputs):
        return self.fc(inputs)


def _config_path(scheme):
    return os.path.join(_CONFIG_DIR, '{}_per_group.pbtxt'.format(scheme))


def run_scheme(scheme, out_dir, input_data, model):
    """Run the PTQ pipeline for one bit-width scheme and print produced files."""
    if scheme not in _SUPPORTED:
        raise ValueError('scheme must be one of {}, got {}'.format(_SUPPORTED, scheme))

    out_dir = os.path.realpath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    config_json = os.path.join(out_dir, '{}_config.json'.format(scheme))
    modified_onnx = os.path.join(out_dir, '{}_modified.onnx'.format(scheme))
    record_path = os.path.join(out_dir, '{}_record.txt'.format(scheme))
    save_prefix = os.path.join(out_dir, scheme)

    # 1) Parse config -> config json
    create_quant_config(
        config_json, model, input_data, config_defination=_config_path(scheme)
    )

    # 2) Calibrate weights/activations and export the "modified" ONNX model
    quant_model = quantize_model(
        config_json, modified_onnx, record_path, model, input_data
    )
    for _ in range(2):
        quant_model(input_data)

    # 3) Export deploy + fakequant models from the record
    save_model(modified_onnx, record_path, save_prefix)

    print('[{}] deploy model   : {}'.format(scheme, save_prefix + '_deploy_model.onnx'))
    print(
        '[{}] fakequant model: {}'.format(
            scheme, save_prefix + '_fake_quant_model.onnx'
        )
    )
    print('[{}] record         : {}'.format(scheme, record_path))


def main():
    parser = argparse.ArgumentParser(
        description='AMCT PyTorch W8/W4 per-group quantization example'
    )
    parser.add_argument(
        '--schemes',
        default='a8w4',
        help='comma separated: a8w8,a8w4,a16w4 (default: a8w4)',
    )
    parser.add_argument('--out-dir', default='./per_group_quant_out')
    parser.add_argument('--in-features', type=int, default=64)
    parser.add_argument('--out-features', type=int, default=32)
    args = parser.parse_args()

    model = LinearModel(args.in_features, args.out_features).eval()
    input_data = torch.randn(4, args.in_features)

    for scheme in [s.strip() for s in args.schemes.split(',') if s.strip()]:
        run_scheme(scheme, args.out_dir, input_data, model)


if __name__ == '__main__':
    main()
