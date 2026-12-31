# coding=utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

import torch
import torch.nn as nn

from amct_pytorch.algorithms.quant import AlgoBuildContext
from amct_pytorch.quantization.modules.quant_base import (
    ActivationQuantizer,
    build_algorithms_by_target,
    get_algo_names_by_target,
)


class QuantizedMatmul(nn.Module):
    def __init__(
        self,
        quant_args,
        l_bits=8,
        r_bits=8,
        left_dim=None,
        right_dim=None,
        transpose_right=True,
    ):
        super(QuantizedMatmul, self).__init__()
        self.quant_args = quant_args
        self.l_bits = l_bits
        self.r_bits = r_bits
        self.transpose_right = transpose_right
        self.enable_attn_cache = "attn-cache" in self.quant_args.quant_target
        self.left_transform = None
        self.right_transform = None
        self.l_node = ActivationQuantizer(quant_args, bits=self.l_bits)
        self.r_node = ActivationQuantizer(quant_args, bits=self.r_bits)
        self._init_structure_transforms(left_dim, right_dim)
        self.eval_mode = False

    def forward(self, left, right):
        if not self.enable_attn_cache:
            if self.transpose_right:
                right = right.transpose(-2, -1)
            return torch.matmul(left, right)
        if self.left_transform is not None:
            left = self.left_transform(left)
        if self.right_transform is not None:
            right = self.right_transform(right)
        left = self.l_node(left)
        right = self.r_node(right)
        if self.transpose_right:
            right = right.transpose(-2, -1)
        output = torch.matmul(left, right)
        return output

    def export_deploy(self, side):
        if not self.enable_attn_cache:
            return {}
        transform, activation = self._side_modules(side)
        payload = {}
        if transform is not None:
            payload.update(transform.export_deploy_params())
        payload.update(activation.export_deploy_params())
        return payload

    def deploy_a_bits(self, side):
        _, activation = self._side_modules(side)
        return int(activation.bits)

    def algo_names(self, side):
        transform, activation = self._side_modules(side)
        names = []
        if transform is not None:
            name = getattr(transform, "algo_name", None)
            if name:
                names.append(name)
        names.extend(activation.algo_names)
        return tuple(names)

    def _side_modules(self, side):
        if side == "left":
            return self.left_transform, self.l_node
        return self.right_transform, self.r_node

    def _init_structure_transforms(self, left_dim, right_dim):
        if not self.enable_attn_cache:
            return
        if int(self.l_bits) >= 16 and int(self.r_bits) >= 16:
            # A fully 16-bit cache is not quantized; skip structure transforms and algorithms.
            return
        if "learnable_had" in get_algo_names_by_target(self.quant_args, "structure"):
            raise NotImplementedError(
                "learnable_had does not support attn-cache quantization: the "
                "left/right matmul transforms are built independently and cannot "
                "cancel (Q_l @ Q_r^T != I), which would silently corrupt attention "
                "scores. Use attn-linear instead."
            )
        if left_dim is not None and int(self.l_bits) < 16:
            ctx = AlgoBuildContext(
                matrix_size=self.quant_args.k_size,
                dim_size=left_dim,
            )
            self.left_transform = build_algorithms_by_target(
                self.quant_args, "structure", ctx
            )
        if right_dim is not None and int(self.r_bits) < 16:
            ctx = AlgoBuildContext(
                matrix_size=self.quant_args.k_size,
                dim_size=right_dim,
            )
            self.right_transform = build_algorithms_by_target(
                self.quant_args, "structure", ctx
            )
