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
import math

import torch

from amct_pytorch.algorithms.quant.calibration import CalibrationAlgorithm
from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY
from amct_pytorch.common.utils.data_utils import check_linear_input_dim
from amct_pytorch.classic.quantize_op.utils import (
    calculate_scale_offset,
    get_weight_min_max_by_granularity,
)
from amct_pytorch.common.utils.quant_util import quant_dequant_tensor
from amct_pytorch.quantization.dtypes.hifp_impl import hifloat4_fake_quant


# int (4/8-bit) and HiFloat4 are supported for now
_INT_QUANT_TYPE_BY_BITS = {4: 'int4', 8: 'int8'}


@ALGO_REGISTRY.register(
    name="gptq",
    description="GPTQ Hessian-based single-pass weight quantizer; supports int4/int8 and "
    "HiFloat4 (mxfp/hifloat8 not yet supported). Composed into WeightQuantizer like any "
    "other targets=(\"weight\",) algorithm and driven by BlockwiseSolver.",
    targets=("weight",),
    classic_algorithm="gptq",
    requires_activations=True,
    supported_quant_dtypes={"int": (4, 8), "hifp": (4,)},
)
class GPTQ(CalibrationAlgorithm):
    """GPTQ: Hessian-based closed-form weight quantizer (int4/int8, HiFloat4)."""

    HIFX4_GROUP_SIZE = 64

    def __init__(self, args, w_bits=None, context=None):
        super().__init__(args, w_bits=w_bits, context=context)
        if args.quant_dtype == 'int':
            quant_type = _INT_QUANT_TYPE_BY_BITS[w_bits]
        elif args.quant_dtype == 'hifp':
            if w_bits != 4:
                raise ValueError(
                    f"gptq: only HiFloat4 (w_bits=4) is currently supported for "
                    f"quant_dtype='hifp', got w_bits={w_bits!r}"
                )
            quant_type = 'hifloat4'
        else:
            raise ValueError(
                f"gptq: unsupported quant_dtype={args.quant_dtype!r} (only 'int' and 'hifp' "
                "(HiFloat4) are currently supported)"
            )
        weight_shape = self._weight_shape()
        if len(weight_shape) != 2:
            raise ValueError(
                f"GPTQ currently expects 2D weight tensors, got shape {weight_shape}"
            )
        self.rows, self.columns = weight_shape

        self.perc_damp = 0.01
        self.block_size = 128
        # The constructor may run before the per-layer recipe is injected (the
        # layerwise online flow), so keep the dtype/bit width only as fallback.
        self._default_wts_type = quant_type
        if self.is_hif4 and self.columns % self.HIFX4_GROUP_SIZE != 0:
            raise ValueError(
                "GPTQ: HiFloat4 requires the weight's column count to be a multiple "
                "of {}, got {}.".format(self.HIFX4_GROUP_SIZE, self.columns)
            )

        self.register_buffer(
            "hessian", torch.zeros((self.columns, self.columns), dtype=torch.float32)
        )
        self.register_buffer("nsamples", torch.tensor(0, dtype=torch.long))

    @property
    def wts_type(self):
        """Weight quant type of the resolved recipe, else the configured fallback."""
        return self._weights_cfg().get('quant_type', self._default_wts_type)

    @property
    def is_hif4(self):
        return self.wts_type == 'hifloat4'

    @property
    def group_size(self):
        """Group size of the resolved recipe; read per use, never cached."""
        return self._weights_cfg().get('group_size')

    def _weights_cfg(self):
        """The weight settings the recipe resolved, or the legacy defaults."""
        config = (self.quant_config or {}).get('weights_cfg') or {}
        if config:
            return config
        return {
            'strategy': 'channel',
            'symmetric': True,
            'quant_type': self._default_wts_type,
        }

    def _validate_resolved_dtype(self):
        """Validate recipe overrides once the per-layer recipe is known."""
        if self.is_hif4 and self.columns % self.HIFX4_GROUP_SIZE != 0:
            raise ValueError(
                "GPTQ: HiFloat4 requires the weight's column count to be a multiple "
                "of {}, got {}.".format(self.HIFX4_GROUP_SIZE, self.columns)
            )

    def _weight_shape(self):
        """Shape to size the Hessian by."""
        weight = self.weight
        if weight is not None:
            return tuple(weight.shape)
        w_size = getattr(self.args, 'w_size', None)
        if w_size is not None:
            return tuple(w_size)
        raise ValueError(
            'gptq needs the weight shape, but neither a context-supplied weight '
            'nor args.w_size is available.'
        )

    def forward(self, x):
        # Required by QuantAlgorithmBase (abstract); not actually used since GPTQ is
        # dispatched via its quantize() hook instead.
        return x

    def trainable_params(self):
        return []

    def observe_input(self, inp: torch.Tensor, weight: torch.Tensor = None):
        """
        Accumulate the input Hessian. Called unconditionally on every QuantLinear forward
        (see WeightQuantizer.observe_input) -- self.is_observe (toggled in lockstep with the
        rest of the module tree by set_model_to_observe) is what actually gates real work.
        """
        if not self._observing:
            return
        check_linear_input_dim(inp)

        if inp.ndim == 2:
            inp = inp.unsqueeze(0)
        batch_size = inp.shape[0]
        inp = inp.reshape(-1, inp.shape[-1]).t()

        self.hessian = self.hessian.to(inp.device)
        current_nsamples = int(self.nsamples.item())
        total_nsamples = current_nsamples + batch_size
        if total_nsamples <= 0:
            return
        if current_nsamples > 0:
            self.hessian.mul_(current_nsamples / total_nsamples)
        self.nsamples.fill_(total_nsamples)

        inp = math.sqrt(2.0 / total_nsamples) * inp.float()
        self.hessian.add_(inp.matmul(inp.t()))

        if not torch.isfinite(self.hessian).all():
            raise RuntimeError("GPTQ's Hessian matrix has invalid value, inf or nan.")
        self._batches_seen += 1

    def export_ptq_params(self):
        if int(self.nsamples.item()) == 0:
            return {}
        return {
            "H": self.hessian.detach().cpu(),
            "nsamples": int(self.nsamples.item()),
        }

    def load_ptq_params(self, params):
        if "H" not in params:
            return
        self.hessian.copy_(
            params["H"].to(device=self.hessian.device, dtype=self.hessian.dtype)
        )
        self.nsamples.fill_(int(params.get("nsamples", 0)))

    @property
    def batches_required(self):
        """The Hessian is the input's second moment; without it there is no solve."""
        if not self.has_recipe:
            return 0
        return (self.quant_config or {}).get('batch_num') or 1

    def _accumulate_weight(self, weight):
        """Only the activations matter; the weight is read when the solve runs."""

    def _accumulate_activation(self, activation, weight):
        """Same accumulation as :meth:`observe_input`, without the observe gate."""
        activation = activation.detach()
        if activation.ndim == 2:
            activation = activation.unsqueeze(0)
        batch_size = activation.shape[0]
        flat = activation.reshape(-1, activation.shape[-1]).t()

        self.hessian = self.hessian.to(flat.device)
        current = int(self.nsamples.item())
        total = current + batch_size
        if total <= 0:
            return
        if current > 0:
            self.hessian.mul_(current / total)
        self.nsamples.fill_(total)
        scaled = math.sqrt(2.0 / total) * flat.float()
        self.hessian.add_(scaled.matmul(scaled.t()))
        if not torch.isfinite(self.hessian).all():
            raise RuntimeError("GPTQ's Hessian matrix has invalid value, inf or nan.")

    def _solve(self):
        weight = self.weight
        if weight is None:
            raise RuntimeError('gptq needs the layer weight, and none was supplied.')
        if int(self.nsamples.item()) == 0:
            raise RuntimeError(
                'gptq solves from the input Hessian, and no calibration '
                'activation reached it.'
            )
        self._validate_resolved_dtype()
        self._deploy_weight = self.quantize(weight, self.quant_obj).to(weight.dtype)
        self._deploy_scale_w, self._deploy_offset_w = self._scale_offset(weight)

    def _scale_offset(self, weight):
        """Quant factors, from the weight the solve started from."""
        if self.is_hif4:
            return None, None
        reference = weight.clone().float()
        if self.hessian is not None:
            dead = torch.diag(self.hessian.to(reference.device)) == 0
            reference[:, dead] = 0
        weights_cfg = self._weights_cfg()
        weight_min, weight_max = get_weight_min_max_by_granularity(
            reference, {'weights_cfg': weights_cfg}
        )
        return calculate_scale_offset(
            weight_max,
            weight_min,
            bool(weights_cfg.get('symmetric', True)),
            self.wts_type,
        )

    def _deploy_params(self):
        tensors = {'scale_w': self._deploy_scale_w, 'weight': self._deploy_weight}
        if self._deploy_offset_w is not None:
            tensors['offset_w'] = self._deploy_offset_w
        return tensors, {}

    @torch.no_grad()
    def quantize(self, weight: torch.Tensor, quant_obj):
        """
        Function: run the GPTQ closed-form solve (column-by-column, or HIFX4_GROUP_SIZE-group-
        by-group for hif4, with second-order error compensation) using the Hessian accumulated
        via observe_input. Falls back to a single whole-tensor quant_obj(weight) call (matching
        AutoRound's usage of quant_obj, amct_pytorch/algorithms/quant/auto_round.py) when no
        calibration data has been observed yet -- this is safe for int/hif4 since it's a
        single call over the full (already 64-column-validated for hif4) tensor, unlike an
        incremental per-column call.
        """
        if int(self.nsamples.item()) == 0:
            return quant_obj(weight)

        self._validate_resolved_dtype()
        wts_type = self.wts_type
        is_hif4 = self.is_hif4
        group_size = self.group_size
        columns = self.columns
        orig_dtype = weight.dtype
        weight = weight.clone().float()
        hessian = self.hessian.to(weight.device).clone()

        dead = torch.diag(hessian) == 0
        hessian[dead, dead] = 1
        weight[:, dead] = 0

        perm = torch.argsort(torch.diag(hessian), descending=True)
        invperm = torch.argsort(perm)

        scale_w, offset_w = self._cal_scale_offset_static(weight)

        weight_column_sorted = weight[:, perm]
        hessian_sorted = hessian[perm][:, perm]

        hessian_inverse = self._cal_hessian_inverse(hessian_sorted, columns)
        del hessian_sorted, hessian

        for i1 in range(0, columns, self.block_size):
            i2 = min(i1 + self.block_size, columns)
            count = i2 - i1

            weight_block = weight_column_sorted[:, i1:i2]
            err_block = torch.zeros_like(weight_block)
            hessian_inverse_block = hessian_inverse[i1:i2, i1:i2]

            if is_hif4:
                for g in range(0, count, self.HIFX4_GROUP_SIZE):
                    g2 = min(g + self.HIFX4_GROUP_SIZE, count)
                    w = weight_block[:, g:g2]
                    d = torch.diagonal(hessian_inverse_block[g:g2, g:g2])
                    w_q = self._cal_quant_weight_group(w)
                    err = (w - w_q) / d.unsqueeze(0)
                    weight_block[:, g:g2] = w_q
                    weight_block[:, g2:] -= err.matmul(hessian_inverse_block[g:g2, g2:])
                    err_block[:, g:g2] = err
            else:
                for i in range(count):
                    w = weight_block[:, i]
                    d = hessian_inverse_block[i, i]
                    w_q = self._cal_quant_weight(
                        w,
                        scale_w,
                        offset_w,
                        column_index=perm[i1 + i],
                        wts_type=wts_type,
                        group_size=group_size,
                    )
                    err = (w - w_q) / d
                    weight_block[:, i] = w_q
                    weight_block[:, i + 1 :] -= err.unsqueeze(1).matmul(
                        hessian_inverse_block[i, i + 1 :].unsqueeze(0)
                    )
                    err_block[:, i] = err

            weight_column_sorted[:, i2:] -= err_block.matmul(
                hessian_inverse[i1:i2, i2:]
            )

        return weight_column_sorted[:, invperm].to(orig_dtype)

    def _cal_quant_weight(
        self, w, scale_w, offset_w, column_index=None, wts_type=None, group_size=None
    ):
        wts_type = self.wts_type if wts_type is None else wts_type
        group_size = self.group_size if group_size is None else group_size
        if group_size and column_index is not None:
            # Match classic ``GPTQuant.cal_quant_weight`` per-group layout.
            scale = (
                None
                if scale_w is None
                else scale_w[:, column_index // group_size].unsqueeze(-1)
            )
            offset = (
                None
                if offset_w is None
                else offset_w[:, column_index // group_size].unsqueeze(-1)
            )
            return quant_dequant_tensor(
                w.unsqueeze(-1).repeat(1, 2),
                wts_type,
                scale,
                offset,
                group_size,
            )[:, 0]
        return quant_dequant_tensor(
            w.reshape(-1, 1), wts_type, scale_w, offset_w
        ).reshape(-1)

    def _cal_quant_weight_group(self, w_group):
        """Quantize-dequantize a contiguous <=HIFX4_GROUP_SIZE-column group as one HiFloat4
        block. Only called when self.is_hif4."""
        return hifloat4_fake_quant(w_group, qdim=-1)

    def _cal_hessian_inverse(self, hessian_sorted, columns):
        damp = self.perc_damp * torch.mean(torch.diag(hessian_sorted))
        diag = torch.arange(columns, device=hessian_sorted.device)
        hessian_sorted[diag, diag] += damp
        device = hessian_sorted.device
        # npu unsupported torch.linalg
        hessian_sorted = hessian_sorted.cpu()
        hessian_sorted = torch.linalg.cholesky(hessian_sorted)
        hessian_sorted = torch.cholesky_inverse(hessian_sorted)
        hessian_inverse = torch.linalg.cholesky(hessian_sorted, upper=True)
        return hessian_inverse.to(device)

    def _cal_scale_offset_static(self, weight):
        if self.is_hif4:
            return None, None

        weights_cfg = self._weights_cfg()
        weight_min, weight_max = get_weight_min_max_by_granularity(
            weight, {'weights_cfg': weights_cfg}
        )
        scale_w, offset_w = calculate_scale_offset(
            weight_max,
            weight_min,
            bool(weights_cfg.get('symmetric', True)),
            self.wts_type,
        )
        return scale_w, offset_w
