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

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Shift value calibration module.

``ShiftCalibrationModule`` wraps a target module (``torch.nn.Linear`` /
``torch.nn.Conv2d`` / ``torch.nn.ConvTranspose2d``) that runs on the FP16
non-quantized or the FP16*INT8 weight-only-quantized path. During user
calibration forward passes it accumulates the per-candidate SSE of the fp16fixed
fixed point pipeline against the FP32 reference, and writes the best
``fixed_shift_value`` into the record file after ``batch_num`` batches.

The wrapper keeps the user model numerics untouched: ``forward`` always
returns the original module output.
"""

import os

import torch

from google.protobuf import message as _proto_message
from google.protobuf import text_format
from torch import nn

from .....amct_pytorch.common.utils.record_file_operator import (
    record_fixed_shift_value,
)
from .....amct_pytorch.nn.module.fp16_fixed_point.shift_value_search import (
    select_index_with_anchor_tiebreak,
)
from .....amct_pytorch.nn.module.quantization import shift_value_kernel
from .....amct_pytorch.proto import scale_offset_record_pb2
from .....amct_pytorch.utils.log import LOGGER
from .....amct_pytorch.utils.singleton_record import SingletonScaleOffsetRecord

FP16_FP16 = 'fp16_fp16'
FP16_INT8 = 'fp16_int8'

# repeated fields of SingleLayerRecord (see scale_offset_record_pytorch.proto):
# the merge below branches on this explicit set instead of the descriptor
# label attribute -- protobuf 7.x (upb) removed FieldDescriptor.label while
# 4.x lacks is_repeated, so any descriptor-based probe breaks one of the
# two; keep the set in sync when the proto gains a repeated field
_REPEATED_RECORD_FIELDS = frozenset(
    (
        'shift_bit',
        'tensor_balance_factor',
        'scale_w',
        'offset_w',
        'scale_r',
        'offset_r',
    )
)


def _fill_missing_fields(dst_value, src_value):
    """Fill the record fields ``dst_value`` does not carry yet from
    ``src_value``; the destination always wins on conflicts.

    Scalar optional fields are copied only when unset in the
    destination (``HasField``), repeated fields only when the
    destination list is empty. Used to fold the persisted record file
    content into the fresher in-memory singleton view without
    duplicating repeated entries. Portable across protobuf 4.x to 7.x:
    only ``field.name``, ``HasField`` and value types are touched (the
    descriptor label attribute is gone in the 7.x upb implementation).
    """
    for field in src_value.DESCRIPTOR.fields:
        name = field.name
        src_field = getattr(src_value, name)
        if name in _REPEATED_RECORD_FIELDS:
            dst_field = getattr(dst_value, name)
            if not len(dst_field) and len(src_field):
                dst_field.extend(src_field)
        elif not dst_value.HasField(name) and src_value.HasField(name):
            if isinstance(src_field, _proto_message.Message):
                getattr(dst_value, name).CopyFrom(src_field)
            else:
                setattr(dst_value, name, src_field)


class ShiftCalibrationModule(nn.Module):
    """Wrap a FP16-path module and calibrate its fixed_shift_value."""

    def __init__(
        self,
        object_module,
        layer_name,
        record_file,
        batch_num,
        quant_regime=FP16_FP16,
    ):
        """
        Args:
            object_module: the wrapped Linear / Conv2d / ConvTranspose2d.
            layer_name: record key, the pytorch module name.
            record_file: scale offset record file path.
            batch_num: number of calibration batches.
            quant_regime: 'fp16_fp16' or 'fp16_int8'.
        """
        super().__init__()
        if quant_regime not in (FP16_FP16, FP16_INT8):
            raise ValueError(
                "quant_regime should be 'fp16_fp16' or 'fp16_int8', but is {}".format(
                    quant_regime
                )
            )
        self.object_module = object_module
        self.layer_name = layer_name
        self.record_file = os.path.realpath(record_file)
        self.batch_num = batch_num
        self.quant_regime = quant_regime
        self.candidates = shift_value_kernel.get_candidates(quant_regime)
        self.default_value = shift_value_kernel.get_default_value(quant_regime)

        self.current_batch = 0
        self.sse_sum = torch.zeros(len(self.candidates), dtype=torch.float64)
        # set True when the fp16fixed kernel is missing or kernel constraints are
        # not satisfied, the default value is written instead of searching.
        self.use_default_value = not self._check_module_supported(object_module)
        # the search runs for both fp16fixed regimes (aligned with the
        # amct-graph PR #97): for fp16_int8 the searched sv is the
        # single source of truth of the weight-only deploy chain (the
        # bias int32 quantization and the AscendDequant scale both follow
        # the record value); for fp16_fp16 the sv is the free quantity
        # positioning the accumulator grid.
        # weight quant factors of this layer, lazily read from the record
        # file by the fp16_int8 regime (None = not read yet)
        self._weight_quant_info = None
        self._weight_quant_info_read = False
        # both regimes clamp the candidate window start with their bias
        # budget: only deployable candidates are searched, an impossible
        # budget refuses the layer up front with the layer name in the
        # error (fp16_int8: the int32 division + tiered clamp guard;
        # fp16_fp16: the int32 accumulator grid bound)
        self.sv_min = self._compute_sv_min(object_module)
        if self.sv_min is not None:
            self.candidates = [sv for sv in self.candidates if sv >= self.sv_min]
            # the accumulator was sized for the full window: resize
            # for the clamped one
            self.sse_sum = torch.zeros(len(self.candidates), dtype=torch.float64)
            if not self.candidates:
                raise ValueError(
                    "Layer '{}': unreachable empty window (sv_min above "
                    'the window end needs a bias beyond fp16 (fp16_int8) '
                    'or ratio > 2**15 (refused by the clamp guard first) '
                    '-- a guard regression'.format(layer_name)
                )

    @staticmethod
    def _check_module_supported(object_module):
        """Check the module against the support constraints.

        The fp16fixed engines implement the full group loop (conv: per
        (batch, group) im2col slice; conv transpose: per-group input
        block -> output channel slice) and the conv-transpose
        output_padding canvas, both verified against
        ``F.conv2d`` / ``F.conv_transpose2d`` with groups in {1, 2, 4}
        and output_padding in {(0,1), (1,1), (1,0)} -- so the former
        first-stage restrictions (groups == 1, output_padding == 0) are
        lifted. The amct_onnx ShiftCalibration kernel keeps its own
        group == 1 / output_padding == 0 constraints (its slice builder
        has no group handling); see the ONNX design doc.
        """
        module_type = type(object_module).__name__
        return module_type in ('Linear', 'Conv2d', 'ConvTranspose2d')

    def forward(self, inputs):
        """Run the original module and accumulate the shift calibration."""
        sub_out = self.object_module(inputs)
        with torch.no_grad():
            if self.current_batch < self.batch_num:
                self._accumulate_sse(inputs)
                self.current_batch += 1
                if self.current_batch == self.batch_num:
                    self._write_record()
        return sub_out

    def _accumulate_sse(self, inputs):
        """Accumulate per-candidate SSE of this batch."""
        if self.use_default_value:
            return
        if self._has_non_finite_data(inputs):
            LOGGER.logi(
                "Layer '{}' falls back to the default fixed_shift_value {}, "
                'because the calibration data entering the fixed point '
                'search contains inf / nan.'.format(
                    self.layer_name, self.default_value
                ),
                'ShiftCalibrationModule',
            )
            self.use_default_value = True
            return
        try:
            weight = self._get_second_operand()
            sse = shift_value_kernel.compute_shift_value_sse(
                inputs,
                weight,
                self.quant_regime,
                self.object_module,
                weight_quant_info=self._get_weight_quant_info(),
                candidates=self.candidates,
            )
        except NotImplementedError as exception:
            LOGGER.logi(
                "Layer '{}' falls back to the default fixed_shift_value {}, "
                'because the fp16fixed shift value kernel is not usable '
                '({}).'.format(self.layer_name, self.default_value, exception),
                'ShiftCalibrationModule',
            )
            self.use_default_value = True
            return
        if sse is None:
            self.use_default_value = True
            return
        if sse.numel() != len(self.candidates):
            raise RuntimeError(
                "Layer '{}': shift value kernel returned {} sse values, "
                'but {} candidates are expected.'.format(
                    self.layer_name, sse.numel(), len(self.candidates)
                )
            )
        self.sse_sum += sse.detach().double().cpu()

    def _has_non_finite_data(self, inputs):
        """Whether the data entering the fixed point search is non-finite.

        The ``ShiftCalibration`` kernel spec forbids inf / nan in the
        calibration data: the fixed point pipeline has no representation
        for them (the raw fp16 exponent 31 marks inf / nan), so the
        layer falls back to the regime default value instead of
        searching on garbage. The check covers the fp16 cast as well --
        a finite fp32 value beyond the fp16 range becomes inf in the
        search domain. The fp16_fp16 regime also checks the second
        operand (the fp16 module weight); the fp16_int8 weight is int8
        and always finite.
        """
        if not torch.isfinite(inputs.to(torch.float16)).all():
            return True
        if self.quant_regime == FP16_FP16:
            weight = self._get_second_operand()
            if not torch.isfinite(weight.to(torch.float16)).all():
                return True
        return False

    def _compute_sv_min(self, object_module):
        """sv_min of this layer's bias budget, None if unconstrained.

        The weight calibration has already run when the shift calibration
        modules are inserted, so the record scale_w is read through the
        same lazily-cached path the int8 rebuild uses; the bias is the
        wrapped module's own parameter. Both regimes share the layer
        name wrapping (a per-layer deployability decision the user must
        act on).
        """
        if self.use_default_value:
            return None
        bias = getattr(object_module, 'bias', None)
        try:
            if self.quant_regime == FP16_INT8:
                weight_info = self._get_weight_quant_info()
                if weight_info is None:
                    return None
                scale_w = weight_info.get('scale_w')
                if not scale_w:
                    return None
                return shift_value_kernel.compute_bias_sv_min(
                    bias,
                    scale_w,
                    self.layer_name,
                    quantization_strategy=weight_info.get('quantization_strategy'),
                )
            return shift_value_kernel._fp16_fp16_bias_sv_min(bias)
        except ValueError as exception:
            raise ValueError(
                "Layer '{}': {}".format(self.layer_name, exception)
            ) from exception

    def _get_weight_quant_info(self):
        """Weight quant factors of this layer, fp16_int8 regime only.

        The weight calibration (``WeightsCalibrationPass``) runs before
        the shift calibration modules are inserted, so ``scale_w`` /
        ``offset_w`` / ``wts_type`` are already in the record file when
        the calibration forwards start. The record is read once and
        cached: the entries do not change during data calibration.
        Returns ``None`` for the fp16_fp16 regime and when this layer
        has no record entry (the kernel then falls back to the default
        value).
        """
        if self.quant_regime != FP16_INT8:
            return None
        if not self._weight_quant_info_read:
            self._weight_quant_info = self._read_weight_quant_info()
            self._weight_quant_info_read = True
        return self._weight_quant_info

    def _read_weight_quant_info(self):
        """Read this layer's weight quant factors from the record file."""
        records = scale_offset_record_pb2.ScaleOffsetRecord()
        if os.path.exists(self.record_file) and (
            os.path.getsize(self.record_file) != 0
        ):
            with open(self.record_file, 'r') as fid:
                text_format.Merge(fid.read(), records)
        for record in records.record:
            if record.key != self.layer_name:
                continue
            if len(record.value.scale_w) == 0:
                return None
            weight_info = {
                'scale_w': list(record.value.scale_w),
                'offset_w': list(record.value.offset_w),
                'wts_type': record.value.wts_type,
            }
            # the per-group record carries quantization_strategy /
            # group_size (the record writer flattens scale_w to 1-D, so
            # the [S, N] shape check alone never fires in production) --
            # surface the strategy so compute_bias_sv_min refuses it
            # explicitly instead of silently skipping the budget
            if record.value.quantization_strategy:
                weight_info['quantization_strategy'] = (
                    record.value.quantization_strategy
                )
            if record.value.HasField('group_size'):
                weight_info['group_size'] = record.value.group_size
            return weight_info
        return None

    def _get_second_operand(self):
        """Get the second operand of the multiplication."""
        return self.object_module.weight

    def _select_value(self):
        """Select the candidate with the minimum accumulated SSE.

        Tie-break aligned with the amct-graph ShiftCalibration kernel
        (PR #97): the fp16 exit makes ties the norm (a power-of-two sv
        rescale keeps the fp16 rounding error), and every risk axis
        (bias int32 budget, accumulator magnitude, the 2**(13-sv) error
        factor when a board still pins 13) worsens with the distance to
        the regime default -- so inside the tie group the candidate
        closest to the default wins, a distance tie preferring the
        larger sv (the budget shrinks as sv grows). The tie limit is
        regime specific: fp16_int8 keeps a tiny relative epsilon (the
        float64 reduction noise); fp16_fp16 uses the EXACT minimum (a
        strictly better candidate with a relative gap under 1e-9 would
        still get anchored to the default, wider than the documented
        exact-tie semantics).
        """
        if self.use_default_value:
            # the fallback default must respect the bias budget: when
            # sv_min (the deployability floor) sits above the regime
            # default, writing the default would produce an int32 bias
            # overflow on the board (e.g. fp16_int8 at ratio 2**15 ->
            # sv_min 14 while the default is 13). The clamped value is
            # the smallest DEPLOYABLE one -- the search could not run,
            # so no better candidate is known.
            if self.sv_min is not None:
                return max(self.default_value, self.sv_min)
            return self.default_value
        # the anchor / equidistant tie-break rules live in ONE place
        # (the shared helper the ShiftValueSearchMixin uses as well)
        return int(
            self.candidates[
                select_index_with_anchor_tiebreak(
                    self.sse_sum, self.candidates, self.default_value
                )
            ]
        )

    def _write_record(self):
        """Write the calibrated fixed_shift_value into the record file.

        Only the fixed_shift_value field of this layer's record is added or
        updated; other fields (scale_w / offset_w ...) of the same record
        entry are kept untouched.

        The record file and the shared singleton carry complementary
        state: the Recorder keeps the not yet flushed activation factors
        of other layers in the singleton, while the file holds what an
        earlier pass (weights calibration) already persisted. The file
        content is therefore rebuilt as the UNION of both: the singleton
        forms the base (it is the freshest view), the file fills the
        keys and the individual fields the singleton does not carry
        yet, and repeated entries never merge in append mode. The
        singleton itself is only upserted in place with this layer's
        value -- a wholesale CopyFrom would wipe the Recorder's unsaved
        activation factors of other layers (two layer calibration with
        a plain quantized layer ahead of a shift wrapped layer would
        silently lose the first layer's scale_d / offset_d).
        """
        value = self._select_value()
        singleton = SingletonScaleOffsetRecord()
        singleton.lock.acquire()
        try:
            merged = scale_offset_record_pb2.ScaleOffsetRecord()
            merged.CopyFrom(singleton.record)
            singleton_keys = {item.key for item in merged.record}
            if os.path.exists(self.record_file) and (
                os.path.getsize(self.record_file) != 0
            ):
                file_records = scale_offset_record_pb2.ScaleOffsetRecord()
                with open(self.record_file, 'r') as fid:
                    text_format.Merge(fid.read(), file_records)
                for file_item in file_records.record:
                    if file_item.key not in singleton_keys:
                        merged.record.add().CopyFrom(file_item)
                    else:
                        for merged_item in merged.record:
                            if merged_item.key == file_item.key:
                                _fill_missing_fields(merged_item.value, file_item.value)
                                break
            record_fixed_shift_value(merged, self.layer_name, value)
            with open(self.record_file, 'w') as fid:
                fid.write(text_format.MessageToString(merged, as_utf8=True))
            # in place upsert: never replace the singleton content, the
            # Recorder still needs the unsaved factors of other layers
            record_fixed_shift_value(singleton.record, self.layer_name, value)
        finally:
            singleton.lock.release()
        LOGGER.logi(
            "Layer '{}' fixed_shift_value is {} (regime: {}).".format(
                self.layer_name, value, self.quant_regime
            ),
            'ShiftCalibrationModule',
        )
