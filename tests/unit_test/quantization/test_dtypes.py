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
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from amct_pytorch.cli.llm.args import parser_gen
from amct_pytorch.quantization.dtypes.int import QuantDequantInt
from amct_pytorch.quantization.dtypes.int_impl import (
    dynamic_per_token_quant,
    int4_assistance_bias,
    pack_4bit,
    scale_fp32_to_u64,
    scale_u64_to_fp32,
    weight_quant,
)
from amct_pytorch.quantization.dtypes.mxfp import (
    MX_INPUT_DTYPES,
    QuantDequantMx,
    npu_dynamic_mx_quant_value,
)
from amct_pytorch.quantization.dtypes.fp_impl import (
    down_size,
    f4_unpacked_to_f32,
    pack_uint4 as mx_pack_uint4,
    quantize_elewise,
    round_to_decimal,
    shared_exponents,
    unpack_mxfloat4_to_fp32,
    unpack_uint4,
    up_size,
    weight_dequant,
)
from amct_pytorch.quantization.dtypes import (
    DTYPE_REGISTRY,
    hifp as hifp_dtype,
    hifp_impl,
)
from amct_pytorch.quantization.dtypes.hifp import QuantDequantHifp
from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer


def _has_npu():
    return (
        hasattr(torch, "npu")
        and hasattr(torch.Tensor, "npu")
        and torch.npu.is_available()
    )


def _has_hifloat8_backend():
    if not _has_npu():
        return False
    if hifp_impl.is_native_hifloat8_cast_available():
        return True
    try:
        return hifp_impl._load_amct_ops_cast() is not None
    except (ImportError, OSError, RuntimeError):
        return False


@pytest.mark.parametrize(
    "dtype_cls, use_rounding_offset",
    [
        pytest.param(QuantDequantInt, True, id="int"),
        pytest.param(QuantDequantMx, True, id="mxfp"),
        pytest.param(QuantDequantHifp, False, id="hifp"),
    ],
)
def test_dtype_observe_returns_input_object_unchanged(dtype_cls, use_rounding_offset):
    quant_obj = dtype_cls(bits=8)
    quant_obj.is_observe = True
    x = torch.linspace(-1.0, 1.0, steps=64).reshape(2, 32)
    snapshot = x.clone()

    if dtype_cls is QuantDequantHifp:
        with patch.object(
            hifp_dtype, "hifloat8_fake_quant", return_value=torch.zeros_like(x)
        ):
            out = quant_obj(x)
    else:
        v = torch.full_like(x, 0.75) if use_rounding_offset else 0.0
        out = quant_obj(x, v=v)

    assert out is x
    assert torch.equal(out, snapshot)


@pytest.mark.parametrize("bits", [4, 8])
def test_mxfp_forward_shape_and_dtype_preserved(bits):
    qdq = QuantDequantMx(bits=bits)
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    y = qdq(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype


def test_mxfp_forward_with_tensor_v():
    qdq = QuantDequantMx(bits=8)
    x = torch.randn(4, 64)
    v = torch.randn(4, 64)
    y = qdq(x, v=v)
    assert y.shape == x.shape


def test_mxfp_export_deploy_accepts_rounding_offset():
    qdq = QuantDequantMx(bits=8)
    x = torch.randn(4, 64)
    v = torch.randn(4, 64)

    out = qdq.export_deploy(x, v=v)
    qweight, weight_scale = qdq.deploy(x, v=v)

    assert torch.equal(out["qweight"], qweight)
    assert torch.equal(out["weight_scale"], weight_scale)


def test_mxfp_forward_bits16_is_passthrough():
    qdq = QuantDequantMx(bits=16)
    x = torch.randn(2, 32)
    assert torch.equal(qdq(x), x)


def test_mxfp_block_size_must_divide_last_dim():
    qdq = QuantDequantMx(bits=8)
    x = torch.randn(2, 17)  # 17 not divisible by 32
    with pytest.raises(RuntimeError):
        qdq(x)


def test_mxfp_zero_input_round_trips_to_zero():
    qdq = QuantDequantMx(bits=8)
    x = torch.zeros(1, 32)
    y = qdq(x)
    assert torch.allclose(y, x)


@pytest.mark.parametrize("bits", [4, 8])
def test_mxfp_quantization_error_bounded(bits):
    qdq = QuantDequantMx(bits=bits)
    x = torch.randn(4, 128, dtype=torch.float32)
    y = qdq(x)
    rel_err = (y - x).abs().mean() / x.abs().mean().clamp_min(1e-6)
    # 4-bit is much coarser than 8-bit; loose upper bound just to catch regressions.
    assert rel_err.item() < (0.6 if bits == 4 else 0.2)


def test_int_weight_bits16_is_passthrough():
    qdq = QuantDequantInt(bits=16, is_act=False)
    x = torch.randn(4, 8)
    assert torch.equal(qdq(x), x)


@pytest.mark.parametrize("is_act,shape", [(False, (4, 16)), (True, (2, 4, 16))])
def test_int_forward_shape_dtype_preserved(is_act, shape):
    qdq = QuantDequantInt(bits=8, is_act=is_act)
    x = torch.randn(*shape, dtype=torch.float32)
    y = qdq(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype


@pytest.fixture
def int_npu_ops(monkeypatch):
    def dynamic_quant(inputs, dst_type):
        maximum = 127 if dst_type == torch.int8 else 7
        inputs = inputs.float()
        scale = inputs.abs().amax(dim=-1).clamp_min(1e-5) / maximum
        return torch.round(inputs / scale.unsqueeze(-1)).clamp(-maximum, maximum), scale

    def anti_quant(quantized, scale, dst_dtype, src_dtype):
        return (quantized.float() * scale).to(dst_dtype)

    module = types.ModuleType("torch_npu")
    module.npu_dynamic_quant = MagicMock(side_effect=dynamic_quant)
    module.npu_anti_quant = MagicMock(side_effect=anti_quant)
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    return module


@pytest.mark.parametrize("bits, quant_type", [(4, torch.quint4x2), (8, torch.int8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_act, shape", [(False, (2, 16)), (True, (2, 3, 16))])
def test_int_npu_true_quant_roundtrip(
    bits, quant_type, dtype, is_act, shape, int_npu_ops
):
    quantizer = QuantDequantInt(bits=bits, is_act=is_act)
    inputs = torch.linspace(-1, 1, 16).repeat(6 if is_act else 2, 1).to(dtype)
    inputs[-1] *= 4
    inputs = inputs.reshape(shape)
    with (
        patch(
            "amct_pytorch.quantization.dtypes.int.quant_format_supported",
            return_value=True,
        ),
        torch.no_grad(),
    ):
        result = quantizer(inputs)

    int_npu_ops.npu_dynamic_quant.assert_called_once()
    args, kwargs = int_npu_ops.npu_dynamic_quant.call_args
    assert args[0].dtype == (torch.float16 if dtype == torch.float32 else dtype)
    assert args[0].shape == (inputs.numel() // shape[-1], shape[-1])
    assert kwargs["dst_type"] == quant_type
    int_npu_ops.npu_anti_quant.assert_called_once()
    assert int_npu_ops.npu_anti_quant.call_args.kwargs == {
        "dst_dtype": torch.float16,
        "src_dtype": quant_type,
    }
    atol = 0.3 if bits == 4 else 0.025
    torch.testing.assert_close(result, inputs, rtol=0, atol=atol)
    reference = quantizer.fake_quant(inputs)
    row_max = inputs.float().abs().amax(dim=-1, keepdim=True)
    # After normalizing each row, one quantization step is 1 / qmax.
    step = 1 / (2 ** (bits - 1) - 1)
    torch.testing.assert_close(
        result.float() / row_max,
        reference.float() / row_max,
        rtol=0,
        atol=step + torch.finfo(dtype).eps,
    )


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("supported, grad_enabled", [(False, False), (True, True)])
def test_int_npu_true_quant_fallback(bits, supported, grad_enabled, int_npu_ops):
    quantizer = QuantDequantInt(bits=bits)
    inputs = torch.randn(6, 16)
    with (
        patch(
            "amct_pytorch.quantization.dtypes.int.quant_format_supported",
            return_value=supported,
        ),
        torch.set_grad_enabled(grad_enabled),
    ):
        result = quantizer(inputs)

    torch.testing.assert_close(result, quantizer.fake_quant(inputs))
    int_npu_ops.npu_dynamic_quant.assert_not_called()
    int_npu_ops.npu_anti_quant.assert_not_called()


def test_int_npu_true_quant_fallback_with_nonzero_v(int_npu_ops):
    quantizer = QuantDequantInt(bits=4)
    inputs = torch.randn(6, 16)
    v = torch.ones_like(inputs)
    with (
        patch(
            "amct_pytorch.quantization.dtypes.int.quant_format_supported",
            return_value=True,
        ),
        torch.no_grad(),
    ):
        result = quantizer(inputs, v=v)

    torch.testing.assert_close(result, quantizer.fake_quant(inputs, v=v))
    int_npu_ops.npu_dynamic_quant.assert_not_called()
    int_npu_ops.npu_anti_quant.assert_not_called()


def test_int_weight_quant_error_smaller_for_higher_bits():
    x = torch.randn(8, 64, dtype=torch.float32)
    err_8 = (QuantDequantInt(bits=8)(x) - x).abs().mean()
    err_4 = (QuantDequantInt(bits=4)(x) - x).abs().mean()
    assert err_8 < err_4


def test_int_export_deploy_uses_rounding_offset_when_provided():
    qdq = QuantDequantInt(bits=8)
    x = torch.tensor([[0.0, 0.49, 1.0]], dtype=torch.float32)
    v = torch.tensor([[0.0, 0.6, 0.0]], dtype=torch.float32)

    without_v = qdq.export_deploy(x)["qweight"]
    with_v = qdq.export_deploy(x, v=v)["qweight"]

    assert without_v[0, 1].item() == 62
    assert with_v[0, 1].item() == 63


def test_int_act_quant_error_smaller_for_higher_bits():
    x = torch.randn(4, 32, dtype=torch.float32)
    err_8 = (QuantDequantInt(bits=8, is_act=True)(x) - x).abs().mean()
    err_4 = (QuantDequantInt(bits=4, is_act=True)(x) - x).abs().mean()
    assert err_8 < err_4


def test_int_quant_passes_gradient_through_ste():
    qdq = QuantDequantInt(bits=8)
    x = torch.randn(4, 8, requires_grad=True)
    y = qdq(x)
    y.sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.ones_like(x), atol=2e-2, rtol=2e-2)

    assert not torch.all(x.grad == 0)


class TestIntImpl:
    def test_dynamic_per_token_quant_preserves_shape(self):
        x = torch.randn(4, 32, dtype=torch.float32)
        y = dynamic_per_token_quant(x, bits=8)
        assert y.shape == x.shape
        assert y.dtype == x.dtype

    def test_dynamic_per_token_quant_4bit_preserves_shape(self):
        x = torch.randn(4, 16, dtype=torch.float32)
        y = dynamic_per_token_quant(x, bits=4)
        assert y.shape == x.shape

    def test_scale_fp32_to_u64_shape(self):
        scale = torch.randn(2, 4, dtype=torch.float32)
        out = scale_fp32_to_u64(scale)
        assert out.dtype == torch.uint64

    def test_scale_u64_to_fp32_roundtrip(self):
        scale = torch.randn(2, 4, dtype=torch.float32)
        restored = scale_u64_to_fp32(scale_fp32_to_u64(scale))
        assert restored.dtype == torch.float32
        assert restored.shape == scale.shape
        torch.testing.assert_close(restored, scale, rtol=0, atol=0)

    def test_scale_u64_to_fp32_passthrough(self):
        scale = torch.randn(2, 1, dtype=torch.float32)
        assert scale_u64_to_fp32(scale) is scale

    def test_pack_4bit_shape(self):
        x = torch.randint(-8, 7, (16, 32), dtype=torch.int8)
        packed = pack_4bit(x)
        assert packed.dtype == torch.int8
        assert packed.shape[1] == 32

    def test_weight_quant_8bit_shape(self):
        w = torch.randn(8, 32, dtype=torch.float32)
        out = weight_quant(w, bits=8)
        assert out.shape == w.shape

    def test_weight_quant_with_tensor_v(self):
        w = torch.randn(8, 32, dtype=torch.float32)
        v = torch.randn(8, 1, dtype=torch.float32)
        out = weight_quant(w, bits=8, v=v)
        assert out.shape == w.shape

    def test_weight_quant_4bit_real_quant(self):
        w = torch.randn(8, 32, dtype=torch.float32)
        qw, scale, bias = weight_quant(w, bits=4, real_quant=True)
        assert qw.dtype == torch.int8
        assert qw.shape[1] == 32
        assert bias.shape == (8,)

    def test_int4_assistance_bias_shape(self):
        weight = torch.randint(-8, 7, (4, 32), dtype=torch.int8)
        scale = torch.randn(4, 1, dtype=torch.float32)
        bias = int4_assistance_bias(weight, scale)
        assert bias.shape == (4,)


class TestMxfpImpl:
    def test_down_size(self):
        assert down_size((4, 8)) == (4, 4)
        with pytest.raises(AssertionError):
            down_size((4, 7))

    def test_up_size(self):
        assert up_size((4, 4)) == (4, 8)

    def test_pack_unpack_roundtrip(self):
        x = torch.randint(0, 16, (4, 8), dtype=torch.uint8)
        packed = mx_pack_uint4(x)
        unpacked = unpack_uint4(packed)
        assert torch.equal(unpacked, x)

    def test_round_to_decimal(self):
        x = torch.tensor([1.0, 1.5, 1.76, 3.0], dtype=torch.float32)
        r = round_to_decimal(x)
        assert r[0].item() == 0.0
        assert r[3].item() == 1.0

    def test_shared_exponents_shape(self):
        x = torch.randn(2, 8, 32, dtype=torch.float32)
        e = shared_exponents(x, emax=8)
        assert e.shape == (2, 8, 1)

    def test_quantize_elewise_shape(self):
        x = torch.randn(2, 4, 16, dtype=torch.float32)
        q = quantize_elewise(x, min_exp=0, max_norm=6.0, shift_val=2)
        assert q.shape == x.shape

    def test_quantize_elewise_with_tensor_v(self):
        x = torch.randn(2, 4, 16, dtype=torch.float32)
        v = torch.randn(2, 4, 16, dtype=torch.float32)
        q = quantize_elewise(x, min_exp=0, max_norm=6.0, shift_val=2, v=v)
        assert q.shape == x.shape

    def test_f4_unpacked_to_f32_returns_float32(self):
        x = torch.randint(0, 16, (4, 8), dtype=torch.uint8)
        out = f4_unpacked_to_f32(x)
        assert out.dtype == torch.float32
        assert out.shape == x.shape


class TestMxfpDeploy:
    def test_deploy_8bit_returns_fp8_weights(self):
        qdq = QuantDequantMx(bits=8)
        x = torch.randn(4, 64, dtype=torch.float32)
        ex_mx, e8m0_data = qdq.deploy(x)
        assert ex_mx.dtype == torch.float8_e4m3fn
        assert e8m0_data.dtype == torch.uint8

    def test_deploy_4bit_returns_packed_uint8(self):
        qdq = QuantDequantMx(bits=4)
        x = torch.randn(4, 64, dtype=torch.float32)
        ex_mx, e8m0_data = qdq.deploy(x)
        assert ex_mx.dtype == torch.uint8
        assert e8m0_data.dtype == torch.uint8

    def test_export_deploy_returns_dict(self):
        qdq = QuantDequantMx(bits=8)
        x = torch.randn(4, 64, dtype=torch.float32)
        out = qdq.export_deploy(x)
        assert "qweight" in out
        assert "weight_scale" in out


def test_unpack_mxfloat4_to_fp32_shape_doubles():
    packed = torch.tensor([[0x01, 0x23], [0x45, 0x67]], dtype=torch.uint8)
    unpacked = unpack_mxfloat4_to_fp32(packed)
    assert unpacked.shape == (2, 4)
    assert unpacked.is_floating_point()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8])
def test_unpack_mxfloat4_to_fp32_matches_all_256_bytes_bitwise(dtype):
    e2m1 = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
    )
    raw = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    expected = torch.stack(
        [e2m1[(raw & 0x0F).long()], e2m1[((raw >> 4) & 0x0F).long()]], dim=-1
    ).reshape(16, 32)
    actual = unpack_mxfloat4_to_fp32(raw.view(dtype))
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_weight_dequant_is_mx():
    weight = torch.randn(16, 32, dtype=torch.float32)
    scale = torch.randn(1, 4, dtype=torch.float32)
    result = weight_dequant(weight, scale, block_size=8, is_mx=True)
    assert result.shape == (16, 32)
    assert result.dtype == torch.get_default_dtype()


def test_weight_dequant_non_mx():
    weight = torch.randn(16, 32)
    scale = torch.randn(2, 4)
    result = weight_dequant(weight, scale, block_size=8, is_mx=False)
    assert result.shape == (16, 32)


def test_weight_dequant_packed_non_mx():
    weight_uint8 = torch.randint(0, 255, (16, 16), dtype=torch.uint8)
    scale = torch.randn(2, 4)
    result = weight_dequant(weight_uint8, scale, block_size=8, is_packed=True)
    assert result.shape == (16, 32)


def test_weight_dequant_asserts_scale_mismatch():
    weight = torch.randn(16, 32)
    scale = torch.randn(3, 4)
    with pytest.raises(AssertionError):
        weight_dequant(weight, scale, block_size=8)


def test_weight_dequant_block_size_one_direct_multiply():
    """block_size=1 takes the else branch: weight * scale directly."""
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    scale = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    result = weight_dequant(weight, scale, block_size=1)
    expected = weight * scale
    assert result.shape == weight.shape
    assert torch.allclose(result, expected.to(torch.get_default_dtype()))


def test_hifp_is_registered_under_hifp_name_only():
    assert DTYPE_REGISTRY.get("hifp") is QuantDequantHifp
    with pytest.raises(KeyError):
        DTYPE_REGISTRY.get("hif")


def test_hifp_quant_dtype_cli_option_replaces_hif():
    with patch.object(
        sys,
        "argv",
        [
            "amct",
            "--model_name",
            "qwen3_5",
            "--trust_remote_code",
            "--quant_dtype",
            "hifp",
        ],
    ):
        assert parser_gen().quant_dtype == "hifp"

    with patch.object(
        sys,
        "argv",
        [
            "amct",
            "--model_name",
            "qwen3_5",
            "--trust_remote_code",
            "--quant_dtype",
            "hif",
        ],
    ):
        with pytest.raises(SystemExit):
            parser_gen()


@pytest.mark.skipif(
    not _has_hifloat8_backend(),
    reason="NPU or HiFloat8 backend is not available",
)
def test_hifp_forward_shape_and_dtype_preserved():
    qdq = QuantDequantHifp(bits=8)
    x = torch.randn(2, 8, dtype=torch.bfloat16).npu()

    y = qdq(x)

    assert torch.mean(abs(x - y)) > 0.0, (
        "HiFloat8 quant-dequant diff should be larger than 0."
    )
    assert y.shape == x.shape
    assert y.dtype == x.dtype


def test_hifp_quant_passes_gradient_through_ste():
    x = torch.randn(2, 8, dtype=torch.float32, requires_grad=True)
    quantized = torch.full_like(x, 0.25)

    with patch.object(hifp_dtype, "hifloat8_fake_quant", return_value=quantized):
        out = QuantDequantHifp(bits=8)(x)

    assert torch.equal(out, quantized)
    out.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_hifp_identity_quant_result_preserves_gradient():
    x = torch.randn(2, 8, dtype=torch.float32, requires_grad=True)

    with patch.object(
        hifp_dtype,
        "hifloat8_fake_quant",
        side_effect=lambda tensor: tensor.detach(),
    ):
        out = QuantDequantHifp(bits=8)(x)

    assert torch.equal(out, x)
    out.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_hifp_forward_bits16_is_passthrough():
    qdq = QuantDequantHifp(bits=16)
    x = torch.randn(2, 8)
    assert torch.equal(qdq(x), x)


def test_hifp_deploy_and_export_deploy_are_unsupported():
    qdq = QuantDequantHifp(bits=8)
    x = torch.randn(2, 8, dtype=torch.bfloat16)

    with pytest.raises(NotImplementedError, match="export_deploy is not supported"):
        qdq.export_deploy(x)
    with pytest.raises(NotImplementedError, match="deploy is not supported"):
        qdq.deploy(x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_hifp_fake_quant_bits4_preserves_shape_and_dtype(dtype):
    x = torch.randn(2, 64, dtype=dtype)
    qdq = QuantDequantHifp(bits=4)

    out = qdq.fake_quant(x)

    assert out.shape == x.shape
    assert out.dtype == x.dtype


def test_hifp_forward_bits4_passes_gradient_through_ste():
    x = torch.randn(2, 64, dtype=torch.float32, requires_grad=True)
    qdq = QuantDequantHifp(bits=4)

    out = qdq(x)
    out.sum().backward()

    assert x.grad is not None
    assert torch.equal(x.grad, torch.ones_like(x))


def test_hifp_fake_quant_unsupported_bits_raises():
    qdq = QuantDequantHifp(bits=4)
    qdq.bits = 32
    x = torch.randn(2, 8)

    with pytest.raises(ValueError, match="not supported"):
        qdq.fake_quant(x)


def test_hifp_forward_unsupported_bits_raises():
    qdq = QuantDequantHifp(bits=32)
    x = torch.randn(2, 8)

    with pytest.raises(ValueError, match="only supports 16/8/4-bit"):
        qdq(x)


def test_hifp_deploy_bits4_returns_packed_value_and_scale():
    torch.manual_seed(0)
    qdq = QuantDequantHifp(bits=4)
    x = torch.randn(2, 64)

    value, scale = qdq.deploy(x)

    assert value.dtype == torch.uint8
    assert value.shape == (2, 32)
    assert scale.dtype == torch.uint8
    assert value.device.type == "cpu"
    assert scale.device.type == "cpu"


def test_hifp_export_deploy_bits4_returns_qweight_and_scale():
    torch.manual_seed(0)
    qdq = QuantDequantHifp(bits=4)
    x = torch.randn(2, 64)

    out = qdq.export_deploy(x)

    assert set(out) == {"qweight", "scale"}
    assert out["qweight"].shape == (2, 32)


def test_weight_dequant_decodes_e8m0_integer_scale():
    from amct_pytorch.quantization.dtypes.fp_impl import weight_dequant

    w8 = torch.zeros(2, 32, dtype=torch.float8_e4m3fn)
    w8[0, 0] = torch.finfo(torch.float8_e4m3fn).max  # 448 in fp32
    # E8M0: e=127 -> 2^0 = 1.0; e=130 -> 2^3 = 8.0
    scale = torch.tensor([[127, 130]], dtype=torch.uint8).expand(2, -1)
    out = weight_dequant(w8, scale, block_size=32, is_mx=True)
    assert out.dtype == torch.get_default_dtype()
    assert out[0, 0] == 448.0  # 448 * 2^(127-127)
    assert out[1, 0] == 0.0


def test_weight_dequant_e8m0_0xff_scale_poisons_block_with_nan():
    from amct_pytorch.quantization.dtypes.fp_impl import weight_dequant

    w8 = torch.zeros(2, 64, dtype=torch.float8_e4m3fn)
    w8[0, 0] = torch.finfo(torch.float8_e4m3fn).max  # 448 in fp32
    # Block 0: e=127 -> scale 1.0; block 1: 0xff -> NaN scale -> whole block NaN
    # per OCP MX, regardless of the element bits (even zeros).
    scale = torch.tensor([[127, 255]], dtype=torch.uint8).expand(2, -1)
    out = weight_dequant(w8, scale, block_size=32, is_mx=True)
    assert out[0, 0] == 448.0  # 448 * 2^(127-127)
    assert out[0, 1] == 0.0
    assert torch.isnan(out[:, 32:]).all()


def test_weight_dequant_float_scale_passes_through():
    from amct_pytorch.quantization.dtypes.fp_impl import weight_dequant

    w8 = torch.zeros(1, 32, dtype=torch.float8_e4m3fn)
    w8[0, 0] = 448.0
    out = weight_dequant(w8, torch.tensor([[2.0]]), block_size=32, is_mx=True)
    assert out[0, 0] == 896.0


# ---------------------------------------------------------------------------
# NPU ops: QuantDequantMx.forward routes module calls (activation/weight)
# to torch_npu fused ops by default
# ---------------------------------------------------------------------------


_MXFP_HELPER_PATH = "amct_pytorch.quantization.dtypes.mxfp.npu_dynamic_mx_quant_value"


class TestMxfpNpuOps:
    def test_helper_returns_none_on_cpu(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        with torch.no_grad():
            assert npu_dynamic_mx_quant_value(x, 8) is None

    def test_helper_raises_without_torch_npu(self):
        from amct_pytorch.quantization.dtypes import mxfp

        x = torch.randn(4, 64, dtype=torch.bfloat16)
        with (
            patch.dict(sys.modules, {"torch_npu": None}),
            patch.object(mxfp, "quant_format_supported", return_value=True),
            torch.no_grad(),
            pytest.raises(ImportError),
        ):
            npu_dynamic_mx_quant_value(x, 8)

    def test_forward_falls_back_bitwise_on_cpu(self):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        # Both activation and weight forward paths try the fused ops; on CPU
        # the probe says no and both must use the torch fallback.
        activation = QuantDequantMx(bits=8, is_act=True)(x)
        weight_only = QuantDequantMx(bits=8, is_act=False)(x)
        assert torch.equal(activation, weight_only)

    def test_forward_uses_helper_result_when_available(self):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        marker = torch.zeros_like(x)
        qdq = QuantDequantMx(bits=8, is_act=True)
        with patch(_MXFP_HELPER_PATH, return_value=marker) as helper:
            out = qdq(x)
        assert out is marker
        helper.assert_called_once_with(x, 8)

    def test_forward_uses_helper_for_weights(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        marker = torch.zeros_like(x)
        qdq = QuantDequantMx(bits=8, is_act=False)
        with patch(_MXFP_HELPER_PATH, return_value=marker) as helper:
            out = qdq(x)
        assert out is marker
        helper.assert_called_once_with(x, 8)

    @pytest.mark.parametrize("v", [1.0])
    def test_forward_skips_helper_for_nonzero_scalar_offset(self, v):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        qdq = QuantDequantMx(bits=8, is_act=True)
        with patch(_MXFP_HELPER_PATH) as helper:
            out = qdq(x, v=v)
        helper.assert_not_called()
        assert torch.equal(out, qdq.fake_quant(x, v=v))

    def test_forward_skips_helper_for_nonzero_offset_tensor(self):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        v = torch.full((2, 64), 0.5)
        qdq = QuantDequantMx(bits=8, is_act=True)
        with patch(_MXFP_HELPER_PATH) as helper:
            out = qdq(x, v=v)
        helper.assert_not_called()
        assert torch.equal(out, qdq.fake_quant(x, v=v))

    def test_forward_uses_helper_for_zero_offset_tensor(self):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        marker = torch.zeros_like(x)
        qdq = QuantDequantMx(bits=8, is_act=True)
        with patch(_MXFP_HELPER_PATH, return_value=marker) as helper:
            out = qdq(x, v=torch.zeros(2, 64))
        assert out is marker
        helper.assert_called_once_with(x, 8)

    @pytest.mark.parametrize("qdim", [-1, 1])
    def test_fake_quant_never_calls_helper(self, qdim):
        x = torch.randn(2, 64, dtype=torch.float32)
        marker = torch.zeros_like(x)
        qdq = QuantDequantMx(bits=8, is_act=True)
        with patch(_MXFP_HELPER_PATH, return_value=marker) as helper:
            out = qdq.fake_quant(x, qdim=qdim)
        helper.assert_not_called()
        assert out is not marker


@pytest.fixture
def fake_a5_mx_ops():
    """Simulate an A5 torch_npu with callable MX ops, without NPU hardware."""
    from amct_pytorch.quantization.dtypes import mxfp

    quant = MagicMock()
    anti = MagicMock()
    fake = types.ModuleType("torch_npu")
    fake.float8_e4m3fn = 292
    fake.float4_e2m1fn_x2 = 296
    fake.npu_dynamic_mx_quant = quant
    fake.npu_anti_mx_quant = anti

    with (
        patch.dict(sys.modules, {"torch_npu": fake}),
        patch.object(mxfp, "quant_format_supported", return_value=True),
    ):
        yield SimpleNamespace(quant=quant, anti=anti)


class TestMxfpNpuOpsWiring:
    @pytest.mark.parametrize("bits, dst_type", [(8, 292), (4, 296)], ids=["fp8", "fp4"])
    def test_helper_wires_ops_and_bits_to_dst_type(
        self, fake_a5_mx_ops, bits, dst_type
    ):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        quantized = torch.zeros_like(x)
        mxscale = torch.zeros(2, 2, dtype=torch.uint8)
        dequantized = torch.ones_like(x)
        fake_a5_mx_ops.quant.return_value = (quantized, mxscale)
        fake_a5_mx_ops.anti.return_value = dequantized

        with torch.no_grad():
            out = npu_dynamic_mx_quant_value(x, bits)

        assert out is dequantized
        fake_a5_mx_ops.quant.assert_called_once_with(
            x, axis=-1, dst_type=dst_type, block_size=32
        )
        fake_a5_mx_ops.anti.assert_called_once_with(
            quantized,
            mxscale,
            axis=-1,
            dst_type=torch.bfloat16,
            src_type=dst_type,
        )

    def test_forward_uses_fused_ops_for_weights(self, fake_a5_mx_ops):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        quantized = torch.zeros_like(x)
        mxscale = torch.zeros(4, 2, dtype=torch.uint8)
        dequantized = torch.ones_like(x)
        fake_a5_mx_ops.quant.return_value = (quantized, mxscale)
        fake_a5_mx_ops.anti.return_value = dequantized

        with torch.no_grad():
            out = QuantDequantMx(bits=8, is_act=False)(x)

        assert out is dequantized
        fake_a5_mx_ops.quant.assert_called_once()
        fake_a5_mx_ops.anti.assert_called_once()

    @pytest.mark.parametrize("dtype", MX_INPUT_DTYPES, ids=["fp16", "bf16", "fp32"])
    def test_helper_accepts_supported_input_dtypes(self, fake_a5_mx_ops, dtype):
        x = torch.randn(2, 64, dtype=dtype)
        fake_a5_mx_ops.quant.return_value = (x, torch.zeros(2, 2, dtype=torch.uint8))
        fake_a5_mx_ops.anti.return_value = x

        with torch.no_grad():
            assert npu_dynamic_mx_quant_value(x, 8) is x

        assert fake_a5_mx_ops.anti.call_args.kwargs["dst_type"] is dtype

    def test_helper_skips_ops_when_grad_enabled(self, fake_a5_mx_ops):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        assert npu_dynamic_mx_quant_value(x, 8) is None
        fake_a5_mx_ops.quant.assert_not_called()

    def test_helper_skips_ops_for_unsupported_dtype(self, fake_a5_mx_ops):
        x = torch.randn(2, 64, dtype=torch.float64)
        with torch.no_grad():
            assert npu_dynamic_mx_quant_value(x, 8) is None
        fake_a5_mx_ops.quant.assert_not_called()

    @pytest.mark.parametrize("bits", [2, 16])
    def test_helper_skips_ops_for_unsupported_bits(self, fake_a5_mx_ops, bits):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        with torch.no_grad():
            assert npu_dynamic_mx_quant_value(x, bits) is None
        fake_a5_mx_ops.quant.assert_not_called()

    def test_helper_raises_on_quant_runtime_error(self, fake_a5_mx_ops):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        fake_a5_mx_ops.quant.side_effect = RuntimeError("aclnn error 161001")

        with torch.no_grad(), pytest.raises(RuntimeError, match="161001"):
            npu_dynamic_mx_quant_value(x, 8)

        fake_a5_mx_ops.anti.assert_not_called()

    def test_helper_raises_on_anti_runtime_error(self, fake_a5_mx_ops):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        fake_a5_mx_ops.quant.return_value = (
            torch.zeros_like(x),
            torch.zeros(2, 2, dtype=torch.uint8),
        )
        fake_a5_mx_ops.anti.side_effect = RuntimeError("aclnn error 161001")

        with torch.no_grad(), pytest.raises(RuntimeError, match="161001"):
            npu_dynamic_mx_quant_value(x, 8)

    @pytest.mark.parametrize(
        "bits, fmt_name", [(8, "MXFP8"), (4, "MXFP4")], ids=["fp8", "fp4"]
    )
    def test_helper_checks_format_capability(self, fake_a5_mx_ops, bits, fmt_name):
        from amct_pytorch.quantization.dtypes import mxfp

        x = torch.randn(2, 64, dtype=torch.bfloat16)
        with patch.object(mxfp, "quant_format_supported", return_value=False) as probe:
            with torch.no_grad():
                assert npu_dynamic_mx_quant_value(x, bits) is None
        probe.assert_called_once_with(getattr(mxfp, fmt_name), x.device)

    def test_forward_raises_when_ops_fail(self, fake_a5_mx_ops):
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        fake_a5_mx_ops.quant.side_effect = RuntimeError("aclnn error 161001")

        with torch.no_grad(), pytest.raises(RuntimeError, match="161001"):
            QuantDequantMx(bits=8, is_act=True)(x)


class TestActivationQuantizerMxfp:
    def test_activation_quantizer_builds_for_mxfp(self):
        args = SimpleNamespace(quant_dtype="mxfp", algos=[])
        quantizer = ActivationQuantizer(args, bits=8)
        assert quantizer.quant_obj.bits == 8
        assert quantizer.quant_obj.is_observe is False
