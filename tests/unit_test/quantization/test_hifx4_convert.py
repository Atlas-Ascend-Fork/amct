# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# ----------------------------------------------------------------------------
"""Smoke tests for MXFP4 decode / HiF4 pack helpers used by tensorwise deploy."""

from __future__ import annotations

import unittest

import torch

from amct_pytorch.quantization.dtypes.hifp_impl import (
    E6_OFFSET,
    E6M0_MBITS,
    hif4_pack,
    hif4_unpack,
)
from amct_pytorch.quantization.dtypes.hifx4_convert import (
    decode_mxfp4_to_bf16,
    e8m0_code_to_pow2_scale,
    pack_bf16_to_hif4,
)


class TestHifx4Convert(unittest.TestCase):
    def test_decode_mxfp4_shape(self):
        rows, k = 4, 128
        packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
        scale = torch.full((rows, k // 32), 127, dtype=torch.uint8)
        out = decode_mxfp4_to_bf16(packed, scale)
        self.assertEqual(tuple(out.shape), (rows, k))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_pack_e6m2_uses_amct_hif4_pack(self):
        torch.manual_seed(0)
        w = torch.randn(4, 64, dtype=torch.bfloat16)
        s_amct, v_amct = hif4_pack(w.float(), scale_mbits=2)
        value, scale, recon = pack_bf16_to_hif4(w, hif4_scale_format="e6m2")
        self.assertTrue(torch.equal(s_amct, scale))
        self.assertTrue(torch.equal(v_amct, value))
        back = hif4_unpack(scale, value, scale_mbits=2).to(torch.bfloat16)
        self.assertEqual((recon.float() - back.float()).abs().max().item(), 0.0)

    def test_pack_e6m0_requires_scales(self):
        w = torch.randn(2, 64, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            pack_bf16_to_hif4(w, hif4_scale_format="e6m0")

    def test_pack_e6m0_with_mxfp_scales(self):
        rows, k = 2, 128
        w = torch.randn(rows, k, dtype=torch.bfloat16)
        e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
        value, scale, recon = pack_bf16_to_hif4(
            w, hif4_scale_format="e6m0", e8m0_scale=e8
        )
        self.assertEqual(tuple(scale.shape), (rows, k // 64, 4))
        back = hif4_unpack(scale, value, scale_mbits=E6M0_MBITS)
        self.assertTrue(torch.isfinite(back).all())
        self.assertEqual((recon.float() - back.float()).abs().max().item(), 0.0)

    def test_pack_e6m0_matches_hif4_pack_under_aligned_l1(self):
        """Same L1 as hif4_pack(E6M0) → packed scale/value bytes must match.

        Guards the in-group half-up rounding law shared with the NPU kernel /
        ``hifp_impl`` reference (not nearest-even on |x|·4 ties).
        """
        torch.manual_seed(0)
        rows, k = 128, 64
        w = torch.randn(rows, k, dtype=torch.bfloat16)
        scale_ref, value_ref = hif4_pack(w.float(), scale_mbits=E6M0_MBITS)
        e6_code = scale_ref[..., 0]
        self.assertTrue((e6_code != 0xFF).all())
        e6_exp = e6_code.to(torch.int16) - E6_OFFSET
        # 2 MXFP4 E8M0 scales per HiF4 group of 64; pair-max → same E6M0 L1.
        e8 = torch.empty(rows, k // 32, dtype=torch.uint8)
        e8_code = (e6_exp + 127).to(torch.uint8)
        e8[..., 0::2] = e8_code
        e8[..., 1::2] = e8_code
        value, scale, _ = pack_bf16_to_hif4(w, hif4_scale_format="e6m0", e8m0_scale=e8)
        self.assertTrue(torch.equal(scale, scale_ref))
        self.assertTrue(torch.equal(value, value_ref))

    def test_bf16_intermediate_keeps_e8m0_for_e6m0(self):
        from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

        rows, k = 2, 128
        w = torch.randn(rows, k, dtype=torch.bfloat16)
        e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
        out, attached = LlmDeployWorkflow._maybe_decode_mxfp4_weight(w, e8)
        self.assertIs(out, w)
        self.assertIsNotNone(attached)
        value, scale, recon = pack_bf16_to_hif4(
            out, hif4_scale_format="e6m0", e8m0_scale=attached
        )
        self.assertEqual(tuple(scale.shape), (rows, k // 64, 4))
        self.assertEqual(tuple(recon.shape), (rows, k))

    def test_mx_0xff_is_nan_on_decode_and_e6m0_pack(self):
        scales = e8m0_code_to_pow2_scale(torch.tensor([127, 0xFF], dtype=torch.uint8))
        self.assertTrue(torch.isfinite(scales[0]) and torch.isnan(scales[1]))

        e8 = torch.tensor([[127, 0xFF]], dtype=torch.uint8)
        out = decode_mxfp4_to_bf16(torch.zeros(1, 32, dtype=torch.uint8), e8)
        self.assertTrue(
            torch.isfinite(out[0, :32]).all() and torch.isnan(out[0, 32:]).all()
        )
        self.assertFalse(torch.isinf(out).any())

        _, scale, recon = pack_bf16_to_hif4(
            torch.randn(1, 64, dtype=torch.bfloat16),
            hif4_scale_format="e6m0",
            e8m0_scale=e8,
        )
        self.assertEqual(int(scale[0, 0, 0].item()), 0xFF)
        self.assertTrue(torch.isnan(recon).all())


if __name__ == "__main__":
    unittest.main()
