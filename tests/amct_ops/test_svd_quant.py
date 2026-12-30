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

import unittest
import torch
import torch_npu
import numpy as np

from amct_ops import svd_quant  # noqa: F401 — Lazy loading of SvdQuant extension


from .quantize_ref import py_quantize_mx4, py_dequantize_mx4

DEVICE_ID = 0
torch_npu.npu.set_device(int(DEVICE_ID))

SVD_QUANT_TEST_CASES = [
    # Prefill, Rank: 32
    (1, 32 * 1024, 10944, 2048, 32),
    # Prefill, Rank: 128
    (1, 32 * 1024, 10944, 2048, 128),
    (1, 32 * 1024, 2816, 2048, 128),
    (1, 32 * 1024, 1408, 2048, 128),
    (1, 32 * 1024, 2048, 10944, 128),
    (1, 32 * 1024, 2048, 2816, 128),
    (1, 32 * 1024, 2048, 1408, 128),
    (1, 32 * 1024, 2048, 2048, 128),
    (1, 32 * 1024, 2048, 3072, 128),
    (1, 32 * 1024, 512, 4096, 128),
    (4, 32 * 1024, 10944, 2048, 128),
    (4, 32 * 1024, 2816, 2048, 128),
    (4, 32 * 1024, 1408, 2048, 128),
    (4, 32 * 1024, 2048, 10944, 128),
    (4, 32 * 1024, 2048, 2816, 128),
    (4, 32 * 1024, 2048, 1408, 128),
    (4, 32 * 1024, 2048, 2048, 128),
    (4, 32 * 1024, 2048, 3072, 128),
    (4, 32 * 1024, 512, 4096, 128),
    # Decode, Rank: 128
    (1, 1, 10944, 2048, 128),
    (1, 1, 2816, 2048, 128),
    (1, 1, 1408, 2048, 128),
    (1, 1, 2048, 10944, 128),
    (1, 1, 2048, 2816, 128),
    (1, 1, 2048, 1408, 128),
    (1, 1, 2048, 2048, 128),
    (1, 1, 2048, 3072, 128),
    (1, 1, 512, 4096, 128),
    (4, 1, 10944, 2048, 128),
    (4, 1, 2816, 2048, 128),
    (4, 1, 1408, 2048, 128),
    (4, 1, 2048, 10944, 128),
    (4, 1, 2048, 2816, 128),
    (4, 1, 2048, 1408, 128),
    (4, 1, 2048, 2048, 128),
    (4, 1, 2048, 3072, 128),
    (4, 1, 512, 4096, 128),
    # Prefill, Rank: 64
    (1, 32 * 1024, 10944, 2048, 64),
    (1, 32 * 1024, 2816, 2048, 64),
    (1, 32 * 1024, 1408, 2048, 64),
    (1, 32 * 1024, 2048, 10944, 64),
    (1, 32 * 1024, 2048, 2816, 64),
    (1, 32 * 1024, 2048, 1408, 64),
    (1, 32 * 1024, 2048, 2048, 64),
    (1, 32 * 1024, 2048, 3072, 64),
    (1, 32 * 1024, 512, 4096, 64),
    (4, 32 * 1024, 10944, 2048, 64),
    (4, 32 * 1024, 2816, 2048, 64),
    (4, 32 * 1024, 1408, 2048, 64),
    (4, 32 * 1024, 2048, 10944, 64),
    (4, 32 * 1024, 2048, 2816, 64),
    (4, 32 * 1024, 2048, 1408, 64),
    (4, 32 * 1024, 2048, 2048, 64),
    (4, 32 * 1024, 2048, 3072, 64),
    (4, 32 * 1024, 512, 4096, 64),
    # Decode, Rank: 64
    (1, 1, 10944, 2048, 64),
    (1, 1, 2816, 2048, 64),
    (1, 1, 1408, 2048, 64),
    (1, 1, 2048, 10944, 64),
    (1, 1, 2048, 2816, 64),
    (1, 1, 2048, 1408, 64),
    (1, 1, 2048, 2048, 64),
    (1, 1, 2048, 3072, 64),
    (1, 1, 512, 4096, 64),
    (4, 1, 10944, 2048, 64),
    (4, 1, 2816, 2048, 64),
    (4, 1, 1408, 2048, 64),
    (4, 1, 2048, 10944, 64),
    (4, 1, 2048, 2816, 64),
    (4, 1, 2048, 1408, 64),
    (4, 1, 2048, 2048, 64),
    (4, 1, 2048, 3072, 64),
    (4, 1, 512, 4096, 64),
    # Boundary: batch > 1 with M >= 2 (decode buffers sized for 16 rows, must
    # route to prefill) and M in [17, 32]
    (4, 8, 2048, 2048, 128),
    (1, 17, 2048, 2048, 128),
]

ROUNDING_MODE_TEST_CASES = [
    (1, 32 * 1024, 2048, 2048, 128),
    (1, 1, 10944, 2048, 128),
    (4, 8, 2048, 2048, 128),
]


def quantize(data, rounding_mode=1):
    data_q = py_quantize_mx4(data.float(), group_size=32, rounding_mode=rounding_mode)
    data_deq = py_dequantize_mx4(data_q, group_size=32)
    return data_deq.to(torch.bfloat16)


class GoldenSubGraph(torch.nn.Module):
    def __init__(self, w, dp, up, mx4_up_mode=False):
        super(GoldenSubGraph, self).__init__()
        self.mx4_up_mode = mx4_up_mode
        self.down_proj = torch.nn.Linear(dp.shape[0], dp.shape[1], bias=False)
        self.down_proj.weight.data = dp.transpose(1, 0)
        self.up_proj = torch.nn.Linear(up.shape[0], up.shape[1], bias=False)
        self.up_proj.weight.data = up.transpose(1, 0)
        self.mx_w = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        self.mx_w.weight.data = w
        if self.mx4_up_mode:
            self.up_proj.weight.data = self.up_proj.weight.data.to(torch.float32)
            self.mx_w.weight.data = self.mx_w.weight.data.to(torch.float32)

    def forward(self, x, x_deq):
        dp_o = self.down_proj(x)
        if not self.mx4_up_mode:
            up_o = self.up_proj(dp_o)
            mx_o = self.mx_w(x_deq)
            return up_o + mx_o, up_o.abs() + mx_o.abs()
        else:
            up_o = self.up_proj(dp_o.to(torch.float32))
            mx_o = self.mx_w(x_deq.to(torch.float32)).to(torch.float32)
            out = (up_o + mx_o).to(torch.bfloat16)
            tol_basis = up_o.abs() + mx_o.abs()
            return out, tol_basis


class TestSvdQuant(unittest.TestCase):
    def test_all_exports_bound(self):
        # Every name advertised in __all__ must be bound on the module,
        # otherwise `from amct_ops.svd_quant import svd_quant` / `import *`
        # raise ImportError/AttributeError (#299).
        import amct_ops.svd_quant as svd_pkg

        for name in svd_pkg.__all__:
            self.assertTrue(hasattr(svd_pkg, name), name)

    def test_svd_quant(self):
        for shape in SVD_QUANT_TEST_CASES:
            test_name = f"{shape}"
            with self.subTest(msg=test_name, shape=shape):
                self.__run_svd_quant(shape)

    def test_svd_quant_rounding_modes(self):
        for shape in ROUNDING_MODE_TEST_CASES:
            for rounding_mode in (1, 2):
                test_name = f"{shape} rounding_mode={rounding_mode}"
                with self.subTest(
                    msg=test_name, shape=shape, rounding_mode=rounding_mode
                ):
                    self.__run_svd_quant(shape, rounding_mode)
            test_name = f"{shape} rounding_mode=default"
            with self.subTest(msg=test_name, shape=shape, rounding_mode=None):
                self.__run_svd_quant(shape, None)

    def test_rounding_mode_changes_output_prefill(self):
        # Zero up-projection weights reduce the output to the mx term, whose
        # fp4 activation quantization is controlled by roundingMode. With a
        # non-zero up term (O(10^5)) the mode effect on the mx term
        # (O(fp4 ULP)) drowns in the bf16 ULP of the dominant sum, so the
        # mode wiring can only be observed with the up term suppressed.
        bs, m, n, k, rank = (1, 32, 2048, 2048, 128)  # m > 16: prefill subkernel
        np.random.seed(0)
        x = torch.tensor(np.random.uniform(-10, 10, (bs, m, k)), dtype=torch.bfloat16)
        w = torch.tensor(np.random.uniform(-10, 10, (n, k)), dtype=torch.bfloat16)
        dp = torch.tensor(
            np.random.uniform(-10, 10, (k, rank)), dtype=torch.bfloat16
        ).npu()
        up = torch.zeros((rank, n), dtype=torch.bfloat16).npu()
        w_quant, scale = torch_npu.npu_dynamic_mx_quant(
            w.npu(), block_size=32, round_mode="round"
        )
        out_floor = torch.ops.amct.svd_quant(x.npu(), w_quant, scale, dp, up, 1)
        out_even = torch.ops.amct.svd_quant(x.npu(), w_quant, scale, dp, up, 2)
        n_diff = int((out_floor != out_even).sum())
        self.assertGreater(
            n_diff, 0, "roundingMode has no effect on the prefill output"
        )

    def test_rounding_mode_changes_output_decode(self):
        # The mode-sensitivity of an input row is rare for U(-10, 10) data:
        # the floor/even scales differ only when a 32-element block max falls
        # into (6, 8), i.e. close enough below the exponent boundary for the
        # even-mode +0x1F mantissa bias to carry over (~0.08% of blocks, so a
        # random single-row input is usually mode-inert -- the original m=1
        # test row was, see device validation round 3). Pin the input to a
        # row proven mode-sensitive for this seed and data: prefill row 11 is
        # the only sensitive row of the (1, 32, 2048) tensor below (1822/2048
        # output elements differ between modes on device); slicing it out
        # keeps every other input identical to the prefill case. Covers both
        # the folded single-row decode path (m == 1) and the multi-row decode
        # path (1 < m <= 16).
        bs, m, n, k, rank = (1, 32, 2048, 2048, 128)
        np.random.seed(0)
        x = torch.tensor(np.random.uniform(-10, 10, (bs, m, k)), dtype=torch.bfloat16)
        w = torch.tensor(np.random.uniform(-10, 10, (n, k)), dtype=torch.bfloat16)
        dp = torch.tensor(
            np.random.uniform(-10, 10, (k, rank)), dtype=torch.bfloat16
        ).npu()
        up = torch.zeros((rank, n), dtype=torch.bfloat16).npu()
        w_quant, scale = torch_npu.npu_dynamic_mx_quant(
            w.npu(), block_size=32, round_mode="round"
        )
        for rows in ([11], [11, 0]):
            with self.subTest(rows=rows):
                xs = x[:, rows, :].npu()
                out_floor = torch.ops.amct.svd_quant(xs, w_quant, scale, dp, up, 1)
                out_even = torch.ops.amct.svd_quant(xs, w_quant, scale, dp, up, 2)
                n_diff = int((out_floor != out_even).sum())
                self.assertGreater(
                    n_diff,
                    0,
                    f"roundingMode has no effect on the decode output (rows={rows})",
                )
        out_floor = torch.ops.amct.svd_quant(x.npu(), w_quant, scale, dp, up, 1)
        out_even = torch.ops.amct.svd_quant(x.npu(), w_quant, scale, dp, up, 2)
        n_diff = int((out_floor != out_even).sum())
        self.assertGreater(n_diff, 0, "roundingMode has no effect on the decode output")

    def __run_svd_quant(self, shape, rounding_mode=1):
        bs, seq_len, n, k, rank = shape
        a_shape = (bs, seq_len, k)
        w_shape = (n, k)
        dp_shape = (k, rank)
        up_shape = (rank, n)

        np.random.seed(0)

        x = torch.tensor(np.random.uniform(-10, 10, a_shape), dtype=torch.bfloat16)
        w = torch.tensor(np.random.uniform(-10, 10, w_shape), dtype=torch.bfloat16)
        dp = torch.tensor(
            np.random.uniform(-10, 10, dp_shape), dtype=torch.bfloat16
        ).npu()
        up = torch.tensor(
            np.random.uniform(-10, 10, up_shape), dtype=torch.bfloat16
        ).npu()

        # Golden Graph
        x_deq = quantize(x, 1 if rounding_mode is None else rounding_mode)
        w_deq = quantize(w)
        golden_model = GoldenSubGraph(w_deq.npu(), dp, up, True)
        golden_out, tol_basis = golden_model(x.npu(), x_deq.npu())
        np_golden_out = golden_out.cpu().float().detach().numpy()
        np_tol_basis = tol_basis.cpu().float().detach().numpy()

        # SVDQuant Graph
        w_quant, scale = torch_npu.npu_dynamic_mx_quant(
            w.npu(), block_size=32, round_mode="round"
        )

        if rounding_mode is None:
            svd_quant_out = torch.ops.amct.svd_quant(x.npu(), w_quant, scale, dp, up)
        else:
            svd_quant_out = torch.ops.amct.svd_quant(
                x.npu(), w_quant, scale, dp, up, rounding_mode
            )
        np_svd_out = svd_quant_out.cpu().float().detach().numpy()
        # Per-element tolerance with three components:
        #  - 1e-2 floor: tight bound for elements with small terms;
        #  - 1e-2 * (|up_o| + |mx_o|): relative to the element's own terms;
        #  - 3e-2 * row_scale (typical |up_o|+|mx_o| across the row): intrinsic
        #    noise floor of any bf16-pipeline implementation. dp_o is computed
        #    in bf16 (also in the golden itself), so its rounding noise scales
        #    with the INTERMEDIATE magnitudes (dp_o ~ O(10^3), summed over
        #    R terms), not with the output value. At cancellation points the
        #    output is near zero while this noise stays O(10^2); measured
        #    divergence between two independent correct implementations reaches
        #    ~1.4-2% of the row-typical scale, hence the 3% margin.
        row_scale = np_tol_basis.mean(axis=-1, keepdims=True)
        allowed = 1e-2 + 1e-2 * np_tol_basis + 3e-2 * row_scale
        ratio = np.abs(np_svd_out - np_golden_out) / allowed
        self.assertTrue(np.all(ratio <= 1.0), f"max tolerance ratio {ratio.max():.3f}")


if __name__ == '__main__':
    unittest.main()
