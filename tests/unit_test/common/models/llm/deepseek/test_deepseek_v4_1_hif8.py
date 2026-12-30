# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    QuantSpec,
    build_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.shard_writer import (
    build_logical_weight_map,
    write_converted_shards,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
    inspect_source_checkpoint,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
    attach_weight_conversion_jobs,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    FP32,
)
from amct_pytorch.common.models.llm.deepseek.deepseek_v4_1.deepseekv4_1 import (
    DeepseekV41,
)
from amct_pytorch.quantization.dtypes import hifp_impl
from amct_pytorch.quantization.dtypes.hifp_impl import (
    HIF8_WEIGHT_SCOPE,
    hif8_pack,
    is_native_hifloat8_cast_available,
)

SHARD = "model.safetensors"
GROUPS, RANK, COLUMNS = 2, 32, 64
WO_A, PLAIN = "layers.0.attn.wo_a", "layers.0.attn.wq_a"
UNSELECTED = "layers.0.attn.wkv"
UNTOUCHED = "layers.0.attn.norm.weight"

requires_hifloat8_npu = pytest.mark.skipif(
    not is_native_hifloat8_cast_available(),
    reason="HiFloat8 pack requires native HiFloat8 cast support in torch_npu",
)


@pytest.fixture
def fake_hifloat8_cast(monkeypatch):
    import torch_npu

    def cast(tensor, dtype, **kwargs):
        return tensor.float().abs().clamp(max=127).to(torch.uint8)

    monkeypatch.setattr(hifp_impl, "is_native_hifloat8_cast_available", lambda: True)
    monkeypatch.setattr(torch_npu, "npu_dtype_cast", cast, raising=False)
    monkeypatch.setattr(torch_npu, "hifloat8", object(), raising=False)
    monkeypatch.setattr(torch.Tensor, "npu", lambda self, *a, **k: self, raising=False)


@pytest.mark.npu
@requires_hifloat8_npu
def test_hif8_pack_round_trips_on_npu():
    import torch_npu

    weight = torch.randn(8, 64) * torch.arange(1, 9).view(-1, 1)
    codes, scale = hif8_pack(weight)
    decoded = torch_npu.npu_dtype_cast(
        codes.npu(), torch.float32, input_dtype=torch_npu.hifloat8
    ).cpu()
    peak = decoded.abs().amax(dim=1)
    assert torch.allclose(peak, torch.full((8,), HIF8_WEIGHT_SCOPE), rtol=0.1)
    assert torch.allclose(decoded * scale, weight, rtol=0.1, atol=1e-3)


def test_hif8_pack_returns_codes_and_row_scales(fake_hifloat8_cast):
    weight = torch.randn(8, 64) * torch.arange(1, 9).view(-1, 1)
    codes, scale = hif8_pack(weight)

    assert codes.dtype == torch.uint8 and codes.shape == weight.shape
    assert scale.dtype == torch.float32 and scale.shape == (8, 1)
    expected = weight.abs().amax(dim=1, keepdim=True) / HIF8_WEIGHT_SCOPE
    assert torch.allclose(scale, expected)


def test_hif8_pack_rejects_non_2d_input():
    with pytest.raises(RuntimeError, match="2-D"):
        hif8_pack(torch.ones(4))


def test_hif8_pack_rejects_non_uint8_codes(fake_hifloat8_cast, monkeypatch):
    import torch_npu

    monkeypatch.setattr(torch_npu, "npu_dtype_cast", lambda t, d, **k: t)
    with pytest.raises(RuntimeError, match="uint8"):
        hif8_pack(torch.ones(2, 2))


def test_hif8_pack_requires_native_cast(monkeypatch):
    monkeypatch.setattr(hifp_impl, "is_native_hifloat8_cast_available", lambda: False)
    with pytest.raises(RuntimeError, match="torch_npu"):
        hif8_pack(torch.ones(2, 2))


def _block_fp8(rows, columns=COLUMNS):
    weight = torch.ones((rows, columns), dtype=torch.float8_e4m3fn)
    scale = torch.full((rows // 32, columns // 32), 127, dtype=torch.uint8)
    return weight, scale.view(torch.float8_e8m0fnu)


def _fp8_source_layout():
    return ConfigSourceLayout(
        {
            "version": 1,
            "weights": [
                {
                    "pattern": "layers.*.attn.*.weight",
                    "role": "mla",
                    "format": {
                        "type": "block_fp8",
                        "block_shape": [32, 32],
                        "scale_encoding": "UE8M0",
                    },
                    "aux": {"block_scale": "{module}.scale"},
                }
            ],
        }
    )


def _hif8_model(tmp_path, selected=(PLAIN, WO_A), groups=GROUPS):
    model = DeepseekV41.__new__(DeepseekV41)
    selection = DeploySelection(
        tuple(QuantLayerRule(name, QuantSpec("hifp", 8, 8)) for name in selected)
    )
    model.args = SimpleNamespace(
        model_name="deepseek_v4_1",
        deploy_platform="ascend950",
        quant_dtype="hifp",
        deploy_selection=selection,
    )
    model.model_path, model.output_dir = tmp_path / "model", tmp_path / "output"
    model.model_path.mkdir()
    model.output_dir.mkdir()
    model.config = {
        "text_config": {"o_groups": groups, "o_lora_rank": RANK},
        "quantization_config": {"quant_method": "fp8"},
    }
    (model.model_path / "config.json").write_text(json.dumps(model.config))

    tensors = {UNTOUCHED: torch.ones(COLUMNS, dtype=torch.bfloat16)}
    for name in (PLAIN, WO_A, UNSELECTED):
        weight, scale = _block_fp8(GROUPS * RANK)
        tensors[f"{name}.weight"], tensors[f"{name}.scale"] = weight, scale
    path = model.model_path / SHARD
    save_file(tensors, str(path), metadata={"format": "pt"})
    return model, tensors


def test_generic_hif8_conversion_writes_grouped_wo_a_and_decodes_unselected(
    tmp_path, fake_hifloat8_cast
):
    model, source = _hif8_model(tmp_path)
    source_plan = inspect_source_checkpoint(
        model.model_path, layout_adapter=_fp8_source_layout()
    )
    assert not source_plan.diagnostics
    index_map = dict.fromkeys(source, SHARD)
    selection_map, passthrough_map = build_logical_weight_map(index_map, source_plan)
    plan = build_tensor_deploy_plan(selection_map, model.args.deploy_selection)
    plan = attach_weight_conversion_jobs(
        plan,
        source_plan,
        hifp8_groups=model.hifp8_groups,
        unselected_mxfp4_format=model.unselected_mxfp4_format,
    )
    final_passthrough = {k: ref.shard for k, ref in plan.passthrough_tensors.items()}
    result = write_converted_shards(
        model.model_path,
        model.output_dir,
        plan.weight_conversion_jobs,
        final_passthrough,
        show_progress=False,
    )

    expected_names = {
        f"{PLAIN}.weight",
        f"{PLAIN}.weight_scale",
        f"{WO_A}.weight",
        f"{WO_A}.weight_scale",
        f"{UNSELECTED}.weight",
        UNTOUCHED,
    }
    assert set(result.weight_map) == expected_names
    assert result.quantized_modules == frozenset({PLAIN, WO_A})
    with safe_open(str(model.output_dir / SHARD), framework="pt") as shard:
        assert shard.get_slice(f"{PLAIN}.weight").get_dtype() == "U8"
        assert shard.get_slice(f"{PLAIN}.weight_scale").get_dtype() == "F32"
        assert shard.get_slice(f"{WO_A}.weight").get_shape() == [GROUPS * RANK, COLUMNS]
        scale = shard.get_tensor(f"{WO_A}.weight_scale")
        unselected = shard.get_tensor(f"{UNSELECTED}.weight")
        untouched = shard.get_tensor(UNTOUCHED)
    per_group = scale.view(GROUPS, RANK)
    assert torch.equal(per_group, per_group[0].expand(GROUPS, RANK))
    assert unselected.dtype == torch.bfloat16
    assert torch.equal(unselected, torch.ones_like(unselected))
    assert torch.equal(untouched, source[UNTOUCHED])


def test_generic_hif8_reads_scale_from_another_shard(tmp_path, fake_hifloat8_cast):
    model, _ = _hif8_model(tmp_path, selected=(PLAIN,))
    weight, scale = _block_fp8(GROUPS * RANK)
    other = "model-00002.safetensors"
    save_file({f"{PLAIN}.weight": weight}, str(model.model_path / SHARD))
    save_file(
        {f"{PLAIN}.scale": scale, UNTOUCHED: torch.ones(COLUMNS)},
        str(model.model_path / other),
    )
    weight_map = {f"{PLAIN}.weight": SHARD, f"{PLAIN}.scale": other, UNTOUCHED: other}
    (model.model_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    source_plan = inspect_source_checkpoint(
        model.model_path, layout_adapter=_fp8_source_layout()
    )
    assert not source_plan.diagnostics
    selection_map, _ = build_logical_weight_map(weight_map, source_plan)
    plan = build_tensor_deploy_plan(selection_map, model.args.deploy_selection)
    plan = attach_weight_conversion_jobs(
        plan, source_plan, hifp8_groups=model.hifp8_groups
    )
    final_passthrough = {k: ref.shard for k, ref in plan.passthrough_tensors.items()}
    result = write_converted_shards(
        model.model_path,
        model.output_dir,
        plan.weight_conversion_jobs,
        final_passthrough,
        show_progress=False,
    )

    assert result.weight_map == {
        f"{PLAIN}.weight": SHARD,
        f"{PLAIN}.weight_scale": SHARD,
        UNTOUCHED: other,
    }
    with safe_open(str(model.output_dir / SHARD), framework="pt") as shard:
        assert shard.get_slice(f"{PLAIN}.weight").get_dtype() == "U8"
        assert shard.get_slice(f"{PLAIN}.weight_scale").get_dtype() == "F32"
    with safe_open(str(model.output_dir / other), framework="pt") as shard:
        assert set(shard.keys()) == {UNTOUCHED}


def test_hif8_groups_and_unselected_mxfp4_policy(tmp_path):
    model, _ = _hif8_model(tmp_path)
    assert model.unselected_mxfp4_format is FP32
    assert model.hifp8_groups(WO_A, (GROUPS * RANK, COLUMNS)) == GROUPS
    assert model.hifp8_groups(PLAIN, (GROUPS * RANK, COLUMNS)) == 1

    model.config["text_config"]["o_groups"] = GROUPS + 1
    with pytest.raises(ValueError, match="o_groups \\* o_lora_rank"):
        model.hifp8_groups(WO_A, (GROUPS * RANK, COLUMNS))


@pytest.mark.parametrize("value", [None, "2"])
def test_hif8_groups_rejects_invalid_o_groups(tmp_path, value):
    model, _ = _hif8_model(tmp_path)
    model.config["text_config"]["o_groups"] = value

    with pytest.raises(ValueError, match="integer 'o_groups'"):
        model.hifp8_groups(WO_A, (GROUPS * RANK, COLUMNS))


def test_validate_deploy_args_accepts_hifp_tensor_deploy(tmp_path):
    model, _ = _hif8_model(tmp_path)
    model.args.granularity = "tensor"
    model.args.quant_layers_config = None
    model.args.deploy_selection = DeploySelection(
        (QuantLayerRule(PLAIN, QuantSpec("hifp", 8, 8)),)
    )
    DeepseekV41.validate_deploy_args(model.args)
    assert model.args.quant_dtype == "hifp"
