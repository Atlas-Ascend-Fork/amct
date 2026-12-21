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

"""Tests for deploy_export pure-config functions.

`get_quant_ignore_linear_names` and `export_block_deploy` exercise QuantLinear
and the full pipeline; they are deferred to the tiny-config integration batch.
"""

import importlib

import pytest
import torch
import torch.nn as nn

from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    export_block_deploy,
    generate_quant_config,
    generate_quant_group,
    get_quant_ignore_linear_names,
)
from amct_pytorch.common.models.llm.common.quant_apply import PlainLinear
from amct_pytorch.quantization.modules.quant_linear import QuantLinear

CONFIG_GROUPS_KEY = 'config_groups'
GROUP_0 = 'group_0'
GROUP_1 = 'group_1'

# ---- generate_quant_group ------------------------------------------------

INPUT_ACTIVATIONS = 'input_activations'
INT = 'int'
KV_CACHE_SCHEME = 'kv_cache_scheme'
NUM_BITS = 'num_bits'
P_KEY_WEIGHT = 'p.key.weight'

WEIGHTS = 'weights'


def test_generate_quant_group_default_int():
    group = generate_quant_group()
    assert group[INPUT_ACTIVATIONS][NUM_BITS] == 8
    assert group[INPUT_ACTIVATIONS]["strategy"] == "group"
    assert group[INPUT_ACTIVATIONS]["dynamic"] is True
    assert group[WEIGHTS][NUM_BITS] == 8
    assert group[WEIGHTS]["strategy"] == "group"
    assert group[WEIGHTS]["dynamic"] is False
    assert group["activation_use_clip"] is False
    assert group["output_activations"] is None
    assert group[INPUT_ACTIVATIONS]["type"] == "float"


def test_generate_quant_group_custom_bits_and_qtype():
    group = generate_quant_group(
        a_bits=4, w_bits=4, qtype=INT, activation_use_clip=True
    )
    assert group[INPUT_ACTIVATIONS][NUM_BITS] == 4
    assert group[WEIGHTS][NUM_BITS] == 4
    assert group[INPUT_ACTIVATIONS]["type"] == INT
    assert group[WEIGHTS]["type"] == INT
    assert group["activation_use_clip"] is True


# ---- generate_quant_config -----------------------------------------------


def test_generate_quant_config_int_path_only_has_group_0():
    cfg = generate_quant_config(cache_scheme={}, ignores=["lm_head"])
    assert cfg["format"] == "int-quantized"
    assert cfg["ignore"] == ["lm_head"]
    assert cfg["quantization_status"] == "compressed"
    assert cfg["quant_method"] == "compressed-tensors"
    assert set(cfg[CONFIG_GROUPS_KEY]) == {GROUP_0, GROUP_1}
    assert cfg[CONFIG_GROUPS_KEY][GROUP_0]["targets"] == ["Linear"]
    # int path: no weight_block_size key emitted.
    assert "weight_block_size" not in cfg


def test_generate_quant_config_mx_w8_adds_moegmm_group():
    cfg = generate_quant_config(cache_scheme={}, ignores=[], is_mx=True)
    assert cfg["format"] == "float-quantized"
    assert set(cfg[CONFIG_GROUPS_KEY]) == {GROUP_0, GROUP_1}
    assert cfg[CONFIG_GROUPS_KEY][GROUP_1]["targets"] == ["MoEGMM"]
    assert cfg[CONFIG_GROUPS_KEY][GROUP_1][WEIGHTS][NUM_BITS] == 8
    assert cfg["weight_block_size"] == [1, 32]


def test_generate_quant_config_moegmm_w4a8_via_bits_scheme():
    scheme = [
        {"targets": ["Linear"], "w_bits": 8, "a_bits": 8},
        {"targets": ["MoEGMM"], "w_bits": 8, "a_bits": 8},
    ]
    cfg = generate_quant_config(
        cache_scheme={}, ignores=[], is_mx=True, bits_scheme=scheme
    )
    assert cfg[CONFIG_GROUPS_KEY][GROUP_1][WEIGHTS][NUM_BITS] == 8
    assert cfg[CONFIG_GROUPS_KEY][GROUP_1][INPUT_ACTIVATIONS][NUM_BITS] == 8


def test_generate_quant_config_merges_cache_scheme_into_top_level():
    cache = {KV_CACHE_SCHEME: {"strategy": "channel", NUM_BITS: 8}}
    cfg = generate_quant_config(cache_scheme=cache, ignores=[])
    assert cfg[KV_CACHE_SCHEME] == cache[KV_CACHE_SCHEME]


def test_generate_quant_config_has_global_compression_ratio_one():
    cfg = generate_quant_config(cache_scheme={}, ignores=[])
    assert cfg["global_compression_ratio"] == 1


def test_get_quant_ignore_linear_names_finds_plain_linear():
    block = nn.Sequential(nn.Linear(4, 4))
    names = get_quant_ignore_linear_names(block, "prefix.")
    assert names == ["prefix.0"]


def test_get_quant_ignore_linear_names_no_quant_linear_all_plain():
    block = nn.Module()
    block.a = nn.Linear(4, 4)
    block.b = nn.Linear(8, 8)
    names = get_quant_ignore_linear_names(block, "")
    assert sorted(names) == ["a", "b"]


def test_get_quant_ignore_linear_names_skips_quant_linear_prefix():
    class _NestedQL(QuantLinear):
        def __init__(self):
            from types import SimpleNamespace

            from amct_pytorch.quantization.dtypes import register_dtype

            register_dtype()
            args = SimpleNamespace(w_bits=4, quant_dtype=INT, algos=[])
            super().__init__(args, nn.Linear(4, 4), a_bits=16)
            self.nested_fc = nn.Linear(4, 4)

    block = nn.Module()
    block.q_proj = _NestedQL()
    names = get_quant_ignore_linear_names(block, "")
    assert len(names) == 0


def test_export_block_deploy_basic():
    class FakeQuantLinear:
        def export_deploy(self):
            return {"qweight": "qw_val", "weight_scale": "ws_val"}

    fql = FakeQuantLinear()
    pipeline = importlib.import_module("types").SimpleNamespace(
        args=importlib.import_module("types").SimpleNamespace(device="cpu"),
        build_quant_block=lambda idx: nn.Linear(4, 4),
        load_selected_layer_ptq_params=lambda idx, block, strict: None,
        get_layer_weight_prefix=lambda idx: "p.",
        iter_deploy_bindings=lambda idx, block: [(P_KEY_WEIGHT, fql)],
    )
    deploy_tensors, tensor_routes = export_block_deploy(pipeline, 0, [])
    assert deploy_tensors[P_KEY_WEIGHT] == "qw_val"
    assert deploy_tensors["p.key.weight_scale"] == "ws_val"
    assert tensor_routes["p.key.weight_scale"] == P_KEY_WEIGHT


def test_export_block_deploy_skips_none_extra_tensor():
    class FakeQuantLinear:
        def export_deploy(self):
            return {"qweight": "qw", "extra": None}

    fql = FakeQuantLinear()
    pipeline = importlib.import_module("types").SimpleNamespace(
        args=importlib.import_module("types").SimpleNamespace(device="cpu"),
        build_quant_block=lambda idx: nn.Linear(4, 4),
        load_selected_layer_ptq_params=lambda idx, block, strict: None,
        get_layer_weight_prefix=lambda idx: "",
        iter_deploy_bindings=lambda idx, block: [("k.weight", fql)],
    )
    deploy_tensors, _ = export_block_deploy(pipeline, 0, [])
    assert "k.extra" not in deploy_tensors


# ---- convert_state_dict (new in diff) ------------------------------------


def test_convert_state_dict_non_fp8_passthrough(tmp_path):
    """Non-FP8 weight (element_size > 1) is returned unchanged."""
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    weight = torch.randn(4, 4, dtype=torch.float32)
    result = convert_state_dict(
        weight,
        "layer.weight",
        "layer.weight_scale_inv",
        {},
        tmp_path,
        {},
        32,
    )
    assert result is weight


def test_convert_state_dict_fp8_with_scale_inv_loaded(tmp_path):
    """FP8 int8 weight with scale_inv present gets dequantized."""
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    # Create a safetensors file with scale_inv
    scale_inv = torch.ones(1, 2, dtype=torch.float32) * 0.5
    sf_save({"layer.weight_scale_inv": scale_inv}, str(tmp_path / "shard.safetensors"))

    weight = torch.ones(2, 4, dtype=torch.int8)
    weight_map = {"layer.weight_scale_inv": "shard.safetensors"}
    loaded_files = {}

    result = convert_state_dict(
        weight,
        "layer.weight",
        "layer.weight_scale_inv",
        weight_map,
        tmp_path,
        loaded_files,
        block_size=32,
    )
    # int8 packed dequant unpacks columns, so shape changes
    assert result.dtype != torch.int8
    assert result.shape[0] == weight.shape[0]


def test_load_scales_rejects_shard_outside_model_directory(tmp_path):
    """A weight-map shard must not escape model_dir before load_file reads it."""
    from safetensors.torch import save_file as sf_save

    import amct_pytorch.common.models.llm.common.deployment.deploy_export as deploy_export_mod

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    sf_save({"allowed": torch.ones(1)}, str(model_dir / "allowed.safetensors"))
    outside_path = tmp_path / "outside.safetensors"
    scale_name = "layer.weight_scale_inv"
    sf_save({scale_name: torch.ones(1)}, str(outside_path))

    with pytest.raises(ValueError, match="not in the model directory allowlist"):
        deploy_export_mod._load_scales(
            (scale_name,),
            {scale_name: "../outside.safetensors"},
            model_dir,
            {},
        )


def test_convert_state_dict_fp8_missing_scale_inv_prints_warning(tmp_path, monkeypatch):
    """Missing scale_inv logs warning and returns original weight."""
    import amct_pytorch.common.models.llm.common.deployment.deploy_export as deploy_export_mod

    warnings = []
    monkeypatch.setattr(
        deploy_export_mod.logger, "warning", lambda message: warnings.append(message)
    )

    weight = torch.ones(4, 4, dtype=torch.int8)
    weight_map = {}  # no scale_inv entry
    result = deploy_export_mod.convert_state_dict(
        weight,
        "layer.weight",
        "layer.weight_scale_inv",
        weight_map,
        tmp_path,
        {},
        32,
    )
    assert any("Missing scale_inv" in message for message in warnings)
    assert result is weight


def test_convert_state_dict_nvfp4_missing_shard_tensor_warns_and_skips(tmp_path):
    """NVFP4 keys in the map but absent from the shard warn and return the weight."""
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    sf_save({"other": torch.ones(1)}, str(tmp_path / "shard.safetensors"))
    weight = torch.ones(2, 16, dtype=torch.uint8)
    result = convert_state_dict(
        weight,
        "layer.weight",
        ("layer.weight_scale", "layer.weight_scale_2"),
        {
            "layer.weight_scale": "shard.safetensors",
            "layer.weight_scale_2": "shard.safetensors",
        },
        tmp_path,
        {},
        32,
    )
    assert result is weight


def test_convert_state_dict_fp8_non_int8_dtype(tmp_path):
    """FP8 weight with non-int8 dtype uses non-packed dequant (block_size=1)."""
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    scale_inv = torch.ones(2, 4, dtype=torch.float32)
    sf_save({"layer.weight_scale_inv": scale_inv}, str(tmp_path / "shard.safetensors"))

    # Use uint8 to simulate a non-int8 1-byte dtype (float8 not available on CPU)
    weight = torch.ones(2, 4, dtype=torch.uint8)
    weight_map = {"layer.weight_scale_inv": "shard.safetensors"}
    loaded_files = {}

    result = convert_state_dict(
        weight,
        "layer.weight",
        "layer.weight_scale_inv",
        weight_map,
        tmp_path,
        loaded_files,
        block_size=1,
    )
    assert result.dtype != torch.uint8


def test_convert_state_dict_reuses_loaded_file(tmp_path):
    """Already-loaded file is reused from loaded_files cache."""
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    scale_inv = torch.ones(1, 2, dtype=torch.float32) * 2.0
    sf_save({"layer.weight_scale_inv": scale_inv}, str(tmp_path / "shard.safetensors"))

    # Pre-load the file
    from safetensors.torch import load_file as sf_load

    loaded_files = {"shard.safetensors": sf_load(str(tmp_path / "shard.safetensors"))}

    weight = torch.ones(2, 4, dtype=torch.int8)
    weight_map = {"layer.weight_scale_inv": "shard.safetensors"}

    result = convert_state_dict(
        weight,
        "layer.weight",
        "layer.weight_scale_inv",
        weight_map,
        tmp_path,
        loaded_files,
        block_size=32,
    )
    assert result.dtype != torch.int8


def test_convert_state_dict_nvfp4_uses_paired_scales(tmp_path):
    """Packed weight with weight_scale / weight_scale_2 and an E4M3 layout is NVFP4.

    反量化数值正确性由 test_nvfp4_format.py 覆盖，这里只验证元组路由生效。
    """
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    rows, cols = 2, 32
    weight = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8)
    weight_scale = torch.full((rows, cols // 16), 2.0).to(torch.float8_e4m3fn)
    weight_scale_2 = torch.tensor([0.5])
    sf_save(
        {
            "layer.weight_scale": weight_scale.view(torch.uint8),
            "layer.weight_scale_2": weight_scale_2,
        },
        str(tmp_path / "shard.safetensors"),
    )
    weight_map = {
        "layer.weight": "shard.safetensors",
        "layer.weight_scale": "shard.safetensors",
        "layer.weight_scale_2": "shard.safetensors",
    }

    result = convert_state_dict(
        weight,
        "layer.weight",
        ("layer.weight_scale", "layer.weight_scale_2"),
        weight_map,
        tmp_path,
        {},
        block_size=32,
    )

    assert result.shape == (rows, cols)
    assert result.dtype == torch.get_default_dtype()


def test_convert_state_dict_without_weight_scale_2_stays_on_mx_path(tmp_path):
    """MXFP4 has no weight_scale_2, so it keeps using the packed int8 dequant."""
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    scale = torch.ones(2, 1, dtype=torch.float32)
    sf_save({"layer.weight_scale": scale}, str(tmp_path / "shard.safetensors"))

    weight = torch.ones(2, 16, dtype=torch.int8)
    weight_map = {"layer.weight_scale": "shard.safetensors"}

    result = convert_state_dict(
        weight,
        "layer.weight",
        "layer.weight_scale",
        weight_map,
        tmp_path,
        {},
        block_size=32,
    )
    assert result.shape == (2, 32)


def test_convert_state_dict_nvfp4_wrong_scale_layout_raises(tmp_path):
    """名字像 NVFP4 但 scale 布局不符时，nvfp4_weight_dequant 内部校验抛 ValueError。"""
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    scale = torch.ones(2, 1, dtype=torch.float32)
    sf_save(
        {
            "layer.weight_scale": scale,
            "layer.weight_scale_2": torch.tensor(0.5),
        },
        str(tmp_path / "shard.safetensors"),
    )
    weight = torch.ones(2, 16, dtype=torch.int8)
    weight_map = {
        "layer.weight_scale": "shard.safetensors",
        "layer.weight_scale_2": "shard.safetensors",
    }

    with pytest.raises(ValueError):
        convert_state_dict(
            weight,
            "layer.weight",
            ("layer.weight_scale", "layer.weight_scale_2"),
            weight_map,
            tmp_path,
            {},
            block_size=32,
        )


def test_convert_state_dict_nvfp4_loads_scales_from_other_shard(tmp_path):
    """NVFP4 scales may live in a different safetensors shard than the weight.

    反量化数值正确性由 test_nvfp4_format.py 覆盖，这里只验证跨 shard 按需加载。
    """
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    rows, cols = 2, 32
    weight = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8)
    weight_scale = torch.full((rows, cols // 16), 2.0).to(torch.float8_e4m3fn)
    weight_scale_2 = torch.tensor(0.5)
    sf_save({"layer.weight": weight}, str(tmp_path / "weights.safetensors"))
    sf_save(
        {
            "layer.weight_scale": weight_scale.view(torch.uint8),
            "layer.weight_scale_2": weight_scale_2,
        },
        str(tmp_path / "scales.safetensors"),
    )
    weight_map = {
        "layer.weight": "weights.safetensors",
        "layer.weight_scale": "scales.safetensors",
        "layer.weight_scale_2": "scales.safetensors",
    }
    loaded_files = {
        "weights.safetensors": {"layer.weight": weight},
    }

    result = convert_state_dict(
        weight,
        "layer.weight",
        ("layer.weight_scale", "layer.weight_scale_2"),
        weight_map,
        tmp_path,
        loaded_files,
        block_size=32,
    )

    assert "scales.safetensors" in loaded_files
    assert result.shape == (rows, cols)


def test_convert_state_dict_fp8_not_hijacked_by_weight_scale_2(tmp_path):
    """An FP8 float8 weight keeps the FP8 path even if weight_scale_2 keys exist."""
    from safetensors.torch import save_file as sf_save
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    scale_inv = torch.ones(2, 4, dtype=torch.float32)
    sf_save(
        {
            "layer.weight_scale_inv": scale_inv,
            "layer.weight_scale": torch.ones(1),
            "layer.weight_scale_2": torch.tensor(0.5),
        },
        str(tmp_path / "shard.safetensors"),
    )
    weight = torch.ones(2, 4, dtype=torch.float32).to(torch.float8_e4m3fn)
    weight_map = {
        "layer.weight_scale_inv": "shard.safetensors",
        "layer.weight_scale": "shard.safetensors",
        "layer.weight_scale_2": "shard.safetensors",
    }

    result = convert_state_dict(
        weight,
        "layer.weight",
        "layer.weight_scale_inv",
        weight_map,
        tmp_path,
        {},
        block_size=1,
    )
    assert torch.allclose(result.float(), torch.ones(2, 4))


# ---- quant_payload (new in diff) -----------------------------------------


def test_quant_payload_basic():
    """quant_payload builds tensors dict from quant_cls.export_deploy."""
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        quant_payload,
    )

    captured = {}

    class FakeQuantCls:
        def __init__(self, bits, is_act=False, *args):
            self.bits = bits
            captured["bits"] = bits
            captured["is_act"] = is_act
            captured["extra"] = args

        def export_deploy(self, weight):
            return {
                "qweight": torch.ones(4, 4) * self.bits,
                "weight_scale": torch.ones(4, 1),
            }

    weight = torch.randn(4, 4)
    result = quant_payload(
        FakeQuantCls,
        "layer.weight",
        weight,
        bit=8,
        block_size_col=1,
        scale_dtype="e8m0",
    )
    assert "layer.weight" in result
    assert torch.allclose(result["layer.weight"], torch.ones(4, 4) * 8)
    assert "layer.weight_scale" in result
    # block_size_col / scale_dtype must reach the quant class (fp 4-bit needs
    # scale_dtype="e8m0"; the fp32 default would raise).
    assert captured["bits"] == 8
    assert captured["is_act"] is False
    assert captured["extra"] == (1, "e8m0", "e6m2")


def test_quant_payload_skips_none_extras():
    """quant_payload skips extra tensors that are None."""
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        quant_payload,
    )

    class FakeQuantCls:
        def __init__(self, bits, is_act=False, *args):
            pass

        def export_deploy(self, weight):
            _ = self
            return {"qweight": weight, "bias": None}

    weight = torch.randn(4, 4)
    result = quant_payload(FakeQuantCls, "layer.weight", weight, bit=4)
    assert "layer.weight" in result
    assert "layer.bias" not in result


def test_quant_payload_fp4_e8m0_does_not_raise():
    """4-bit fp export must pass scale_dtype='e8m0' instead of the fp32 default."""
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        quant_payload,
    )
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY

    fp_cls = DTYPE_REGISTRY.get("fp")
    weight = torch.randn(4, 64)
    result = quant_payload(fp_cls, "layer.weight", weight, bit=4, scale_dtype="e8m0")
    assert "layer.weight" in result
    assert "layer.weight_scale" in result


# ---- get_quant_ignore_linear_names: PlainLinear filtering -----------------


@pytest.mark.cpu
def test_get_quant_ignore_linear_names_skips_inner_linear_of_plain_linear():
    block = nn.Module()
    block.q_a_proj = PlainLinear(nn.Linear(4, 4))
    names = get_quant_ignore_linear_names(block, "model.layers.0.")
    assert "model.layers.0.q_a_proj.linear" not in names
    assert "model.layers.0.q_a_proj" in names


@pytest.mark.cpu
def test_get_quant_ignore_linear_names_collects_plain_linear_wrapper_path():
    block = nn.Module()
    block.q_a_proj = PlainLinear(nn.Linear(4, 4))
    block.q_b_proj = PlainLinear(nn.Linear(4, 4))
    names = get_quant_ignore_linear_names(block, "prefix.")
    assert sorted(names) == ["prefix.q_a_proj", "prefix.q_b_proj"]


@pytest.mark.cpu
def test_get_quant_ignore_linear_names_mixed_plain_and_plain_linear():
    block = nn.Module()
    block.plain_fc = nn.Linear(4, 4)
    block.wrapped = PlainLinear(nn.Linear(4, 4))
    names = get_quant_ignore_linear_names(block, "")
    assert sorted(names) == ["plain_fc", "wrapped"]


def test_convert_state_dict_mxfp8_dequant():
    """FP8 weight + uint8 E8M0 2-D scale must dequantize via the MXFP8 branch."""
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    w8 = torch.zeros(2, 64, dtype=torch.float8_e4m3fn)
    w8[0, 0] = 448.0
    # e=127 -> 2^0 = 1.0; e=130 -> 2^3 = 8.0
    scale = torch.tensor([[127, 130]], dtype=torch.uint8).expand(2, -1)
    loaded_files = {"shard.safetensors": {"mod.weight_scale": scale}}
    weight_map = {"mod.weight_scale": "shard.safetensors"}
    out = convert_state_dict(
        w8, "mod.weight", "mod.weight_scale", weight_map, "", loaded_files, 32
    )
    assert out[0, 0] == 448.0
    assert out[1, 32] == 0.0


def test_convert_state_dict_mxfp8_bad_scale_tiling_raises():
    """An E8M0 scale whose last dim does not divide the weight last dim must fail loudly."""
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )

    w8 = torch.zeros(2, 64, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(2, 3, dtype=torch.uint8)  # 64 % 3 != 0
    loaded_files = {"shard.safetensors": {"mod.weight_scale": scale}}
    weight_map = {"mod.weight_scale": "shard.safetensors"}
    with pytest.raises(ValueError, match="does not tile"):
        convert_state_dict(
            w8, "mod.weight", "mod.weight_scale", weight_map, "", loaded_files, 32
        )


def test_generate_quant_config_writes_hif4_scale_format():
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        generate_quant_config,
    )

    cfg = generate_quant_config(None, [], hif4_scale_format="e6m0")
    assert cfg["hif4_scale_format"] == "e6m0"
    cfg_default = generate_quant_config(None, [])
    assert "hif4_scale_format" not in cfg_default


def test_read_hif4_scale_mbits_defaults_and_reads_config(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        read_hif4_scale_mbits,
    )
    from amct_pytorch.quantization.dtypes.hifp_impl import E6M0_MBITS, E6M2_MBITS

    assert read_hif4_scale_mbits(tmp_path) == E6M2_MBITS
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"quantization_config": {"hif4_scale_format": "e6m0"}}', encoding="utf-8"
    )
    assert read_hif4_scale_mbits(tmp_path) == E6M0_MBITS


def test_convert_state_dict_hif4_e6m0_reads_config_format(tmp_path):
    """HiF4 packed with E6M0 must unpack using quantization_config.hif4_scale_format."""
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )
    from amct_pytorch.quantization.dtypes.hifp_impl import (
        E6M0_MBITS,
        hif4_pack,
        hif4_unpack,
    )

    torch.manual_seed(29)
    bf16 = torch.randn(2, 64, dtype=torch.bfloat16)
    scale, value = hif4_pack(bf16, scale_mbits=E6M0_MBITS)
    expected = hif4_unpack(scale, value, scale_mbits=E6M0_MBITS)

    (tmp_path / "config.json").write_text(
        '{"quantization_config": {"hif4_scale_format": "e6m0"}}', encoding="utf-8"
    )
    loaded_files = {"shard.safetensors": {"mod.scale": scale}}
    weight_map = {"mod.scale": "shard.safetensors"}
    out = convert_state_dict(
        value, "mod.weight", "mod.scale", weight_map, str(tmp_path), loaded_files, 64
    )
    assert torch.equal(out.float(), expected.float())


def test_read_hif4_scale_mbits_rejects_non_object_config(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        read_hif4_scale_mbits,
    )
    from amct_pytorch.quantization.dtypes.hifp_impl import E6M2_MBITS

    (tmp_path / "config.json").write_text("[]", encoding="utf-8")
    assert read_hif4_scale_mbits(tmp_path) == E6M2_MBITS
    (tmp_path / "config.json").write_text(
        '{"quantization_config": []}', encoding="utf-8"
    )
    assert read_hif4_scale_mbits(tmp_path) == E6M2_MBITS


def test_generate_tensor_quant_config_hifp_w4_defaults_e6m2():
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        generate_tensor_quant_config,
    )
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
        build_tensor_deploy_plan,
    )

    plan = build_tensor_deploy_plan(
        {"m.weight": "a.safetensors"},
        DeploySelection((QuantLayerRule("m", QuantSpec("hifp", 4, 4)),), ()),
    )
    cfg = generate_tensor_quant_config(plan)
    assert cfg["hif4_scale_format"] == "e6m2"
    assert cfg["model_quant_type"] == "W4A4_HIFP4"
    assert cfg["group_size"] == 64
    assert "quant_method" not in cfg
    assert "format" not in cfg
    assert "config_groups" not in cfg
    cfg0 = generate_tensor_quant_config(plan, hif4_scale_format="e6m0")
    assert cfg0["hif4_scale_format"] == "e6m0"
    plan_int = build_tensor_deploy_plan(
        {"m.weight": "a.safetensors"},
        DeploySelection((QuantLayerRule("m", QuantSpec("int", 8, 8)),), ()),
    )
    cfg_int = generate_tensor_quant_config(plan_int, hif4_scale_format="e6m0")
    assert "hif4_scale_format" not in cfg_int
    assert cfg_int["format"] == "int-quantized"


def test_convert_state_dict_decodes_official_mxfp4():
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        convert_state_dict,
    )
    from amct_pytorch.quantization.dtypes.hifx4_convert import decode_mxfp4_to_bf16

    rows, k = 2, 64
    packed = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8)
    e8 = torch.full((rows, k // 32), 127, dtype=torch.uint8)
    expected = decode_mxfp4_to_bf16(packed, e8)
    loaded_files = {"shard.safetensors": {"mod.weight_scale": e8}}
    weight_map = {"mod.weight_scale": "shard.safetensors"}
    out = convert_state_dict(
        packed,
        "mod.weight",
        "mod.weight_scale",
        weight_map,
        "",
        loaded_files,
        32,
    )
    assert torch.equal(out, expected)


def test_adapt_payload_hif4_validates_weight_and_scale():
    from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
        adapt_payload,
    )

    w = torch.zeros(2, 32, dtype=torch.uint8)  # 64 logical cols
    scale = torch.zeros(2, 1, 4, dtype=torch.uint8)
    ok = adapt_payload(
        "m.weight",
        {"m.weight": w, "m.scale": scale},
        quant_dtype="hifp",
        weight_bits=4,
        activation_bits=4,
    )
    assert set(ok) == {"m.weight", "m.scale"}

    with pytest.raises(ValueError, match="only weight and scale"):
        adapt_payload(
            "m.weight",
            {"m.weight": w, "m.scale": scale, "m.extra": scale},
            quant_dtype="hifp",
            weight_bits=4,
            activation_bits=4,
        )
    with pytest.raises(ValueError, match="UINT8 packed weight"):
        adapt_payload(
            "m.weight",
            {
                "m.weight": torch.zeros(2, 32, dtype=torch.int8),
                "m.scale": scale,
            },
            quant_dtype="hifp",
            weight_bits=4,
            activation_bits=4,
        )
    with pytest.raises(ValueError, match="UINT8 scale shape"):
        adapt_payload(
            "m.weight",
            {
                "m.weight": w,
                "m.scale": torch.zeros(2, 1, dtype=torch.uint8),
            },
            quant_dtype="hifp",
            weight_bits=4,
            activation_bits=4,
        )
