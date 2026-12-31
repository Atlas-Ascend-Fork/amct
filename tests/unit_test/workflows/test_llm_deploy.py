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
"""Logic tests for LlmDeployWorkflow.

The full `_run_blockwise` requires a real safetensors-backed model dir; we
cover the file-IO and helper logic in isolation.
"""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import load_file, save_file

from amct_pytorch.algorithms.quant import register_algorithms
from amct_pytorch.common.models.llm.common.deploy_contracts import DeployNode
from amct_pytorch.quantization.modules.quant_linear import QuantLinear
from amct_pytorch.quantization.modules.quant_matmul import QuantizedMatmul
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

CONFIG_JSON = "config.json"
GRANULARITY_BLOCK = "block"
SAFETENSORS_INDEX_JSON = "model.safetensors.index.json"
LAYER_WEIGHT = "layer.weight"
MODEL_SAFETENSORS = "model.safetensors"
TMP_DEPLOY_OUT = "/tmp/deploy_out"
FAKE_MODEL = "/fake/model"
MODEL_NAME_QWEN3 = "qwen3"
REST_00000 = "rest_00000.safetensors"
TMP_FAKE = "/tmp/fake"

BIG = 'big'
METADATA_KEY = 'metadata'
MODEL_LAYERS_0_MLP_UP_PROJ_WEIGHT = 'model.layers.0.mlp.up_proj.weight'
QUANTIZATION_CONFIG = 'quantization_config'
KEY_SHARD1_SAFETENSORS = 'shard1.safetensors'
KEY_SUBDIR = 'subdir'
KEY_UNKNOWN_WEIGHT = 'unknown.weight'
STANDARD_BF16_SOURCE_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "amct_pytorch/configs/deploy/common/source_standard_bf16.json"
)


def _make_pipeline_mock(num_layers=2, **overrides):
    """Create a SimpleNamespace pipeline mock with required deploy methods."""
    defaults = {
        "num_layers": num_layers,
        "cache_scheme": lambda: {
            "kv_cache_scheme": {"num_bits": 8, "type": "float"},
            "li_cache_scheme": {"type": "float", "num_bits": 8},
        },
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_workflow(
    model_path=FAKE_MODEL, output_dir=TMP_DEPLOY_OUT, quant_dtype="int8"
):
    workflow = LlmDeployWorkflow.__new__(LlmDeployWorkflow)
    args = SimpleNamespace(
        granularity=GRANULARITY_BLOCK,
        model_name=MODEL_NAME_QWEN3,
        model=model_path,
        quant_dtype=quant_dtype,
        output_dir=output_dir,
    )
    workflow.args = args
    workflow.granularity = args.granularity
    workflow.model_name = args.model_name
    workflow.model_path = args.model
    workflow.quant_dtype = args.quant_dtype
    workflow.output_dir = args.output_dir
    workflow.is_mx = quant_dtype.startswith("mx")
    workflow.is_int = quant_dtype.startswith("int")
    workflow.is_hif = quant_dtype.startswith("hif")
    workflow.pipeline = None
    return workflow


def _tensor_json_args(
    workflow, quant=("model.layers.0.self_attn.o_proj",), ignore=(), tmp_path=None
):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.bit_policy import BitPolicy

    workflow.granularity = workflow.args.granularity = "tensor"
    workflow.args.model_name = "glm5_2"
    workflow.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    workflow.args.deploy_selection = DeploySelection(
        tuple(QuantLayerRule(name, QuantSpec("int", 8, 8)) for name in quant),
        ignore,
    )
    workflow.args.bit_policy = BitPolicy(
        {group: {"w_bits": 8, "a_bits": 8} for group in ("attn-linear", "mlp", "moe")}
    )
    if tmp_path is not None:
        config = {
            "quant_layers": [
                {
                    "pattern": name,
                    "quant_dtype": "int",
                    "w_bits": 8,
                    "a_bits": 8,
                }
                for name in quant
            ],
            "ignore_layers": list(ignore),
        }
        config_path = Path(tmp_path) / "quant_layers_config.json"
        config_path.write_text(json.dumps(config))
        workflow.args.quant_layers_config = str(config_path)


def test_workflow_initializes_plural_safetensors_files_cache():
    args = SimpleNamespace(
        granularity=GRANULARITY_BLOCK,
        quant_target=["mlp"],
        model_name=MODEL_NAME_QWEN3,
        model=FAKE_MODEL,
        quant_dtype="int8",
        output_dir=TMP_DEPLOY_OUT,
        seed=0,
    )

    workflow = LlmDeployWorkflow(args)

    assert workflow.safetensors_files is None


def test_tensor_workflow_init_allows_quant_dtype_none():
    args = SimpleNamespace(
        granularity="tensor",
        quant_target=None,
        model_name="qwen3_6",
        model=FAKE_MODEL,
        quant_dtype=None,
        output_dir=TMP_DEPLOY_OUT,
        seed=0,
    )

    workflow = LlmDeployWorkflow(args)

    assert workflow.deploy_plan is None
    assert workflow.quant_dtype == ""
    assert not workflow.is_mx
    assert not workflow.is_int
    assert not hasattr(workflow, "safetensors_file")


# ---- dtype flag derivation ----------------------------------------------


@pytest.mark.parametrize(
    "dtype,is_mx,is_int,is_hif",
    [
        ("int8", False, True, False),
        ("mxfp8", True, False, False),
        ("hifp8", False, False, True),
    ],
)
def test_quant_dtype_flags_set_correctly(dtype, is_mx, is_int, is_hif):
    wf = _make_workflow(quant_dtype=dtype)
    assert wf.is_mx is is_mx
    assert wf.is_int is is_int
    assert wf.is_hif is is_hif


# ---- _is_weight_file -----------------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        (SAFETENSORS_INDEX_JSON, True),
        ("model-00001-of-00002.safetensors", True),
        (CONFIG_JSON, False),
        ("tokenizer.model", False),
        ("README.md", False),
    ],
)
def test_is_weight_file_recognizes_safetensors_artifacts(name, expected):
    assert LlmDeployWorkflow._is_weight_file(Path(name)) is expected


# ---- _copy_support_files -------------------------------------------------


def test_copy_support_files_copies_non_weight_files_only(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text("{}")
    (src / "tokenizer.model").write_text("tok")
    (src / MODEL_SAFETENSORS).write_text(BIG)
    (src / SAFETENSORS_INDEX_JSON).write_text("{}")
    (src / ".hidden").write_text("skip")
    (src / KEY_SUBDIR).mkdir()
    (src / KEY_SUBDIR / "more.txt").write_text("x")

    wf = _make_workflow(model_path=str(src), output_dir=str(dst))
    wf._copy_support_files()

    assert (dst / CONFIG_JSON).exists()
    assert (dst / "tokenizer.model").exists()
    assert (dst / KEY_SUBDIR / "more.txt").exists()
    # Weight files and hidden dotfiles are skipped.
    assert not (dst / MODEL_SAFETENSORS).exists()
    assert not (dst / SAFETENSORS_INDEX_JSON).exists()
    assert not (dst / ".hidden").exists()


def test_copy_support_files_skips_existing_destinations(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text("new")
    (dst / CONFIG_JSON).write_text("old")

    wf = _make_workflow(model_path=str(src), output_dir=str(dst))
    wf._copy_support_files()
    assert (dst / CONFIG_JSON).read_text() == "old"


# ---- _load_weight_index --------------------------------------------------


def test_load_weight_index_reads_json(tmp_path):
    index = {
        "weight_map": {"a.weight": KEY_SHARD1_SAFETENSORS},
        METADATA_KEY: {"total_size": 999},
    }
    save_file({"a.weight": torch.ones(1)}, str(tmp_path / KEY_SHARD1_SAFETENSORS))
    (tmp_path / SAFETENSORS_INDEX_JSON).write_text(json.dumps(index))
    wf = _make_workflow(model_path=str(tmp_path))
    assert wf._load_weight_index() == index


def test_load_weight_index_rejects_shard_outside_model_directory(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_file({"allowed": torch.ones(1)}, str(model_dir / "allowed.safetensors"))
    outside_path = tmp_path / "outside.safetensors"
    save_file({"a.weight": torch.ones(1)}, str(outside_path))
    index = {"weight_map": {"a.weight": "../outside.safetensors"}}
    (model_dir / SAFETENSORS_INDEX_JSON).write_text(json.dumps(index))

    wf = _make_workflow(model_path=str(model_dir))
    with pytest.raises(ValueError, match="not in the model directory allowlist"):
        wf._load_weight_index()


# ---- _write_safetensor_file / _write_block_file ------------------------


def test_write_safetensor_file_creates_file_atomically(tmp_path):
    wf = _make_workflow(output_dir=str(tmp_path))
    wf._write_safetensor_file("layer.safetensors", {"w": torch.zeros(2, 3)})
    out = tmp_path / "layer.safetensors"
    assert out.exists()
    # The .tmp file should have been renamed away.
    assert not list(tmp_path.glob(".*tmp"))


def test_write_safetensor_file_no_op_for_empty_tensors(tmp_path):
    wf = _make_workflow(output_dir=str(tmp_path))
    wf._write_safetensor_file("layer.safetensors", {})
    assert not (tmp_path / "layer.safetensors").exists()


def test_write_block_file_uses_zero_padded_filename_and_returns_routing(tmp_path):
    wf = _make_workflow(output_dir=str(tmp_path))
    # Pretend the model has 12 layers so width = max(3, 2) = 3.
    wf.pipeline = SimpleNamespace(num_layers=12)
    routing = wf._write_block_file(
        layer_idx=4, layer_tensors={"a.weight": torch.zeros(2, 3)}
    )
    assert routing == {"a.weight": "layer_004.safetensors"}
    assert (tmp_path / "layer_004.safetensors").exists()


def test_refresh_weight_index_writes_metadata_and_total_size(tmp_path):
    wf = _make_workflow(output_dir=str(tmp_path))
    # Create two shard files so total_size sums them.
    (tmp_path / REST_00000).write_bytes(b"x" * 100)
    (tmp_path / "layer_000.safetensors").write_bytes(b"y" * 50)

    original = {METADATA_KEY: {"foo": "bar"}, "weight_map": {}}
    weight_map = {
        "alpha": REST_00000,
        "beta": "layer_000.safetensors",
    }
    index_path = wf._refresh_weight_index(original, weight_map)
    saved = json.loads(Path(index_path).read_text())
    assert saved[METADATA_KEY]["foo"] == "bar"
    assert saved[METADATA_KEY]["total_size"] == 150
    assert saved["weight_map"] == weight_map


# ---- _write_remaining_original_weights ----------------------------------


def test_write_remaining_original_weights_skips_replaced_and_shards_rest(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    # Source shard with three small tensors.
    save_file(
        {"a": torch.zeros(2), "b": torch.ones(3), "c": torch.full((4,), 2.0)},
        str(src / KEY_SHARD1_SAFETENSORS),
    )
    wf = _make_workflow(model_path=str(src), output_dir=str(dst))

    weight_map = {
        "a": KEY_SHARD1_SAFETENSORS,
        "b": KEY_SHARD1_SAFETENSORS,
        "c": KEY_SHARD1_SAFETENSORS,
    }
    replaced = {"b"}  # b is replaced by a quant routine; should be skipped here.

    updated = wf._write_remaining_original_weights(weight_map, replaced)
    # a + c land in rest_00000 (small tensors easily fit one shard).
    assert set(updated) == {"a", "c"}
    assert (dst / REST_00000).exists()
    assert all(file_name.startswith("rest_") for file_name in updated.values())


def test_write_remaining_weights_rejects_shard_outside_model_directory(tmp_path):
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "output"
    model_dir.mkdir()
    output_dir.mkdir()
    save_file({"allowed": torch.ones(1)}, str(model_dir / "allowed.safetensors"))
    save_file({"a": torch.ones(1)}, str(tmp_path / "outside.safetensors"))

    wf = _make_workflow(model_path=str(model_dir), output_dir=str(output_dir))
    with pytest.raises(ValueError, match="not in the model directory allowlist"):
        wf._write_remaining_original_weights({"a": "../outside.safetensors"}, set())


def test_convert_tensorwise_shard_rejects_source_outside_model_directory(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.shard_writer import (
        convert_and_write_shard,
    )

    model_dir = tmp_path / "model"
    output_dir = tmp_path / "output" / "deploy"
    model_dir.mkdir()
    output_dir.mkdir(parents=True)
    save_file({"allowed": torch.ones(1)}, str(model_dir / "allowed.safetensors"))
    save_file({"a.weight": torch.ones(1)}, str(tmp_path / "outside.safetensors"))

    with pytest.raises(ValueError, match="local shard filename"):
        convert_and_write_shard(
            model_dir,
            output_dir,
            "../outside.safetensors",
            (),
            ("a.weight",),
        )

    assert not (output_dir.parent / "outside.safetensors").exists()


def test_llm_deploy_run_blockwise(monkeypatch):
    calls = []
    wf = _make_workflow()
    wf.granularity = GRANULARITY_BLOCK
    wf.args._deploy_args_prepared = True
    wf.args.attn_linear_param_dir = "ptq"

    def setup():
        calls.append("setup")
        return "sink"

    wf.setup = setup

    def _run_blockwise():
        calls.append("block")
        return {"index_path": "/out", "num_output_files": 1}

    wf._run_blockwise = _run_blockwise
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.logger",
        importlib.import_module("types").SimpleNamespace(
            remove=lambda h: None, info=lambda *a, **k: None
        ),
    )
    wf._validate_deploy_output = lambda: calls.append("output")
    wf._validate_deploy_source = lambda: None
    result = wf.run()
    assert result["index_path"] == "/out"
    assert calls == ["output", "setup", "block"]


def test_deploy_setup_creates_output_dir_and_registers(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.register_llm_models", lambda: None
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.register_dtype", lambda: None
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.register_algorithms", lambda: None
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.ensure_log_dir", lambda d: None
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.setup_run_logging",
        lambda log_dir, name: ("sink", None),
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.MODEL_REGISTRY",
        SimpleNamespace(get=lambda k: type("FM", (), {"__init__": lambda s, a: None})),
    )
    out = tmp_path / "deploy_out"
    wf = _make_workflow(output_dir=str(out))
    wf._validate_deploy_source = lambda: None
    wf.setup()
    assert out.exists()
    assert wf.pipeline is not None


def test_tensor_setup_validates_source_after_adapter_normalization(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.mkdir()
    (source / CONFIG_JSON).write_text(json.dumps({"model_type": "qwen3"}))
    output = tmp_path / "output"
    args = SimpleNamespace(
        model=str(source),
        model_name="fake_deploy_model",
        quant_dtype="",
        granularity="tensor",
        output_dir=str(output),
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
    )
    workflow = LlmDeployWorkflow.__new__(LlmDeployWorkflow)
    workflow.args = args
    workflow.granularity = "tensor"
    workflow.model_name = args.model_name
    workflow.model_path = args.model
    workflow.output_dir = args.output_dir
    workflow.quant_dtype = ""
    workflow.is_mx = workflow.is_int = workflow.is_hif = False
    workflow.pipeline = None

    class Adapter:
        def __init__(self, adapter_args):
            adapter_args.quant_dtype = "int"

    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.MODEL_REGISTRY",
        {args.model_name: Adapter},
    )
    monkeypatch.setattr(workflow, "_register_components", lambda: None)
    monkeypatch.setattr(workflow, "_build_pipeline", lambda: Adapter(args))
    monkeypatch.setattr(workflow, "_prepare_tensor_deploy_plan", lambda: None)
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.ensure_log_dir", lambda _: None
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.setup_run_logging",
        lambda *_: (1, None),
    )

    workflow.setup()

    assert workflow.quant_dtype == "int"
    assert output.exists()


def test_deploy_run_unsupported_granularity(monkeypatch):
    monkeypatch.setattr("amct_pytorch.workflows.llm_deploy.logger", MagicMock())
    wf = _make_workflow()
    wf.granularity = "model"
    wf.args._deploy_args_prepared = True

    def setup():
        return "fake_sink"

    wf.setup = setup
    wf._validate_deploy_output = lambda: None
    with pytest.raises(ValueError, match="Unsupported granularity"):
        wf.run()


# ---- _run_blockwise (mocked helpers) -------------------------------------


def _make_blockwise_export_workflow(tmp_path, with_q_proj=True):
    from types import SimpleNamespace

    from amct_pytorch.quantization.dtypes import register_dtype
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    register_dtype()
    args = SimpleNamespace(
        device="cpu",
        quant_dtype="int",
        attn_linear_param_dir=str(tmp_path / "ptq"),
        output_dir=str(tmp_path / "out"),
    )
    args.w_bits = 8
    args.a_bits = 8
    args.algos = []
    args.block_size_col = 128
    args.scale_dtype = "fp32"
    args.is_per_tensor = False
    args.quant_target = ["attn-linear"]
    args.k_size = 4
    quant_linear = QuantLinear(
        args, torch.nn.Linear(4, 4), w_bits=8, a_bits=8, name="q_proj"
    )

    def build_quant_block(layer_idx):
        block = torch.nn.Module()
        if with_q_proj:
            block.q_proj = quant_linear
        return block

    pipeline = SimpleNamespace(
        num_layers=1,
        quant_target=["attn-linear"],
        args=args,
        build_quant_block=build_quant_block,
        iter_deploy_bindings=lambda layer_idx, block: [],
        iter_ptq_units=lambda layer_idx, block, for_load=False: iter(()),
        load_selected_layer_ptq_params=lambda layer_idx, block, strict=False: {},
    )
    (tmp_path / "out").mkdir()
    wf = _make_workflow(
        model_path=str(tmp_path / "src"), output_dir=str(tmp_path / "out")
    )
    wf.pipeline = pipeline
    wf.args = args
    return wf


def _prepare_blockwise_case(monkeypatch, tmp_path, tensors=None, *, with_q_proj=False):
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm",
        lambda iterable, desc="": iterable,
    )
    src = tmp_path / "src"
    src.mkdir()
    (src / CONFIG_JSON).write_text('{"model_type": "qwen3"}')
    if tensors:
        save_file(tensors, str(src / MODEL_SAFETENSORS))
    return _make_blockwise_export_workflow(tmp_path, with_q_proj=with_q_proj)


def _read_blockwise_outputs(tmp_path):
    out = tmp_path / "out"
    description = json.loads((out / "quant_model_description.json").read_text())
    index = json.loads((out / SAFETENSORS_INDEX_JSON).read_text())
    layer_path = out / "layer_000.safetensors"
    layer = load_file(str(layer_path)) if layer_path.exists() else {}
    return description, index, layer


def _blockwise_node(key, module, *, source=None):
    return DeployNode(
        key=key,
        module=module,
        quant_dtype="int",
        source_checkpoint_name=source or key,
    )


def test_deploy_run_blockwise_writes_outputs(monkeypatch, tmp_path):
    wf = _prepare_blockwise_case(
        monkeypatch, tmp_path, {"other.weight": torch.ones(1)}, with_q_proj=True
    )
    linear = wf.pipeline.build_quant_block(0).q_proj
    node = _blockwise_node("model.layers.0.q_proj.weight", linear)
    wf.args.algos = ["lac"]
    wf.args.quant_target = ["attn-cache"]
    register_algorithms()
    matmul = QuantizedMatmul(wf.args, l_bits=8, r_bits=8)
    matmul.l_node.algorithms["lac"].maxval.fill_(1.0)
    matmul.l_node.algorithms["lac"].minval.fill_(-1.0)
    cache_node = DeployNode(
        key="model.layers.0.self_attn.q_cache",
        module=matmul,
        quant_dtype="int",
        side="left",
    )
    wf.pipeline.iter_deploy_bindings = lambda layer_idx, block: [node, cache_node]

    result = wf._run_blockwise()
    description, index, _ = _read_blockwise_outputs(tmp_path)
    assert "index_path" in result
    assert (tmp_path / "out" / "layer_000.safetensors").exists()
    assert (tmp_path / "out" / REST_00000).exists()
    assert description["model_quant_type"] == "W8A8_DYNAMIC"
    assert description["other.weight"] == "FLOAT"
    cache_key = "model.layers.0.self_attn.q_cache.lac_maxval"
    assert description[cache_key] == "CACHE_A8_INT_LAC"
    config_text = (tmp_path / "out" / CONFIG_JSON).read_text()
    assert "quantization_config" not in config_text
    assert "kv_cache_type" not in config_text
    assert "k_proj.kv_cache_scale" not in config_text
    assert json.loads(config_text) == {"model_type": "qwen3"}
    assert index["weight_map"]["other.weight"] == REST_00000
    description_keys = set(description) - {"model_quant_type", "group_size"}
    assert description_keys <= set(index["weight_map"])


# ---- __init__ via actual constructor -------------------------------------


def test_deploy_init_sets_all_attrs():
    args = SimpleNamespace(
        granularity=GRANULARITY_BLOCK,
        quant_target=["mlp"],
        model_name=MODEL_NAME_QWEN3,
        model=FAKE_MODEL,
        quant_dtype="int8",
        output_dir=TMP_DEPLOY_OUT,
        seed=0,
    )
    wf = LlmDeployWorkflow(args)
    assert wf.args is args
    assert wf.granularity == GRANULARITY_BLOCK
    assert wf.pipeline is None
    assert wf.model_name == MODEL_NAME_QWEN3
    assert wf.model_path == FAKE_MODEL
    assert wf.quant_dtype == "int8"
    assert wf.output_dir == TMP_DEPLOY_OUT
    assert wf.is_mx is False
    assert wf.is_int is True
    assert wf.is_hif is False


def test_deploy_init_rejects_unsupported_granularity():
    args = SimpleNamespace(
        granularity="model",
        model_name=MODEL_NAME_QWEN3,
        model=FAKE_MODEL,
        quant_dtype="int8",
        output_dir=TMP_DEPLOY_OUT,
        seed=0,
    )
    with pytest.raises(ValueError, match="granularity 'block' or 'tensor'"):
        LlmDeployWorkflow(args)


def test_deploy_init_requires_quant_target_for_block():
    args = SimpleNamespace(
        granularity=GRANULARITY_BLOCK,
        quant_target=[],
        model_name=MODEL_NAME_QWEN3,
        model=FAKE_MODEL,
        quant_dtype="int",
        output_dir=TMP_DEPLOY_OUT,
        seed=0,
    )
    with pytest.raises(ValueError, match="block requires: --quant_target"):
        LlmDeployWorkflow(args)


def test_deploy_init_requires_quant_dtype_for_block():
    args = SimpleNamespace(
        granularity=GRANULARITY_BLOCK,
        quant_target=["mlp"],
        model_name=MODEL_NAME_QWEN3,
        model=FAKE_MODEL,
        quant_dtype="",
        output_dir=TMP_DEPLOY_OUT,
        seed=0,
    )
    with pytest.raises(ValueError, match="block requires: --quant_dtype"):
        LlmDeployWorkflow(args)


# ---- _write_remaining_original_weights: shard split -----------------------


def test_write_remaining_weights_splits_on_max_shard_size(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    n_elements = 3 * 1024 * 1024
    save_file(
        {BIG: torch.zeros(n_elements, dtype=torch.float32)},
        str(src / "shard.safetensors"),
    )
    wf = _make_workflow(model_path=str(src), output_dir=str(dst))
    weight_map = {BIG: "shard.safetensors"}
    updated = wf._write_remaining_original_weights(weight_map, set())
    assert BIG in updated
    assert (dst / REST_00000).exists()


# ---- _write_remaining_original_weights: empty chunk -----------------------


def test_write_remaining_weights_empty_input_returns_empty():
    wf = _make_workflow()
    updated = wf._write_remaining_original_weights({}, set())
    assert updated == {}


# ---- _run_blockwise: empty layer tensors ----------------------------------


def test_deploy_run_blockwise_packed_nodes(monkeypatch, tmp_path):
    packed = "model.layers.0.mlp.experts.gate_up_proj"
    wf = _prepare_blockwise_case(
        monkeypatch, tmp_path, {packed: torch.ones(4, 4)}, with_q_proj=False
    )
    gate = QuantLinear(wf.args, torch.nn.Linear(4, 4), w_bits=8, a_bits=8, name="gate")
    up = QuantLinear(wf.args, torch.nn.Linear(4, 4), w_bits=16, a_bits=16, name="up")
    gate_key = "model.layers.0.mlp.experts.0.gate_proj.weight"
    up_key = "model.layers.0.mlp.experts.0.up_proj.weight"
    nodes = [
        _blockwise_node(gate_key, gate, source=packed),
        _blockwise_node(up_key, up, source=packed),
    ]
    wf.pipeline.iter_deploy_bindings = lambda layer_idx, block: nodes

    result = wf._run_blockwise()

    description, index, layer = _read_blockwise_outputs(tmp_path)
    assert result["index_path"]
    assert packed not in index["weight_map"]
    assert packed not in description
    assert description[gate_key] == "W8A8_DYNAMIC"
    assert description[up_key] == "FLOAT"
    assert torch.equal(layer[up_key], up.linear.weight)
    assert gate_key in index["weight_map"] and up_key in index["weight_map"]


def test_deploy_run_blockwise_rejects_description_tensor_without_output(
    monkeypatch, tmp_path
):
    from amct_pytorch.common.models.llm.common.deployment.blockwise import (
        LayerDeployResult,
    )

    wf = _prepare_blockwise_case(
        monkeypatch, tmp_path, {"other.weight": torch.ones(1)}, with_q_proj=False
    )
    missing_key = "model.layers.0.q_proj.weight"
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.export_block_deploy",
        lambda pipeline, layer_idx: LayerDeployResult(
            tensors={},
            tensor_name_to_quant_type_map={missing_key: "FLOAT"},
            replaced_source_tensor_names=frozenset(),
        ),
    )

    with pytest.raises(RuntimeError, match="description references tensors"):
        wf._run_blockwise()


def test_run_tensorwise_copies_and_rewrites_weight_index(monkeypatch, tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text("{}")
    (dst / CONFIG_JSON).write_text("{}")
    save_file(
        {
            MODEL_LAYERS_0_MLP_UP_PROJ_WEIGHT: torch.arange(
                6, dtype=torch.bfloat16
            ).reshape(2, 3),
        },
        str(src / KEY_SHARD1_SAFETENSORS),
    )

    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm",
        lambda iterable, desc="": iterable,
    )
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.logger",
        MagicMock(),
    )

    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    wf = _make_workflow(model_path=str(src), output_dir=str(dst), quant_dtype="int")
    _tensor_json_args(wf, ("model.layers.0.mlp.up_proj",), tmp_path=tmp_path)
    wf._copy_support_files = MagicMock()
    original_index = {
        METADATA_KEY: {"foo": "bar"},
        "weight_map": {
            MODEL_LAYERS_0_MLP_UP_PROJ_WEIGHT: KEY_SHARD1_SAFETENSORS,
        },
    }
    wf._load_weight_index = MagicMock(return_value=original_index)
    wf.pipeline = MagicMock(
        spec=[
            "config",
            "get_deploy_candidates",
            "validate_deploy_selection",
        ]
    )
    wf.pipeline.config = SimpleNamespace()
    wf.pipeline.get_deploy_candidates.side_effect = lambda names: names
    wf.pipeline.validate_deploy_selection.return_value = None

    result = wf._run_tensorwise()

    saved_index = json.loads((dst / SAFETENSORS_INDEX_JSON).read_text())
    refreshed = json.loads((dst / CONFIG_JSON).read_text())
    assert result["index_path"] == str(dst / SAFETENSORS_INDEX_JSON)
    assert result["num_output_files"] == 1
    assert saved_index[METADATA_KEY]["foo"] == "bar"
    assert saved_index["weight_map"] == {
        MODEL_LAYERS_0_MLP_UP_PROJ_WEIGHT: KEY_SHARD1_SAFETENSORS,
        "model.layers.0.mlp.up_proj.weight_scale": KEY_SHARD1_SAFETENSORS,
        "model.layers.0.mlp.up_proj.weight_offset": KEY_SHARD1_SAFETENSORS,
    }
    assert QUANTIZATION_CONFIG not in refreshed


# ---- Task 14: _convert_tensor ----------------------------------------------


def _make_bit_policy():
    """Build a minimal BitPolicy suitable for constructor tests."""
    from amct_pytorch.quantization.bit_policy import BitPolicy

    return BitPolicy(
        {
            "mlp": {"gate_proj": {"w_bits": 8, "a_bits": 8}},
            "attn-linear": {},
            "attn-cache": {"q": 8, "k": 8, "p": 8, "v": 8},
        }
    )


def test_convert_tensor_bf16():
    wf = _make_workflow(quant_dtype="bf16")
    t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    out = wf._convert_tensor("test.weight", t)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.float(), t)


def test_convert_tensor_unsupported_raises():
    wf = _make_workflow(quant_dtype="int8")
    t = torch.zeros(2, 3)
    with pytest.raises(NotImplementedError, match="tensor granularity"):
        wf._convert_tensor("test.weight", t)


# ---- _run_tensorwise int/mxfp quant branch (diff coverage) ---------------


def test_run_tensorwise_int_quant_path(monkeypatch, tmp_path):
    """When quant_dtype='int', weights in quant_layers go through quant_payload."""
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    (src / CONFIG_JSON).write_text(json.dumps({"torch_dtype": "float32"}))
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(
                4, 4, dtype=torch.bfloat16
            )
        },
        str(src / KEY_SHARD1_SAFETENSORS),
    )
    (src / SAFETENSORS_INDEX_JSON).write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.layers.0.self_attn.o_proj.weight": KEY_SHARD1_SAFETENSORS
                },
            }
        )
    )

    logger = MagicMock()
    monkeypatch.setattr("amct_pytorch.workflows.llm_deploy.logger", logger)
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.tqdm",
        lambda iterable, desc="": iterable,
    )

    wf = _make_workflow(model_path=str(src), output_dir=str(dst), quant_dtype="int")
    _tensor_json_args(wf, tmp_path=tmp_path)
    wf.deploy_plan = None
    wf.pipeline = MagicMock(
        spec=[
            "config",
            "get_scale_name",
            "block_size",
            "get_deploy_candidates",
            "validate_deploy_selection",
        ]
    )
    wf.pipeline.get_scale_name = MagicMock(
        return_value=("_scale_inv", "missing_scale_inv")
    )
    wf.pipeline.config = SimpleNamespace()
    wf.pipeline.block_size = MagicMock(return_value=32)
    wf.pipeline.get_deploy_candidates.side_effect = lambda names: names
    wf.pipeline.validate_deploy_selection.return_value = None
    wf.setup = MagicMock(return_value="sink")

    result = wf.run()

    # Should produce output with quantized weight keys
    refreshed_index = json.loads((dst / SAFETENSORS_INDEX_JSON).read_text())
    assert result["num_output_files"] == 1
    # quant_payload produces qweight + weight_scale + weight_bias
    assert "model.layers.0.self_attn.o_proj.weight" in refreshed_index["weight_map"]


def test_load_weight_index_single_shard_synthesizes(tmp_path):
    # Single model.safetensors (no index.json) -> synthesize equivalent index
    save_file(
        {"a.weight": torch.zeros(2), "b.weight": torch.ones(3)},
        str(tmp_path / MODEL_SAFETENSORS),
    )
    wf = _make_workflow(model_path=str(tmp_path))
    idx = wf._load_weight_index()  # pylint: disable=protected-access
    assert idx["weight_map"] == {
        "a.weight": MODEL_SAFETENSORS,
        "b.weight": MODEL_SAFETENSORS,
    }
    assert idx[METADATA_KEY]["total_size"] > 0


def test_load_weight_index_missing_raises(tmp_path):
    # Neither index.json nor model.safetensors -> FileNotFoundError
    wf = _make_workflow(model_path=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        wf._load_weight_index()  # pylint: disable=protected-access


# ---- seed wiring -----------------------------------------------------------


def test_init_applies_seed_from_args(monkeypatch):
    captured = []
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.seed_everything", captured.append
    )
    args = SimpleNamespace(
        granularity=GRANULARITY_BLOCK,
        quant_target=["mlp"],
        model_name=MODEL_NAME_QWEN3,
        model=FAKE_MODEL,
        quant_dtype="int",
        output_dir=TMP_DEPLOY_OUT,
        seed=13,
    )
    workflow = LlmDeployWorkflow(args)
    assert captured == [13]
    assert workflow.seed == 13


def test_cpu_tensor_deploy_seeds_without_a_registered_npu_backend(monkeypatch):
    monkeypatch.delattr(torch, "npu", raising=False)
    args = SimpleNamespace(
        granularity="tensor",
        device="cpu",
        model_name=MODEL_NAME_QWEN3,
        model=FAKE_MODEL,
        output_dir=TMP_DEPLOY_OUT,
        seed=13,
    )

    LlmDeployWorkflow(args)
    first = torch.rand(2)
    LlmDeployWorkflow(args)

    assert torch.equal(torch.rand(2), first)


@pytest.mark.parametrize(
    "marker",
    [
        "is_rot_used",
        "quant_model_description.json",
        "quant_model_weights.safetensors.index.json",
        "rot.safetensors",
    ],
)
def test_ascend_rejects_quantized_source_before_output(tmp_path, marker, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    config = {"is_rot_used": True} if marker == "is_rot_used" else {}
    (source / "config.json").write_text(json.dumps(config))
    if marker != "is_rot_used":
        (source / marker).write_text("{}")
    workflow = _make_workflow(str(source), str(output), "int")
    _tensor_json_args(workflow, tmp_path=tmp_path)
    workflow.model_name = workflow.args.model_name = "qwen3_5"
    monkeypatch.setattr(workflow, "_build_pipeline", lambda: SimpleNamespace())
    with pytest.raises(ValueError, match="source"):
        workflow.run()
    assert not output.exists()


def test_shared_shard_export_serializes_payload_once(monkeypatch, tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file

    from amct_pytorch.common.models.llm.common.deployment import (
        weight_conversion_graph,
    )
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    original_int = weight_conversion_graph._to_int
    calls = []

    def counted_int(bits, payload):
        calls.append(bits)
        return original_int(bits, payload)

    monkeypatch.setattr(weight_conversion_graph, "_to_int", counted_int)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    # Non-square matrix catches an accidental transpose; zero/constant rows
    # exercise the minimum scale and per-channel quantization.
    weight = torch.tensor([[0, 0, 0], [2, 2, 2], [-1, 0.25, 0.5]], dtype=torch.bfloat16)
    tensors = {"layer.weight": weight, "ignored.weight": torch.ones(2, 3)}
    tensors["layer.bias"] = torch.ones(3, dtype=torch.bfloat16)
    (src / CONFIG_JSON).write_text(json.dumps({"model_type": "qwen3"}))
    save_file(tensors, str(src / MODEL_SAFETENSORS))
    src_cfg = tmp_path / "source_config.json"
    src_cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "weights": [
                    {"pattern": "layer.weight", "role": "linear", "format": "bf16"}
                ],
            }
        )
    )
    wf = _make_workflow(str(src), str(dst), "int")
    wf.granularity = wf.args.granularity = "tensor"
    wf.args.deploy_platform = "A3"
    wf.args.source_config = str(src_cfg)
    wf.args.deploy_selection = DeploySelection(
        (QuantLayerRule("layer", QuantSpec("int", 8, 8)),)
    )
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )
    wf._run_tensorwise()
    result = load_file(str(dst / MODEL_SAFETENSORS))
    assert calls == [8]
    assert set(result) == set(tensors) | {"layer.weight_scale", "layer.weight_offset"}
    assert result["layer.weight"].shape == weight.shape
    assert result["layer.weight"].dtype == torch.int8
    assert torch.equal(
        result["layer.weight"],
        torch.tensor([[0, 0, 0], [127, 127, 127], [-127, 32, 64]], dtype=torch.int8),
    )
    assert torch.equal(result["ignored.weight"], tensors["ignored.weight"])
    assert result["ignored.weight"].dtype == torch.float32
    scale = result["layer.weight_scale"]
    assert scale.shape == (3, 1)
    assert torch.isfinite(scale).all() and (scale > 0).all()
    # Includes INT rounding plus BF16 division/scale rounding.
    error = (result["layer.weight"].float() * scale.float() - weight.float()).abs()
    bound = (
        weight.float().abs().amax(dim=1, keepdim=True) / 127 / 2
        + weight.float().abs() / 128
        + 1e-8
    )
    assert (error <= bound).all()
    with safe_open(str(dst / MODEL_SAFETENSORS), framework="pt") as f:
        assert f.get_slice("layer.weight").get_dtype() == "I8"
        assert f.get_slice("layer.weight_scale").get_dtype() == ("BF16")
        assert f.get_slice("layer.weight_offset").get_dtype() == "BF16"
        assert torch.equal(result["layer.weight_offset"], torch.zeros_like(scale))
        assert torch.equal(result["layer.bias"], tensors["layer.bias"])


@pytest.mark.parametrize(
    "weight",
    [
        torch.ones(2, 3),
        torch.ones(3, dtype=torch.bfloat16),
        torch.ones(2, 3, dtype=torch.int8),
        torch.empty(0, 3, dtype=torch.bfloat16),
        torch.full((2, 3), float("nan"), dtype=torch.bfloat16),
        torch.full((2, 3), float("inf"), dtype=torch.bfloat16),
    ],
)
def test_ascend_rejects_invalid_weight_before_quantization(
    monkeypatch, tmp_path, weight
):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.dtypes.int import QuantDequantInt

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text(json.dumps({"model_type": "qwen3"}))
    save_file({"layer.weight": weight}, str(src / MODEL_SAFETENSORS))
    wf = _make_workflow(str(src), str(dst), "int")
    wf.granularity = wf.args.granularity = "tensor"
    wf.args.deploy_platform = "A3"
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = DeploySelection(
        (QuantLayerRule("layer", QuantSpec("int", 8, 8)),)
    )
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )

    def unexpected_export(self, x):
        pytest.fail("Invalid source must be rejected before quantization")

    monkeypatch.setattr(QuantDequantInt, "export_deploy", unexpected_export)
    with pytest.raises(ValueError, match="layer.weight|matched no tensors"):
        wf._run_tensorwise()
    assert not (dst / MODEL_SAFETENSORS).exists()


@pytest.mark.parametrize(
    "quant_spec,expected_weight_dtype,expected_scale_dtype",
    [
        ("int", torch.int8, torch.bfloat16),
        ("mxfp", torch.float8_e4m3fn, torch.uint8),
        ("hifp", torch.uint8, torch.float32),
    ],
)
def test_structured_quant_spec_controls_standard_conversion_payload(
    tmp_path, monkeypatch, quant_spec, expected_weight_dtype, expected_scale_dtype
):
    from safetensors.torch import load_file

    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.dtypes import hifp_impl, register_dtype

    register_dtype()
    if quant_spec == "hifp":
        monkeypatch.setattr(
            hifp_impl,
            "hif8_pack",
            lambda w: (
                torch.ones(w.shape, dtype=torch.uint8),
                torch.ones((w.shape[0], 1), dtype=torch.float32),
            ),
        )
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text(json.dumps({"model_type": "qwen3"}))
    save_file(
        {"layer.weight": torch.ones(2, 64, dtype=torch.bfloat16)},
        str(src / MODEL_SAFETENSORS),
    )
    wf = _make_workflow(str(src), str(dst), quant_dtype="")
    wf.args.deploy_platform = "ascend950"
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = DeploySelection(
        (QuantLayerRule("layer", QuantSpec(quant_spec, 8, 8)),)
    )
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )
    result_info = wf._run_tensorwise()
    result = load_file(str(dst / MODEL_SAFETENSORS))

    assert result["layer.weight"].dtype == expected_weight_dtype
    assert result["layer.weight_scale"].dtype == expected_scale_dtype
    assert ("layer.weight_offset" in result) is (quant_spec == "int")
    report = json.loads(Path(result_info["validation_path"]).read_text())
    assert report["status"] == "passed", report


@pytest.mark.parametrize(
    "quant_dtype,global_dtype,platform",
    [
        ("int", "mxfp", "A3"),
        ("int", "", "A3"),
        ("mxfp", "int", "ascend950"),
    ],
)
def test_qwen3_6_dense_structured_plan_exports_planned_dtype(
    tmp_path, quant_dtype, global_dtype, platform
):
    from safetensors.torch import load_file

    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    name = "model.language_model.layers.0.mlp.gate_proj"
    tensors = {
        name + ".weight": torch.arange(128, dtype=torch.bfloat16).reshape(2, 64),
        "model.language_model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src / MODEL_SAFETENSORS))
    (src / CONFIG_JSON).write_text('{"num_hidden_layers": 1}')
    index = {"weight_map": dict.fromkeys(tensors, MODEL_SAFETENSORS)}
    selection = DeploySelection((QuantLayerRule(name, QuantSpec(quant_dtype, 8, 8)),))

    wf = _make_workflow(str(src), str(dst), global_dtype)
    wf.granularity = wf.args.granularity = "tensor"
    wf.args.deploy_platform = platform
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = selection
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(num_hidden_layers=1),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )
    wf._load_weight_index = lambda: index

    result = wf._run_tensorwise()

    output = load_file(str(dst / MODEL_SAFETENSORS))
    if quant_dtype == "int":
        assert output[name + ".weight"].dtype == torch.int8
        assert output[name + ".weight_scale"].dtype == torch.bfloat16
        assert output[name + ".weight_offset"].dtype == torch.bfloat16
    else:
        assert output[name + ".weight"].dtype == torch.float8_e4m3fn
        assert output[name + ".weight_scale"].dtype == torch.uint8
        assert output[name + ".weight_scale"].shape == (2, 2)
        assert name + ".weight_offset" not in output
    assert output["model.language_model.norm.weight"].dtype == torch.bfloat16
    validation = json.loads(Path(result["validation_path"]).read_text())
    assert validation["status"] == "passed"


@pytest.mark.cpu
@pytest.mark.parametrize(
    "schemes",
    [
        pytest.param([("int", 8, 8), ("int", 8, 8)], id="single-bit-single-dtype"),
        pytest.param([("mxfp", 8, 8), ("mxfp", 4, 8)], id="multi-bit-single-dtype"),
        pytest.param([("mxfp", 8, 8), ("mxfp", 4, 4)], id="mixed-mxfp-activation-bits"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shards", [1, 2])
def test_tensorwise_exports_per_module_bit_and_dtype(
    tmp_path, schemes, reverse, shards
):
    from safetensors.torch import load_file

    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        load_deploy_selection,
    )
    from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY, register_dtype

    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    rules = [
        {"pattern": f"layer.{i}", "quant_dtype": dtype, "w_bits": wb, "a_bits": ab}
        for i, (dtype, wb, ab) in enumerate(schemes)
    ]
    tensors = {
        rule["pattern"] + ".weight": (
            torch.arange(-64, 64, dtype=torch.float32).reshape(2, 64) / (i + 1)
        ).to(torch.bfloat16)
        for i, rule in enumerate(rules)
    }
    tensors["model.norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
    weight_map = {
        name: f"shard_{i % shards}.safetensors" for i, name in enumerate(tensors)
    }
    for file_name in set(weight_map.values()):
        save_file(
            {
                name: value
                for name, value in tensors.items()
                if weight_map[name] == file_name
            },
            str(src / file_name),
        )
    (src / CONFIG_JSON).write_text('{"num_hidden_layers": 1}', encoding="utf-8")
    if reverse:
        rules.reverse()
    selection_path = tmp_path / "quant_layers.json"
    selection_path.write_text(json.dumps({"quant_layers": rules}), encoding="utf-8")
    index = {"metadata": {"source": "test"}, "weight_map": weight_map}
    if shards > 1:
        (src / SAFETENSORS_INDEX_JSON).write_text(json.dumps(index), encoding="utf-8")
    wf = _make_workflow(str(src), str(dst), "")
    wf.granularity = wf.args.granularity = "tensor"
    wf.args.deploy_platform = "ascend950"
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = load_deploy_selection(selection_path)
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(num_hidden_layers=1),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )
    wf._load_weight_index = lambda: index

    result = wf._run_tensorwise()

    output_index = json.loads(Path(result["index_path"]).read_text())
    output = {}
    for file_name in set(output_index["weight_map"].values()):
        output.update(load_file(str(dst / file_name)))
    description = json.loads(Path(result["description_path"]).read_text())
    validation = json.loads(Path(result["validation_path"]).read_text())
    expected_names = {"model.norm.weight"}
    quant_types = {
        ("int", 8, 8): "W8A8_DYNAMIC",
        ("mxfp", 8, 8): "W8A8_MXFP8",
        ("mxfp", 4, 8): "W4A8_MXFP",
        ("mxfp", 4, 4): "W4A4_MXFP4",
    }
    for rule in rules:
        name = rule["pattern"]
        dtype, bits, activation_bits = (
            rule["quant_dtype"],
            rule["w_bits"],
            rule["a_bits"],
        )
        # Compare each jointly exported module against its independent quantizer output.
        raw = DTYPE_REGISTRY.get(dtype)(bits, False).export_deploy(
            tensors[name + ".weight"]
        )
        expected_weight = raw["qweight"]
        expected_scale = raw["weight_scale"]
        if dtype == "int":
            expected_scale = expected_scale.to(torch.bfloat16)
            expected_names.add(name + ".weight_offset")
            assert torch.equal(
                output[name + ".weight_offset"], torch.zeros_like(expected_scale)
            )
            assert description[name + ".weight_offset"] == "W8A8_DYNAMIC"
        assert output[name + ".weight"].dtype == expected_weight.dtype
        assert output[name + ".weight"].shape == expected_weight.shape
        assert torch.equal(
            output[name + ".weight"].view(torch.uint8),
            expected_weight.view(torch.uint8),
        )
        assert output[name + ".weight_scale"].dtype == expected_scale.dtype
        assert torch.equal(output[name + ".weight_scale"], expected_scale)
        for suffix in (".weight", ".weight_scale"):
            expected_names.add(name + suffix)
            assert (
                description[name + suffix] == quant_types[dtype, bits, activation_bits]
            )
        for output_name in expected_names & {
            name + suffix for suffix in (".weight", ".weight_scale", ".weight_offset")
        }:
            assert (
                output_index["weight_map"][output_name] == weight_map[name + ".weight"]
            )
    assert set(output) == set(output_index["weight_map"]) == expected_names
    assert torch.equal(output["model.norm.weight"], tensors["model.norm.weight"])
    assert description["model.norm.weight"] == "FLOAT"
    assert output_index["metadata"]["source"] == "test"
    assert output_index["metadata"]["total_size"] == sum(
        t.numel() * t.element_size() for t in output.values()
    )
    assert validation["status"] == "passed"
    if len(set(schemes)) > 1:
        from amct_pytorch.common.models.llm.common.deployment.schemes import (
            QuantSpec,
            get_quant_scheme,
        )

        expected_group_size = max(
            get_quant_scheme(QuantSpec(*scheme)).group_size for scheme in set(schemes)
        )
        assert description["group_size"] == expected_group_size
        assert "model_quant_type" not in description
        assert set(description) - expected_names == {"group_size"}


def test_qwen3_dense_tensorwise_reuses_generic_int_export(tmp_path):
    from safetensors.torch import load_file

    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.common.models.llm.qwen.qwen3.qwen3 import Qwen3
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    selected = (
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    )
    untouched = "model.layers.0.self_attn.q_proj"
    tensors = {
        **{
            name + ".weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
            for name in selected
        },
        untouched + ".weight": torch.ones(3, 4, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src / MODEL_SAFETENSORS))
    (src / CONFIG_JSON).write_text("{}")
    index = {"weight_map": dict.fromkeys(tensors, MODEL_SAFETENSORS)}

    selection = DeploySelection(
        tuple(QuantLayerRule(name, QuantSpec("int", 8, 8)) for name in selected),
    )
    wf = _make_workflow(str(src), str(dst), "int")
    wf.granularity = wf.args.granularity = "tensor"
    wf.args.deploy_platform = "A3"
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = selection
    wf.pipeline = Qwen3.__new__(Qwen3)
    wf.pipeline.args = wf.args
    wf.pipeline.config = SimpleNamespace(num_hidden_layers=1)
    wf._load_weight_index = lambda: index

    result = wf._run_tensorwise()
    output = load_file(str(dst / MODEL_SAFETENSORS))

    assert set(wf.deploy_plan.weight_conversion_jobs) == {
        name + ".weight" for name in selected
    }
    assert wf._passthrough_map == {untouched + ".weight": MODEL_SAFETENSORS}
    for name in selected:
        assert output[name + ".weight"].dtype == torch.int8
        assert output[name + ".weight_scale"].dtype == torch.bfloat16
        assert output[name + ".weight_offset"].dtype == torch.bfloat16
    assert torch.equal(output[untouched + ".weight"], tensors[untouched + ".weight"])
    assert json.loads(Path(result["validation_path"]).read_text())["status"] == "passed"


@pytest.mark.parametrize("relation", ["same", "child", "parent", "nonempty", "symlink"])
def test_ascend_rejects_unsafe_output_before_setup(tmp_path, relation, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    output = tmp_path / "output"
    if relation == "same":
        output = source
    elif relation == "child":
        output = source / "output"
    elif relation == "parent":
        output = tmp_path
    elif relation == "nonempty":
        output.mkdir()
        (output / "keep.txt").write_text("keep")
    else:
        try:
            output.symlink_to(source, target_is_directory=True)
        except OSError as exc:
            if sys.platform == "win32" and getattr(exc, "winerror", None) == 1314:
                pytest.skip(
                    "creating directory symlinks requires Windows developer mode"
                )
            raise
    wf = _make_workflow(str(source), str(output), "int")
    _tensor_json_args(wf, tmp_path=tmp_path)
    monkeypatch.setattr(
        wf, "setup", lambda: pytest.fail("Unsafe output must fail before setup")
    )
    with pytest.raises(ValueError, match="output"):
        wf.run()
    assert (source / "config.json").read_text() == "{}"


def test_ascend_shards_release_source_tensors(monkeypatch, tmp_path):
    import weakref

    from amct_pytorch.common.models.llm.common.deployment import shard_writer
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    original = shard_writer.execute_weight_conversion
    references = []

    def tracked_execute(*args, **kwargs):
        out = original(*args, **kwargs)
        references.extend(weakref.ref(tensor) for tensor in out.values())
        return out

    monkeypatch.setattr(shard_writer, "execute_weight_conversion", tracked_execute)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / CONFIG_JSON).write_text(json.dumps({"model_type": "qwen3"}))
    weight_map = {}
    for i in range(2):
        shard_name = f"{i}.safetensors"
        tensors = {
            f"layer{i}.weight": torch.ones(2, 3, dtype=torch.bfloat16),
            f"mtp{i}.weight": torch.ones(2, 3, dtype=torch.bfloat16),
        }
        save_file(tensors, str(src / shard_name))
        weight_map.update(dict.fromkeys(tensors, shard_name))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    wf = _make_workflow(str(src), str(dst), "int")
    wf.args.deploy_platform = "A3"
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = DeploySelection(
        (QuantLayerRule("layer*", QuantSpec("int", 8, 8)),)
    )
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )
    wf._run_tensorwise()
    assert references
    assert all(ref() is None for ref in references)


@pytest.mark.parametrize(
    "filename",
    ["/tmp/escape.safetensors", "../escape.safetensors", "nested/weights.safetensors"],
)
def test_ascend_plan_rejects_nonlocal_shard_names(filename):
    wf = _make_workflow(quant_dtype="int")
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    with pytest.raises(ValueError, match="shard"):
        wf._prepare_tensor_deploy_plan({"weight_map": {"x.weight": filename}})


def test_prepare_ascend_structured_plan_does_not_require_bit_policy(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )

    name = "model.language_model.layers.0.mlp.gate_proj"
    (tmp_path / CONFIG_JSON).write_text(json.dumps({"model_type": "qwen3"}))
    save_file(
        {name + ".weight": torch.ones(2, 4, dtype=torch.bfloat16)},
        str(tmp_path / MODEL_SAFETENSORS),
    )
    wf = _make_workflow(model_path=str(tmp_path), quant_dtype="")
    wf.args.deploy_platform = "A3"
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = DeploySelection(
        (QuantLayerRule(name, QuantSpec("int", 8, 8)),)
    )
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(num_hidden_layers=1, num_nextn_predict_layers=0),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )

    plan = wf._prepare_tensor_deploy_plan(
        {"weight_map": {name + ".weight": MODEL_SAFETENSORS}}
    )

    assert plan.module_schemes[name].spec == QuantSpec("int", 8, 8)
    assert name + ".weight" in plan.weight_conversion_jobs


def test_json_tensor_export_two_shards_preserves_float_bias_and_metadata(
    tmp_path, monkeypatch
):
    from safetensors.torch import load_file

    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.bit_policy import BitPolicy
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    selected = "model.layers.0.self_attn.o_proj"
    ignored = "model.layers.1.self_attn.o_proj"
    unselected = "model.layers.0.mlp.up_proj"
    tensors = {
        selected + ".weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        selected + ".bias": torch.tensor([0.5, -1.0, 2.0]),
        ignored + ".weight": torch.full((3, 4), 0.5),
        unselected + ".weight": torch.full((3, 4), 1.5),
        "model.norm.weight": torch.ones(4),
    }
    weight_map = {k: f"shard-{i % 2}.safetensors" for i, k in enumerate(tensors)}
    for filename in set(weight_map.values()):
        save_file(
            {k: v for k, v in tensors.items() if weight_map[k] == filename},
            str(src / filename),
        )
    (src / CONFIG_JSON).write_text(
        '{"num_hidden_layers":1,"num_nextn_predict_layers":1}'
    )
    (src / SAFETENSORS_INDEX_JSON).write_text(json.dumps({"weight_map": weight_map}))
    src_cfg = tmp_path / "source_config.json"
    src_cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": selected + ".weight",
                        "role": "linear",
                        "format": "bf16",
                    }
                ],
            }
        )
    )
    args = SimpleNamespace(
        model=str(src),
        model_name="glm5_2",
        seed=42,
        granularity="tensor",
        quant_dtype="int",
        output_dir=str(dst),
        quant_target=["moe"],
        quant_layers_config=str(tmp_path / "quant_layers_config.json"),
        source_config=str(src_cfg),
        deploy_selection=DeploySelection(
            (
                QuantLayerRule(
                    "model.layers.*.self_attn.o_proj", QuantSpec("int", 8, 8)
                ),
            ),
            (ignored,),
        ),
        bit_policy=BitPolicy({"attn-linear": {"w_bits": 8, "a_bits": 8}}),
    )
    Path(args.quant_layers_config).write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "model.layers.*.self_attn.o_proj",
                        "quant_dtype": "int",
                        "w_bits": 8,
                        "a_bits": 8,
                    }
                ],
                "ignore_layers": [ignored],
            }
        )
    )
    wf = LlmDeployWorkflow(args)

    def forbidden(*args):
        pytest.fail("Tensor JSON path must not call model generators or bits_scheme")

    pipeline = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=1, num_nextn_predict_layers=1),
        get_scale_name=lambda k: ("_scale_inv", k + "_scale_inv"),
        block_size=lambda w: 32,
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
        generate_tensorwise_quant_layers=forbidden,
        generate_tensorwise_ignore_layers=forbidden,
        bits_scheme=forbidden,
    )
    monkeypatch.setattr(wf, "_build_pipeline", lambda: pipeline)
    refresh = MagicMock(wraps=wf._refresh_config)
    monkeypatch.setattr(wf, "_refresh_config", refresh)
    result = wf.run()
    refresh.assert_not_called()
    actual = {}
    for file in dst.glob("*.safetensors"):
        actual.update(load_file(str(file)))
    assert set(actual) == set(tensors) | {
        selected + ".weight_scale",
        selected + ".weight_offset",
    }
    assert actual[selected + ".weight"].dtype == torch.int8
    ref_scale = tensors[selected + ".weight"].abs().amax(dim=1, keepdim=True) / 127
    expected_weight = torch.clamp(
        torch.round(tensors[selected + ".weight"] / ref_scale), -127, 127
    ).to(torch.int8)
    assert torch.equal(
        actual[selected + ".weight"],
        expected_weight,
    )
    for key in set(tensors) - {selected + ".weight"}:
        assert torch.equal(actual[key], tensors[key])
    cfg = json.loads((dst / CONFIG_JSON).read_text())
    assert "quantization_config" not in cfg
    assert set(json.loads(Path(result["index_path"]).read_text())["weight_map"]) == set(
        actual
    )
    assert wf.deploy_plan.mtp.status == "fully_ignored"


def test_tensor_invalid_bits_fails_before_setup(tmp_path, monkeypatch):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )

    args = SimpleNamespace(
        model="missing",
        model_name="glm5_2",
        seed=42,
        granularity="tensor",
        quant_dtype="int",
        output_dir=str(tmp_path / "out"),
        quant_layers_config=str(tmp_path / "quant_layers_config.json"),
        source_config=str(STANDARD_BF16_SOURCE_CONFIG),
        deploy_selection=DeploySelection(
            (
                QuantLayerRule(
                    "model.layers.*.mlp.experts.*.up_proj",
                    QuantSpec("int", 4, 8),
                ),
            )
        ),
    )
    Path(args.quant_layers_config).write_text(
        json.dumps(
            {
                "quant_layers": [
                    {
                        "pattern": "model.layers.*.mlp.experts.*.up_proj",
                        "quant_dtype": "int",
                        "w_bits": 4,
                        "a_bits": 8,
                    }
                ]
            }
        )
    )
    wf = LlmDeployWorkflow(args)
    monkeypatch.setattr(wf, "setup", lambda: pytest.fail("Must validate before setup"))
    with pytest.raises(ValueError, match="Unsupported deployment quantization scheme"):
        wf.run()
    assert not Path(args.output_dir).exists()


def test_ascend_tensor_run_preserves_source_config(tmp_path, monkeypatch):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    source_config = '{\n  "model_type": "glm5", "custom_field": [1, 2]\n}\n'
    (src / CONFIG_JSON).write_text(source_config)
    name = "model.layers.0.self_attn.o_proj"
    save_file(
        {name + ".weight": torch.ones(2, 3, dtype=torch.bfloat16)},
        str(src / MODEL_SAFETENSORS),
    )
    index = {"weight_map": {name + ".weight": MODEL_SAFETENSORS}}
    wf = _make_workflow(str(src), str(dst), "int")
    wf.granularity = wf.args.granularity = "tensor"
    wf.args.model_name = "hy_v3"
    wf.args.source_config = str(STANDARD_BF16_SOURCE_CONFIG)
    wf.args.deploy_selection = DeploySelection(
        (QuantLayerRule(name, QuantSpec("int", 8, 8)),), ()
    )
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=SimpleNamespace(),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )
    monkeypatch.setattr(wf, "_load_weight_index", lambda: index)
    refresh = MagicMock(
        side_effect=AssertionError("Deployment must not refresh config")
    )
    monkeypatch.setattr(wf, "_refresh_config", refresh)
    validation_report = {"status": "passed", "contract": {"quant_dtype": "int"}}
    monkeypatch.setattr(
        "amct_pytorch.workflows.llm_deploy.validate_artifacts",
        lambda output_dir, plan: validation_report,
    )
    wf._run_tensorwise()
    refresh.assert_not_called()
    assert (dst / CONFIG_JSON).read_bytes() == (src / CONFIG_JSON).read_bytes()
    assert (
        json.loads((dst / "deployment_validation.json").read_text())
        == validation_report
    )


def test_weight_conversion_workflow_strips_quant_config_and_skips_sidecar(
    tmp_path, monkeypatch
):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    cfg = {
        "model_type": "glm_moe_dsa",
        "expert_dtype": "fp4",
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [32, 32],
        },
        "custom_flag": True,
    }
    (src / CONFIG_JSON).write_text(json.dumps(cfg), encoding="utf-8")
    (src / "hf_quant_config.json").write_text('{"model": {}}', encoding="utf-8")
    mod = "model.layers.0.mlp.gate_proj"
    save_file(
        {
            mod + ".weight": torch.ones((32, 32), dtype=torch.float8_e4m3fn),
            mod + ".weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
            "model.norm.weight": torch.ones((32,), dtype=torch.bfloat16),
        },
        str(src / MODEL_SAFETENSORS),
    )
    src_cfg = tmp_path / "source_config.json"
    src_cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "weights": [
                    {
                        "pattern": mod + ".weight",
                        "role": "mlp",
                        "format": {
                            "type": "block_fp8",
                            "block_shape": [32, 32],
                            "scale_encoding": "float",
                        },
                        "aux": {"block_scale": "{module}.weight_scale_inv"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    wf = _make_workflow(str(src), str(dst), "mxfp")
    wf.granularity = wf.args.granularity = "tensor"
    wf.args.deploy_platform = "ascend950"
    wf.args.source_config = str(src_cfg)
    wf.args.deploy_selection = DeploySelection(
        (QuantLayerRule(mod, QuantSpec("mxfp", 8, 8)),), ()
    )
    wf.pipeline = SimpleNamespace(
        args=wf.args,
        config=cfg,
        get_deploy_capabilities=lambda: {"ascend950": frozenset({"mxfp"})},
        get_deploy_candidates=lambda names: {mod},
        validate_deploy_selection=lambda selected: None,
    )
    first = wf._prepare_tensor_deploy_plan()
    assert wf._passthrough_map == {"model.norm.weight": MODEL_SAFETENSORS}
    with pytest.raises(ValueError, match="local filenames"):
        wf._prepare_tensor_deploy_plan({"weight_map": {mod + ".weight": "../bad"}})
    assert wf.deploy_plan is None
    assert wf._passthrough_map is None

    result = wf._run_tensorwise()
    assert wf.deploy_plan is not first
    assert wf._passthrough_map == {"model.norm.weight": MODEL_SAFETENSORS}
    assert not (dst / "hf_quant_config.json").exists()
    out_cfg = json.loads((dst / CONFIG_JSON).read_text(encoding="utf-8"))
    assert out_cfg == {"model_type": "glm_moe_dsa", "custom_flag": True}
    report = json.loads(Path(result["validation_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed", report


def test_repeated_prepare_invalidates_previous_selection_before_retry(tmp_path):
    (tmp_path / CONFIG_JSON).write_text(json.dumps({"model_type": "qwen3"}))
    wf = _make_workflow(model_path=str(tmp_path), quant_dtype="int")
    _tensor_json_args(wf, ("layer.*",))
    wf.pipeline = SimpleNamespace(
        config=SimpleNamespace(),
        get_deploy_candidates=lambda names: names,
        validate_deploy_selection=lambda selected: None,
    )

    def prepare(module):
        save_file(
            {module + ".weight": torch.ones(2, 4, dtype=torch.bfloat16)},
            str(tmp_path / MODEL_SAFETENSORS),
        )
        return wf._prepare_tensor_deploy_plan(
            {"weight_map": {module + ".weight": MODEL_SAFETENSORS}}
        )

    first = prepare("layer.a")
    assert wf.deploy_plan is first
    assert first.selected_modules == {"layer.a"}
    with pytest.raises(ValueError, match="matched no modules"):
        prepare("other")
    assert wf.deploy_plan is None
    assert wf._passthrough_map is None
    retry = prepare("layer.b")
    assert wf.deploy_plan is retry
    assert retry.selected_modules == {"layer.b"}
    assert prepare("layer.c").selected_modules == {"layer.c"}
    assert wf.deploy_plan.selected_modules == {"layer.c"}


def test_prepare_generic_conversion_inputs_distinguishes_empty_vs_uninitialized_passthrough(
    tmp_path,
):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        MtpSelectionReport,
        ResolvedDeployPlan,
    )
    from amct_pytorch.common.models.llm.common.deployment.schemes import (
        QuantSpec,
        get_quant_scheme,
    )
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        BF16,
        INT8,
        TensorOutput,
        TensorRef,
        WeightConversionJob,
        WeightReadPlan,
    )

    weight_key = "layer.0.proj.weight"
    extra_key = "model.norm.weight"
    source_weight_map = {
        weight_key: MODEL_SAFETENSORS,
        extra_key: MODEL_SAFETENSORS,
    }
    read = WeightReadPlan(
        weight_key,
        (2, 4),
        "linear",
        BF16,
        TensorRef(MODEL_SAFETENSORS, weight_key, "BF16", (2, 4)),
        {},
        ("test",),
    )
    job = WeightConversionJob(
        source=read,
        target_format=INT8,
        quant_spec=QuantSpec("int", 8, 8),
        steps=("bf16_to_int8",),
        output={"weight": TensorOutput(weight_key, "I8", (2, 4))},
    )
    empty = frozenset()
    wf = _make_workflow(model_path=str(tmp_path), quant_dtype="int")
    wf._passthrough_map = None

    # 已初始化且合法为空 ({}) 时，不应误回退到 derive_passthrough_map。
    initialized_empty_plan = ResolvedDeployPlan(
        module_schemes={"layer.0.proj": get_quant_scheme(QuantSpec("int", 8, 8))},
        ignored_modules=empty,
        unselected_weight_modules=empty,
        match_counts={},
        mtp=MtpSelectionReport(empty, empty, empty),
        weight_conversion_jobs={weight_key: job},
        passthrough_tensors={},
    )
    _, resolved_empty = wf._prepare_generic_conversion_inputs(
        tmp_path, source_weight_map, initialized_empty_plan
    )
    assert resolved_empty == {}

    # 旧式预构建 plan (passthrough_tensors=None) 仍正确回退到 derive_passthrough_map。
    legacy_prebuilt_plan = ResolvedDeployPlan(
        module_schemes={"layer.0.proj": get_quant_scheme(QuantSpec("int", 8, 8))},
        ignored_modules=empty,
        unselected_weight_modules=empty,
        match_counts={},
        mtp=MtpSelectionReport(empty, empty, empty),
        weight_conversion_jobs={weight_key: job},
    )
    assert legacy_prebuilt_plan.passthrough_tensors is None
    assert legacy_prebuilt_plan.passthrough_map == {}
    _, resolved_legacy = wf._prepare_generic_conversion_inputs(
        tmp_path, source_weight_map, legacy_prebuilt_plan
    )
    assert resolved_legacy == {extra_key: MODEL_SAFETENSORS}
