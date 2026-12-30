# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

import importlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import QuantSpec
from amct_pytorch.common.models.llm.common.deployment.schemes import get_quant_scheme


def validate(path, quant_dtype="int"):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    )
    return module.validate_artifacts(
        path,
        SimpleNamespace(
            module_schemes={"x": get_quant_scheme(QuantSpec(quant_dtype, 8, 8))},
            selected_modules=frozenset({"x"}),
        ),
    )


@pytest.fixture
def artifacts(tmp_path):
    tensors = {
        "x.weight": torch.ones(2, 3, dtype=torch.int8),
        "x.weight_scale": torch.ones(2, 1, dtype=torch.bfloat16),
        "x.weight_offset": torch.zeros(2, 1, dtype=torch.bfloat16),
        "model.layers.2.eh_proj.weight": torch.ones(2, 3, dtype=torch.bfloat16),
    }
    description = {
        "version": "1.0.0",
        "model_quant_type": "W8A8_DYNAMIC",
        "metadata": {},
        "group_size": 0,
        "is_rot_used": False,
    }
    description.update(
        {k: "W8A8_DYNAMIC" if k.startswith("x.") else "FLOAT" for k in tensors}
    )
    index = {
        "metadata": {"total_size": 26},
        "weight_map": dict.fromkeys(tensors, "one.safetensors"),
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 2, "num_nextn_predict_layers": 1})
    )

    def write():
        save_file(tensors, str(tmp_path / "one.safetensors"))
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
        (tmp_path / "quant_model_description.json").write_text(json.dumps(description))

    write()
    return tmp_path, tensors, index, description, write


def test_valid_artifacts_report_header_bytes_and_counts(artifacts):
    path, *_ = artifacts
    report = validate(path)
    assert report["status"] == "passed"
    assert report["total_tensor_bytes"] == 26
    assert report["tensor_count"] == 4 and report["selected_modules"] == 1
    assert report["dynamic_tensor_count"] == 3 and report["float_tensor_count"] == 1
    assert all(value == 0 for value in report["error_counts"].values())
    assert report["contract"] == {
        "quant_dtype": "int",
        "weight_bits": 8,
        "activation_bits": 8,
        "model_quant_type": "W8A8_DYNAMIC",
        "group_size": 0,
    }
    assert report["artifacts"] == {
        "config": "config.json",
        "description": "quant_model_description.json",
        "index": "model.safetensors.index.json",
        "shards": ["one.safetensors"],
    }


@pytest.fixture
def mxfp_artifacts(tmp_path):
    tensors = {
        "x.weight": torch.ones(2, 64).to(torch.float8_e4m3fn),
        "x.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
        "model.norm.weight": torch.ones(2, 64, dtype=torch.bfloat16),
    }
    description = {
        "version": "1.0.0",
        "model_quant_type": "W8A8_MXFP8",
        "metadata": {},
        "group_size": 32,
        "optional": {},
        "x.weight": "W8A8_MXFP8",
        "x.weight_scale": "W8A8_MXFP8",
        "model.norm.weight": "FLOAT",
    }
    index = {
        "metadata": {"total_size": 388},
        "weight_map": dict.fromkeys(tensors, "one.safetensors"),
    }
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    save_file(tensors, str(tmp_path / "one.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))
    return tmp_path


def test_valid_mxfp8_artifacts_report_header_bytes_and_counts(mxfp_artifacts):
    report = validate(mxfp_artifacts, quant_dtype="mxfp")

    assert report["status"] == "passed"
    assert report["total_tensor_bytes"] == 388
    assert report["dynamic_tensor_count"] == 2
    assert report["float_tensor_count"] == 1
    assert report["contract"]["quant_dtype"] == "mxfp"
    assert report["contract"]["model_quant_type"] == "W8A8_MXFP8"


def test_single_scheme_rejects_foreign_global_field(mxfp_artifacts):
    description_path = mxfp_artifacts / "quant_model_description.json"
    description = json.loads(description_path.read_text())
    description["is_rot_used"] = False
    description_path.write_text(json.dumps(description))

    report = validate(mxfp_artifacts, quant_dtype="mxfp")

    assert report["status"] == "failed"
    assert any("is_rot_used" in error for error in report["errors"])


def test_mixed_description_global_fields_are_not_tensors(tmp_path):
    tensors = {
        "mxfp8.weight": torch.ones(2, 64).to(torch.float8_e4m3fn),
        "mxfp8.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
        "mxfp4.weight": torch.ones(2, 32, dtype=torch.uint8),
        "mxfp4.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
    }
    description = {
        "version": "1.0.0",
        "model_quant_type": "W4A8_MXFP",
        "metadata": {},
        "group_size": 32,
        "optional": {},
        "mxfp8.weight": "W8A8_MXFP8",
        "mxfp8.weight_scale": "W8A8_MXFP8",
        "mxfp4.weight": "W4A8_MXFP",
        "mxfp4.weight_scale": "W4A8_MXFP",
    }
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    save_file(tensors, str(tmp_path / "one.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_size},
                "weight_map": dict.fromkeys(tensors, "one.safetensors"),
            }
        )
    )
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))
    plan = SimpleNamespace(
        module_schemes={
            "mxfp8": get_quant_scheme(QuantSpec("mxfp", 8, 8)),
            "mxfp4": get_quant_scheme(QuantSpec("mxfp", 4, 8)),
        },
        selected_modules=frozenset({"mxfp8", "mxfp4"}),
    )

    report = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    ).validate_artifacts(tmp_path, plan)

    assert report["status"] == "passed"


def test_mixed_contract_includes_per_module_activation_bits(tmp_path):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    )
    plan = SimpleNamespace(
        selected_modules=frozenset({"mxfp8", "mxfp4"}),
        module_schemes={
            "mxfp8": get_quant_scheme(QuantSpec("mxfp", 8, 8)),
            "mxfp4": get_quant_scheme(QuantSpec("mxfp", 4, 8)),
        },
    )

    report = module.validate_artifacts(tmp_path, plan)
    assert report["contract"] == {
        "quant_schemes": [("mxfp", 4, 8), ("mxfp", 8, 8)],
        "group_size": 32,
    }


def test_valid_mixed_int_hifp_contract_uses_zero_group_size(tmp_path):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_export"
    )
    tensors = {
        "int8.weight": torch.ones(2, 3, dtype=torch.int8),
        "int8.weight_scale": torch.ones(2, 1, dtype=torch.bfloat16),
        "int8.weight_offset": torch.zeros(2, 1, dtype=torch.bfloat16),
        "hifp8.weight": torch.ones(2, 3, dtype=torch.uint8),
        "hifp8.weight_scale": torch.ones(2, 1, dtype=torch.float32),
    }
    plan = SimpleNamespace(
        module_schemes={
            "int8": get_quant_scheme(QuantSpec("int", 8, 8)),
            "hifp8": get_quant_scheme(QuantSpec("hifp", 8, 8)),
        },
        selected_modules=frozenset({"int8", "hifp8"}),
    )
    description = module.make_description_from_plan(set(tensors), plan)
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    save_file(tensors, str(tmp_path / "one.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(
                        tensor.numel() * tensor.element_size()
                        for tensor in tensors.values()
                    )
                },
                "weight_map": dict.fromkeys(tensors, "one.safetensors"),
            }
        )
    )
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))

    report = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    ).validate_artifacts(tmp_path, plan)

    assert description["group_size"] == 0
    assert report["status"] == "passed"
    assert report["contract"]["group_size"] == 0


def test_mixed_contract_validation_reports_per_module_schemes(tmp_path):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    )
    plan = SimpleNamespace(
        module_schemes={
            "mxfp8": get_quant_scheme(QuantSpec("mxfp", 8, 8)),
            "mxfp4": get_quant_scheme(QuantSpec("mxfp", 4, 8)),
        },
        selected_modules=frozenset({"mxfp8", "mxfp4"}),
    )

    report = module.validate_artifacts(tmp_path, plan)

    assert report["contract"]["quant_schemes"] == [
        ("mxfp", 4, 8),
        ("mxfp", 8, 8),
    ]


def test_valid_mixed_contract_uses_shared_group_size(tmp_path):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    )
    tensors = {
        "mxfp8.weight": torch.ones(2, 64).to(torch.float8_e4m3fn),
        "mxfp8.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
        "mxfp4.weight": torch.ones(2, 32, dtype=torch.uint8),
        "mxfp4.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
        "model.norm.weight": torch.ones(2, 64, dtype=torch.bfloat16),
    }
    description = {
        "group_size": 32,
        "mxfp8.weight": "W8A8_MXFP8",
        "mxfp8.weight_scale": "W8A8_MXFP8",
        "mxfp4.weight": "W4A8_MXFP",
        "mxfp4.weight_scale": "W4A8_MXFP",
        "model.norm.weight": "FLOAT",
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 1}), encoding="utf-8"
    )
    save_file(tensors, str(tmp_path / "one.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 456},
                "weight_map": dict.fromkeys(tensors, "one.safetensors"),
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_description.json").write_text(
        json.dumps(description), encoding="utf-8"
    )
    plan = SimpleNamespace(
        module_schemes={
            "mxfp8": get_quant_scheme(QuantSpec("mxfp", 8, 8)),
            "mxfp4": get_quant_scheme(QuantSpec("mxfp", 4, 8)),
        },
        selected_modules=frozenset({"mxfp8", "mxfp4"}),
    )

    report = module.validate_artifacts(tmp_path, plan)

    assert report["status"] == "passed"
    assert report["contract"] == {
        "quant_schemes": [("mxfp", 4, 8), ("mxfp", 8, 8)],
        "group_size": 32,
    }


def test_artifacts_reject_config_quant_type_mismatch(artifacts):
    path, *_ = artifacts
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization_config"] = {
        "quant_method": "ascend",
        "model_quant_type": "W8A8_MXFP8",
    }
    config_path.write_text(json.dumps(config))

    report = validate(path)

    assert report["status"] == "failed"
    assert any("config.json" in error for error in report["errors"])


def test_artifacts_reject_nonlocal_index_shard(artifacts):
    path, _, index, _, write = artifacts
    index["weight_map"]["x.weight"] = "../one.safetensors"
    write()

    report = validate(path)

    assert report["status"] == "failed"
    assert any("local shard filename" in error for error in report["errors"])


def test_mxfp8_artifacts_reject_weight_offset(mxfp_artifacts):
    tensors = {
        "x.weight": torch.ones(2, 64).to(torch.float8_e4m3fn),
        "x.weight_scale": torch.ones(2, 2, dtype=torch.uint8),
        "x.weight_offset": torch.zeros(2, 1, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(2, 64, dtype=torch.bfloat16),
    }
    save_file(tensors, str(mxfp_artifacts / "one.safetensors"))
    index_path = mxfp_artifacts / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["metadata"]["total_size"] = 392
    index["weight_map"] = dict.fromkeys(tensors, "one.safetensors")
    index_path.write_text(json.dumps(index))
    description_path = mxfp_artifacts / "quant_model_description.json"
    description = json.loads(description_path.read_text())
    description["x.weight_offset"] = "FLOAT"
    description_path.write_text(json.dumps(description))

    report = validate(mxfp_artifacts, quant_dtype="mxfp")

    assert report["status"] == "failed"
    assert any("weight_offset" in error for error in report["errors"])


@pytest.mark.parametrize(
    "fault",
    [
        "missing_scale",
        "missing_offset",
        "nonzero_offset",
        "nan_scale",
        "zero_scale",
        "wrong_weight_dtype",
        "wrong_scale_dtype",
        "wrong_offset_shape",
        "index_missing",
        "index_wrong_file",
        "description_missing",
        "description_wrong",
        "duplicate",
        "total_size",
        "rotation",
        "mtp_quantized",
        "extra_tensor",
        "metadata",
        "static_parameter",
    ],
)
def test_corrupt_artifacts_fail_validation(artifacts, fault):
    path, tensors, index, description, write = artifacts
    if fault in {"missing_scale", "missing_offset"}:
        del tensors["x.weight_" + fault.removeprefix("missing_")]
    elif fault == "nonzero_offset":
        tensors["x.weight_offset"].fill_(1)
    elif fault in {"nan_scale", "zero_scale"}:
        tensors["x.weight_scale"].fill_(float("nan") if fault == "nan_scale" else 0)
    elif fault == "wrong_weight_dtype":
        tensors["x.weight"] = tensors["x.weight"].float()
    elif fault == "wrong_scale_dtype":
        tensors["x.weight_scale"] = tensors["x.weight_scale"].float()
    elif fault == "wrong_offset_shape":
        tensors["x.weight_offset"] = torch.zeros(2, dtype=torch.bfloat16)
    elif fault == "index_missing":
        del index["weight_map"]["x.weight"]
    elif fault == "index_wrong_file":
        index["weight_map"]["x.weight"] = "missing.safetensors"
    elif fault == "description_missing":
        del description["x.weight"]
    elif fault == "description_wrong":
        description["x.weight"] = "FLOAT"
    elif fault == "duplicate":
        save_file({"x.weight": tensors["x.weight"]}, str(path / "two.safetensors"))
    elif fault == "total_size":
        index["metadata"]["total_size"] += 8
    elif fault in {"rotation", "static_parameter", "extra_tensor"}:
        key = {
            "rotation": "rot.weight",
            "static_parameter": "x.input_scale",
            "extra_tensor": "extra.weight",
        }[fault]
        tensors[key] = torch.ones(1)
        if fault != "extra_tensor":
            index["weight_map"][key] = "one.safetensors"
            description[key] = "FLOAT"
            index["metadata"]["total_size"] += 4
    elif fault == "mtp_quantized":
        tensors["model.layers.2.eh_proj.weight"] = tensors[
            "model.layers.2.eh_proj.weight"
        ].to(torch.int8)
    elif fault == "metadata":
        description["is_rot_used"] = True
    write()
    report = validate(path)
    assert report["status"] == "failed"
    assert sum(report["error_counts"].values()) > 0
    assert report["errors"]


def test_validation_reads_only_auxiliary_tensor_values(artifacts, monkeypatch):
    path, *_ = artifacts
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    )
    original = module.safe_open
    reads = []

    class HeaderOnlyWeights:
        def __init__(self, *args, **kwargs):
            self.inner = original(*args, **kwargs)

        def __enter__(self):
            self.inner.__enter__()
            return self

        def __exit__(self, *args):
            return self.inner.__exit__(*args)

        def keys(self):
            return self.inner.keys()

        def get_slice(self, key):
            return self.inner.get_slice(key)

        def get_tensor(self, key):
            assert key in {"x.weight_scale", "x.weight_offset"}
            reads.append(key)
            return self.inner.get_tensor(key)

    monkeypatch.setattr(module, "safe_open", HeaderOnlyWeights)
    assert validate(path)["status"] == "passed"
    assert set(reads) == {"x.weight_scale", "x.weight_offset"}


@pytest.mark.cpu
def test_validation_detects_nested_text_config_language_model_mtp(tmp_path):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    )
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        MtpSelectionReport,
        QuantSpec,
        ResolvedDeployPlan,
    )

    mtp_mod = "model.language_model.layers.2.mlp.gate_proj"
    tensors = {
        "x.weight": torch.ones((2, 4), dtype=torch.int8),
        "x.weight_scale": torch.ones((2, 1), dtype=torch.bfloat16),
        "x.weight_offset": torch.zeros((2, 1), dtype=torch.bfloat16),
        mtp_mod + ".weight": torch.ones((2, 4), dtype=torch.int8),
        mtp_mod + ".weight_scale": torch.ones((2, 1), dtype=torch.bfloat16),
        mtp_mod + ".weight_offset": torch.zeros((2, 1), dtype=torch.bfloat16),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm5_next",
                "text_config": {
                    "num_hidden_layers": 2,
                    "num_nextn_predict_layers": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(t.nbytes for t in tensors.values()),
                },
                "weight_map": dict.fromkeys(tensors, "model.safetensors"),
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_description.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "model_quant_type": "W8A8_DYNAMIC",
                "metadata": {},
                "group_size": 0,
                "is_rot_used": False,
                "x.weight": "W8A8_DYNAMIC",
                "x.weight_scale": "W8A8_DYNAMIC",
                "x.weight_offset": "W8A8_DYNAMIC",
                mtp_mod + ".weight": "W8A8_DYNAMIC",
                mtp_mod + ".weight_scale": "W8A8_DYNAMIC",
                mtp_mod + ".weight_offset": "W8A8_DYNAMIC",
            }
        ),
        encoding="utf-8",
    )
    spec = QuantSpec("int", 8, 8)
    plan = ResolvedDeployPlan(
        module_schemes={"x": get_quant_scheme(spec), mtp_mod: get_quant_scheme(spec)},
        ignored_modules=frozenset(),
        unselected_weight_modules=frozenset(),
        match_counts={"*": 2},
        mtp=MtpSelectionReport(frozenset({mtp_mod}), frozenset(), frozenset({mtp_mod})),
    )
    report = module.validate_artifacts(tmp_path, plan)
    assert report["status"] == "failed"
    assert any("MTP must remain FLOAT" in err for err in report["errors"])


def test_validate_artifacts_rejects_quantized_model_mtp_layers(artifacts):
    from amct_pytorch.common.models.llm.common.deployment.deploy_validation import (
        validate_artifacts,
    )

    path, tensors, index, description, write = artifacts
    mtp_mod = "model.mtp_layers.0.mlp.down_proj"
    tensors[mtp_mod + ".weight"] = torch.ones((2, 2), dtype=torch.int8)
    tensors[mtp_mod + ".weight_scale"] = torch.ones((2, 1), dtype=torch.bfloat16)
    tensors[mtp_mod + ".weight_offset"] = torch.zeros((2, 1), dtype=torch.bfloat16)
    for suffix in (".weight", ".weight_scale", ".weight_offset"):
        key = mtp_mod + suffix
        index["weight_map"][key] = "one.safetensors"
        description[key] = "W8A8_DYNAMIC"
        index["metadata"]["total_size"] += (
            tensors[key].numel() * tensors[key].element_size()
        )
    write()
    spec = QuantSpec("int", 8, 8)
    plan = SimpleNamespace(
        module_schemes={"x": get_quant_scheme(spec), mtp_mod: get_quant_scheme(spec)},
        selected_modules=frozenset({"x", mtp_mod}),
        mtp=None,
    )
    report = validate_artifacts(path, plan)
    assert report["status"] == "failed"
    assert any("MTP must remain FLOAT" in err for err in report["errors"])


@pytest.mark.parametrize(
    "source_dtype, value, error",
    [
        ("I64", torch.arange(3), None),
        ("I32", torch.arange(3, dtype=torch.int32), None),
        ("I32", torch.arange(3), "dtype"),
        ("I64", torch.arange(3, dtype=torch.float32), "dtype"),
        ("BF16", torch.arange(3, dtype=torch.float32), "dtype"),
        ("I64", torch.arange(3).reshape(1, 3), "shape"),
        ("I64", None, "missing"),
    ],
)
def test_passthrough_requires_source_key_dtype_and_shape(
    artifacts, source_dtype, value, error
):
    from amct_pytorch.common.models.llm.common.deployment.deploy_validation import (
        validate_artifacts,
    )

    from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
        TensorRef,
    )

    path, tensors, index, description, write = artifacts
    key = "model.lookup.offsets"
    if value is not None:
        tensors[key] = value
        index["metadata"]["total_size"] += value.numel() * value.element_size()
        index["weight_map"][key] = "one.safetensors"
        description[key] = "FLOAT"
        write()
    plan = SimpleNamespace(
        module_schemes={"x": get_quant_scheme(QuantSpec("int", 8, 8))},
        selected_modules=frozenset({"x"}),
        passthrough_tensors={
            key: TensorRef("one.safetensors", key, source_dtype, (3,))
        },
    )
    report = validate_artifacts(path, plan)
    if error is None:
        assert report["status"] == "passed"
        assert validate(path)["error_counts"]["dtype"] == 1
    else:
        assert report["status"] == "failed"
        assert report["error_counts"][error] == 1


def test_passthrough_uses_source_headers_not_rank_dtype_or_suffix(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
        ConfigSourceLayout,
    )
    from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
        inspect_source_checkpoint,
    )

    (tmp_path / "config.json").write_text("{}")
    buffers = {
        "lookup.offsets": torch.arange(3),
        "lookup.table.weight": torch.arange(6, dtype=torch.int32).reshape(2, 3),
        "flags": torch.tensor(True),
        "conv.weight": torch.ones(2, 1, 4, dtype=torch.bfloat16),
        "norm.weight": torch.ones(3, dtype=torch.float32),
    }
    linear = "proj.weight"
    save_file(
        {**buffers, linear: torch.ones(4, 32, dtype=torch.bfloat16)},
        tmp_path / "model.safetensors",
    )
    layout = ConfigSourceLayout(
        {
            "version": 1,
            "weights": [{"pattern": linear, "role": "linear", "format": "bf16"}],
        }
    )
    plan = inspect_source_checkpoint(tmp_path, layout_adapter=layout)
    assert not plan.diagnostics
    assert set(plan.weights) == {linear}
    assert set(plan.passthrough_tensors) == set(buffers)
    assert plan.passthrough_tensors["lookup.table.weight"].storage_dtype == "I32"
    for key, ref in plan.passthrough_tensors.items():
        assert ref.storage_shape == tuple(buffers[key].shape)


def test_mxfp_rejects_reserved_ue8m0_scale_code(tmp_path):
    from amct_pytorch.common.models.llm.common.deployment.deploy_validation import (
        validate_artifacts,
    )

    tensors = {
        "x.weight": torch.ones((4, 32), dtype=torch.float8_e4m3fn),
        "x.weight_scale": torch.full((4, 1), 127, dtype=torch.uint8),
    }
    tensors["x.weight_scale"][0, 0] = 0xFF
    save_file(tensors, tmp_path / "one.safetensors")
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total},
                "weight_map": dict.fromkeys(tensors, "one.safetensors"),
            }
        )
    )
    (tmp_path / "quant_model_description.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "model_quant_type": "W8A8_MXFP8",
                "group_size": 32,
                "x.weight": "W8A8_MXFP8",
                "x.weight_scale": "W8A8_MXFP8",
            }
        )
    )
    plan = SimpleNamespace(
        module_schemes={"x": get_quant_scheme(QuantSpec("mxfp", 8, 8))},
        selected_modules=frozenset({"x"}),
    )
    report = validate_artifacts(tmp_path, plan)
    assert report["status"] == "failed"
    assert report["error_counts"]["values"] == 1


def test_hif4_scale_expects_trailing_group_dim(tmp_path):
    module = importlib.import_module(
        "amct_pytorch.common.models.llm.common.deployment.deploy_validation"
    )
    # Wrong rank-2 scale should fail; expected HiF4 shape is [out, groups, 4].
    tensors = {
        "x.weight": torch.zeros(2, 32, dtype=torch.uint8),
        "x.scale": torch.zeros(2, 1, dtype=torch.uint8),
    }
    description = {
        "version": "1.0.0",
        "model_quant_type": "W4A4_HIFP4",
        "metadata": {},
        "group_size": 64,
        "optional": {},
        "x.weight": "W4A4_HIFP4",
        "x.scale": "W4A4_HIFP4",
    }
    index = {
        "metadata": {"total_size": 66},
        "weight_map": dict.fromkeys(tensors, "one.safetensors"),
    }
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    save_file(tensors, str(tmp_path / "one.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))
    report = module.validate_artifacts(
        tmp_path,
        SimpleNamespace(
            module_quant_specs={"x": QuantSpec("hifp", 4, 4)},
            selected_modules=frozenset({"x"}),
        ),
    )
    assert report["status"] == "failed"
    assert report["error_counts"]["shape"] == 1
    assert any("[2, 1, 4]" in msg for msg in report["errors"])
