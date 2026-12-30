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

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from . import test_hyv4_adapter as adapter_tests

from amct_pytorch.common.models.llm.common.deployment.deploy_export import (
    adapt_payload,
    quant_payload,
)
from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY
from amct_pytorch.workflows.llm_deploy import LlmDeployWorkflow

pytestmark = pytest.mark.cpu
checkpoint = adapter_tests.checkpoint


def _workflow(checkpoint, quant_dtype="int", platform=None, profile=None):
    from amct_pytorch.cli.llm.args import parser_gen

    if profile is None:
        profile = (
            Path(__file__).resolve().parents[6]
            / "amct_pytorch/configs/deploy/hy/hy_v4/hy_v4_w8a8_int.json"
        )
    source_config = (
        Path(__file__).resolve().parents[6]
        / "amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json"
    )
    with patch(
        "sys.argv",
        [
            "deploy",
            "--model",
            str(checkpoint.model),
            "--model_name",
            "hy_v4",
            "--granularity",
            "tensor",
            "--deploy_platform",
            platform or ("ascend950" if quant_dtype == "mxfp" else "A3"),
            "--source_config",
            str(source_config),
            "--quant_layers_config",
            str(profile),
            "--output_dir",
            str(checkpoint.output),
            "--device",
            "cpu",
        ],
    ):
        args = parser_gen(command="deploy")
    return LlmDeployWorkflow(args)


def _mxfp_profile(tmp_path, *, expert_bits=8):
    profile = (
        Path(__file__).resolve().parents[6]
        / "amct_pytorch/configs/deploy/hy/hy_v4/hy_v4_w8a8_int.json"
    )
    selection = json.loads(profile.read_text(encoding="utf-8"))
    for rule in selection["quant_layers"]:
        rule.update(quant_dtype="mxfp", w_bits=expert_bits, a_bits=expert_bits)
    mxfp_profile = tmp_path / "hy_v4_mxfp.json"
    mxfp_profile.write_text(json.dumps(selection), encoding="utf-8")
    return mxfp_profile


def _read_output(output):
    index = json.loads(
        (output / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    tensors = {}
    for filename in set(index["weight_map"].values()):
        tensors.update(load_file(str(output / filename)))
    return index, tensors


def _logical_tensors(checkpoint, workflow):
    from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
        read_tensor_ref,
    )

    logical = {
        key: checkpoint.tensors[key]
        for key in workflow._passthrough_map
        if key in checkpoint.tensors
    }
    for key, job in workflow.deploy_plan.weight_conversion_jobs.items():
        logical[key] = read_tensor_ref(checkpoint.model, job.source.weight)
    return logical


@pytest.mark.parametrize("single", [False, True])
def test_int_workflow_uses_common_bf16_exporter(checkpoint, single):
    checkpoint.write(single=single)
    workflow = _workflow(checkpoint)
    result = workflow.run()
    plan = workflow.deploy_plan
    index, output = _read_output(checkpoint.output)
    description = json.loads(
        (checkpoint.output / "quant_model_description.json").read_text()
    )

    assert json.loads(Path(result["validation_path"]).read_text())["status"] == "passed"
    assert workflow._quantized_modules == plan.selected_modules
    assert len(plan.selected_modules) == 12
    assert index["metadata"]["total_size"] == sum(
        tensor.numel() * tensor.element_size() for tensor in output.values()
    )
    assert (checkpoint.output / "config.json").read_bytes() == (
        checkpoint.model / "config.json"
    ).read_bytes()

    for name, original in _logical_tensors(checkpoint, workflow).items():
        if name in plan.selected_weight_keys:
            module = name.removesuffix(".weight")
            assert output[name].dtype == torch.int8
            scale = output[module + ".weight_scale"]
            offset = output[module + ".weight_offset"]
            assert scale.dtype == offset.dtype == torch.bfloat16
            assert scale.shape == offset.shape == (original.shape[0], 1)
            assert torch.isfinite(scale).all() and (scale > 0).all()
            assert torch.count_nonzero(offset) == 0
            expected = adapt_payload(
                name, quant_payload(DTYPE_REGISTRY.get("int"), name, original, 8)
            )
            for key, value in expected.items():
                assert torch.equal(output[key], value)
            assert description[name] == "W8A8_DYNAMIC"
        else:
            assert torch.equal(output[name], original)
            assert description[name] == "FLOAT"


@pytest.mark.parametrize("checkpoint", [True], indirect=True)
def test_mxfp_workflow_uses_same_selection(checkpoint, tmp_path):
    checkpoint.write(single=True)
    workflow = _workflow(checkpoint, "mxfp", profile=_mxfp_profile(tmp_path))
    workflow.run()
    plan = workflow.deploy_plan
    _, output = _read_output(checkpoint.output)
    description = json.loads(
        (checkpoint.output / "quant_model_description.json").read_text()
    )

    assert workflow._quantized_modules == plan.selected_modules
    assert len(plan.selected_modules) == 12
    assert description["model_quant_type"] == "W8A8_MXFP8"
    for name, original in _logical_tensors(checkpoint, workflow).items():
        if name in plan.selected_weight_keys:
            module = name.removesuffix(".weight")
            assert output[name].dtype == torch.float8_e4m3fn
            assert output[module + ".weight_scale"].dtype == torch.uint8
            assert module + ".weight_offset" not in output
        else:
            assert torch.equal(output[name], original)


@pytest.mark.parametrize("checkpoint", [True], indirect=True)
def test_mixed_expert_export(checkpoint, tmp_path):
    profile = _mxfp_profile(tmp_path, expert_bits=4)
    _workflow(checkpoint, "mxfp", profile=profile).run()
    description = json.loads(
        (checkpoint.output / "quant_model_description.json").read_text()
    )
    _, output = _read_output(checkpoint.output)
    for name, original in checkpoint.tensors.items():
        if not name.startswith("model.layers.") or ".self_attn." not in name:
            continue
        assert description[name] == "FLOAT"
        assert output[name].dtype == original.dtype
        assert torch.equal(output[name], original)
    assert description["model.layers.1.mlp.experts.0.gate_proj.weight"] == "W4A4_MXFP4"
    assert description["model.mtp_layers.0.self_attn.o_proj.weight"] == "FLOAT"


def test_partial_selection_still_uses_public_plan(checkpoint):
    from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
        DeploySelection,
        QuantLayerRule,
        QuantSpec,
    )

    workflow = _workflow(checkpoint)
    selected = "model.layers.1.mlp.experts.0.gate_proj"
    workflow.args.deploy_selection = DeploySelection(
        (QuantLayerRule(selected, QuantSpec("int", 8, 8)),),
        ("model.mtp_layers.*",),
    )
    workflow.run()
    _, output = _read_output(checkpoint.output)
    assert workflow._quantized_modules == {selected}
    assert output[selected + ".weight"].dtype == torch.int8


def test_mxfp_is_rejected_on_a3_before_export(checkpoint, tmp_path):
    with pytest.raises(ValueError, match="does not support"):
        _workflow(
            checkpoint,
            "mxfp",
            platform="A3",
            profile=_mxfp_profile(tmp_path),
        ).run()
    assert not checkpoint.output.exists()
