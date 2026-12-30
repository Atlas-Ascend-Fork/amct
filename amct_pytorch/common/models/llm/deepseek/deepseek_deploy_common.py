# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared tensorwise deployment policy hooks for DeepSeek adapters."""

from __future__ import annotations

import torch


class DeepSeekTensorwiseDeployCommon:
    """Mixin containing shared DeepSeek tensorwise deploy policies."""

    # Whether structured quant_layers rules may mix non-HiFP8 quant_dtypes
    # (e.g. INT8 + MXFP on DeepSeek V4.1). Mixing HiFP8 with any other
    # quant_dtype is always rejected; V4 keeps this False (single quant_dtype).
    _allow_mixed_non_hifp: bool = False

    @property
    def unselected_mxfp4_format(self):
        # Preserve downstream HiFP8 expectation for unselected MXFP4 experts.
        from ..common.deployment.weight_conversion_types import BF16, FP32

        if not self._is_hif8() or torch.get_default_dtype() == torch.bfloat16:
            return BF16
        if torch.get_default_dtype() != torch.float32:
            raise ValueError(
                "DeepSeek HiFP8 requires a float32 or bfloat16 default dtype"
            )
        return FP32

    def hifp8_groups(self, name, shape):
        if not name.endswith(".attn.wo_a"):
            return 1
        text = self.config.get("text_config", self.config)
        groups = self._required_int(text, "o_groups")
        rank = self._required_int(text, "o_lora_rank")
        if groups <= 0 or rank <= 0 or shape[0] != groups * rank:
            raise ValueError(f"{name}: expected o_groups * o_lora_rank rows")
        return groups

    def _is_hif8(self):
        return getattr(getattr(self, "args", None), "quant_dtype", None) == "hifp"

    @staticmethod
    def _required_int(text_config, key):
        value = text_config.get(key)
        if type(value) is not int:
            raise ValueError(
                f"config.json text_config requires integer '{key}' for HiFloat8 "
                f"export, got {value!r}"
            )
        return value

    @classmethod
    def validate_deploy_args(cls, args):
        model_name = getattr(args, "model_name", "")
        if not model_name:
            raise ValueError("--model_name is required")
        capabilities = cls.get_deploy_capabilities()
        supported_dtypes = frozenset().union(*capabilities.values())
        cli_dtype = getattr(args, "quant_dtype", None)
        if (
            getattr(args, "granularity", None) == "tensor"
            and cli_dtype
            and cli_dtype not in supported_dtypes
        ):
            raise NotImplementedError(
                f"{model_name} tensor deployment with quant_dtype '{cli_dtype}' "
                "is temporarily unsupported"
            )

        from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
            DeploySelection,
            load_deploy_selection,
        )
        from amct_pytorch.common.models.llm.common.deployment.schemes import (
            configured_schemes,
            resolve_deploy_platform,
        )

        if getattr(args, "granularity", None) != "tensor":
            raise NotImplementedError(
                f"{model_name} supports tensor deployment only; PTQ is not implemented"
            )
        path = getattr(args, "quant_layers_config", None)
        if path:
            args.deploy_selection = load_deploy_selection(path)
        elif not isinstance(getattr(args, "deploy_selection", None), DeploySelection):
            raise ValueError(f"{model_name} requires --quant_layers_config")
        selection = args.deploy_selection
        platform = resolve_deploy_platform(getattr(args, "deploy_platform", None))
        allowed = capabilities.get(platform)
        if allowed is None:
            raise ValueError(
                f"{model_name} does not support Deployment platform {platform!r}"
            )
        if not selection.uses_structured_rules:
            raise ValueError(
                f"{model_name} tensor deployment requires structured quant_layers rules"
            )
        allow_dequant_only = (
            bool(getattr(args, "allow_quantized_source", False))
            and getattr(args, "source_config", None) is None
        )
        if not selection.quant_layers and not allow_dequant_only:
            if getattr(args, "source_config", None) is not None:
                raise ValueError(
                    f"{model_name} with --source_config requires a nonempty "
                    "quantization scheme"
                )
            raise ValueError(
                f"{model_name} requires a nonempty quantization scheme "
                "(or pass --allow_quantized_source for dequant-only)"
            )
        rule_dtypes = {
            scheme.quant_dtype
            for scheme in configured_schemes(selection, allow_empty=allow_dequant_only)
        }
        if not rule_dtypes:
            args.quant_dtype = cli_dtype or ""
            return
        if not cls._allow_mixed_non_hifp and len(rule_dtypes) != 1:
            raise ValueError(
                f"{model_name} requires a single deployment quant_dtype, "
                f"got {sorted(rule_dtypes)}"
            )
        if "hifp" in rule_dtypes and len(rule_dtypes) > 1:
            raise ValueError(
                f"{model_name} cannot mix hifp with other quant_dtype values: "
                f"{sorted(rule_dtypes)}"
            )
        if cli_dtype and (len(rule_dtypes) != 1 or cli_dtype not in rule_dtypes):
            raise ValueError(
                f"{model_name} --quant_dtype does not match "
                "quant_layers_config: "
                f"{cli_dtype!r} != {sorted(rule_dtypes)}"
            )
        unsupported = rule_dtypes - allowed
        if unsupported:
            raise ValueError(
                f"{model_name} on {platform} does not support quant_dtype "
                f"values: {sorted(unsupported)}"
            )
        args.quant_dtype = next(iter(rule_dtypes)) if len(rule_dtypes) == 1 else ""
