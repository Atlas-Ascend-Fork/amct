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

"""Contracts shared by tensor deployment producers and validators."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .vllm_adapter import VLLMQuantTypeSpec, build_quant_type


@dataclass(frozen=True)
class QuantSpec:
    """Complete module quantization identity used by a deployment artifact."""

    quant_dtype: str
    weight_bits: int
    activation_bits: int


@dataclass(frozen=True)
class QuantScheme:
    """VLLM metadata and tensor contract for one supported scheme."""

    spec: QuantSpec
    model_quant_type: str
    group_size: int
    tensor_suffixes: tuple[str, ...]
    weight_dtype: str
    scale_dtype: str
    global_fields: tuple[tuple[str, object], ...]

    @property
    def key(self):
        return self.spec

    @property
    def quant_dtype(self):
        return self.spec.quant_dtype

    @property
    def weight_bits(self):
        return self.spec.weight_bits

    @property
    def activation_bits(self):
        return self.spec.activation_bits

    def globals_dict(self):
        return dict(self.global_fields)


_INT_W8A8 = QuantSpec("int", 8, 8)
_MXFP_W8A8 = QuantSpec("mxfp", 8, 8)
_MXFP_W4A8 = QuantSpec("mxfp", 4, 8)
_MXFP_W4A4 = QuantSpec("mxfp", 4, 4)
_HIFP_W8A8 = QuantSpec("hifp", 8, 8)
_HIFP_W4A4 = QuantSpec("hifp", 4, 4)


def _build_scheme_quant_type(spec: VLLMQuantTypeSpec, expected: str) -> str:
    """Resolve a vLLM-Ascend type name while guarding the published contract."""
    quant_type = build_quant_type(spec)
    if quant_type != expected:
        raise RuntimeError(
            f"Unexpected deployment quant type for {spec}: "
            f"expected {expected!r}, got {quant_type!r}"
        )
    return quant_type


_INT_W8A8_TYPE = _build_scheme_quant_type(
    VLLMQuantTypeSpec("int", 8, 8), "W8A8_DYNAMIC"
)
_MXFP_W8A8_TYPE = _build_scheme_quant_type(
    VLLMQuantTypeSpec("mxfp", 8, 8), "W8A8_MXFP8"
)
_MXFP_W4A8_TYPE = _build_scheme_quant_type(VLLMQuantTypeSpec("mxfp", 4, 8), "W4A8_MXFP")
_MXFP_W4A4_TYPE = _build_scheme_quant_type(
    VLLMQuantTypeSpec("mxfp", 4, 4), "W4A4_MXFP4"
)
_HIFP_W8A8_TYPE = _build_scheme_quant_type(
    VLLMQuantTypeSpec("hifp", 8, 8), "W8A8_HIFP8"
)
_HIFP_W4A4_TYPE = _build_scheme_quant_type(
    VLLMQuantTypeSpec("hifp", 4, 4), "W4A4_HIFP4"
)

QUANT_SCHEMES = {
    _INT_W8A8: QuantScheme(
        spec=_INT_W8A8,
        model_quant_type=_INT_W8A8_TYPE,
        group_size=0,
        tensor_suffixes=(".weight", ".weight_scale", ".weight_offset"),
        weight_dtype="I8",
        scale_dtype="BF16",
        global_fields=(
            ("version", "1.0.0"),
            ("model_quant_type", _INT_W8A8_TYPE),
            ("metadata", {}),
            ("group_size", 0),
            ("is_rot_used", False),
        ),
    ),
    _MXFP_W8A8: QuantScheme(
        spec=_MXFP_W8A8,
        model_quant_type=_MXFP_W8A8_TYPE,
        group_size=32,
        tensor_suffixes=(".weight", ".weight_scale"),
        weight_dtype="F8_E4M3",
        scale_dtype="U8",
        global_fields=(
            ("version", "1.0.0"),
            ("model_quant_type", _MXFP_W8A8_TYPE),
            ("metadata", {}),
            ("group_size", 32),
            ("optional", {}),
        ),
    ),
    _MXFP_W4A8: QuantScheme(
        spec=_MXFP_W4A8,
        model_quant_type=_MXFP_W4A8_TYPE,
        group_size=32,
        tensor_suffixes=(".weight", ".weight_scale"),
        weight_dtype="U8",
        scale_dtype="U8",
        global_fields=(
            ("version", "1.0.0"),
            ("model_quant_type", _MXFP_W4A8_TYPE),
            ("metadata", {}),
            ("group_size", 32),
            ("optional", {}),
        ),
    ),
    _MXFP_W4A4: QuantScheme(
        spec=_MXFP_W4A4,
        model_quant_type=_MXFP_W4A4_TYPE,
        group_size=32,
        tensor_suffixes=(".weight", ".weight_scale"),
        weight_dtype="U8",
        scale_dtype="U8",
        global_fields=(
            ("version", "1.0.0"),
            ("model_quant_type", _MXFP_W4A4_TYPE),
            ("metadata", {}),
            ("group_size", 32),
            ("optional", {}),
        ),
    ),
    _HIFP_W8A8: QuantScheme(
        spec=_HIFP_W8A8,
        model_quant_type=_HIFP_W8A8_TYPE,
        group_size=0,
        tensor_suffixes=(".weight", ".weight_scale"),
        weight_dtype="U8",
        scale_dtype="F32",
        global_fields=(
            ("version", "1.0.0"),
            ("model_quant_type", _HIFP_W8A8_TYPE),
            ("metadata", {}),
            ("group_size", 0),
            ("optional", {}),
        ),
    ),
    _HIFP_W4A4: QuantScheme(
        spec=_HIFP_W4A4,
        model_quant_type=_HIFP_W4A4_TYPE,
        group_size=64,
        # AMCT HiF4 blockwise layout: packed uint8 weight + 4-byte group scale.
        tensor_suffixes=(".weight", ".scale"),
        weight_dtype="U8",
        scale_dtype="U8",
        global_fields=(
            ("version", "1.0.0"),
            ("model_quant_type", _HIFP_W4A4_TYPE),
            ("metadata", {}),
            ("group_size", 64),
            ("optional", {}),
        ),
    ),
}

PLATFORM_QUANT_DTYPES = {
    "A3": frozenset({"int"}),
    "ascend950": frozenset({"int", "mxfp", "hifp"}),
}
DEFAULT_DEPLOY_PLATFORM = "A3"


def resolve_deploy_platform(deploy_platform: str | None) -> str:
    """Resolve the common deployment platform default."""
    return deploy_platform or DEFAULT_DEPLOY_PLATFORM


def get_quant_scheme(key: QuantSpec) -> QuantScheme:
    """Resolve a complete supported scheme or raise a clear configuration error."""
    try:
        return QUANT_SCHEMES[key]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "Unsupported deployment quantization scheme: "
            f"({getattr(key, 'quant_dtype', None)!r}, "
            f"{getattr(key, 'weight_bits', None)!r}, "
            f"{getattr(key, 'activation_bits', None)!r}); "
            "supported schemes are int/W8A8, mxfp/W8A8, mxfp/W4A8, "
            "mxfp/W4A4, hifp/W8A8, hifp/W4A4"
        ) from exc


def effective_schemes(schemes: Iterable[QuantScheme]) -> tuple[QuantScheme, ...]:
    """Unique selected contracts in first-use order, excluding ignored rules."""
    return tuple({scheme.spec: scheme for scheme in schemes}.values())


def validate_quant_spec(spec: QuantSpec, path: str) -> None:
    """Check the rule schema independently of the deployment registry."""
    if not isinstance(spec.quant_dtype, str) or spec.quant_dtype not in {
        "int",
        "mxfp",
        "hifp",
    }:
        raise ValueError(
            f"{path}.quant_dtype={spec.quant_dtype!r}: expected 'int', 'mxfp', or 'hifp'"
        )
    for field, value in (
        ("w_bits", spec.weight_bits),
        ("a_bits", spec.activation_bits),
    ):
        if type(value) is not int or value not in {4, 8}:
            raise ValueError(f"{path}.{field}={value!r}: expected 4 or 8")
    if (spec.weight_bits, spec.activation_bits) not in {(8, 8), (4, 8), (4, 4)}:
        raise ValueError(
            f"{path}: Quantization configuration compatibility issue: "
            f"bit combination W{spec.weight_bits}A{spec.activation_bits} "
            "is outside the AMCT selection schema; "
            "expected W8A8, W4A8, or W4A4"
        )


def configured_schemes(
    selection, *, deploy_platform: str | None = None, allow_empty: bool = False
) -> tuple[QuantScheme, ...]:
    """Resolve all declarations in first-use order, including ignored rules.

    Check platform support before registry lookup. Keep the first rule location
    per spec so diagnostics do not depend on the hash seed or module selection.
    """
    if deploy_platform is not None and deploy_platform not in PLATFORM_QUANT_DTYPES:
        raise ValueError(f"Unsupported Deployment platform: {deploy_platform!r}")

    locations = {}
    for index, rule in enumerate(getattr(selection, "quant_layers", ())):
        spec = getattr(rule, "quant_spec", None)
        if spec is None:
            raise ValueError("Deployment JSON requires structured quant_layers rules")
        location = f"quant_layers[{index}] pattern={rule.pattern!r}"
        validate_quant_spec(spec, location)
        if (
            deploy_platform is not None
            and spec.quant_dtype not in PLATFORM_QUANT_DTYPES[deploy_platform]
        ):
            raise ValueError(
                f"{location}: Deployment platform {deploy_platform} does not support "
                f"quant_dtype {spec.quant_dtype!r}"
            )
        locations.setdefault(spec, location)
    if not locations:
        if allow_empty:
            return ()
        raise ValueError("Deployment requires a nonempty quantization scheme")

    schemes = []
    for spec, location in locations.items():
        try:
            schemes.append(get_quant_scheme(spec))
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc
    return tuple(schemes)


def validate_selection_quant_scheme(selection) -> None:
    """Validate that a JSON selection contains supported deployment schemes.

    Empty ``quant_layers`` is allowed for dequant-only tensorwise conversion
    (e.g. MXFP4 -> BF16); callers must opt in via ``--allow_quantized_source``.
    """
    configured_schemes(selection, allow_empty=True)


def validate_platform_quant_scheme(selection, deploy_platform: str) -> None:
    """Check every declared dtype and complete specification for this platform."""
    configured_schemes(
        selection,
        deploy_platform=resolve_deploy_platform(deploy_platform),
        allow_empty=True,
    )
