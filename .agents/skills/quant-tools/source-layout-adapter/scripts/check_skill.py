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
"""source-layout-adapter skill L1 静态契约自检脚本。

校验七类静态契约（纯标准库，不依赖 torch / NPU）：
  1. SKILL.md frontmatter 完整性（name / description）；
  2. SKILL.md 与 references/*.md 内仓内相对链接存在性与 GitHub 锚点可达性；
  3. 源码路径、AST 符号、Generic Conversion Graph 边集合及关键文档术语双向一致性；
  4. Skill 文档与 evals/routing.json 禁止残留已废弃历史符号（防契约回退）；
  5. .agents/README.md 与 .agents/docs/architecture.md 登记一致性；
  6. evals/routing.json 结构合法性与正/反路由覆盖度；
  7. references/model-profiles.md 卡片唯一性、必填字段、档位/里程碑枚举及 Layout 类名一致性。

用法：
  python .agents/skills/quant-tools/source-layout-adapter/scripts/check_skill.py [--verbose]
  python .agents/skills/quant-tools/source-layout-adapter/scripts/check_skill.py --self-test
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

SKILL_NAME = "source-layout-adapter"
SKILL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SKILL_DIR.parents[3]

LINK_RE = re.compile(r"\]\((?!https?://)([^)#\s]+)(?:#([^)\s]+))?\)")
HEADING_RE = re.compile(r"^#+\s+(.+)$", re.M)

# 源码路径 -> (必须存在的顶层/类内 AST 符号集合, 必须存在的字符串字面量集合)
SOURCE_CONTRACTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "amct_pytorch/common/models/llm/common/deployment/config_source_layout.py": (
        (
            "ConfigSourceLayout",
            "from_json",
            "iter_projections",
            "iter_full_projections",
            "non_linear_weight_keys",
        ),
        ("source_config.json", "expert_axis", "interleaved"),
    ),
    "amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py": (
        (
            "SourceLayoutAdapter",
            "inspect_source_checkpoint",
            "_read_tensor_headers",
            "_read_plan",
            "LOW_PRECISION_DTYPES",
            "EXPLICIT_QUANT_AUX_SUFFIXES",
            "PAIRED_QUANT_AUX_SUFFIXES",
            "ALLOWED_PASSTHROUGH_DTYPES",
            "_guard_unconsumed_passthrough",
        ),
        (
            "supplemental_shards",
            "non_linear_weight_keys",
            "iter_full_projections",
            ".weight_packed",
            "Low-precision tensor has no logical projection",
        ),
    ),
    "amct_pytorch/common/models/llm/common/deployment/weight_conversion_types.py": (
        (
            "TensorRef",
            "WeightFormat",
            "LogicalProjection",
            "WeightReadPlan",
            "SourceCheckpointPlan",
            "TensorOutput",
            "WeightConversionJob",
            "WeightPayload",
            "SCALE_SUFFIXES",
            "unconsumed_tensors",
            "BF16",
            "FP32",
            "INT8",
            "INT4",
            "HIFP8",
            "MXFP4",
            "MXFP8",
            "NVFP4",
        ),
        (),
    ),
    "amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py": (
        ("ConversionEdge", "CONVERSION_EDGES", "shortest_weight_path"),
        (),
    ),
    "amct_pytorch/common/models/llm/common/deployment/weight_conversion.py": (
        (
            "_can_passthrough_weight",
            "plan_weight_conversion",
            "attach_weight_conversion_jobs",
            "execute_weight_conversion",
            "read_tensor_ref",
        ),
        (),
    ),
    "amct_pytorch/common/models/llm/common/deployment/shard_writer.py": (
        (
            "MAX_OPEN_SHARDS",
            "ShardWriteResult",
            "derive_passthrough_map",
            "build_logical_weight_map",
            "convert_and_write_shard",
            "write_converted_shards",
            "strip_source_quantization_config",
        ),
        (),
    ),
    "amct_pytorch/common/models/llm/common/deployment/schemes.py": (
        ("QuantSpec", "QuantScheme", "QUANT_SCHEMES"),
        ("W8A8_HIFP8", "W8A8_DYNAMIC", "W8A8_MXFP8", "W4A8_MXFP", "W4A4_MXFP4"),
    ),
    "amct_pytorch/common/models/llm/common/deployment/deploy_validation.py": (
        ("validate_artifacts",),
        (),
    ),
    "amct_pytorch/workflows/llm_deploy.py": (
        ("_resolve_source_layout_adapter", "_prepare_tensor_deploy_plan"),
        ("hf_quant_config.json",),
    ),
    "amct_pytorch/common/models/llm/glm/glm5_3/glm5_3.py": (
        (
            "GLM5_3",
            "validate_deploy_args",
            "get_deploy_capabilities",
            "get_deploy_candidates",
            "validate_deploy_selection",
            "validate_deploy_quant_specs",
        ),
        (),
    ),
    "amct_pytorch/common/models/llm/deepseek/deepseek_deploy_common.py": (
        (
            "DeepSeekTensorwiseDeployCommon",
            "validate_deploy_args",
            "hifp8_groups",
            "unselected_mxfp4_format",
        ),
        (),
    ),
    "amct_pytorch/common/models/llm/deepseek/deepseek_v4_1/deepseekv4_1.py": (
        (
            "DeepseekV41",
            "get_deploy_capabilities",
            "get_deploy_candidates",
            "validate_deploy_selection",
            "validate_deploy_quant_specs",
        ),
        (),
    ),
    "amct_pytorch/common/models/__init__.py": (
        ("MODEL_REGISTRY",),
        (),
    ),
}

EXPECTED_CONVERSION_EDGES = (
    "block_fp8_to_mxfp8",
    "mxfp4_to_mxfp8",
    "mxfp4_to_fp32",
    "to_bf16",
    "bf16_to_mxfp4",
    "bf16_to_mxfp8",
    "bf16_to_int8",
    "bf16_to_int4",
    "bf16_to_hifp8",
)

REQUIRED_DOC_TERMS = (
    "ConfigSourceLayout",
    "SourceLayoutAdapter",
    "source_config.json",
    "--source_config",
    "iter_projections",
    "iter_full_projections",
    "non_linear_weight_keys",
    "supplemental_shards",
    "derive_passthrough_map",
    "build_logical_weight_map",
    "unconsumed_tensors",
    "passthrough_tensors",
    "_can_passthrough_weight",
    "EXPLICIT_QUANT_AUX_SUFFIXES",
    "PAIRED_QUANT_AUX_SUFFIXES",
    "MAX_OPEN_SHARDS",
    "strip_source_quantization_config",
    "bf16_to_hifp8",
    "W8A8_HIFP8",
    "torch_npu.hifloat8",
    ".weight_packed",
    "Stop & Escalate",
    "GLM5_3",
    "KimiK3",
    "get_deploy_capabilities",
    "get_deploy_candidates",
    "validate_deploy_selection",
    "validate_deploy_quant_specs",
    "MODEL_REGISTRY",
)

REGISTRY_DOCS = (
    ".agents/README.md",
    ".agents/docs/architecture.md",
)

# 已废弃或删除的历史符号，禁止残留在 Skill 文档与 evals/routing.json 中误导 Agent。
FORBIDDEN_DEPRECATED_SYMBOLS = (
    "StandardSourceLayout",
    "StandardCheckedConfigSourceLayout",
    "source_layouts/",
    "use_generic_weight_conversion",
    "get_source_layout_adapter",
    "get_source_layout(",
    "refresh_config(",
    "inspect_source_checkpoint(root)",
    "source_validation.py",
    "run.py",
    "cases.json",
    "independent_mapping_checked",
)

PROFILE_REQUIRED_FIELDS = (
    "快照与日期",
    "model_type",
    "决策档位",
    "Layout",
    "当前里程碑",
    "核心结构与下游契约",
    "失效与重探规则",
)
PROFILE_ALLOWED_TIERS = frozenset({"档 1", "档 2", "档 3"})
PROFILE_ALLOWED_MILESTONES = frozenset(
    {"仅勘探", "L3 离线验证通过", "L4 整模导出通过", "下游推理加载通过"}
)
PROFILE_LAYOUT_PLACEHOLDERS = frozenset({"待实现", "无（触发档 3）"})
PROFILE_FIELD_RE = re.compile(r"^- \*\*(.+?)\*\*：(.*)$")
BACKTICK_TOKEN_RE = re.compile(r"`([^`]+)`")


def gh_anchor(heading: str) -> str:
    """GitHub 风格锚点归一化：小写、移除标点（保留字母数字/汉字/下划线/连字符）、空格转连字符。"""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\- ]", "", heading.strip().lower())
    return cleaned.replace(" ", "-")


def check_frontmatter(skill_md: Path) -> list[str]:
    """校验 SKILL.md 的 YAML frontmatter 含合法 name 与非空 description。"""
    if not skill_md.is_file():
        return [f"missing skill document: {skill_md}"]
    text = skill_md.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if match is None:
        return [f"{skill_md.name}: missing YAML frontmatter block"]
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    issues = []
    if fields.get("name") != SKILL_NAME:
        issues.append(
            f"{skill_md.name}: frontmatter name={fields.get('name')!r}, expected {SKILL_NAME!r}"
        )
    if not fields.get("description"):
        issues.append(f"{skill_md.name}: frontmatter description is empty")
    return issues


def check_links(files: list[Path]) -> list[str]:
    """校验 markdown 相对链接的路径存在性与锚点可达性。"""
    issues = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            rel_path, anchor = match.group(1), match.group(2)
            target = (path.parent / rel_path).resolve()
            if not target.exists():
                issues.append(f"{path.name}: broken link {rel_path}")
                continue
            if anchor:
                if target.is_dir():
                    issues.append(
                        f"{path.name}: anchor on directory link {rel_path}#{anchor}"
                    )
                    continue
                headings = {
                    gh_anchor(heading)
                    for heading in HEADING_RE.findall(
                        target.read_text(encoding="utf-8")
                    )
                }
                if anchor not in headings:
                    issues.append(f"{path.name}: broken anchor {rel_path}#{anchor}")
    return issues


def _collect_ast_symbols_and_strings(source_path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    symbols: set[str] = set()
    strings: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                symbols.add(alias.asname or alias.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.add(node.value)
    return symbols, strings


def _extract_registered_edge_ids(graph_path: Path) -> list[str]:
    tree = ast.parse(graph_path.read_text(encoding="utf-8"), filename=str(graph_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_EDGES":
                    if not isinstance(node.value, (ast.Tuple, ast.List)):
                        return []
                    edge_ids = []
                    for elt in node.value.elts:
                        if (
                            isinstance(elt, ast.Call)
                            and elt.args
                            and isinstance(elt.args[0], ast.Constant)
                            and isinstance(elt.args[0].value, str)
                        ):
                            edge_ids.append(elt.args[0].value)
                    return edge_ids
    return []


def check_source_contracts(
    repo_root: Path,
    contracts: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]] = SOURCE_CONTRACTS,
    expected_edges: tuple[str, ...] = EXPECTED_CONVERSION_EDGES,
) -> list[str]:
    """校验 Skill 引用的源码文件、关键符号与转换图边集合与实际源码一致。"""
    issues = []
    for rel_path, (req_symbols, req_strings) in contracts.items():
        path = repo_root / rel_path
        if not path.is_file():
            issues.append(f"missing source file: {rel_path}")
            continue
        symbols, strings = _collect_ast_symbols_and_strings(path)
        for symbol in req_symbols:
            if symbol not in symbols:
                issues.append(f"{rel_path}: missing symbol {symbol!r}")
        for literal in req_strings:
            if literal not in strings:
                issues.append(f"{rel_path}: missing literal {literal!r}")

    graph_path = (
        repo_root
        / "amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py"
    )
    if graph_path.is_file():
        actual_edges = tuple(_extract_registered_edge_ids(graph_path))
        if set(actual_edges) != set(expected_edges):
            issues.append(
                "weight_conversion_graph.py: _EDGES drift: "
                f"expected {sorted(expected_edges)}, got {sorted(actual_edges)}"
            )
    return issues


def check_doc_coverage(
    doc_files: list[Path], required_terms: tuple[str, ...] = REQUIRED_DOC_TERMS
) -> list[str]:
    """校验 Skill 文档整体覆盖所有核心契约术语与全部转换边 ID。"""
    combined = "\n".join(path.read_text(encoding="utf-8") for path in doc_files)
    issues = []
    for term in (*required_terms, *EXPECTED_CONVERSION_EDGES):
        if term not in combined:
            issues.append(f"skill docs missing required contract term: {term!r}")
    return issues


def check_deprecated_symbols(
    files: list[Path],
    forbidden: tuple[str, ...] = FORBIDDEN_DEPRECATED_SYMBOLS,
) -> list[str]:
    """校验 Skill 文档与路由评测中不含已删除或废弃的历史架构符号。"""
    issues = []
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for symbol in forbidden:
            if symbol in text:
                issues.append(f"{path.name}: contains deprecated symbol {symbol!r}")
    return issues


def check_registrations(
    repo_root: Path, docs: tuple[str, ...] = REGISTRY_DOCS
) -> list[str]:
    """校验 source-layout-adapter 已登记到 .agents/README.md 与 architecture.md。"""
    issues = []
    for rel_path in docs:
        path = repo_root / rel_path
        if not path.is_file():
            issues.append(f"missing registry doc: {rel_path}")
            continue
        if SKILL_NAME not in path.read_text(encoding="utf-8"):
            issues.append(f"{rel_path}: missing registration for {SKILL_NAME!r}")
    return issues


def check_routing_evals(routing_path: Path) -> list[str]:
    """校验 evals/routing.json 结构、字段、唯一 ID 与正/反分流覆盖度。"""
    if not routing_path.is_file():
        return [f"missing routing eval file: {routing_path}"]
    try:
        data = json.loads(routing_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{routing_path.name}: invalid JSON: {exc}"]
    issues = []
    if not isinstance(data, dict):
        return [f"{routing_path.name}: root must be a JSON object"]
    if data.get("skill_name") != SKILL_NAME:
        issues.append(
            f"{routing_path.name}: skill_name={data.get('skill_name')!r}, expected {SKILL_NAME!r}"
        )
    evals = data.get("evals")
    if not isinstance(evals, list) or not evals:
        return [*issues, f"{routing_path.name}: evals must be a non-empty list"]

    seen_ids: set[int] = set()
    categories: set[str] = set()
    for idx, item in enumerate(evals):
        if not isinstance(item, dict):
            issues.append(f"{routing_path.name}: evals[{idx}] must be an object")
            continue
        case_id = item.get("id")
        if type(case_id) is not int or case_id in seen_ids:
            issues.append(
                f"{routing_path.name}: evals[{idx}] invalid or duplicate id {case_id!r}"
            )
        else:
            seen_ids.add(case_id)
        category = item.get("category")
        if category not in {"in_scope", "delegate"}:
            issues.append(
                f"{routing_path.name}: evals[{idx}] invalid category {category!r}"
            )
        else:
            categories.add(category)
        for field in ("prompt", "expected"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                issues.append(f"{routing_path.name}: evals[{idx}] empty {field}")
        rubric = item.get("rubric")
        if not isinstance(rubric, dict):
            issues.append(f"{routing_path.name}: evals[{idx}] missing rubric object")
            continue
        must_mention = rubric.get("must_mention")
        if (
            not isinstance(must_mention, list)
            or not must_mention
            or any(not isinstance(group, list) or not group for group in must_mention)
        ):
            issues.append(
                f"{routing_path.name}: evals[{idx}] rubric.must_mention must be non-empty list of lists"
            )
        if not isinstance(rubric.get("must_not_claim"), list):
            issues.append(
                f"{routing_path.name}: evals[{idx}] rubric.must_not_claim must be a list"
            )
        if not isinstance(rubric.get("allow"), list):
            issues.append(
                f"{routing_path.name}: evals[{idx}] rubric.allow must be a list"
            )

    if categories != {"in_scope", "delegate"}:
        issues.append(
            f"{routing_path.name}: must cover both 'in_scope' and 'delegate' categories, got {sorted(categories)}"
        )
    return issues


def _collect_source_layout_classes(repo_root: Path) -> set[str]:
    layout_file = (
        repo_root
        / "amct_pytorch/common/models/llm/common/deployment/config_source_layout.py"
    )
    classes: set[str] = set()
    if not layout_file.is_file():
        return classes
    tree = ast.parse(layout_file.read_text(encoding="utf-8"), filename=str(layout_file))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name != "SourceLayoutAdapter":
            classes.add(node.name)
    return classes


def _parse_profile_sections(text: str) -> list[tuple[str, dict[str, str]]]:
    sections: list[tuple[str, dict[str, str]]] = []
    current_title: str | None = None
    current_fields: dict[str, str] = {}
    in_fence = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("## "):
            if current_title is not None:
                sections.append((current_title, current_fields))
            current_title = line[3:].strip()
            current_fields = {}
            continue
        if current_title is not None:
            match = PROFILE_FIELD_RE.match(line)
            if match:
                current_fields[match.group(1).strip()] = match.group(2).strip()
    if current_title is not None:
        sections.append((current_title, current_fields))
    return sections


def check_model_profiles(
    profiles_path: Path,
    repo_root: Path,
    known_layouts: set[str] | None = None,
) -> list[str]:
    """校验 model-profiles.md 档案卡片必填字段、枚举词表与 Layout 类名一致性。"""
    if not profiles_path.is_file():
        return [f"missing model profiles file: {profiles_path}"]
    layout_classes = (
        _collect_source_layout_classes(repo_root)
        if known_layouts is None
        else known_layouts
    )
    sections = _parse_profile_sections(profiles_path.read_text(encoding="utf-8"))
    model_sections = [
        (title, fields) for title, fields in sections if title != "档案模板"
    ]
    if not model_sections:
        return [
            f"{profiles_path.name}: must contain at least one model profile section"
        ]

    issues: list[str] = []
    seen_titles: set[str] = set()
    for title, fields in model_sections:
        if title in seen_titles:
            issues.append(f"{profiles_path.name} [{title}]: duplicate profile section")
        else:
            seen_titles.add(title)
        for req in PROFILE_REQUIRED_FIELDS:
            if not fields.get(req):
                issues.append(
                    f"{profiles_path.name} [{title}]: missing required field {req!r}"
                )
        tier_raw = fields.get("决策档位", "")
        tier_match = BACKTICK_TOKEN_RE.search(tier_raw)
        if tier_raw and (
            tier_match is None or tier_match.group(1) not in PROFILE_ALLOWED_TIERS
        ):
            issues.append(
                f"{profiles_path.name} [{title}]: invalid 决策档位 {tier_raw!r}; "
                f"expected backticked one of {sorted(PROFILE_ALLOWED_TIERS)}"
            )
        milestone_raw = fields.get("当前里程碑", "")
        milestone_match = BACKTICK_TOKEN_RE.search(milestone_raw)
        if milestone_raw and (
            milestone_match is None
            or milestone_match.group(1) not in PROFILE_ALLOWED_MILESTONES
        ):
            issues.append(
                f"{profiles_path.name} [{title}]: invalid 当前里程碑 {milestone_raw!r}; "
                f"expected backticked one of {sorted(PROFILE_ALLOWED_MILESTONES)}"
            )
        layout_raw = fields.get("Layout", "")
        layout_match = BACKTICK_TOKEN_RE.search(layout_raw)
        if layout_raw:
            if layout_match is None:
                issues.append(
                    f"{profiles_path.name} [{title}]: Layout must wrap class name or placeholder in backticks"
                )
            else:
                layout_name = layout_match.group(1)
                if (
                    layout_name not in PROFILE_LAYOUT_PLACEHOLDERS
                    and layout_name not in layout_classes
                ):
                    issues.append(
                        f"{profiles_path.name} [{title}]: unknown Layout class {layout_name!r}; "
                        f"known={sorted(layout_classes)}"
                    )
    return issues


def run_all_checks(
    skill_dir: Path = SKILL_DIR, repo_root: Path = REPO_ROOT
) -> dict[str, list[str]]:
    """执行全量静态检查并按类别返回问题字典。"""
    skill_md = skill_dir / "SKILL.md"
    ref_files = sorted((skill_dir / "references").glob("*.md"))
    doc_files = [skill_md, *ref_files]
    routing_path = skill_dir / "evals" / "routing.json"
    profiles_path = skill_dir / "references" / "model-profiles.md"
    return {
        "frontmatter": check_frontmatter(skill_md),
        "links": check_links(doc_files),
        "source_contracts": check_source_contracts(repo_root),
        "doc_coverage": check_doc_coverage(doc_files),
        "deprecated_symbols": check_deprecated_symbols([*doc_files, routing_path]),
        "registrations": check_registrations(repo_root),
        "routing_evals": check_routing_evals(routing_path),
        "model_profiles": check_model_profiles(profiles_path, repo_root),
    }


def run_self_test() -> list[str]:
    """用负例验证每项检查器确实能够拦截违规内容，防止静默假通过。"""
    failures = []
    with tempfile.TemporaryDirectory(prefix="source-layout-skill-selftest-") as tmp:
        root = Path(tmp)

        bad_skill = root / "SKILL.md"
        bad_skill.write_text("# No frontmatter\n", encoding="utf-8")
        if not check_frontmatter(bad_skill):
            failures.append(
                "self-test: check_frontmatter failed to catch missing block"
            )

        doc = root / "doc.md"
        target = root / "target.md"
        target.write_text("# Valid Heading\n", encoding="utf-8")
        doc.write_text(
            "[bad](missing.md) [bad-anchor](target.md#nonexistent)\n", encoding="utf-8"
        )
        link_issues = check_links([doc])
        if len(link_issues) != 2:
            failures.append(
                f"self-test: check_links expected 2 issues, got {link_issues}"
            )

        src_file = root / "mod.py"
        src_file.write_text("def present():\n    return 1\n", encoding="utf-8")
        src_issues = check_source_contracts(
            root,
            contracts={"mod.py": (("present", "missing_sym"), ("missing_lit",))},
            expected_edges=(),
        )
        if len(src_issues) != 2:
            failures.append(
                f"self-test: check_source_contracts expected 2 issues, got {src_issues}"
            )

        reg_file = root / "README.md"
        reg_file.write_text("# No skill listed here\n", encoding="utf-8")
        if not check_registrations(root, docs=("README.md",)):
            failures.append(
                "self-test: check_registrations failed to catch missing entry"
            )

        bad_routing = root / "routing.json"
        bad_routing.write_text(
            json.dumps(
                {
                    "skill_name": SKILL_NAME,
                    "evals": [
                        {
                            "id": 1,
                            "category": "in_scope",
                            "prompt": "only positive",
                            "expected": "ok",
                            "rubric": {
                                "must_mention": [["a"]],
                                "must_not_claim": [],
                                "allow": [],
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        if not check_routing_evals(bad_routing):
            failures.append(
                "self-test: check_routing_evals failed to catch missing delegate case"
            )

        if not check_doc_coverage([bad_skill], required_terms=("ConfigSourceLayout",)):
            failures.append(
                "self-test: check_doc_coverage failed to catch missing contract term"
            )

        stale_doc = root / "stale.md"
        stale_doc.write_text(
            "Uses StandardSourceLayout and use_generic_weight_conversion.\n",
            encoding="utf-8",
        )
        dep_issues = check_deprecated_symbols([stale_doc])
        if len(dep_issues) != 2:
            failures.append(
                f"self-test: check_deprecated_symbols expected 2 issues, got {dep_issues}"
            )

        bad_profiles = root / "model-profiles.md"
        bad_profiles.write_text(
            "## 档案模板\n\n```markdown\n## <模型名>\n```\n\n"
            "## BadModel\n"
            "- **model_type**：`bad`\n"
            "- **决策档位**：`档 9`\n"
            "- **Layout**：`GhostLayout`\n"
            "- **当前里程碑**：`整模已支持`\n"
            "- **核心结构与下游契约**：ok\n"
            "- **失效与重探规则**：ok\n\n"
            "## BadModel\n"
            "- **快照与日期**：dup\n"
            "- **model_type**：`bad`\n"
            "- **决策档位**：`档 1`\n"
            "- **Layout**：`ConfigSourceLayout`\n"
            "- **当前里程碑**：`仅勘探`\n"
            "- **核心结构与下游契约**：ok\n"
            "- **失效与重探规则**：ok\n",
            encoding="utf-8",
        )
        profile_issues = check_model_profiles(
            bad_profiles, root, known_layouts={"ConfigSourceLayout"}
        )
        if len(profile_issues) != 5:
            failures.append(
                f"self-test: check_model_profiles expected 5 issues, got {profile_issues}"
            )

        ok_profiles = root / "model-profiles-ok.md"
        ok_profiles.write_text(
            "## ExampleMoE-35B-A3B\n"
            "- **快照与日期**：`ExampleMoE-35B-A3B`（2026-12-18）\n"
            "- **model_type**：`example_moe`\n"
            "- **决策档位**：`档 2`（新低精度封装）\n"
            "- **Layout**：`待实现`\n"
            "- **当前里程碑**：`仅勘探`\n"
            "- **核心结构与下游契约**：示例\n"
            "- **失效与重探规则**：换快照重探\n",
            encoding="utf-8",
        )
        ok_issues = check_model_profiles(
            ok_profiles, root, known_layouts={"ConfigSourceLayout"}
        )
        if ok_issues:
            failures.append(
                f"self-test: valid placeholder profile should pass, got {ok_issues}"
            )

    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verbose", action="store_true", help="Print per-category summary"
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run negative self-tests for checkers"
    )
    args = parser.parse_args(argv)

    if args.self_test:
        failures = run_self_test()
        if failures:
            for item in failures:
                print(f"[FAIL] {item}", file=sys.stderr)
            return 1
        print("[PASS] source-layout-adapter check_skill.py --self-test")
        return 0

    results = run_all_checks()
    total_issues = sum(len(items) for items in results.values())
    for category, issues in results.items():
        if issues:
            for issue in issues:
                print(f"[FAIL][{category}] {issue}", file=sys.stderr)
        elif args.verbose:
            print(f"[PASS][{category}]")
    if total_issues:
        print(f"Found {total_issues} issue(s).", file=sys.stderr)
        return 1
    print(f"[PASS] {SKILL_NAME} static contract checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
