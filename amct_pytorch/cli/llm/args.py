# Adapted from
# https://github.com/ruikangliu/FlatQuant/blob/main/flatquant/args_utils.py
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Copyright (c) 2024 ruikangliu. Licensed under MIT.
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

import argparse
import os

from loguru import logger

from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    prepare_deploy_args,
)
from amct_pytorch.quantization.bit_policy import BitPolicy

# Sentinel telling "the flag was not passed on the command line". Reserved
# flags use it as their argparse default so an explicit value can be told
# apart from a missing one.
_UNSET = object()

# Reserved flags that are documented in the released user guides and appear in
# existing user scripts, so dropping them would turn those invocations into an
# argparse error. They currently have no consumer anywhere in the
# eval / extract_ptq_data / ptq / deploy chain: the passed value is ignored and
# reset to the documented default, and a warning tells the user the parameter
# is reserved and not effective yet.
# Format: (dest, flag, documented default kept on the namespace)
_RESERVED_NOT_EFFECTIVE_ARGS = (
    ('min_lr', '--min_lr', 0.0),
    ('wikitext_final_out', '--wikitext_final_out', ""),
)

_RESERVED_HELP = (
    '[RESERVED] Reserved parameter, not effective in the current version: '
    'no workflow consumes it. Kept for compatibility with existing scripts; '
    'the passed value is ignored and a warning is printed.'
)


def _positive_int(value):
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return ivalue


def _ignore_reserved_args(args):
    """Warn about reserved flags and reset them to their documented defaults."""
    for dest, flag, default_value in _RESERVED_NOT_EFFECTIVE_ARGS:
        value = getattr(args, dest, _UNSET)
        if value is _UNSET:
            setattr(args, dest, default_value)
            continue
        logger.warning(
            "{} is a reserved parameter and is not effective in the current "
            "version: the passed value {!r} is ignored.",
            flag,
            value,
        )
        setattr(args, dest, default_value)


def _validate_eval_mode(args):
    if args.eval_mode != "bf16":
        return
    policy = args.bit_policy
    if policy.has_quant_linear() or policy.has_quant_cache():
        raise ValueError(
            "eval_mode=bf16 requires a bit_config with no <16-bit entries.\n"
            f"{policy.summary()}"
        )


def parser_gen(command=None):
    parser = argparse.ArgumentParser()

    if command == "deploy":
        parser.add_argument(
            "--deploy_platform",
            choices=["A3", "ascend950"],
            default=None,
            help="Target deployment hardware; required for DeepSeek V4.1.",
        )
        parser.add_argument(
            "--quant_layers_config",
            type=str,
            default=None,
            help="Required for configured tensor deployment: JSON module globs "
            "with per-rule dtype and bit widths; replaces quant_target, "
            "bit_config, and quant_dtype for structured rules.",
        )
        parser.add_argument(
            "--source_config",
            type=str,
            default=None,
            help="Required for tensor deployment: JSON describing source checkpoint "
            "weight keys, formats, auxiliary scales, and stacked expert slices.",
        )

    parser.add_argument(
        '--model',
        type=str,
        default='deepseek-ai/DeepSeek-V4-Flash',
        help='Model to load.',
    )
    parser.add_argument(
        '--model_name',
        type=str,
        required=True,
        help='Model registry name, e.g. qwen3_5, deepseek_v4.',
    )
    parser.add_argument(
        '--trust_remote_code',
        action='store_true',
        default=False,
        help='Whether to allow HuggingFace model repositories to execute custom code.',
    )
    parser.add_argument('--device', type=str, default='npu:0', help='Device to use.')
    parser.add_argument(
        '--granularity',
        type=str,
        default='block',
        help='Granularity used by the sub-command. Defaults to block. '
        '"model" (eval only) loads the whole model for PPL; "tensor" '
        '(deploy only) converts weights tensor-wise (dequant/direct quant).',
    )
    parser.add_argument(
        '--seed', type=int, default=42, help='Random seed for HuggingFace and PyTorch.'
    )
    parser.add_argument(
        '--quant_target',
        nargs="+",
        default=[],
        choices=["mlp", "moe", "attn-linear", "attn-cache"],
        help='Only support [mlp, moe, attn-linear, attn-cache]',
    )

    parser.add_argument("--seq_len", type=int, default=4096)

    parser.add_argument(
        '--data_dir',
        default="",
        help='Directory holding extract_ptq_data outputs; '
        'required by extract_ptq_data and ptq.',
    )

    parser.add_argument(
        '--output_dir', type=str, default="./outputs", help='Output directory path.'
    )

    parser.add_argument(
        '--nsamples', type=int, default=128, help='Number of calibration data samples.'
    )
    parser.add_argument(
        '--eval_mode',
        type=str,
        default='bf16',
        choices=['bf16', 'quant'],
        help='bf16 uses the original model path; '
        'quant rebuilds quant modules and toggles quantizers by bit-widths.',
    )

    parser.add_argument(
        "--quant_dtype",
        type=str,
        default="",
        choices=['int', 'mxfp', 'hifp', 'fp'],
        help='Quantization data type.',
    )
    parser.add_argument(
        "--hif4_scale_format",
        type=str,
        default="e6m2",
        choices=["e6m2", "e6m0"],
        help=(
            "HiF4 L1 shared-scale format for tensorwise hifp W4 deploy. "
            "e6m2 derives L1 from BF16; e6m0 requires original MXFP4 E8M0 scales "
            "(source MXFP4 or BF16 intermediate with --keep_mxfp_scales). "
            "Written to quantization_config.hif4_scale_format on deploy."
        ),
    )
    parser.add_argument(
        "--allow_quantized_source",
        action="store_true",
        default=False,
        help=(
            "Allow tensorwise deploy from an already-quantized checkpoint "
            "(MXFP4/FP8) or a BF16 intermediate that still has "
            "quant_model_description.json. Required for MXFP4→BF16 dequant and "
            "both steps of MXFP4→BF16→HiF4 E6M0. Does not bypass rotation checks."
        ),
    )
    parser.add_argument(
        "--keep_mxfp_scales",
        action="store_true",
        default=False,
        help=(
            "When dequantizing MXFP4→BF16, keep original E8M0 scale tensors so a "
            "later HiF4 E6M0 deploy can consume them."
        ),
    )

    parser.add_argument(
        '--cali_bsz', type=int, default=4, help='Batch size default is 4.'
    )
    parser.add_argument(
        '--base_lr',
        type=float,
        default=1e-5,
        help='Learning rate for learnable transformation.',
    )
    parser.add_argument('--optimizer', type=str, default='adamw')
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--lr_scheduler', type=str, default='cosine')
    parser.add_argument('--min_lr', type=float, default=_UNSET, help=_RESERVED_HELP)
    parser.add_argument('--lr_step_size', type=int, default=1)
    parser.add_argument('--lr_gamma', type=float, default=0.1)
    parser.add_argument(
        '--epochs', type=int, default=15, help='Number of training epochs.'
    )

    parser.add_argument("--block_size_col", type=int, default=128, choices=[1, 128])

    parser.add_argument(
        "--scale_dtype", type=str, default='fp32', choices=['fp32', 'e8m0']
    )

    parser.add_argument(
        '--algos',
        nargs="*",
        default=[],
        help='Enabled quantization algorithms. The framework routes them by registry targets.',
    )
    parser.add_argument(
        '--is_per_tensor',
        action="store_true",
        default=False,
        help='Use per-tensor statistics in activation clipping.',
    )
    parser.add_argument(
        '--k_size',
        type=_positive_int,
        default=128,
        help='Transform matrix size for structure-class algorithms '
        '(e.g. learnable_had, flatquant). Default 128.',
    )

    parser.add_argument("--start_block_idx", type=int, default=0)
    parser.add_argument("--end_block_idx", type=int, default=61)

    parser.add_argument(
        '--bit_config',
        type=str,
        default=None,
        help='Path to a yaml file describing per-role bit-widths. '
        'See configs/ for examples.',
    )

    parser.add_argument('--attn_linear_param_dir', default="")
    parser.add_argument('--attn_cache_param_dir', default="")
    parser.add_argument('--moe_mlp_param_dir', default="")
    parser.add_argument('--wikitext_final_out', default=_UNSET, help=_RESERVED_HELP)

    parser.add_argument(
        '--dump',
        action='store_true',
        default=False,
        help='Only for eval: save and resume blockwise checkpoints (granularity=block only).',
    )

    args = parser.parse_args()

    _ignore_reserved_args(args)

    if command == "deploy":
        prepare_deploy_args(args)
    elif args.bit_config:
        args.bit_policy = BitPolicy.from_yaml(args.bit_config)
    else:
        args.bit_policy = BitPolicy()

    if command == "eval":
        _validate_eval_mode(args)
    elif command == "deploy" and args.granularity != "tensor":
        args.deploy_selection = None

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    return args
