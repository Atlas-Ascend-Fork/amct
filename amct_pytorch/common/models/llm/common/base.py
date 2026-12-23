# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

from abc import ABCMeta
from functools import partial
import gc
import torch
from accelerate import init_empty_weights
from compressed_tensors.utils.safetensors_load import get_weight_mappings
from loguru import logger
from safetensors import safe_open
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from amct_pytorch.common.datasets.ptq_io import (
    load_ptq_inps,
    save_ptq_inps,
    save_ptq_kwargs,
)
from amct_pytorch.common.models.llm.common.capture import (
    Catcher,
    register_forward_hooks,
)
from amct_pytorch.common.models.llm.common.ptq_params import (
    PtqParamHandler,
    PtqParamStore,
)
from amct_pytorch.common.models.llm.common.ptq_units import (
    PtqUnit,
    iter_indexed_units,
    make_ptq_unit,
)
from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
    resolve_safetensors_path,
)
from amct_pytorch.quantization.modules.quant_linear import QuantLinear


class BaseModel(metaclass=ABCMeta):
    # Names of the pre-attn / pre-ffn norms on a single decoder block.
    # HuggingFace convention; adapters with different naming override these.
    attn_norm_name = "input_layernorm"
    ffn_norm_name = "post_attention_layernorm"

    #: ``(marker, quant_target)`` pairs that classify a unit from its module
    #: path, checked in order. A unit matching none of them belongs to the FFN.
    #: Adapters whose attention attribute is not the HuggingFace ``self_attn``
    #: override this so the marker follows the name they actually use.
    _UNIT_TARGET_MARKERS = (
        ("expert", "moe"),
        ("self_attn", "attn-linear"),
        ("linear_attn", "attn-linear"),
    )

    def unit_target_markers(self):
        """Return the ``(marker, quant_target)`` pairs this adapter's units use."""
        return self._UNIT_TARGET_MARKERS

    def layerwise_unit_filter(self, layer_idx, relative_name):
        """Whether a selected Linear is actually wrapped by ``build_quant_block``."""
        return True

    def layerwise_block_path(self, relative_name, layer_idx):
        """Map a float-model relative path to the module path in the quant block."""
        return relative_name

    def validate_layerwise_recipe(self, algorithm_names):
        """Refuse a recipe this adapter's quant block cannot carry."""
        return None

    def source_model_type(self, raw_model_config):
        """Return the model_type the reload side will compute for this model."""
        adapter_config = getattr(getattr(self, 'model', None), 'config', None)
        model_type = getattr(adapter_config, 'model_type', None)
        if not isinstance(model_type, str) or not model_type.strip():
            model_type = (
                raw_model_config.get('model_type')
                if isinstance(raw_model_config, dict)
                else None
            )
        return model_type

    def embed_prefix(self, kind):
        """Checkpoint prefix of one of the three modules outside the layers."""
        base = self._embed_base_prefix()
        if kind == 'embed_tokens':
            return base + 'embed_tokens.'
        if kind == 'norm':
            return base + 'norm.'
        if kind == 'lm_head':
            tie = bool(getattr(self.config, 'tie_word_embeddings', False))
            return base + 'embed_tokens.' if tie else 'lm_head.'
        raise ValueError(
            'kind must be one of embed_tokens/norm/lm_head, got {!r}.'.format(kind)
        )

    def __init__(self, args):
        self.args = args
        self.quant_target = args.quant_target
        self.quant_dtype = args.quant_dtype
        # Source weights dtype. The layerwise pipeline passes the dtype the
        # checkpoint declares (the full pipeline selects layers against the
        # real weight dtype, e.g. fp16-only W4A8); the CLI leaves it unset and
        # keeps its historical bf16 load.
        self.model_dtype = getattr(args, 'model_dtype', None) or torch.bfloat16
        self.position_ids = None
        self.attention_mask = None
        self.position_embeddings = None
        self.input_ids = None
        self.model_path = self.args.model
        self.safetensors_files = None
        self.trust_remote_code = getattr(self.args, "trust_remote_code", False)
        if not self.trust_remote_code:
            model_name = getattr(self.args, "model_name", self.__class__.__name__)
            logger.warning(
                f"{model_name} is running without --trust_remote_code. "
                "Some models may require --trust_remote_code to load custom model code."
            )
        self.config = AutoConfig.from_pretrained(
            self.model_path, trust_remote_code=self.trust_remote_code
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=self.trust_remote_code
        )
        self.ptq_param_handler = PtqParamHandler()
        self.ptq_param_store = PtqParamStore(
            self.ptq_param_handler, partial(self.iter_ptq_units, for_load=True)
        )

    @staticmethod
    def block_size(weight):
        return 32

    @staticmethod
    def load_unit_inputs(data_dir, unit: PtqUnit):
        return load_ptq_inps(data_dir, unit.kind, unit.layer_idx)

    @staticmethod
    def _embed_base_prefix() -> str:
        """Checkpoint-side public prefix for `embed_tokens` / `norm`.

        Override in adapters whose checkpoint nests the text backbone under a
        multimodal wrapper (e.g. return `"model.language_model."`).
        """
        return "model."

    def float_model(self):
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=self.model_dtype,
        )
        return model

    def empty_weights_model(self):
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(
                self.config,
                trust_remote_code=self.trust_remote_code,
                torch_dtype=self.model_dtype,
            )
        return model

    def init_cls(self):
        pass

    def generate_tensorwise_quant_layers(self):
        raise NotImplementedError()

    def generate_tensorwise_ignore_layers(self):
        raise NotImplementedError()

    def get_embed_load_specs(self):
        """Default (embed_tokens, norm, lm_head) load specs.

        The `lm_head` prefix is chosen from `config.tie_word_embeddings`:
        - tied:   read from `<base>embed_tokens.` (lm_head shares weight with
                  embed_tokens; the checkpoint has no separate `lm_head.weight`).
        - untied: read from `lm_head.`.
        Falls back to untied when the field is missing (a strict-load mismatch
        is safer than silently loading the wrong tensor).
        Adapters that need extra entries can extend `super().get_embed_load_specs()`.
        """
        return [
            (self.model.model.embed_tokens, self.embed_prefix('embed_tokens')),
            (self.model.model.norm, self.embed_prefix('norm')),
            (self.model.lm_head, self.embed_prefix('lm_head')),
        ]

    def load_embed_state_dict(self):
        for module, prefix in self.get_embed_load_specs():
            module.to_empty(device="cpu")
            module.load_state_dict(self.load_layer_weight(prefix), strict=True)

    def load_layer_weight(self, prefix):
        weight_map = getattr(self, "_weight_map", None)
        if weight_map is None:
            weight_map = get_weight_mappings(self.model_path)
        file_list = set()
        for weight_name, file_name in weight_map.items():
            if weight_name.startswith(prefix):
                file_list.add(file_name)
        state_dict = {}
        for file_path in file_list:
            full_path = resolve_safetensors_path(
                self.model_path, file_path, self.get_safetensors_files()
            )
            with safe_open(str(full_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key.startswith(prefix):
                        new_key = key[len(prefix) :]
                        state_dict[new_key] = f.get_tensor(key)
        state_dict.pop('self_attn.rotary_emb.inv_freq', None)
        return state_dict

    def get_safetensors_files(self):
        if self.safetensors_files is None:
            self.safetensors_files = collect_safetensors_files(self.model_path)
        return self.safetensors_files

    def block(self, layer_idx):
        decoder_layer = self.cls(self.config, layer_idx)
        state_dict = self.load_layer_weight(self.get_layer_weight_prefix(layer_idx))
        decoder_layer.load_state_dict(state_dict, strict=True)
        decoder_layer.eval().to(self.model_dtype)
        return decoder_layer

    def get_block_forward_kwargs(self):
        kwargs = {}
        if self.position_ids is not None:
            kwargs["position_ids"] = self.position_ids.to(self.args.device)
        if self.position_embeddings is not None:
            kwargs["position_embeddings"] = (
                self.position_embeddings[0].to(self.args.device),
                self.position_embeddings[1].to(self.args.device),
            )
        if self.attention_mask is not None:
            kwargs["attention_mask"] = self.attention_mask.to(self.args.device)
        return kwargs

    def save_block_hook_inputs(self, act_stat, hook_name, layer_idx):
        if hook_name is None:
            raise ValueError("hook_name cannot be None")
        save_target = (
            "attn"
            if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target
            else self.quant_target[0]
        )
        save_ptq_inps(act_stat, hook_name, save_target, layer_idx, self.args.data_dir)

    def do_embedding_forward(self, samples, dtype=None, hook_name=None):
        dtype = self.model_dtype if dtype is None else dtype
        outs = []
        self.load_embed_state_dict()
        layers = self.model.model.layers
        layers[0] = self.block(0)
        layers[0] = layers[0].to(dtype)
        layers[0] = Catcher(layers[0], outs)
        with torch.no_grad():
            for bs, inputs in tqdm(
                enumerate(samples), total=len(samples), desc="Embedding Processing..."
            ):
                try:
                    self.model(inputs)
                except ValueError:
                    pass
        self.position_ids = layers[0].position_ids
        self.position_embeddings = layers[0].position_embeddings
        self.attention_mask = layers[0].attention_mask
        if hook_name is not None:
            save_ptq_kwargs(
                self.position_ids,
                self.position_embeddings,
                self.attention_mask,
                self.args.data_dir,
            )
        layers[0] = layers[0].module
        return outs

    def export_eval_state(self):
        """Return optional CPU state needed to resume blockwise evaluation."""
        return None

    def restore_eval_state(self, state, completed_block_idx, inter_io):
        """Restore optional model state; return whether the checkpoint is usable."""
        return True

    def do_head_forward(self, inps):
        self.model.model.norm.to(self.args.device)
        self.model.lm_head.to(self.args.device)
        with torch.no_grad():
            for inp in inps:
                inp = inp.to(self.args.device)
                out = self.model.model.norm(inp)
                yield self.model.lm_head(out)[:, :-1, :].contiguous()

    def build_quant_block(self, layer_idx):
        return self.block(layer_idx)

    def do_block_forward(
        self,
        layer_idx,
        samples,
        hook_name=None,
        use_quant_block=False,
        enable_quant=False,
    ):
        act_stat = {}
        outs, hooks = [], []
        block = self._build_block_for_forward(
            layer_idx, use_quant_block=use_quant_block
        )
        if use_quant_block:
            import amct_pytorch.common.models.llm.common.quant_apply as quant_apply

            quant_apply.set_model_to_observe(block, not enable_quant)

        block = self._dispatch_block(block).eval()
        if use_quant_block and hook_name is None:
            for mod in block.modules():
                if isinstance(mod, QuantLinear):
                    mod.eval_mode = True
                    mod.cached_eval_weight = None
        if hook_name is not None:
            register_forward_hooks(block, hook_name, hooks, act_stat)

        block_kwargs = self.get_block_forward_kwargs()
        input_ids_list = (
            self.input_ids if self.input_ids is not None else [None] * len(samples)
        )
        with torch.no_grad():
            for sample, ids in zip(samples, input_ids_list):
                sample = sample.to(self.args.device)
                call_kwargs = dict(block_kwargs)
                if ids is not None:
                    call_kwargs["input_ids"] = ids.to(self.args.device)
                out = block(sample, **call_kwargs)
                out = out[0] if isinstance(out, (tuple, list)) else out
                outs.append(out.to("cpu"))

        if hook_name is not None:
            for hook in hooks:
                hook.remove()
            self.save_block_hook_inputs(act_stat, hook_name, layer_idx)
        try:
            from accelerate.hooks import remove_hook_from_module

            remove_hook_from_module(block, recurse=True)
        except Exception:
            pass
        block = None
        gc.collect()
        torch.npu.empty_cache()
        return outs

    def get_layer_weight_prefix(self, layer_idx: int) -> str:
        pass

    def module_prefix(self, layer_idx: int) -> str:
        """Prefix of this layer's *module* path in the float model, trailing dot."""
        prefix = self.get_layer_weight_prefix(layer_idx)
        if not isinstance(prefix, str) or not prefix:
            raise NotImplementedError(
                "{} must implement get_layer_weight_prefix() or "
                "module_prefix() to support layerwise quantization.".format(
                    type(self).__name__
                )
            )
        return prefix

    def quant_module_path(self, relative_name: str, layer_idx: int) -> str:
        """Map a block-relative module name to its full path in the float model."""
        if not isinstance(relative_name, str) or not relative_name:
            raise ValueError(
                "relative_name must be a non-empty str, got {!r}.".format(relative_name)
            )
        return self.module_prefix(layer_idx) + relative_name

    def iter_ptq_units(self, layer_idx, block, *, for_load=False):
        """Yield training units, or runtime parameter destinations for loading.

        Training may materialize independent expert weights. ``for_load=True``
        selects the experts used by forward instead, regardless of module mode.
        Overrides must accept and forward this flag when delegating to super().
        """
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            layer_type = getattr(block, "layer_type", None) or getattr(
                block, "block_type", None
            )
            attn_name = (
                "linear_attn" if layer_type == "linear_attention" else "self_attn"
            )
            quant_attn = getattr(block, attn_name, None)
            yield make_ptq_unit("attn", attn_name, layer_idx, quant_attn)
            return

        mlp = getattr(block, "mlp", None)
        if mlp is None:
            raise ValueError(f"Unsupported quant target '{self.quant_target}'.")
        if "moe" in self.quant_target:
            experts = getattr(mlp, "experts", [])
            if not for_load and hasattr(experts, "iter_ptq_expert_modules"):
                experts = experts.iter_ptq_expert_modules()
            elif hasattr(experts, "expert_modules"):
                experts = experts.expert_modules
            elif getattr(self.args, "layerwise", False) and not hasattr(
                experts, "__iter__"
            ):
                # Packed 3D experts stay in float under layerwise.
                return
            yield from iter_indexed_units(
                kind="moe",
                name_prefix="expert",
                layer_idx=layer_idx,
                items=experts,
                metadata_fn=lambda expert_idx, _: {"expert_idx": expert_idx},
            )
            return
        if "mlp" in self.quant_target:
            yield make_ptq_unit("mlp", "mlp", layer_idx, mlp)
            return

    def iter_deploy_bindings(self, layer_idx, block):
        weight_prefix = self.get_layer_weight_prefix(layer_idx)
        for name, module in block.named_modules():
            if not isinstance(module, QuantLinear):
                continue
            yield f"{weight_prefix}{name}.weight", module

    def load_layer_ptq_params(
        self, layer_idx: int, block, param_dir: str, strict: bool = False
    ):
        return self.ptq_param_store.load_layer(
            layer_idx, block, param_dir, strict=strict
        )

    def load_selected_layer_ptq_params(
        self, layer_idx: int, block, strict: bool = False
    ):
        results = {}
        quant_targets = (
            self.quant_target
            if isinstance(self.quant_target, (list, tuple, set))
            else [self.quant_target]
        )

        target_specs = []
        if "attn-linear" in quant_targets:
            target_specs.append(("attn-linear", self.args.attn_linear_param_dir))
        if "attn-cache" in quant_targets:
            target_specs.append(("attn-cache", self.args.attn_cache_param_dir))
        if "mlp" in quant_targets:
            target_specs.append(("mlp", self.args.moe_mlp_param_dir))
        if "moe" in quant_targets:
            target_specs.append(("moe", self.args.moe_mlp_param_dir))

        original_quant_target = self.quant_target
        try:
            for target_name, param_dir in target_specs:
                if not param_dir:
                    logger.debug(
                        "No PTQ param dir specified for target '{}' at layer {}; "
                        "fallback to direct quant for this target.",
                        target_name,
                        layer_idx,
                    )
                    results[target_name] = {"loaded": [], "missing": []}
                    continue

                self.quant_target = [target_name]
                result = self.load_layer_ptq_params(
                    layer_idx, block, param_dir, strict=strict
                )
                results[target_name] = result

                if result["loaded"] and result["missing"]:
                    logger.debug(
                        "Partially loaded PTQ params for layer {} target '{}' from '{}'; missing units: {}.",
                        layer_idx,
                        target_name,
                        param_dir,
                        ", ".join(result["missing"]),
                    )
                elif not result["loaded"]:
                    logger.debug(
                        "No PTQ params loaded for layer {} target '{}' from '{}'; "
                        "fallback to direct quant for this target.",
                        layer_idx,
                        target_name,
                        param_dir,
                    )
        finally:
            self.quant_target = original_quant_target
        return results

    def _build_block_for_forward(self, layer_idx, use_quant_block=False):
        if use_quant_block:
            block = self.build_quant_block(layer_idx)
            # Layerwise solves blocks online and has no PTQ params to load.
            if not getattr(self.args, 'layerwise', False):
                self.load_selected_layer_ptq_params(layer_idx, block, strict=False)
            return block
        return self.block(layer_idx)

    def _dispatch_block(self, module):
        return module.to(self.args.device)
