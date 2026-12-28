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


from importlib import import_module

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from tqdm import tqdm

from amct_pytorch.algorithms.quant import AlgoBuildContext
from amct_pytorch.common.datasets.ptq_io import save_ptq_kwargs
from amct_pytorch.common.models.llm.common.base import BaseModel
from amct_pytorch.classic.quantize_layerwise.llm.adapters.base import (
    LayerwiseAdapterMixin,
)
from amct_pytorch.classic.quantize_layerwise.llm.helpers import Catcher
from amct_pytorch.common.models.llm.common.ptq_units import (
    iter_indexed_units,
    make_ptq_unit,
)
from amct_pytorch.common.utils.log import LOGGER
from amct_pytorch.quantization.bit_policy import ensure_bit_policy
from amct_pytorch.quantization.modules.quant_base import (
    ActivationQuantizer,
    build_algorithms_by_target,
)
from amct_pytorch.quantization.modules.quant_linear import QuantLinear

__all__ = ['GenericModel', 'load_decoder_class']

#: Bit-policy group each declared submodule belongs to. An expert lives under
#: ``moe.routed`` the way the built-in gated-MLP wrapper files it.
_ATTN_GROUP = 'attn-linear'
_MLP_GROUP = 'mlp'
_EXPERT_GROUP = 'moe.routed'
_MOE_SHARED_GROUP = 'moe.shared'


class _GenericQuantLinear(QuantLinear):
    """QuantLinear that also owns per-Linear activation and structure hooks."""

    def __init__(self, args, linear, w_bits, a_bits, name):
        algos = set(getattr(args, 'algos', None) or ())
        structure = None
        if 'let' in algos:
            ctx = AlgoBuildContext(
                matrix_size=getattr(args, 'k_size', 128),
                dim_size=linear.in_features,
            )
            structure = build_algorithms_by_target(args, 'structure', ctx)
        activation = ActivationQuantizer(args, a_bits) if 'lac' in algos else None
        super().__init__(
            args,
            linear,
            w_bits=w_bits,
            a_bits=a_bits,
            name=name,
            structure=structure,
            activation=activation,
        )
        # Keep the wrapper-owned instances as submodules: training collects
        # their parameters through the unit, and the layerwise pipeline links
        # them to this Linear through ``algo_refs`` / these attributes.
        self.structure_transform = structure
        self.activation_quantizer = activation


def load_decoder_class(path):
    """Import the decoder layer class ``path`` names."""
    if not isinstance(path, str) or '.' not in path:
        raise ValueError(
            "decoder_cls_path must be a dotted import path such as "
            "'transformers.models.llama.modeling_llama.LlamaDecoderLayer', got "
            '{!r}.'.format(path)
        )
    module_path, _, class_name = path.rpartition('.')
    try:
        module = import_module(module_path)
    except ImportError as error:
        raise ValueError(
            "decoder_cls_path '{}' cannot be imported: {}.".format(path, error)
        ) from error
    decoder_cls = getattr(module, class_name, None)
    if decoder_cls is None:
        raise ValueError(
            "module '{}' has no attribute '{}'; decoder_cls_path must end with "
            'the decoder layer class name.'.format(module_path, class_name)
        )
    if not isinstance(decoder_cls, type):
        raise ValueError(
            "decoder_cls_path '{}' names {}, not a class.".format(
                path, type(decoder_cls).__name__
            )
        )
    return decoder_cls


class GenericModel(LayerwiseAdapterMixin, BaseModel):
    """``BaseModel`` implementation driven entirely by a :class:`BlockSpec`."""

    def __init__(self, args, block_spec):
        super().__init__(args)
        self.block_spec = block_spec
        self.num_layers = block_spec.num_layers
        declared = getattr(self.config, 'num_hidden_layers', None)
        if isinstance(declared, int) and declared != block_spec.num_layers:
            raise ValueError(
                'config.block_spec.num_layers is {}, but the checkpoint '
                "config.json declares {} decoder layer(s). The declaration must "
                'match the checkpoint: a wrong count either skips layers or '
                'reads past the last one.'.format(block_spec.num_layers, declared)
            )
        self.attn_norm_name = block_spec.attn_norm_name
        self.ffn_norm_name = block_spec.ffn_norm_name
        self.cls = load_decoder_class(block_spec.decoder_cls_path)
        self.model = self._build_empty_model()
        self._module_prefix = self._detect_module_prefix()

    def unit_target_markers(self):
        """Classify a unit by the names this checkpoint actually uses."""
        return (
            ('expert', 'moe'),
            (self.block_spec.attn_name, 'attn-linear'),
        )

    _ROUTER_MODULE_NAMES = frozenset({'gate', 'router'})

    def layerwise_unit_filter(self, layer_idx, relative_name):
        """Keep MoE router projections in float, as the built-in adapters do."""
        parts = relative_name.split('.')
        if parts and parts[0] == self.block_spec.mlp_name:
            if any(part in self._ROUTER_MODULE_NAMES for part in parts[1:]):
                return False
        return True

    def _build_empty_model(self):
        """Build the structure-only model from the declared decoder class."""
        architectures = getattr(self.config, 'architectures', None) or []
        if not architectures:
            raise ValueError(
                "the checkpoint's config.json declares no 'architectures', so its "
                'causal-LM class cannot be built without a built-in adapter. Add '
                'an "architectures" entry naming the model class, or use a '
                'supported model.'
            )
        try:
            module = import_module(
                'transformers.models.{}'.format(self.config.model_type)
            )
        except ImportError as error:
            raise ValueError(
                "model_type '{}' names no module under transformers.models, so its "
                'causal-LM class cannot be imported: {}. Use a checkpoint whose '
                'class ships with the installed transformers.'.format(
                    self.config.model_type, error
                )
            ) from error
        model_cls = getattr(module, architectures[0], None)
        if model_cls is None:
            raise ValueError(
                "config.json names architecture '{}' under model_type '{}', but "
                'transformers exposes no such class; the layerwise pipeline can '
                'only build a model whose class ships with the installed '
                'transformers.'.format(architectures[0], self.config.model_type)
            )
        # ``torch_dtype`` is what keeps the meta model in the source dtype the
        # checkpoint declares. It matters beyond dtype parity: the full
        # pipeline skips a Linear whose dtype the recipe does not allow, so an
        # fp32 structure model would select *nothing* and the run would fail
        # with "no quantizable module".
        with init_empty_weights():
            return model_cls._from_config(self.config, torch_dtype=self.model_dtype)

    def get_layer_weight_prefix(self, layer_idx: int) -> str:
        return self.block_spec.weight_prefix(layer_idx)

    def _detect_module_prefix(self):
        """Return the path of the decoder-layer container in the built model."""
        for path, module in self.model.named_modules():
            if not isinstance(module, self.cls):
                continue
            parent, _, index = path.rpartition('.')
            if parent and index.isdigit():
                return parent + '.'
        raise ValueError(
            "no module of class {} was found under the built model; "
            'config.block_spec.decoder_cls_path must name the decoder layer '
            'class of the checkpoint architecture.'.format(self.cls.__name__)
        )

    def module_prefix(self, layer_idx: int) -> str:
        """Module path prefix of layer ``layer_idx`` in the built float model.

        The checkpoint ``layer_prefix`` and the module path can differ (for
        example a checkpoint storing ``transformer.h.{idx}.`` while the
        HuggingFace causal-LM class exposes ``model.layers.{idx}.``).
        """
        return '{}{}.'.format(self._module_prefix, layer_idx)

    def embed_prefix(self, kind):
        """Checkpoint prefix declared for ``kind``, else the HuggingFace layout."""
        declared = (self.block_spec.embed_prefixes or {}).get(kind)
        if declared is not None:
            return declared
        return super().embed_prefix(kind)

    def _default_embed_module_path(self, kind):
        """Derive the HF module path from the detected decoder container."""
        parent = self._module_prefix.rstrip('.').rpartition('.')[0]
        if kind == 'lm_head':
            if hasattr(self.model, 'lm_head'):
                return 'lm_head'
            return '{}.lm_head'.format(parent) if parent else 'lm_head'
        attribute = 'embed_tokens' if kind == 'embed_tokens' else 'norm'
        return '{}.{}'.format(parent, attribute) if parent else attribute

    def _embed_module(self, kind):
        """Resolve one of the modules outside the decoder layers."""
        declared = (self.block_spec.embed_module_paths or {}).get(kind)
        path = (
            declared if declared is not None else self._default_embed_module_path(kind)
        )
        try:
            return self.model.get_submodule(path)
        except AttributeError as error:
            field = 'config.block_spec.embed_module_paths.{}'.format(kind)
            if declared is None:
                hint = (
                    "the derived module path '{}' does not exist in the built "
                    'model; declare {} with the module path this HuggingFace '
                    "class uses (for example 'transformer.wte' for GPT-2).".format(
                        path, field
                    )
                )
            else:
                hint = (
                    "{} declares '{}', which does not exist in the built model.".format(
                        field, path
                    )
                )
            raise ValueError(
                'cannot locate the {} module for layerwise quantization: {}'.format(
                    kind, hint
                )
            ) from error

    def get_embed_load_specs(self):
        """Return the declared embed/norm/lm_head modules and checkpoint prefixes."""
        return [
            (self._embed_module('embed_tokens'), self.embed_prefix('embed_tokens')),
            (self._embed_module('norm'), self.embed_prefix('norm')),
            (self._embed_module('lm_head'), self.embed_prefix('lm_head')),
        ]

    def _decoder_layers(self):
        """Return the built model's decoder-layer container."""
        path = self._module_prefix.rstrip('.')
        try:
            return self.model.get_submodule(path)
        except AttributeError as error:
            raise ValueError(
                "the built model has no decoder-layer container '{}'.".format(path)
            ) from error

    def do_embedding_forward(self, samples, dtype=None, hook_name=None):
        dtype = self.model_dtype if dtype is None else dtype
        outs = []
        self.load_embed_state_dict()
        layers = self._decoder_layers()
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

    def do_head_forward(self, inps):
        norm = self._embed_module('norm')
        lm_head = self._embed_module('lm_head')
        norm.to(self.args.device)
        lm_head.to(self.args.device)
        with torch.no_grad():
            for inp in inps:
                inp = inp.to(self.args.device)
                out = norm(inp)
                yield lm_head(out)[:, :-1, :].contiguous()

    def build_quant_block(self, layer_idx):
        """Build one layer and wrap its Linears in place."""
        block = self.block(layer_idx)
        if 'attn-linear' in self.quant_target:
            attention = getattr(block, self.block_spec.attn_name, None)
            if attention is None:
                raise ValueError(
                    "layer {} has no attribute '{}'; config.block_spec.attn_name "
                    'does not match the decoder layer class {}.'.format(
                        layer_idx, self.block_spec.attn_name, self.cls.__name__
                    )
                )
            self._quantize_linears(attention, _ATTN_GROUP)
        if 'moe' in self.quant_target:
            self._quantize_moe(block, layer_idx)
        elif 'mlp' in self.quant_target:
            mlp = getattr(block, self.block_spec.mlp_name, None)
            if mlp is None:
                raise ValueError(
                    "layer {} has no attribute '{}'; config.block_spec.mlp_name "
                    'does not match the decoder layer class {}.'.format(
                        layer_idx, self.block_spec.mlp_name, self.cls.__name__
                    )
                )
            if (
                getattr(self.args, 'layerwise', False)
                and getattr(mlp, 'experts', None) is not None
            ):
                self._quantize_moe(block, layer_idx)
            else:
                self._require_dense_mlp(mlp, layer_idx)
                self._quantize_linears(mlp, _MLP_GROUP)
        return block

    def iter_ptq_units(self, layer_idx, block, *, for_load=False):
        """Yield this layer's units under the declared names."""
        if 'attn-linear' in self.quant_target:
            attention = getattr(block, self.block_spec.attn_name, None)
            yield make_ptq_unit('attn', self.block_spec.attn_name, layer_idx, attention)
            return

        mlp = getattr(block, self.block_spec.mlp_name, None)
        if mlp is None:
            raise ValueError(
                "layer {} has no attribute '{}', so quant target {} has nothing "
                'to train.'.format(
                    layer_idx, self.block_spec.mlp_name, list(self.quant_target)
                )
            )
        if 'moe' in self.quant_target:
            experts = self._moe_experts(mlp, layer_idx)
            if not for_load and hasattr(experts, 'iter_ptq_expert_modules'):
                experts = experts.iter_ptq_expert_modules()
            elif hasattr(experts, 'expert_modules'):
                experts = experts.expert_modules
            elif self._is_packed_experts(experts) or not hasattr(experts, '__iter__'):
                if getattr(self.args, 'layerwise', False):
                    return
                raise ValueError(
                    'layer {}: routed MoE experts are packed 3D parameters; '
                    'GenericModel cannot enumerate them as per-Linear PTQ units. '
                    'Use layerwise quantization (which leaves them in float) or '
                    'a dedicated model adapter.'.format(layer_idx)
                )
            yield from iter_indexed_units(
                kind='moe',
                name_prefix='expert',
                layer_idx=layer_idx,
                items=experts,
                metadata_fn=lambda expert_idx, _: {'expert_idx': expert_idx},
            )
            return
        if 'mlp' in self.quant_target:
            if getattr(mlp, 'experts', None) is not None:
                return
            yield make_ptq_unit('mlp', self.block_spec.mlp_name, layer_idx, mlp)

    def _moe_experts(self, mlp, layer_idx):
        experts = getattr(mlp, 'experts', None)
        if experts is None:
            raise ValueError(
                "layer {} is quantized with target 'moe', but '{}' has no "
                "'experts' attribute. A dense FFN uses quant_target='mlp'; "
                'dense and MoE layers are classified by their own structure.'.format(
                    layer_idx, self.block_spec.mlp_name
                )
            )
        return experts

    def _require_dense_mlp(self, mlp, layer_idx):
        """Refuse ``quant_target='mlp'`` on a layer whose FFN is MoE."""
        if getattr(mlp, 'experts', None) is not None:
            raise ValueError(
                "layer {} of this model is a MoE layer, which does not support "
                "quant_target='mlp'; a MoE layer's FFN owns its experts, so "
                "select quant_target='moe' for that layer.".format(layer_idx)
            )

    def _quantize_moe(self, block, layer_idx):
        mlp = getattr(block, self.block_spec.mlp_name, None)
        if mlp is None:
            raise ValueError(
                "layer {} has no attribute '{}'; config.block_spec.mlp_name does "
                'not match the decoder layer class {}.'.format(
                    layer_idx, self.block_spec.mlp_name, self.cls.__name__
                )
            )
        experts = self._moe_experts(mlp, layer_idx)
        if hasattr(experts, 'expert_modules'):
            experts = experts.expert_modules
        if self._is_packed_experts(experts) or not hasattr(experts, '__iter__'):
            if getattr(self.args, 'layerwise', False):
                LOGGER.logi(
                    'layer {}: routed MoE experts are packed 3D parameters '
                    '(no per-Linear module); layerwise quantization leaves '
                    'them in float.'.format(layer_idx),
                    'layerwise',
                )
            else:
                raise ValueError(
                    'layer {}: routed MoE experts are packed 3D parameters; '
                    'GenericModel cannot wrap them as per-Linear modules. Use '
                    'layerwise quantization (which leaves them in float) or a '
                    'dedicated model adapter.'.format(layer_idx)
                )
        else:
            for expert in experts:
                if expert is not None:
                    self._quantize_linears(expert, _EXPERT_GROUP)
        self._quantize_moe_shared(mlp)

    def _quantize_moe_shared(self, mlp):
        """Wrap non-router MLP children under ``moe.shared``; router stays float."""
        for name, child in list(mlp.named_children()):
            if name == 'experts' or name in self._ROUTER_MODULE_NAMES:
                continue
            if isinstance(child, nn.Linear):
                self._wrap_linear(mlp, name, child, _MOE_SHARED_GROUP)
            else:
                self._quantize_linears(child, _MOE_SHARED_GROUP, skip_router=True)

    @staticmethod
    def _is_packed_experts(experts):
        return hasattr(experts, 'gate_up_proj') and hasattr(experts, 'down_proj')

    def _wrap_linear(self, parent, name, child, group):
        policy = ensure_bit_policy(self.args)
        bits = policy[group]
        algos = set(getattr(self.args, 'algos', None) or ())
        wrapper_cls = _GenericQuantLinear if algos & {'lac', 'let'} else QuantLinear
        layer_bits = bits[name]
        setattr(
            parent,
            name,
            wrapper_cls(
                self.args,
                child,
                w_bits=layer_bits.w,
                a_bits=layer_bits.a,
                name=name,
            ),
        )

    def _quantize_linears(self, root, group, *, skip_router=False):
        """Replace every ``nn.Linear`` under ``root`` with a ``QuantLinear``."""
        for name, child in list(root.named_children()):
            if skip_router and name in self._ROUTER_MODULE_NAMES:
                continue
            if isinstance(child, nn.Linear):
                self._wrap_linear(root, name, child, group)
            else:
                self._quantize_linears(child, group, skip_router=skip_router)
