# coding=utf-8
# Copyright 2023-present the HuggingFace Inc. team.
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
# limitations under the License.\
    
#soft MultiModal MOE(SM3) Lora
import importlib
import math
import re
import warnings
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Union, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from ..utils import PeftConfig, PeftType, transpose


def is_bnb_available():
    return importlib.util.find_spec("bitsandbytes") is not None


if is_bnb_available():
    import bitsandbytes as bnb


@dataclass
class SM3LoraConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`~peft.Lora`].

    Args:
        r (`int`): Lora attention dimension
        target_modules (`Union[List[str],str]`): The names of the modules to apply Lora to.
        lora_alpha (`float`): The alpha parameter for Lora scaling.
        lora_dropout (`float`): The dropout probability for Lora layers.
        merge_weights (`bool`):
            Whether to merge the weights of the Lora layers with the base transformer model in `eval` mode.
        fan_in_fan_out (`bool`): Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        enable_lora ( `List[bool]`): Used with `lora.MergedLinear`.
        bias (`str`): Bias type for Lora. Can be 'none', 'all' or 'lora_only'
        modules_to_save (`List[str]`):List of modules apart from LoRA layers to be set as trainable
            and saved in the final checkpoint.
    """

    r: int = field(default=8, metadata={"help": "Lora attention dimension"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to replace with Lora."
            "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$' "
        },
    )
    lora_alpha: int = field(default=None, metadata={"help": "Lora alpha"})
    lora_dropout: float = field(default=None, metadata={"help": "Lora dropout"})
    merge_weights: bool = field(
        default=False, metadata={"help": "Merge weights of the original model and the Lora model"}
    )
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    enable_lora: Optional[List[bool]] = field(default=None, metadata={"help": "Used with `lora.MergedLinear`."})
    bias: str = field(default="none", metadata={"help": "Bias type for Lora. Can be 'none', 'all' or 'lora_only'"})
    training:bool = field(default=False, metadata={"help": "Training mode"})
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint. "
            "For example, in Sequence Classification or Token Classification tasks, "
            "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        },
    )
    
    def __post_init__(self):
        self.peft_type = PeftType.LORA


class SM3LoraModel(torch.nn.Module):
    """
    Creates Low Rank Adapter (Lora) model from a pretrained transformers model.

    Args:
        model ([`transformers.PreTrainedModel`]): The model to be adapted.
        config ([`LoraConfig`]): The configuration of the Lora model.

    Returns:
        `torch.nn.Module`: The Lora model.

    Example::

        >>> from transformers import AutoModelForSeq2SeqLM, LoraConfig >>> from peft import LoraModel, LoraConfig >>>
        config = LoraConfig(
            peft_type="LORA", task_type="SEQ_2_SEQ_LM", r=8, lora_alpha=32, target_modules=["q", "v"],
            lora_dropout=0.01, )
        >>> model = AutoModelForSeq2SeqLM.from_pretrained("t5-base") >>> lora_model = LoraModel(config, model)

    **Attributes**:
        - **model** ([`transformers.PreTrainedModel`]) -- The model to be adapted.
        - **peft_config** ([`LoraConfig`]): The configuration of the Lora model.
    """

    def __init__(self, config, model):
        super().__init__()
        self.peft_config = config
        self.model = model
        self._find_and_replace()
        mark_only_lora_as_trainable(self.model, self.peft_config.bias)
        self.forward = self.model.forward

    def _find_and_replace(self):
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)
        if loaded_in_8bit and not is_bnb_available():
            raise ImportError(
                "To use Lora with 8-bit quantization, please install the `bitsandbytes` package. "
                "You can install it with `pip install bitsandbytes`."
            )
        is_target_modules_in_base_model = False
        kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
            "merge_weights": self.peft_config.merge_weights or self.peft_config.inference_mode,
            "training": self.peft_config.training,
        }
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(self.peft_config.target_modules, str):
                target_module_found = re.fullmatch(self.peft_config.target_modules, key)
            else:
                target_module_found = any(key.endswith(target_key) for target_key in self.peft_config.target_modules)
            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = self._get_submodules(key)
                bias = target.bias is not None
                if isinstance(target, torch.nn.Linear) and self.peft_config.enable_lora is None:
                    new_module = SM3Lora(target.in_features, target.out_features, bias=bias, **kwargs)
                self._replace_module(parent, target_name, new_module, target)
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {self.peft_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _get_submodules(self, key):
        parent = self.model.get_submodule(".".join(key.split(".")[:-1]))
        target_name = key.split(".")[-1]
        target = self.model.get_submodule(key)
        return parent, target, target_name

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)
        new_module.weight = old_module.weight
        if old_module.bias is not None:
            new_module.bias = old_module.bias
        if getattr(old_module, "state", None) is not None:
            new_module.state = old_module.state
            new_module.to(old_module.weight.device)

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.model, name)

    @property
    def modules_to_save(self):
        return None

    def get_peft_config_as_dict(self, inference: bool = False):
        config = {k: v.value if isinstance(v, Enum) else v for k, v in asdict(self.peft_config).items()}
        if inference:
            config["inference_mode"] = True
        return config

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.disable_adapters = False if enabled else True

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)


# Below code is based on https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# and modified to work with PyTorch FSDP


#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------


# had to adapt it for `lora_only` to work
def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for n, p in model.named_parameters():
        if  ("lora_" not in n ) and ("experts" not in n) and ('gates' not in  n) and ('dynamic_weight_fc' not in n) :
            p.requires_grad = False
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoraLayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError


class LoraLayer:
    def __init__(
        self,
        r: int,
        lora_alpha: int,
        lora_dropout: float,
        merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False 
        self.merge_weights = merge_weights
        self.disable_adapters = False
        
class Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)

class SM3Lora(nn.Linear, LoraLayer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        num_experts: int = 2,
        expert_dropout: float = 0,
        visual_range: Tuple[int, int] = (6, 265), #6，265 73
        fan_in_fan_out: bool = False,
        merge_weights: bool = False,
        training: bool = False,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, 
                         merge_weights=merge_weights)

        self.training = training
        self.fan_in_fan_out = fan_in_fan_out
        self.modal_config = ['all', 'visual', 'non_visual']
        self.num_experts = num_experts
        self.expert_dropout = expert_dropout
        self.visual_range = visual_range if training else (visual_range[0]+2, visual_range[1]+2)
        self.dynamic_weight_fc = nn.Linear(2 * out_features, 1, bias=True)
        self.temperature = 100  
        self.softmax = nn.Softmax(dim=-1)
        self.feature_pool = nn.AdaptiveAvgPool1d(1)

        self.experts_A = nn.ModuleDict({
            modal: nn.Linear(in_features, r, bias=False)
            for modal in self.modal_config
        })
        self.scale_factor = 0.1
        
        self.experts_B = nn.ModuleDict({
            modal: nn.ModuleList([
                nn.Linear(r, out_features, bias=False)
                for _ in range(num_experts)
            ]) for modal in self.modal_config
        })
        
        self.gates = nn.ModuleDict({
            modal: nn.Sequential(
                nn.Linear(in_features, num_experts, bias=False),
            ) for modal in self.modal_config
        })
        
        self.scaling = lora_alpha / r
        self.weight.requires_grad = False
        self._init_parameters()
        
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    def _init_parameters(self):
        for modal in self.modal_config:
            nn.init.kaiming_uniform_(self.experts_A[modal].weight, a=math.sqrt(5))
            for expert_B in self.experts_B[modal]:
                nn.init.zeros_(expert_B.weight)
            nn.init.normal_(self.gates[modal][-1].weight, std=0.02)
            nn.init.normal_(self.dynamic_weight_fc.weight, std=0.02)
    def eval(self, mode=False):
        nn.Linear.eval(self)
        
        for module in [self.experts_A, self.experts_B, self.gates]:
            for m in module.values():
                m.eval()

        if hasattr(self, 'lora_dropout'):
            self.lora_dropout.eval()            
    def _compute_dynamic_weights(self, visual_out: torch.Tensor, audio_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_visual = self.feature_pool(visual_out.permute(0, 2, 1)).squeeze(-1)
        h_audio = self.feature_pool(audio_out.permute(0, 2, 1)).squeeze(-1)
        
        combined = torch.cat([h_visual, h_audio], dim=1)  # (batch_size, 2*out_features)

        delta = torch.tanh(self.dynamic_weight_fc(combined)) * self.scale_factor
        
        alpha = 0.5 + delta.squeeze(-1)  # [batch]
        beta = 0.5 - delta.squeeze(-1)
        return alpha, beta
    
    def _get_modal_mask(self, x: torch.Tensor, modal_type: str) -> torch.Tensor:
        batch_size, seq_len = x.size(0), x.size(1)
        indices = torch.arange(seq_len, device=x.device)
        
        if modal_type == 'all':
            return x.new_ones(1, dtype=torch.bool).expand(batch_size, seq_len, 1)
        elif modal_type == 'visual':
            start, end = self.visual_range
            mask = (indices >= start) & (indices < end)
        else:  # non_visual
            start, end = self.visual_range
            mask = ~((indices >= start) & (indices < end))
        
        return mask.view(1, -1, 1).expand(batch_size, -1, -1)

    def _modal_forward(self, x: torch.Tensor, modal_type: str, mask: torch.Tensor) -> torch.Tensor:
        h = self.lora_dropout(x) @ self.experts_A[modal_type].weight.T
        
        gate_logits = self.gates[modal_type](x)
        gate_weights = F.softmax(gate_logits, dim=-1)
        
        expert_outputs = []
        for expert_B in self.experts_B[modal_type]:
            expert_out = h @ expert_B.weight.T
            expert_outputs.append(expert_out * mask)  
            
        return torch.stack(expert_outputs, dim=-1).mul(gate_weights.unsqueeze(-2)).sum(dim=-1) * self.scaling

    def forward(self, x: torch.Tensor):
        if self.disable_adapters:
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        
        base_output = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        moe_output = torch.zeros_like(base_output)
        
        #for modal in self.modal_config:
        mask1 = self._get_modal_mask(x, 'all')
        moe_output1 = self._modal_forward(x, 'all', mask1)
        mask2 = self._get_modal_mask(x, 'visual')
        moe_output2 = self._modal_forward(x, 'visual', mask2)
        mask3 = self._get_modal_mask(x, 'non_visual')
        moe_output3 = self._modal_forward(x, 'non_visual', mask3)
            
        alpha, beta = self._compute_dynamic_weights(moe_output2, moe_output3)

        
        moe_output += moe_output1 *0.5+  alpha * moe_output2  + beta * moe_output3
            
        return base_output + moe_output.to(x.dtype)

    def merge(self):
        if not self.merged and self.r > 0:
            with torch.no_grad():
                total_delta = 0
                for modal in ['all', 'visual', 'non_visual']:
                    for expert in self.experts[modal]:
                        delta = transpose(
                            expert['B'].weight @ expert['A'].weight, 
                            self.fan_in_fan_out
                        ) * self.scaling
                        weight = 1.0 if modal == 'all' else 0.5
                        total_delta += delta * weight / (self.num_experts * 2)
                self.weight.data += total_delta
            self.merged = True

    def unmerge(self):
        if self.merged and self.r > 0:
            with torch.no_grad():
                total_delta = 0
                for modal in ['all', 'visual', 'non_visual']:
                    for expert in self.experts[modal]:
                        delta = transpose(
                            expert['B'].weight @ expert['A'].weight, 
                            self.fan_in_fan_out
                        ) * self.scaling
                        weight = 1.0 if modal == 'all' else 0.5
                        total_delta += delta * weight / (self.num_experts * 2)
                self.weight.data -= total_delta
            self.merged = False