import logging
import random

import torch
from torch.cuda.amp import autocast as autocast
import torch.nn as nn

from minigpt4.common.registry import registry
from minigpt4.models.base_model import disabled_train
from minigpt4.models.minigpt_base import MiniGPTBase
from minigpt4.models.Qformer import BertConfig, BertLMHeadModel


def load_and_rename_ckpt(ckpt_path, key_mapping):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        new_state_dict = {}
        for key, value in ckpt['model'].items():
            for src, tgt in key_mapping.items():
                if src in key:
                    new_key = key.replace(src, tgt)
                    new_state_dict[new_key] = value
                    break  
            else:
                new_state_dict[key] = value
        return new_state_dict

import torch.nn.functional as F

def mean_pooling_downsample(image_inputs, num_tokens):
    B, T, D = image_inputs.shape
    if T % num_tokens != 0:
        # Padding so that T can be divided evenly by num_tokens
        pad_len = num_tokens - (T % num_tokens)
        image_inputs = F.pad(image_inputs, (0, 0, 0, pad_len), mode='constant', value=0)
        T += pad_len

    # Reshape and mean pool
    image_inputs = image_inputs.view(B, num_tokens, T // num_tokens, D)
    pooled = image_inputs.mean(dim=2)
    return pooled

@registry.register_model("minigpt_v2")
class MiniGPTv2(MiniGPTBase):
    """
    MiniGPT-v2 model
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/minigpt_v2.yaml",
    }

    def __init__(
            self,
            vit_model="eva_clip_g",
            img_size=448,
            drop_path_rate=0,
            use_grad_checkpoint=False,
            vit_precision="fp16",
            freeze_vit=True,
            llama_model="",
            prompt_template='[INST] {} [/INST]',
            max_txt_len=300,
            end_sym='\n',
            lora_r=64,
            lora_target_modules=["q_proj", "v_proj"],
            lora_alpha=16,
            lora_dropout=0.05,
            chat_template=False,
            use_grad_checkpoint_llm=False,
            max_context_len=3800,
            training=False,
            choose_lora_config = 'LoraConfig',
            attention_vis = False,
            visual_mask = False,
            audio_mask = False,
            low_resource=False,  # use 8 bit and put vit in cpu
            device_8bit=0,  # the device of 8bit model should be set when loading and cannot be changed anymore.
    ):
        # lora_target_modules = ["q_proj", "v_proj"]
        # lora_r=128
        super().__init__(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            llama_model=llama_model,
            max_txt_len=max_txt_len,
            max_context_len=max_context_len,
            training=training,
            choose_lora_config=choose_lora_config, 
            attention_vis = attention_vis,
            visual_mask = visual_mask,
            audio_mask = audio_mask,
            end_sym=end_sym,
            prompt_template=prompt_template,
            low_resource=low_resource,
            device_8bit=device_8bit,
            lora_r=lora_r,
            lora_target_modules=lora_target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )

        self.visual_mask = visual_mask
        self.audio_mask = audio_mask
        img_f_dim = self.visual_encoder.num_features * 4
        self.llama_proj = nn.Linear(
            img_f_dim, self.llama_model.config.hidden_size
        )
        
        self.feats_llama_proj1 = nn.Linear(
            1024, self.llama_model.config.hidden_size
        )
        self.feats_llama_proj2 = nn.Linear(
            1024, self.llama_model.config.hidden_size
        )
        self.feats_llama_proj3 = nn.Linear(
            1024, self.llama_model.config.hidden_size
        )
        
        self.cls_tk_llama_proj = nn.Linear(
            1408, self.llama_model.config.hidden_size
        )

        self.chat_template = chat_template

        if self.visual_mask:
            for param in self.llama_proj.parameters():
                param.requires_grad = False
            for param in self.feats_llama_proj1.parameters():
                param.requires_grad = False
            for param in self.feats_llama_proj2.parameters():
                param.requires_grad = False
            for param in self.cls_tk_llama_proj.parameters():
                param.requires_grad = False

        # Freeze layers based on audio_mask
        if self.audio_mask:
            for param in self.feats_llama_proj3.parameters():
                param.requires_grad = False

        if use_grad_checkpoint_llm:
            self.llama_model.gradient_checkpointing_enable()

    def encode_img(self, image, video_features):
        # device = 'cuda:0'
        device = image.device
        if len(image.shape) > 4:
            image = image.reshape(-1, *image.shape[-3:])
        with self.maybe_autocast():
            image_feats = self.visual_encoder(image)    # [1, 1025, 1408]
            image_embeds = self.ln_vision(image_feats).to(device)   # [1, 1025, 1408]
            image_cls_tk = image_embeds[:, :1, :]       # [1, 1, 1408]
            
            image_embeds = image_embeds[:, 1:, :]       # [1, 1024, 1408]
            bs, pn, hs = image_embeds.shape             
            image_embeds = image_embeds.view(bs, int(pn / 4), int(hs * 4))  # [1, 256, 5632]
            
            video_features = video_features.to(device)   # [1, 3, 1024]
            video_features_split = torch.split(video_features, 1, dim=1)
            if self.visual_mask:
                video_features_split = list(video_features_split)
                video_features_split[0] = torch.zeros_like(video_features_split[0])
                video_features_split[1] = torch.zeros_like(video_features_split[1])
                video_features_split = tuple(video_features_split)
                image_embeds = torch.zeros_like(image_embeds)
                image_cls_tk = torch.zeros_like(image_cls_tk)
                cls_tk_feats =  torch.zeros(bs,1,4096).to(device)
                image_inputs_llama =  torch.zeros(bs,256,4096).to(device)
                output1=  torch.zeros(1,4096).to(device)
                output2=  torch.zeros(1,4096).to(device)
            else:
                image_inputs_llama = self.llama_proj(image_embeds)    # [1, 256, 4096]
                # image_inputs_llama = mean_pooling_downsample(image_inputs_llama, num_tokens=1)  
                cls_tk_feats = self.cls_tk_llama_proj(image_cls_tk)    # [1, 1, 4096]
                output1 = self.feats_llama_proj1(video_features_split[0].squeeze(1))
                output2 = self.feats_llama_proj2(video_features_split[1].squeeze(1))

            # Apply audio_mask to zero specific tensors
            if self.audio_mask:
                video_features_split = list(video_features_split)
                video_features_split[2] = torch.zeros_like(video_features_split[2])
                video_features_split = tuple(video_features_split)
                output3 = torch.zeros(1,4096).to(device)
            else:
                output3 = self.feats_llama_proj3(video_features_split[2].squeeze(1))      
            video_feats = torch.stack([output1, output2, output3], dim=1)
            inputs_llama = torch.cat((image_inputs_llama, video_feats, cls_tk_feats), dim=1) # cls_tk_feats
            # inputs_llama = torch.cat((image_inputs_llama, video_feats), dim=1)

            atts_llama = torch.ones(inputs_llama.size()[:-1], dtype=torch.long).to(image.device)    
        return inputs_llama, atts_llama


    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        llama_model = cfg.get("llama_model")

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)
        low_resource = cfg.get("low_resource", False)

        prompt_template = cfg.get("prompt_template", '[INST] {} [/INST]')
        max_txt_len = cfg.get("max_txt_len", 300)
        end_sym = cfg.get("end_sym", '\n')

        lora_r = cfg.get("lora_r", 64)
        lora_alpha = cfg.get("lora_alpha", 16)
        chat_template = cfg.get("chat_template", False)
        training = cfg.get("training", False)
        choose_lora_config = cfg.get("choose_lora_config", 'LoraConfig')
        attention_vis = cfg.get("attention_vis",False)
        visual_mask = cfg.get("visual_mask", False)
        audio_mask = cfg.get("audio_mask", False)

        use_grad_checkpoint_llm = cfg.get("use_grad_checkpoint_llm", False)
        max_context_len = cfg.get("max_context_len", 3800)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            llama_model=llama_model,
            prompt_template=prompt_template,
            max_txt_len=max_txt_len,
            low_resource=low_resource,
            end_sym=end_sym,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            chat_template=chat_template,
            use_grad_checkpoint_llm=use_grad_checkpoint_llm,
            max_context_len=max_context_len,
            training=training,
            choose_lora_config = choose_lora_config,
            attention_vis =attention_vis,
            visual_mask = visual_mask,
            audio_mask = audio_mask,
        )

        ckpt_path = cfg.get("ckpt", "")  # load weights of MiniGPT-4
        video_ckpt_path = cfg.get("video_ckpt_path", "") 
        audio_ckpt_path = cfg.get("audio_ckpt_path", "") 
        import re
        if ckpt_path:
            if training:
                print("Load Minigpt-4-LLM Checkpoint: {}".format(ckpt_path))
                ckpt = torch.load(ckpt_path, map_location="cpu")
                state_dict = ckpt['model']
                
                model_keys = model.state_dict().keys()
                new_state_dict = {}
                
                for key in model_keys:
                    old_key = key
                    
                    # load trained lora
                    # -----------------------------------------------------------
                    # type1
                    if re.search(r'\.experts_([AB])\.', old_key):
                        old_key = re.sub(
                            r'\.experts_([AB])\.[a-zA-Z0-9_\.]+\.weight$', 
                            r'.lora_\1.weight', 
                            old_key
                        )
                    
                    # type2
                    elif re.search(r'\.experts\.[a-z_]+\.\d+\.([AB])', old_key):
                        old_key = re.sub(
                            r'\.experts\.[a-zA-Z_]+\.\d+\.([AB])', 
                            r'.lora_\1', 
                            old_key
                        )
                    
                    # type3
                    elif re.search(r'lora_([AB])\d+', old_key):
                        old_key = re.sub(
                            r'lora_([AB])\d+', 
                            r'lora_\1', 
                            old_key
                        )
                    
                    # -----------------------------------------------------------
                    if old_key in state_dict:
                        new_state_dict[key] = state_dict[old_key]
                    elif key in state_dict:
                        new_state_dict[key] = state_dict[key]
                
                msg = model.load_state_dict(new_state_dict, strict=False)
            else:
                print("Load Minigpt-4-LLM Checkpoint: {}".format(ckpt_path))
                ckpt = torch.load(ckpt_path, map_location="cpu")
                state_dict = ckpt['model']
                msg = model.load_state_dict(state_dict, strict=False)
                

        if video_ckpt_path:
            model1_mapping = {
                "lora_A": "lora_A2",
                "lora_B": "lora_B2"
            }
            model1_ckpt = load_and_rename_ckpt(video_ckpt_path, model1_mapping)
            msg = model.load_state_dict(model1_ckpt, strict=False)

        if audio_ckpt_path:
            model2_mapping = {
                "lora_A": "lora_A3",
                "lora_B": "lora_B3"
            }
            model2_ckpt = load_and_rename_ckpt(audio_ckpt_path, model2_mapping)
            msg = model.load_state_dict(model2_ckpt, strict=False)


        return model
