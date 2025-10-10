import math
import types
from typing import Optional, Tuple
import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

def llama_new_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()
    

    query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    if past_key_value is not None:
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)
    past_key_value = (key_states, value_states) if use_cache else None
    

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attn_weights += attention_mask
        attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    
    # AR code here
    if getattr(self, "enable_balance", False) and q_len > 0:


        current_attn = attn_weights[:, :, -1, :]  # [bsz, heads, seq_len]
        audio_pos = self.audio_pos
        img_start, img_end = self.img_start_idx, self.img_end_idx

        audio_scores = current_attn[:, :, audio_pos]  # [batch_size, num_heads]
        visual_scores = current_attn[:, :, img_start:img_end].sum(dim=-1)  # [batch_size, num_heads]
        other_scores = 1 - (audio_scores + visual_scores)  


        eps = 1e-7  
        layer_audio_mean = audio_scores.mean(dim=1, keepdim=True)  # [batch_size, 1]
        layer_visual_mean = visual_scores.mean(dim=1, keepdim=True)  # [batch_size, 1]
        balance_ratio = layer_audio_mean / (layer_visual_mean + eps)  # [batch_size, 1]


        threshold = 1
        adjust_mask = (balance_ratio > threshold).float()  # [batch_size, 1]


        for b in range(bsz):
            if adjust_mask[b] > 0:
                
                head_ratio = audio_scores[b] / (visual_scores[b] + eps)  # [num_heads]
                
                
                adjust_heads = head_ratio > balance_ratio[b]  # [num_heads]
                
                for h in range(self.num_heads):
                    if adjust_heads[h]:

                        a = audio_scores[b, h]
                        v = visual_scores[b, h]
                        o = other_scores[b, h]
                        

                        total_av = a + v
                        a_new = (balance_ratio[b] / (balance_ratio[b] + 1)) * total_av
                        v_new = (1 / (balance_ratio[b] + 1)) * total_av
                        

                        current_attn[b, h, audio_pos] = a_new
                        current_attn[b, h, img_start:img_end] *= (v_new / (v + eps))  
                        

                        total_new = a_new + v_new + o
                        current_attn[b, h] /= total_new


        attn_weights[:, :, -1, :] = current_attn
        

    

    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)
    
    return attn_output, (attn_weights if output_attentions else None), past_key_value

def llama_modify(
    model,
    start_layer: int,
    end_layer: int,
    enable_balance: bool,
    alpha: float = 0.5,
    use_cfg: bool = False,
    img_start_idx: int = 8,
    img_end_idx: int = 264,
):
    for i in range(start_layer, end_layer):
        layer = model.model.layers[i].self_attn
        layer.audio_pos = 273
        layer.img_start_idx = img_start_idx
        layer.img_end_idx = img_end_idx
        layer.enable_balance = enable_balance
        layer.forward = types.MethodType(llama_new_forward, layer)