from transformers import PretrainedConfig
import torch 
import torch.nn as nn
import math 
from typing import Optional, Tuple
from .activate_functions import ACT2FN

class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        
        ############ MoE ############
        use_moe:bool=False,
        num_experts_per_tok:int=2,
        n_routed_experts:int=4,
        n_shared_experts:int=1,
        scoring_func:str='softmax',
        aux_loss_alpha:float=0.1,
        seq_aux:bool=True,
        norm_topk_prob:bool=True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe=use_moe
        self.num_experts_per_tok=num_experts_per_tok
        self.n_routed_experts=n_routed_experts
        self.n_shared_experts=n_shared_experts
        self.seq_aux=seq_aux
        self.norm_topk_prob=norm_topk_prob
        self.aux_loss_alpha=aux_loss_alpha
        self.scoring_func=scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 4,
                "beta_slow": 1,
                "factor": 4,
                "original_max_position_embeddings": 2048,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )

class RmsNorm(nn.Module):
    def __init__(self, hidden_size, eps = 1e-8):
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim = True).add(self.eps).rsqrt()
        return x * rms * self.weight

def precomput_freqs_cis(dim:int, 
                        end:int=int(32*1024), 
                        rope_base:float=1e6,
                        rope_scaling:Optional[dict]=None):
# 最初的Rope
    freqs = 1.0 / rope_base**(torch.arange(0, dim, 2)[:dim//2].float()/dim)
# Yarn
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 4),
            rope_scaling.get("beta_fast", 4),
            rope_scaling.get("beta_slow", 1),
        )

    # 计算corr_dim
        corr_dim = next((i for i in range(dim//2) if 2 * math.pi / freqs[i] > orig_max), dim//2)
        power = torch.arange(0, dim//2, device = freqs.device).float() / (max(dim//2-1, 1))

    # 计算beta
        beta = beta_slow + (beta_fast - beta_slow) * power 

    # 计算scale
        scale = torch.where(
            torch.arange(dim//2, device = freqs.device) < corr_dim,
            (beta*factor-beta+1)/(beta*factor),
            1.0/factor
        )
    # 应用scale
        freqs = freqs * scale
    # 生成位置索引，与频率相乘
    t = torch.arange(end, device = freqs.device)
    freqs = torch.outer(t, freqs).float() # [end, dim//2]
    # 返回一个cos和sin
    freqs_cos = torch.cos(freqs).repeat_interleave(2,dim=-1)
    freqs_sin = torch.sin(freqs).repeat_interleave(2,dim=-1)
    return freqs_cos, freqs_sin 

def apply_ratary_pos_emb(q, k, cos, sin, unsqueeze_dim = 1):
    # -x[..., x.shape[-1]//2:]取后半部分加负号
    # x[..., :x.shape[-1]//2]取前半部分
    def rotate_half(x):
        return torch.cat([-x[..., x.shape[-1]//2:], x[..., :x.shape[-1]//2]], 
                         dim = -1)
    # 应用旋转位置编码
    # x_rotated = x*cos + rotate_half(x)*sin
    # unsqueeze用于后续维度扩展
    q_embed = (q*cos.unsqueeze(unsqueeze_dim) + rotate_half(q)*sin.unsqueeze(unsqueeze_dim))
    k_embed = (k*cos.unsqueeze(unsqueeze_dim) + rotate_half(k)*sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed

def repeat_kv(x:torch.Tensor, n_rep:int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape 
    if n_rep == 1:
        return x 
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )
class Attention(nn.Module):
    def __init__(self, args:MokioMindConfig):
        super().__init__()
        self.num_key_value_heads = args.num_key_value_heads if args.num_key_value_heads is not None else args.num_attention_heads
        assert args.num_attention_heads % self.num_key_value_heads == 0,
        "num_key_value_heads must divide num_attention_heads evenly"
        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.num_key_value_heads
        self.head_dim = args.hidden_size // args.num_attention_heads    

        self.q_proj = nn.Linear(args.hidden_size, args.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(args.num_attention_heads * self.head_dim, args.hidden_size, bias=False)

        self.atte_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention") and args.flash_attention
    
    def forward(
                self, 
                x:torch.Tensor, 
                position_embeding: Tuple[torch.Tensor, torch.Tensor], 
                past_key_value:Optional[Tuple[torch.Tensor, torch.Tensor]]=None, 
                use_cache=False,
                attention_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        # 投影， 计算qkv
        bsz, seq_len, _ = x.shape 
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # 把输入拆分成多个头
        q = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        k = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        v = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        # q和k， 使用rope
        cos, sin = position_embeding
        xq, xk = apply_ratary_pos_emb(xq, xk, cos[:seq_len], sin[:seq_len])
        # 对于k和v，使用repeat（注意kv， cache）
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2)
        )

        # 进行attention计算
        if self.flash and seq_len > 1 and (attention_mask is None or torch.all(attention_mask==1)):
            attn_mask=(
                None
                if attention_mask is None
                else attention_mask.view(bsz, 1, 1, -1).expand(bsz, self.n_local_heads, seq_len, -1).bool()
            )
            output = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0, is_causal=True) 
        else:
            scores = (xq@xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + torch.triu(
                torch.full((seq_len, seq_len), float('-inf'), device=scores.device),
                diagonal=1
            ).unsqueeze(0).unsqueeze(0) 
        # 最后进行拼接头，输出投影，返回
            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        scores = self.atte_dropout(scores)
        output = scores @ xv
    output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
    output = self.resid_dropout(self.out_proj(output))
    return output, past_kv
class FeedForward(nn.Module):
    def __init__(self, args: MokoMindConfig):
        super().__init__()
        if args.intermediate_size is None:
            intermediate_size = int(args.hidden_size * 8/3)
            args.intermediate_size = 64 * ((intermediate_size + 63) // 64)

        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)

        self.dropout = nn.Dropout(args.dropout)
        self.act_fn = ACT2FN[args.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(self.act_fn(self.up_proj(x)) * self.gate_proj(x)))

class MokioMindBlock(nn.Module):
    def __init__(self, layer_id:int, config:MokioMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads 
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.self_attn = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, 
                use_cache = False, attention_mask = None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            
        )