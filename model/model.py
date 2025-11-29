from transformers import PretrainedConfig
import torch 
import torch.nn as nn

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
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight

def precomput_freqs_cis(dim:int, 
                        end:int=int(32*1024), 
                        rope_base:float=1e6,
                        rope_scaling:Optional[dict]=None):
# 最初的Rope
    freqs = 1.0 / rope_base**(torch.arange(0, dim, 2)[:dim//2].float()/dim)
    if rope_scaling is not None:
        orig_maX, factor, beta_fast, beta_slow = (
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