import torch
from torch import nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h, self.kv = cfg.heads, cfg.kv_heads
        self.d = cfg.hidden_size // self.h
        assert cfg.hidden_size % self.h == 0 and self.h % self.kv == 0 and self.d % 2 == 0
        self.q = nn.Linear(cfg.hidden_size, self.h*self.d, bias=False)
        self.k = nn.Linear(cfg.hidden_size, self.kv*self.d, bias=False)
        self.v = nn.Linear(cfg.hidden_size, self.kv*self.d, bias=False)
        self.o = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.register_buffer("inv_freq", cfg.rope_theta ** (-torch.arange(0, self.d, 2).float()/self.d), persistent=False)

    def rope(self, x):
        angles = torch.outer(torch.arange(x.shape[-2], device=x.device).float(), self.inv_freq.float())
        c, s = angles.cos(), angles.sin()
        xf = x.float()  # rotate in fp32, cast back to the activation dtype
        a, b = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((a*c-b*s, a*s+b*c), dim=-1).flatten(-2).to(x.dtype)

    def forward(self, x):
        b,t,_ = x.shape
        q = self.rope(self.q(x).view(b,t,self.h,self.d).transpose(1,2))
        k = self.rope(self.k(x).view(b,t,self.kv,self.d).transpose(1,2))
        v = self.v(x).view(b,t,self.kv,self.d).transpose(1,2)
        k = k.repeat_interleave(self.h//self.kv, dim=1)
        v = v.repeat_interleave(self.h//self.kv, dim=1)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.o(y.transpose(1,2).reshape(b,t,-1))
