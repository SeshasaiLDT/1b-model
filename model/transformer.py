import math
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .attention import Attention
from .moe import MoE


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    hidden_size: int = 768
    layers: int = 24
    heads: int = 12
    kv_heads: int = 4
    expert_size: int = 2048
    experts: int = 8
    top_k: int = 2
    context: int = 4096
    rope_theta: float = 10000
    balance_coef: float = 0.01
    z_coef: float = 0.001


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.hidden_size, eps=1e-5)
        self.norm2 = nn.RMSNorm(cfg.hidden_size, eps=1e-5)
        self.attn = Attention(cfg)
        self.moe = MoE(cfg)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        y, bal, z, counts = self.moe(self.norm2(x))
        return x+y, bal, z, counts


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if not 1 <= cfg.top_k <= cfg.experts:
            raise ValueError("Invalid top_k")
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=1e-5)
        self.activation_checkpointing = False
        self.apply(self.init_weights)
        std = 0.02 / math.sqrt(2 * cfg.layers)  # depth-scaled init for residual output projections
        for block in self.blocks:
            nn.init.normal_(block.attn.o.weight, std=std)
            for expert in block.moe.experts:
                nn.init.normal_(expert.down.weight, std=std)

    @staticmethod
    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, targets=None):
        if ids.shape[1] > self.cfg.context:
            raise ValueError("Context exceeded")
        x = self.embedding(ids)
        bal, z, counts = [], [], []
        for block in self.blocks:
            if self.training and self.activation_checkpointing:
                x,b,r,c = checkpoint(block,x,use_reentrant=False)
            else:
                x,b,r,c = block(x)
            bal.append(b); z.append(r); counts.append(c)
        logits = F.linear(self.norm(x), self.embedding.weight)
        result = {"logits": logits, "balance": torch.stack(bal).mean(),
                  "router_z": torch.stack(z).mean(), "utilization": torch.stack(counts)}
        if targets is not None:
            lm = F.cross_entropy(logits.float().flatten(0,1), targets.flatten())
            result["lm_loss"] = lm
            result["loss"] = lm + self.cfg.balance_coef*result["balance"] + self.cfg.z_coef*result["router_z"]
        return result

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        expert = sum(p.numel() for b in self.blocks for p in b.moe.experts.parameters())
        return total, total-expert+expert*self.cfg.top_k//self.cfg.experts
