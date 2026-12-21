import torch
from torch import nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.gate = nn.Linear(width, intermediate, bias=False)
        self.up = nn.Linear(width, intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    """Dropless reference dispatch; grouped kernels are a future optimization."""
    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.top_k
        self.n = cfg.experts
        self.router = nn.Linear(cfg.hidden_size, self.n, bias=False)
        self.experts = nn.ModuleList(
            Expert(cfg.hidden_size, cfg.expert_size) for _ in range(self.n)
        )

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
            probs = logits.softmax(-1)
            weights, ids = probs.topk(self.k, dim=-1)
            weights = weights / weights.sum(-1, keepdim=True)
            counts = F.one_hot(ids, self.n).float().mean((0, 1))
            balance = self.n * (probs.mean(0) * counts).sum()
            z = logits.logsumexp(-1).square().mean()
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            token, slot = torch.where(ids == i)
            if token.numel():
                values = expert(flat[token]) * weights[token, slot, None].to(flat.dtype)
                out = out.index_add(0, token, values.to(out.dtype))
        return out.reshape_as(x), balance, z, counts.detach()
