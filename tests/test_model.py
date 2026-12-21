import torch
from model import Transformer,ModelConfig

def test_forward_backward():
    m=Transformer(ModelConfig(vocab_size=128,hidden_size=32,layers=2,heads=4,kv_heads=2,expert_size=64,experts=4,top_k=2,context=16))
    x=torch.randint(0,128,(2,8))
    result=m(x,x)
    assert result["logits"].shape==(2,8,128)
    assert torch.isfinite(result["loss"])
    assert torch.allclose(result["utilization"].sum(-1),torch.ones(2))
    result["loss"].backward()
    assert m.blocks[0].moe.router.weight.grad is not None

def test_parameter_budget():
    with torch.device("meta"):
        m=Transformer(ModelConfig())
    total,active=m.parameter_counts()
    assert 990_000_000<total<1_020_000_000
    assert 290_000_000<active<340_000_000
