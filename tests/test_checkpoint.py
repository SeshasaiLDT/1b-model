import torch
from training.checkpoint import save,restore

def test_resume(tmp_path):
    m=torch.nn.Linear(2,2)
    o=torch.optim.AdamW(m.parameters())
    s=torch.optim.lr_scheduler.StepLR(o,1)
    m(torch.ones(1,2)).sum().backward();o.step();s.step()
    expected=m.weight.detach().clone()
    save(tmp_path,1,m,o,s,32,"test")
    with torch.no_grad(): m.weight.zero_()
    assert restore(tmp_path,m,o,s,"test")== (1,32)
    assert torch.equal(m.weight,expected)
