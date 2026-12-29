import math
import torch

@torch.no_grad()
def evaluate(model,streams,seq,batches,device,dtype):
    """Evaluate each validation domain on the same fixed slice; returns per-domain and mean (macro) loss."""
    model.eval()
    domains={}
    for name,stream in streams.items():
        stream.cursor=0
        values=[]
        for _ in range(batches):
            if stream.cursor+seq+1>stream.ends[-1]: break
            x,y=stream.batch(1,seq)
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=dtype==torch.bfloat16):
                values.append(model(x.to(device),y.to(device))["lm_loss"].item())
        if values:
            loss=sum(values)/len(values)
            domains[name]={"val_loss":loss,"perplexity":math.exp(min(loss,80)),"tokens":len(values)*seq}
    model.train()
    if not domains: return {}
    mean=sum(v["val_loss"] for v in domains.values())/len(domains)
    return {"val_loss":mean,"perplexity":math.exp(min(mean,80)),"domains":domains}
