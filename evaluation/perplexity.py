import math
import torch

@torch.no_grad()
def evaluate(model,stream,seq,batches,device,dtype):
    model.eval()
    stream.cursor=0
    values=[]
    for _ in range(batches):
        if stream.cursor+seq+1>stream.ends[-1]: break
        x,y=stream.batch(1,seq)
        with torch.autocast(device_type=device.type,dtype=dtype,enabled=dtype==torch.bfloat16):
            values.append(model(x.to(device),y.to(device))["lm_loss"].item())
    model.train()
    if not values: return {}
    loss=sum(values)/len(values)
    return {"val_loss":loss,"perplexity":math.exp(min(loss,80))}
