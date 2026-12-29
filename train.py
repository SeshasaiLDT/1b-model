import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from model import ModelConfig,Transformer
from data_pipeline.loader import TokenStream
from training.checkpoint import save,restore
from training.scheduler import cosine
from training.signals import Shutdown
from evaluation.perplexity import evaluate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/training.yaml")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    raw=Path(a.config).read_bytes()
    cfg=yaml.safe_load(raw)
    t,d=cfg["training"],cfg["data"]
    device=torch.device(a.device)
    dtype={"bfloat16":torch.bfloat16,"float32":torch.float32}[t["dtype"]]
    if device.type=="cuda" and dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported(): raise RuntimeError("BF16 unsupported")
    random.seed(t["seed"]);np.random.seed(t["seed"]);torch.manual_seed(t["seed"])
    stream=TokenStream(d["manifest"],"train")
    domains=sorted(d["mix"])
    val={name:TokenStream(d["manifest"],"val",name) for name in domains}
    batch_tokens=t["seq_len"]*t["micro_batch"]*t["grad_accum"]
    target=batch_tokens*t["max_steps"]
    if target!=d["target_train_tokens"] or stream.ends[-1]!=target+1: raise ValueError("One-pass budget mismatch")
    manifest=Path(d["manifest"]).read_bytes()
    tokenizer=Path(d["tokenizer"]).read_bytes()
    if json.loads(manifest)["tokenizer_sha256"]!=hashlib.sha256(tokenizer).hexdigest(): raise ValueError("Tokenizer mismatch")
    if {k:round(v,6) for k,v in json.loads(manifest)["mix"].items()}!={k:round(v,6) for k,v in d["mix"].items()}: raise ValueError("Data mix mismatch")
    signature=hashlib.sha256(raw+manifest+tokenizer).hexdigest()
    model=Transformer(ModelConfig(**cfg["model"])).to(device)
    model.activation_checkpointing=t["activation_checkpointing"]
    print("total, active parameters:",model.parameter_counts(),flush=True)
    decay,no_decay=[],[]
    for name,param in model.named_parameters():
        (no_decay if param.ndim<2 or name.startswith("embedding.") else decay).append(param)
    print("decayed, non-decayed tensors:",len(decay),len(no_decay),flush=True)
    optimizer=torch.optim.AdamW([{"params":decay,"weight_decay":t["weight_decay"]},{"params":no_decay,"weight_decay":0.0}],lr=t["learning_rate"],betas=tuple(t["betas"]))
    scheduler=cosine(optimizer,t["learning_rate"],t["min_lr"],t["warmup_steps"],t["max_steps"])
    step,stream.cursor=restore(t["checkpoint_dir"],model,optimizer,scheduler,signature)
    if stream.cursor!=step*batch_tokens: raise ValueError("Checkpoint cursor mismatch")
    stop=Shutdown()
    model.train()
    while step<t["max_steps"] and not stop.requested:
        start=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss=0
        for _ in range(t["grad_accum"]):
            x,y=stream.batch(t["micro_batch"],t["seq_len"])
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=dtype==torch.bfloat16):
                out=model(x.to(device),y.to(device))
                objective=out["loss"]/t["grad_accum"]
            objective.backward()
            loss+=out["lm_loss"].detach().item()/t["grad_accum"]
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),t["grad_clip"],error_if_nonfinite=True)
        optimizer.step();scheduler.step();step+=1
        if step%10==0 or step==1:
            print(json.dumps({"step":step,"tokens":stream.cursor,"lm_loss":loss,"lr":scheduler.get_last_lr()[0],"grad_norm":norm.item(),"tokens_per_second":batch_tokens/(time.monotonic()-start),"expert_utilization":out["utilization"].mean(0).tolist(),"balance":out["balance"].item(),"router_z":out["router_z"].item()}),flush=True)
        if step%t["checkpoint_every"]==0 or stop.requested or step==t["max_steps"]:
            save(t["checkpoint_dir"],step,model,optimizer,scheduler,stream.cursor,signature,t["keep_last"])
        if not stop.requested and step%t["eval_every"]==0:
            print(json.dumps({"step":step,**evaluate(model,val,t["seq_len"],t["eval_batches"],device,dtype)}),flush=True)
    if stop.requested and step:
        save(t["checkpoint_dir"],step,model,optimizer,scheduler,stream.cursor,signature,t["keep_last"])

if __name__=="__main__":
    main()
