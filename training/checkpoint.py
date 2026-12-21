import os
import random
import shutil
import tempfile
from pathlib import Path
import numpy as np
import torch

def save(root,step,model,optimizer,scheduler,cursor,signature,keep=3):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    dest=root/f"step_{step:09d}"
    if not dest.exists():
        tmp=Path(tempfile.mkdtemp(prefix=".writing_",dir=root))
        try:
            state=dict(step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),cursor=cursor,signature=signature,torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            with (tmp/"state.pt").open("wb") as f:
                torch.save(state,f);f.flush();os.fsync(f.fileno())
            (tmp/"COMPLETE").touch()
            os.replace(tmp,dest)
        finally:
            if tmp.exists(): shutil.rmtree(tmp)
    if not (dest/"COMPLETE").exists(): raise RuntimeError("Incomplete checkpoint")
    pointer=root/".latest.tmp"
    pointer.write_text(dest.name)
    os.replace(pointer,root/"latest")
    dirs=sorted(p for p in root.glob("step_*") if (p/"COMPLETE").exists())
    for old in dirs[:-keep]:
        if int(old.name.split("_")[1])%10000: shutil.rmtree(old)

def restore(root,model,optimizer,scheduler,signature):
    root=Path(root)
    pointer=root/"latest"
    if not pointer.exists(): return 0,0
    dest=root/pointer.read_text().strip()
    if not (dest/"COMPLETE").exists(): raise RuntimeError("Incomplete checkpoint")
    # Only load locally trusted checkpoint files.
    s=torch.load(dest/"state.pt",map_location="cpu",weights_only=False)
    if s["signature"]!=signature: raise ValueError("Config or dataset changed")
    model.load_state_dict(s["model"])
    optimizer.load_state_dict(s["optimizer"])
    scheduler.load_state_dict(s["scheduler"])
    torch.set_rng_state(s["torch_rng"])
    random.setstate(s["python_rng"])
    np.random.set_state(s["numpy_rng"])
    if torch.cuda.is_available() and s["cuda_rng"] is not None: torch.cuda.set_rng_state_all(s["cuda_rng"])
    return s["step"],s["cursor"]
