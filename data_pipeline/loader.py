import bisect
import json
from pathlib import Path
import numpy as np
import torch

class TokenStream:
    def __init__(self, manifest, split, domain=None):
        path = Path(manifest)
        entries = json.loads(path.read_text())[split]
        if domain is not None: entries = entries[domain]
        self.arrays = [np.memmap(path.parent/e["file"], dtype="<u2", mode="r") for e in entries]
        self.ends = [0]
        for arr,e in zip(self.arrays,entries):
            if len(arr)!=e["tokens"]:
                raise ValueError("Shard size mismatch")
            self.ends.append(self.ends[-1]+len(arr))
        self.cursor=0

    def batch(self,batch,seq):
        n=batch*seq
        if self.cursor+n+1>self.ends[-1]:
            raise EOFError("Corpus exhausted; wrapping forbidden")
        pos=self.cursor
        remaining=n+1
        chunks=[]
        while remaining:
            i=bisect.bisect_right(self.ends,pos)-1
            offset=pos-self.ends[i]
            take=min(remaining,len(self.arrays[i])-offset)
            chunks.append(self.arrays[i][offset:offset+take])
            pos+=take
            remaining-=take
        a=np.concatenate(chunks).astype(np.int64)
        self.cursor+=n
        return torch.from_numpy(a[:-1].reshape(batch,seq)),torch.from_numpy(a[1:].reshape(batch,seq))
