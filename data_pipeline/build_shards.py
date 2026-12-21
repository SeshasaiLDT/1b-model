"""Prepare already quality-filtered, mixed JSONL inputs with exact deduplication."""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from .train_tokenizer import texts

class Writer:
    def __init__(self,root,split,capacity):
        self.root,self.split,self.capacity=root,split,capacity
        self.entries=[]
        self.file=None
        self.count=0

    def add(self,ids):
        arr=np.asarray(ids,dtype="<u2")
        while len(arr):
            if self.file is None:
                name=f"{self.split}_{len(self.entries):05d}.bin"
                self.file=(self.root/name).open("xb")
                self.entries.append({"file":name,"tokens":0})
            e=self.entries[-1]
            n=min(len(arr),self.capacity-e["tokens"])
            self.file.write(arr[:n].tobytes())
            e["tokens"]+=n
            self.count+=n
            arr=arr[n:]
            if e["tokens"]==self.capacity: self.close()

    def close(self):
        if self.file:
            self.file.close()
            self.file=None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("inputs",nargs="+")
    p.add_argument("--tokenizer",default="data/tokenizer/tokenizer.json")
    p.add_argument("--output",default="data/shards")
    p.add_argument("--capacity",type=int,default=50_000_000)
    p.add_argument("--train-tokens",type=int,default=50_000_035_840)
    p.add_argument("--val-fraction",type=float,default=.01)
    a=p.parse_args()
    root=Path(a.output)
    root.mkdir(parents=True,exist_ok=False)
    tok=Tokenizer.from_file(a.tokenizer)
    eos=tok.token_to_id("<eos>")
    if tok.get_vocab_size()>65536 or eos is None: raise ValueError("Invalid tokenizer")
    db=sqlite3.connect(root/"dedup.sqlite")
    db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY)")
    train,val=Writer(root,"train",a.capacity),Writer(root,"val",a.capacity)
    target=a.train_tokens+1
    for i,t in enumerate(texts(a.inputs)):
        h=hashlib.sha256(" ".join(t.split()).encode()).digest()
        if not db.execute("INSERT OR IGNORE INTO seen VALUES (?)",(h,)).rowcount: continue
        if i%10000==0: db.commit()
        ids=tok.encode(t).ids+[eos]
        if int.from_bytes(h[:8],"big")/2**64<a.val_fraction: val.add(ids)
        else: train.add(ids[:max(0,target-train.count)])
        if train.count>=target: break
    db.commit();db.close();train.close();val.close()
    if train.count!=target or val.count<2: raise ValueError("Insufficient corpus; no manifest published")
    spec={"train":train.entries,"val":val.entries,"train_tokens":a.train_tokens,"tokenizer_sha256":hashlib.sha256(Path(a.tokenizer).read_bytes()).hexdigest()}
    tmp=root/".manifest.tmp"
    tmp.write_text(json.dumps(spec,indent=2))
    tmp.replace(root/"manifest.json")

if __name__=="__main__":
    main()
