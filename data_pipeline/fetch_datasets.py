import argparse
import json
from pathlib import Path
from datasets import load_dataset

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--subset")
    p.add_argument("--revision",required=True)
    p.add_argument("--split",default="train")
    p.add_argument("--field",default="text")
    p.add_argument("--limit",type=int,required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    ds=load_dataset(a.dataset,a.subset,revision=a.revision,split=a.split,streaming=True)
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        for i,row in enumerate(ds):
            if i>=a.limit: break
            t=row.get(a.field)
            if isinstance(t,str) and t.strip():
                f.write(json.dumps({"text":t,"source":a.dataset,"revision":a.revision},ensure_ascii=False)+"\n")

if __name__=="__main__":
    main()
