import argparse
from pathlib import Path
import torch
import yaml
from tokenizers import Tokenizer
from model import Transformer,ModelConfig

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--config",default="configs/training.yaml")
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    c=yaml.safe_load(Path(a.config).read_text())
    tok=Tokenizer.from_file(c["data"]["tokenizer"])
    m=Transformer(ModelConfig(**c["model"]))
    root=Path(c["training"]["checkpoint_dir"])
    state=torch.load(root/(root/"latest").read_text().strip()/"state.pt",map_location="cpu",weights_only=False)
    m.load_state_dict(state["model"]);del state
    m.to(a.device).eval()
    ids=tok.encode(a.prompt).ids or [tok.token_to_id("<bos>")]
    for _ in range(a.tokens):
        x=torch.tensor([ids[-m.cfg.context:]],device=a.device)
        logits=m(x)["logits"][0,-1].float()
        values,indices=logits.topk(min(50,len(logits)))
        nxt=indices[torch.multinomial((values/.8).softmax(-1),1)].item()
        ids.append(nxt)
        if nxt==tok.token_to_id("<eos>"): break
    print(tok.decode(ids))

if __name__=="__main__":
    main()
