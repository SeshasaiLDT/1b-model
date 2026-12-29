import json
import numpy as np
import pytest
pytest.importorskip("tokenizers")
from tokenizers import Tokenizer
from data_pipeline import build_shards
from data_pipeline.mix import DEFAULT_MIX
from data_pipeline.train_tokenizer import main as train_tok

def test_build(tmp_path, monkeypatch):
    raw=tmp_path/"raw"; raw.mkdir()
    words={"fineweb_edu":"alpha","dclm":"bravo","code":"def","math":"integral"}
    for d,w in words.items():
        with (raw/f"{d}.jsonl").open("w") as f:
            for i in range(3000):
                f.write(json.dumps({"text":f"{w} doc {i} {w} number {i*7}","domain":d})+"\n")
    tokj=tmp_path/"tok.json"
    monkeypatch.setattr("sys.argv",["x",*[str(p) for p in raw.glob("*.jsonl")],"--output",str(tokj),"--vocab-size","400"])
    train_tok()
    out=tmp_path/"shards"
    build_shards.main([*[str(p) for p in raw.glob("*.jsonl")],"--tokenizer",str(tokj),"--output",str(out),"--capacity","5000",
                       "--train-tokens","20000","--val-prob","0.3","--val-tokens","300","--val-min-tokens","30","--batch-docs","50"])
    m=json.loads((out/"manifest.json").read_text())
    assert sum(e["tokens"] for e in m["train"])==20001
    assert not (out/"staging").exists()
    used=m["train_domain_tokens"]
    assert sum(used.values())==20001
    for d,w in DEFAULT_MIX.items():
        assert abs(used[d]/20001-w)<0.02
        assert sum(e["tokens"] for e in m["val"][d])>=30
    tok=Tokenizer.from_file(str(tokj))
    bos,eos=tok.token_to_id("<bos>"),tok.token_to_id("<eos>")
    first=np.fromfile(out/m["train"][0]["file"],dtype="<u2")
    assert first[0]==bos and eos in first
    text=tok.decode(first[:600].tolist())
    assert sum(w in text for w in words.values())>=3  # interleaved, not blocked by source
