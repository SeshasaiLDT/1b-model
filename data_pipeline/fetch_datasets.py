"""Stream one dataset (optionally several data_dirs) to JSONL until a token budget is reached."""
import argparse
import json
from pathlib import Path
from .mix import DOMAINS

BATCH = 1000


def fetch(f, dataset, domain, budget, revision, subset=None, data_dir=None, split="train", field="text",
          chars_per_token=4.0, buffer=1.10, tokenizer=None, seed=0, shuffle_buffer=10_000):
    """Append documents to open file `f` until ~budget*buffer tokens. Returns (docs, tokens)."""
    from datasets import load_dataset
    tok = None
    if tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer)
    ds = load_dataset(dataset, subset, data_dir=data_dir, revision=revision, split=split, streaming=True)
    if shuffle_buffer:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    goal = budget * buffer
    docs = tokens = 0
    batch = []

    def flush():
        nonlocal docs, tokens
        if tok:
            counts = [len(e.ids) + 2 for e in tok.encode_batch(batch)]  # +2 for <bos>/<eos>
        else:
            counts = [len(t) / chars_per_token + 2 for t in batch]
        for t, n in zip(batch, counts):
            if tokens >= goal:
                break
            f.write(json.dumps({"text": t, "source": dataset, "subset": data_dir or subset, "revision": revision, "domain": domain}, ensure_ascii=False) + "\n")
            docs += 1
            tokens += n
        batch.clear()

    for row in ds:
        t = row.get(field)
        if isinstance(t, str) and t.strip():
            batch.append(t)
        if len(batch) >= BATCH:
            flush()
            if tokens >= goal:
                break
    if batch and tokens < goal:
        flush()
    if tokens < goal:
        raise RuntimeError(f"{dataset} ({data_dir or subset}) exhausted at ~{int(tokens):,} of {int(goal):,} tokens")
    return docs, int(tokens)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--domain", required=True, choices=DOMAINS)
    p.add_argument("--subset")
    p.add_argument("--data-dir", action="append", help="NAME[:WEIGHT]; repeatable, splits the budget by weight")
    p.add_argument("--revision", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--field", default="text")
    p.add_argument("--token-budget", type=int, required=True)
    p.add_argument("--chars-per-token", type=float, default=4.0, help="estimator used when --tokenizer is not given")
    p.add_argument("--buffer", type=float, default=1.10, help="fetch this multiple of the budget to cover dedup/validation losses")
    p.add_argument("--tokenizer", help="count tokens exactly with this tokenizer.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    dirs = [(None, 1.0)]
    if a.data_dir:
        dirs = [(n, float(w or 1)) for n, _, w in (d.partition(":") for d in a.data_dir)]
    total = sum(w for _, w in dirs)
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for name, w in dirs:
            docs, tokens = fetch(f, a.dataset, a.domain, int(a.token_budget * w / total), a.revision, a.subset, name, a.split, a.field,
                                 a.chars_per_token, a.buffer, a.tokenizer, a.seed, a.shuffle_buffer)
            print(f"{a.dataset} {name or a.subset or ''}: {docs:,} docs, ~{tokens:,} tokens", flush=True)


if __name__ == "__main__":
    main()
