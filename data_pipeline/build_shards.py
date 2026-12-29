"""Build globally shuffled, domain-balanced token shards with per-domain validation.

Stage 1: exact-dedup, batch-tokenize (<bos> doc <eos>) and stage tokens per domain until each
         domain reaches its quota (mix share x budget); hash-selected documents go to that domain's
         validation set instead.
Stage 2: shuffle all staged documents globally and write fixed-size training shards.
"""
import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import sys
from array import array
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from .mix import DEFAULT_MIX, parse_mix, rows, validate_mix


class Writer:
    def __init__(self, root, prefix, capacity):
        self.root, self.prefix, self.capacity = root, prefix, capacity
        self.entries = []
        self.file = None
        self.count = 0

    def add(self, ids):
        arr = np.asarray(ids, dtype="<u2")
        while len(arr):
            if self.file is None:
                name = f"{self.prefix}_{len(self.entries):05d}.bin"
                self.file = (self.root / name).open("xb")
                self.entries.append({"file": name, "tokens": 0})
            e = self.entries[-1]
            n = min(len(arr), self.capacity - e["tokens"])
            self.file.write(arr[:n].tobytes())
            e["tokens"] += n
            self.count += n
            arr = arr[n:]
            if e["tokens"] == self.capacity:
                self.close()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


class Sink:
    """Per-domain staging area (train documents) plus validation writer."""
    def __init__(self, root, domain, quota, val_cap, capacity):
        self.domain, self.quota, self.val_cap = domain, quota, val_cap
        self.file = (root / "staging" / f"{domain}.bin").open("wb")
        self.lens = array("I")
        self.train = 0
        self.val = Writer(root, f"val_{domain}", capacity)

    @property
    def done(self):
        return self.train >= self.quota

    def add(self, ids, is_val):
        if is_val and self.val.count < self.val_cap:
            self.val.add(ids)
        elif self.train < self.quota:
            self.file.write(ids.tobytes())
            self.lens.append(len(ids))
            self.train += len(ids)


def special_info(tok):
    specials = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    n = max(specials) + 1
    if specials != set(range(n)):
        raise ValueError("Special tokens must occupy ids 0..N-1")
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    if bos is None or eos is None or tok.get_vocab_size() > 65536:
        raise ValueError("Invalid tokenizer")
    return n, bos, eos


def encode(tok, texts, nspecial, bos, eos):
    """Batch-encode; literal special-token strings inside documents are dropped, then <bos>/<eos> are added."""
    out = []
    for enc in tok.encode_batch(texts):
        ids = np.asarray(enc.ids, dtype=np.int64)
        ids = ids[ids >= nspecial]
        out.append(np.concatenate(([bos], ids, [eos])).astype("<u2") if len(ids) else None)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", help="JSONL files; rows carry a 'domain' field, or use DOMAIN=PATH")
    p.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    p.add_argument("--output", default="data/shards")
    p.add_argument("--capacity", type=int, default=50_000_000)
    p.add_argument("--train-tokens", type=int, default=39_999_766_528)  # 152587 steps x 262144 tokens
    p.add_argument("--mix", type=parse_mix, default=DEFAULT_MIX, help="e.g. fineweb_edu=.5,dclm=.3,code=.12,math=.08")
    p.add_argument("--val-prob", type=float, default=0.005, help="hash probability that a document is a validation candidate")
    p.add_argument("--val-tokens", type=int, default=1_500_000, help="validation tokens per domain (cap)")
    p.add_argument("--val-min-tokens", type=int, default=500_000)
    p.add_argument("--batch-docs", type=int, default=2000)
    p.add_argument("--batch-chars", type=int, default=64_000_000)
    p.add_argument("--seed", type=int, default=1337)
    a = p.parse_args(argv)
    validate_mix(a.mix)
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=False)
    (root / "staging").mkdir()
    tok = Tokenizer.from_file(a.tokenizer)
    nspecial, bos, eos = special_info(tok)
    target = a.train_tokens + 1  # one extra token for shifted labels
    sinks = {d: Sink(root, d, math.ceil(w * target), a.val_tokens, a.capacity) for d, w in a.mix.items()}

    db = sqlite3.connect(root / "dedup.sqlite")
    db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY)")
    pending = {d: [] for d in sinks}
    chars = dict.fromkeys(sinks, 0)

    def flush(domain):
        batch = pending[domain]
        if not batch:
            return
        for (_, is_val), ids in zip(batch, encode(tok, [t for t, _ in batch], nspecial, bos, eos)):
            if ids is not None:
                sinks[domain].add(ids, is_val)
        pending[domain], chars[domain] = [], 0

    processed = 0
    for domain, text in rows(a.inputs):
        processed += 1
        if processed % 10_000 == 0:  # commit every 10k processed documents, duplicates included
            db.commit()
        if processed % 200_000 == 0:
            print(f"{processed:,} docs read; " + ", ".join(f"{d}={s.train:,}/{s.quota:,}" for d, s in sinks.items()), file=sys.stderr, flush=True)
        if domain not in sinks:
            raise ValueError(f"domain {domain!r} not in mix")
        if sinks[domain].done:
            continue
        h = hashlib.sha256(" ".join(text.split()).encode()).digest()
        if not db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (h,)).rowcount:
            continue
        pending[domain].append((text, int.from_bytes(h[:8], "big") / 2**64 < a.val_prob))
        chars[domain] += len(text)
        if len(pending[domain]) >= a.batch_docs or chars[domain] >= a.batch_chars:
            flush(domain)
        if all(s.done for s in sinks.values()):
            break
    for d in sinks:
        flush(d)
    db.commit()
    db.close()
    for s in sinks.values():
        s.file.close()
        s.val.close()
    short = {d: (s.train, s.quota) for d, s in sinks.items() if not s.done}
    thin = {d: s.val.count for d, s in sinks.items() if s.val.count < a.val_min_tokens}
    if short or thin:
        raise ValueError(f"Insufficient corpus; no manifest published. train shortfall (have, need): {short}; validation tokens: {thin}")

    # Stage 2: global document-level shuffle across all domains.
    names = list(sinks)
    maps = {i: np.memmap(root / "staging" / f"{d}.bin", dtype="<u2", mode="r") for i, d in enumerate(names)}
    assert sinks[names[0]].lens.itemsize == 4
    lens = [np.frombuffer(sinks[d].lens, dtype=np.uint32).astype(np.int64) for d in names]
    dom = np.concatenate([np.full(len(l), i, dtype=np.int8) for i, l in enumerate(lens)])
    off = np.concatenate([np.cumsum(l) - l for l in lens])
    ln = np.concatenate(lens)
    perm = np.random.default_rng(a.seed).permutation(len(dom))
    train = Writer(root, "train", a.capacity)
    used = np.zeros(len(names))
    for s in range(0, len(perm), 50_000):
        idx = perm[s:s + 50_000]
        remaining = target - train.count
        cum = np.cumsum(ln[idx])
        if cum[-1] >= remaining:
            k = int(np.searchsorted(cum, remaining))
            idx, over = idx[:k + 1], int(cum[k] - remaining)
        else:
            over = 0
        used += np.bincount(dom[idx], weights=ln[idx], minlength=len(names))
        used[dom[idx[-1]]] -= over
        train.add(np.concatenate([maps[dom[j]][off[j]:off[j] + ln[j]] for j in idx])[:remaining])
        if train.count >= target:
            break
    train.close()
    if train.count != target:
        raise ValueError("Insufficient corpus; no manifest published")
    spec = {
        "train": train.entries,
        "val": {d: sinks[d].val.entries for d in names},
        "train_tokens": a.train_tokens,
        "mix": a.mix,
        "train_domain_tokens": {d: int(used[i]) for i, d in enumerate(names)},
        "val_domain_tokens": {d: sinks[d].val.count for d in names},
        "tokenizer_sha256": hashlib.sha256(Path(a.tokenizer).read_bytes()).hexdigest(),
        "seed": a.seed,
    }
    tmp = root / ".manifest.tmp"
    tmp.write_text(json.dumps(spec, indent=2))
    tmp.replace(root / "manifest.json")
    del maps
    shutil.rmtree(root / "staging")


if __name__ == "__main__":
    main()
