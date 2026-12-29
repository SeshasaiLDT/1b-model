"""Fetch all four domains at the exact 50/30/12/8 token mix.

Use for both the tokenizer sample (small --total-tokens, --buffer 1.0, different --seed) and the
full corpus (--total-tokens 40000000000, default buffer, --tokenizer once it is trained).
"""
import argparse
import json
from pathlib import Path
from .fetch_datasets import fetch
from .mix import DEFAULT_MIX, DOMAINS, MATH_FALLBACK, SOURCES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-tokens", type=int, required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--revision", action="append", required=True, metavar="DOMAIN=COMMIT", help="pin one dataset revision per domain")
    p.add_argument("--math-source", choices=["finemath", "open-web-math"], default="finemath")
    p.add_argument("--tokenizer")
    p.add_argument("--buffer", type=float, default=1.10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    a = p.parse_args()
    revisions = dict(r.split("=", 1) for r in a.revision)
    if set(revisions) != set(DOMAINS):
        raise SystemExit(f"--revision needed for each of {DOMAINS}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for domain in DOMAINS:
        src = dict(SOURCES[domain])
        if domain == "math" and a.math_source == "open-web-math":
            src = dict(MATH_FALLBACK)
        budget = int(a.total_tokens * DEFAULT_MIX[domain])
        dirs = src.get("data_dirs") or {None: 1.0}
        wsum = sum(dirs.values())
        docs = tokens = 0
        with (out / f"{domain}.jsonl").open("x", encoding="utf-8") as f:
            for name, w in dirs.items():
                d, t = fetch(f, src["dataset"], domain, int(budget * w / wsum), revisions[domain], src.get("subset"), name,
                             field=src["field"], chars_per_token=src["chars_per_token"], buffer=a.buffer,
                             tokenizer=a.tokenizer, seed=a.seed, shuffle_buffer=a.shuffle_buffer)
                docs += d
                tokens += t
                print(f"{domain}/{name or src.get('subset') or ''}: {d:,} docs ~{t:,} tokens", flush=True)
        report[domain] = {"dataset": src["dataset"], "revision": revisions[domain], "budget_tokens": budget, "fetched_tokens": tokens, "docs": docs, "exact_count": bool(a.tokenizer)}
    (out / "mix_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
