# Training guide

Install Python 3.11+ and a compatible PyTorch build: `python3 -m pip install -r requirements.txt`. Run `python3 -m pytest -q` before training.

## Budget and mix
152,587 steps × 262,144 tokens/step = 39,999,766,528 training tokens (~40.0B), one pass, no repetition. Mix by tokens: FineWeb-Edu 50% (20B), DCLM 30% (12B), code 12% (4.8B), math 8% (3.2B). Code is `bigcode/starcoderdata` (gated: accept its terms on Hugging Face first) limited to Python, JavaScript, TypeScript, C++, Java, Rust, Go, Shell (Bash) and SQL, weighted in `data_pipeline/mix.py`. Math is `HuggingFaceTB/finemath` (`finemath-4plus`), with `open-web-math/open-web-math` as fallback (`--math-source open-web-math`). Shares live in `data_pipeline/mix.py` and `configs/training.yaml` (`data.mix`); `train.py` refuses a manifest whose mix differs.

## Corpus
Pin a dataset revision per domain, then fetch token-budgeted streams. `fetch_mix` shuffles each stream (buffered) and stops each domain at its share of `--total-tokens`. Without `--tokenizer` it estimates tokens from characters (per-domain priors), so use the default 10% `--buffer`; with a trained tokenizer it counts exactly.

```sh
REVS="--revision fineweb_edu=SHA --revision dclm=SHA --revision code=SHA --revision math=SHA"

# 1) tokenizer sample at the same 50/30/12/8 mix (~1B tokens; different seed, exact budget)
python3 -m data_pipeline.fetch_mix --total-tokens 1000000000 --buffer 1.0 --seed 1 --out-dir data/raw/tokenizer_sample $REVS
python3 -m data_pipeline.train_tokenizer data/raw/tokenizer_sample/*.jsonl

# 2) full corpus (~40B tokens plus 10% buffer for dedup/validation), counted with the new tokenizer
python3 -m data_pipeline.fetch_mix --total-tokens 39999766528 --tokenizer data/tokenizer/tokenizer.json --seed 0 --out-dir data/raw/corpus $REVS

# 3) dedup, tokenize, shuffle globally, write shards + per-domain validation
python3 -m data_pipeline.build_shards data/raw/corpus/*.jsonl

python3 train.py --config configs/training.yaml --device cuda
python3 -m inference.generate "Once upon a time" --device cuda
```
`fetch_datasets` fetches a single dataset when you need something custom (`--domain`, `--token-budget`, repeatable `--data-dir NAME:WEIGHT`). The tokenizer sample comes from the same sources as the corpus; exact dedup in `build_shards` does not remove overlap with it, so keep the sample small relative to the corpus.

## Shards
`build_shards` needs a fresh output directory. Stage 1 exact-deduplicates normalized documents across all domains (SQLite, committed every 10,000 documents read), batch-tokenizes with `encode_batch`, wraps every document as `<bos> … <eos>` (special-token strings occurring in raw text are dropped), and stops each domain at its quota. Stage 2 shuffles all documents globally (seeded) and writes uint16 shards, so domains are interleaved, never concatenated. Needs roughly 2× the corpus size in free disk while staging (~80 GB staging + ~80 GB shards). One extra token is retained for shifted labels. Validation: documents hash-selected per domain, capped at 1.5M tokens each (minimum 500k), stored as separate `val_<domain>_*.bin` streams listed under `val.<domain>` in the manifest. Attention can cross document boundaries. Near deduplication, quality filtering, PII removal, shard checksums and resumable preprocessing remain production gates. Never modify shards during training.

## Training
Single-device FP32 parameters and AdamW (weight decay 0.1 on 2D+ weight matrices only; none on norms, biases and the embedding), BF16 autocast, RoPE rotation in fp32, depth-scaled init on residual output projections, activation checkpointing, 4096 context × 1 microbatch × 64 accumulation = 262,144 tokens per optimizer step. No dataset wrapping. Every 500 steps, each of the four validation domains is evaluated on 262,144 tokens; the log line has per-domain loss/perplexity and their mean. CTRL+C/SIGTERM requests a stop at the end of the current optimizer step. Re-run the same command to resume. Checkpoints store model, optimizer, scheduler, RNG and token cursor; latest is an atomic text pointer. Three recent checkpoints plus 10k milestones are retained. Forced termination can lose work since the last checkpoint.

## Before full training
This is a reference implementation, not a throughput-certified production trainer. First run tests, then a tiny corpus smoke test, then a full-size pilot. Benchmark grouped expert kernels, memory, throughput, routing and resume equivalence. Multi-GPU, fused expert dispatch, benchmark harness and instruction fine-tuning are not implemented. Checkpoint file integrity checks and distributed-safe shutdown remain to be added. Do not launch the 40B-token run before these gates pass.
