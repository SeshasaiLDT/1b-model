# Training guide

Install Python 3.11+ and a compatible PyTorch build: `pip install -r requirements.txt`. Run `python -m pytest -q` before training.

## Corpus
Choose licensed datasets, pin revisions, quality-filter, remove PII and near duplicates, and mix sources before packing. The generic fetcher only downloads text; it does not perform these production preparation steps. Train tokenizer on a representative training-only sample; avoid validation leakage. Use a separate sample for tokenizer training.

```sh
python -m data_pipeline.fetch_datasets DATASET --revision COMMIT --limit 10000 --output data/raw/sample.jsonl
python -m data_pipeline.train_tokenizer data/raw/tokenizer_sample.jsonl
python -m data_pipeline.build_shards data/raw/mixed.jsonl
python train.py --config configs/training.yaml --device cuda
python -m inference.generate "Once upon a time" --device cuda
```

The shard builder expects a fresh output directory, pre-mixed documents, and enough tokens to meet the exact budget. It exact-deduplicates normalized documents using SQLite, assigns validation by hash, and writes uint16 shards. One extra token is retained for shifted labels. EOS marks document boundaries but attention can cross them. Near deduplication, source quotas, quality filtering, shard checksums and resumable preprocessing remain production gates. Never modify shards during training.

## Training
Single-device FP32 parameters and AdamW, BF16 autocast, activation checkpointing, 4096 context × 1 microbatch × 64 accumulation = 262144 tokens per optimizer step. No dataset wrapping. CTRL+C/SIGTERM requests a stop at the end of the current optimizer step. Re-run the same command to resume. Checkpoints store model, optimizer, scheduler, RNG and token cursor; latest is an atomic text pointer. Three recent checkpoints plus 10k milestones are retained. Forced termination can lose work since the last checkpoint.

## Before full training
This is a reference implementation, not a throughput-certified production trainer. First run tests, then a tiny corpus smoke test, then a full-size pilot. Benchmark grouped expert kernels, memory, throughput, routing and resume equivalence. Multi-GPU, fused expert dispatch, benchmark harness and instruction fine-tuning are not implemented. Checkpoint file integrity checks and distributed-safe shutdown remain to be added. Do not launch the 50B-token run before these gates pass.
