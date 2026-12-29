from pathlib import Path
import yaml
from data_pipeline.mix import DEFAULT_MIX, validate_mix

def test_budget_and_mix():
    c=yaml.safe_load(Path("configs/training.yaml").read_text())
    t,d=c["training"],c["data"]
    assert t["seq_len"]*t["micro_batch"]*t["grad_accum"]*t["max_steps"]==d["target_train_tokens"]==39_999_766_528
    assert d["mix"]==DEFAULT_MIX
    validate_mix(d["mix"])
    assert t["eval_batches"]*t["seq_len"]>=250_000
