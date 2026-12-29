import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from .mix import parse_input


def texts(paths):
  for spec in paths:
    path = parse_input(spec)[1]  # accepts DOMAIN=PATH or plain PATH
    with open(path, encoding="utf-8") as f:
      for line in f:
        t = json.loads(line).get("text")
        if isinstance(t, str) and t.strip():
          yield t


def main():
  p = argparse.ArgumentParser()
  p.add_argument("inputs", nargs="+")
  p.add_argument("--output", default="data/tokenizer/tokenizer.json")
  p.add_argument("--vocab-size", type=int, default=32768)
  a = p.parse_args()

  tok = Tokenizer(models.BPE(unk_token="<unk>"))

  tok.pre_tokenizer = pre_tokenizers.Sequence([
      pre_tokenizers.Digits(individual_digits=True),
      pre_tokenizers.ByteLevel(add_prefix_space=False),
  ])
  tok.decoder = decoders.ByteLevel()
  tok.post_processor = processors.ByteLevel(trim_offsets=False)

  special_tokens = [
      "<pad>",
      "<bos>",
      "<eos>",
      "<unk>",
      "<|system|>",
      "<|user|>",
      "<|assistant|>",
      "<|eot_id|>",
  ] + [f"<|reserved_{i}|>" for i in range(8)]

  tok.train_from_iterator(
      texts(a.inputs),
      trainers.BpeTrainer(
          vocab_size=a.vocab_size,
          min_frequency=2,
          initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
          special_tokens=special_tokens,
      ),
  )

  Path(a.output).parent.mkdir(parents=True, exist_ok=True)
  tok.save(a.output)


if __name__ == "__main__":
  main()
