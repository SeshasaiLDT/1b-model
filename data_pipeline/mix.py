"""Shared definition of the training data mix and JSONL helpers (no heavy dependencies)."""
import json

# Share of training tokens per domain: 20B / 12B / 4.8B / 3.2B of 40B.
DEFAULT_MIX = {"fineweb_edu": 0.50, "dclm": 0.30, "code": 0.12, "math": 0.08}
DOMAINS = tuple(DEFAULT_MIX)

# chars_per_token values are rough priors used only when no tokenizer is given to the fetcher.
SOURCES = {
    "fineweb_edu": {"dataset": "HuggingFaceFW/fineweb-edu", "subset": "sample-100BT", "field": "text", "chars_per_token": 4.5},
    "dclm": {"dataset": "mlfoundations/dclm-baseline-1.0", "field": "text", "chars_per_token": 4.4},
    "code": {
        "dataset": "bigcode/starcoderdata",
        "field": "content",
        "chars_per_token": 3.2,
        # starcoderdata data_dir name -> share of the code budget
        "data_dirs": {
            "python": 0.30, "javascript": 0.15, "typescript": 0.12, "c++": 0.12, "java": 0.10,
            "rust": 0.07, "go": 0.07, "shell": 0.04, "sql": 0.03,
        },
    },
    "math": {"dataset": "HuggingFaceTB/finemath", "subset": "finemath-4plus", "field": "text", "chars_per_token": 3.5},
}
MATH_FALLBACK = {"dataset": "open-web-math/open-web-math", "field": "text", "chars_per_token": 3.5}


def parse_mix(spec):
    """Parse 'fineweb_edu=.5,dclm=.3,...' into a validated dict."""
    mix = {k: float(v) for k, v in (item.split("=") for item in spec.split(","))}
    validate_mix(mix)
    return mix


def validate_mix(mix):
    if set(mix) != set(DOMAINS) or abs(sum(mix.values()) - 1) > 1e-9 or min(mix.values()) <= 0:
        raise ValueError(f"mix must cover exactly {DOMAINS} and sum to 1")


def parse_input(spec):
    """'domain=path' -> (domain, path); plain 'path' -> (None, path)."""
    head, sep, tail = spec.partition("=")
    if sep and head in DOMAINS:
        return head, tail
    return None, spec


def rows(specs):
    """Yield (domain, text) from JSONL files. Domain comes from 'domain=path' or each row's 'domain' field."""
    for spec in specs:
        forced, path = parse_input(spec)
        with open(path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                text = obj.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                domain = forced or obj.get("domain")
                if domain not in DOMAINS:
                    raise ValueError(f"{path}: unknown or missing domain {domain!r}")
                yield domain, text
