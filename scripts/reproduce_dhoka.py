"""Baseline reproduction of Dhoka et al. (2026) on Qwen2.5-1.5B-Instruct, GSM8K.

Uses their 200 test problems, their prompt, their greedy decoding settings and their exact removed
layers, then compares with their saved per-problem results.

    python scripts/reproduce_dhoka.py --limit 5 --configs full,cut4   # smoke test
    python scripts/reproduce_dhoka.py                                 # full reproduction
    python scripts/reproduce_dhoka.py --max-new-tokens 512 --tag _cap512   # truncation check

Outputs go to results/repro/: one .jsonl per configuration and summary{tag}.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from rorc.generate import generate  # noqa: E402
from rorc.io import environment, read_jsonl, write_json, write_jsonl  # noqa: E402
from rorc.metrics import bootstrap_ci, paired_diff_ci  # noqa: E402
from rorc.model import MODEL_ID, chat_prompt, check_pruned, load_model, load_tokenizer, prune_layers  # noqa: E402
from rorc.parse import extract_number_dhoka, gold_number, is_correct  # noqa: E402

DHOKA_DIR = ROOT / "data" / "external" / "dhoka"
# our configuration name -> (their prune_specs.json key, their saved results file)
CONFIGS = {
    "full": (None, "eval_base_test.json"),
    "cut4": ("light", "eval_light_test.json"),
    "cut7": ("main", "eval_main_test.json"),
}


def removed_layers(name: str) -> list[int]:
    key = CONFIGS[name][0]
    if key is None:
        return []
    specs = json.loads((DHOKA_DIR / "prune_specs.json").read_text())
    return specs[key]["removed"]


def their_scores(name: str) -> dict[str, float]:
    path = DHOKA_DIR / CONFIGS[name][1]
    if not path.exists():
        return {}
    recs = json.loads(path.read_text())["records"]
    return {r["id"]: r["score"] for r in recs if r["cap"] == "math"}


def run_config(name, items, tok, args) -> tuple[list[dict], dict]:
    removed = removed_layers(name)
    model = load_model(args.model)
    n_layers = len(model.model.layers)
    prune_layers(model, removed)
    check_pruned(model, n_layers - len(removed))
    print(f"[{name}] removed layers {removed} -> {len(model.model.layers)} layers", flush=True)

    prompts = [chat_prompt(tok, it["messages"]) for it in items]
    t0 = time.perf_counter()
    gens = generate(model, tok, prompts, args.max_new_tokens, args.batch_size)
    seconds = time.perf_counter() - t0

    rows = []
    for it, g in zip(items, gens):
        pred, how = extract_number_dhoka(g["text"])
        gold = gold_number(it["meta"]["answer"])
        rows.append({"id": it["id"], "config": name, "removed": removed, "response": g["text"],
                     "pred": pred, "parsed_by": how, "gold": gold, "correct": is_correct(pred, gold),
                     "n_new_tokens": g["n_new_tokens"], "hit_cap": g["hit_cap"]})

    acc, lo, hi = bootstrap_ci([r["correct"] for r in rows])
    n_tokens = sum(r["n_new_tokens"] for r in rows)
    summary = {
        "config": name, "removed": removed, "n_layers": n_layers - len(removed), "n": len(rows),
        "accuracy": acc, "ci95": [lo, hi],
        "hit_cap_rate": sum(r["hit_cap"] for r in rows) / len(rows),
        "hash_answer_rate": sum(r["parsed_by"] == "hash" for r in rows) / len(rows),
        "mean_new_tokens": n_tokens / len(rows),
        "seconds": seconds, "tokens_per_second": n_tokens / seconds if seconds else None,
    }

    theirs = their_scores(name)
    if theirs:
        ids = [r["id"] for r in rows if r["id"] in theirs]
        ours_s = [float(r["correct"]) for r in rows if r["id"] in theirs]
        their_s = [theirs[i] for i in ids]
        d, dlo, dhi = paired_diff_ci(ours_s, their_s)
        summary["dhoka"] = {
            "n_matched": len(ids), "their_accuracy": sum(their_s) / len(ids),
            "our_accuracy_same_items": sum(ours_s) / len(ids),
            "difference": d, "difference_ci95": [dlo, dhi],
            "per_problem_agreement": sum(a == b for a, b in zip(ours_s, their_s)) / len(ids),
        }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="full,cut4,cut7", help=f"comma list from {list(CONFIGS)}")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems (smoke test)")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="Dhoka et al. use 256")
    ap.add_argument("--batch-size", type=int, default=48, help="Dhoka et al. use 48")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", default=str(ROOT / "results" / "repro"))
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _cap512")
    args = ap.parse_args()

    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in names if c not in CONFIGS]
    if unknown:
        ap.error(f"unknown configs {unknown}; choose from {list(CONFIGS)}")
    data = DHOKA_DIR / "math_test.jsonl"
    if not data.exists():
        sys.exit(f"{data} is missing: run `python scripts/fetch.py` first")

    items = read_jsonl(data)[: args.limit]
    tok = load_tokenizer(args.model)
    out = Path(args.out)
    summaries = []
    for name in names:
        rows, summary = run_config(name, items, tok, args)
        write_jsonl(out / f"{name}{args.tag}.jsonl", rows)
        summaries.append(summary)
        line = (f"[{name}] accuracy {summary['accuracy']:.3f} "
                f"(95% CI {summary['ci95'][0]:.3f}-{summary['ci95'][1]:.3f}), "
                f"hit cap {summary['hit_cap_rate']:.0%}, '####' answers {summary['hash_answer_rate']:.0%}, "
                f"{summary['tokens_per_second']:.0f} tok/s")
        if "dhoka" in summary:
            dk = summary["dhoka"]
            line += (f" | Dhoka et al. {dk['their_accuracy']:.3f} on the same {dk['n_matched']} problems, "
                     f"agreement {dk['per_problem_agreement']:.0%}")
        print(line, flush=True)

    write_json(out / f"summary{args.tag}.json", {
        "settings": {"model": args.model, "max_new_tokens": args.max_new_tokens,
                     "batch_size": args.batch_size, "limit": args.limit, "decoding": "greedy"},
        "environment": environment(), "results": summaries})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
