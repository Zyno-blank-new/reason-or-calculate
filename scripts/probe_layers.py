"""E6 logit lens and E7 single-layer ablation, on the full model's own correct solutions.

Probe set: N problems the full model solved correctly in the main test run (results/runs/test/d0/
cot_gsm8k.jsonl), fed in unchanged (teacher forcing). Three kinds of number are scored: operands
(what to compute), results (after '<arithmetic> ='), and the final answer. See rorc/probe.py.

E6  For the depth-pruned models (default 0-4 layers removed), the log-probability of each kind of
    number after every block (logit lens): where in depth does each become predictable, and how
    does pruning change that?
E7  Remove one layer at a time (all 28). For each: the drop in log-probability of operands, results
    and answers, and step-by-step accuracy on the 100 dev problems. Then: does Block Influence
    predict the damage (Spearman), and is removing several layers worse than the sum of removing
    each alone (additivity)?

    python scripts/probe_layers.py                      # both (~30-40 min on an A100)
    python scripts/probe_layers.py --skip-ablation      # E6 only
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from rorc import prompts  # noqa: E402
from rorc.data import load_problems, load_split  # noqa: E402
from rorc.generate import generate  # noqa: E402
from rorc.io import environment, read_jsonl, write_json  # noqa: E402
from rorc.layers import spearman  # noqa: E402
from rorc.metrics import bootstrap_ci, paired_diff_ci  # noqa: E402
from rorc.model import MODEL_ID, chat_prompt, load_model, load_tokenizer  # noqa: E402
from rorc.parse import answer_correct, extract_answer  # noqa: E402
from rorc.probe import CATEGORIES, build_item, layers_removed, score_items, summarize_scores  # noqa: E402


def probe_items(tok, problems, source: Path, n: int, seed: int) -> list[dict]:
    items = []
    for r in read_jsonl(source):
        if not r.get("correct"):
            continue
        it = build_item(tok, chat_prompt(tok, prompts.cot(problems[r["id"]]["question"])), r["response"], r["id"])
        if it:
            items.append(it)
    random.Random(seed).shuffle(items)
    return sorted(items[:n], key=lambda it: int(it["id"].split("-")[1]))


def cot_accuracy(model, tok, problems, ids, batch_size) -> dict:
    texts = [chat_prompt(tok, prompts.cot(problems[i]["question"])) for i in ids]
    gens = generate(model, tok, texts, prompts.CONDITIONS["cot"][0], batch_size)
    correct = []
    for i, g in zip(ids, gens):
        pred, _ = extract_answer(g["text"])
        correct.append(float(answer_correct(pred, problems[i]["answer"])))
    m, lo, hi = bootstrap_ci(correct)
    return {"acc": m, "ci95": [lo, hi], "n": len(correct), "per_problem": correct}


def last(summary: dict, cat: str, key: str = "logp") -> float:
    return summary[cat][key][-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300, help="number of probe solutions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default=str(ROOT / "results" / "runs" / "test" / "d0" / "cot_gsm8k.jsonl"))
    ap.add_argument("--order", default=str(ROOT / "results" / "layers" / "order.json"))
    ap.add_argument("--lens-depths", default="0,1,2,3,4")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--gen-limit", type=int, default=100, help="dev problems for accuracy per ablation (0: none)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=128)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", default=str(ROOT / "results" / "probe"))
    args = ap.parse_args()

    out = Path(args.out)
    order_info = json.loads(Path(args.order).read_text())
    bi = order_info["block_influence_mean"]
    problems = load_problems()
    tok = load_tokenizer(args.model)
    model = load_model(args.model)
    n_layers = len(model.model.layers)

    items = probe_items(tok, problems, Path(args.source), args.n, args.seed)
    counts = {c: sum(len(it["numbers"][c]) for it in items) for c in CATEGORIES}
    print(f"{len(items)} probe solutions; numbers per category: {counts}", flush=True)
    write_json(out / "probe_items.json", [{"id": it["id"], "numbers": it["numbers"]} for it in items])

    # ---- E6: logit lens for each depth ----------------------------------------------------------
    lens = {}
    for k in map(int, args.lens_depths.split(",")):
        removed = order_info["cuts"][str(k)]
        t0 = time.perf_counter()
        with layers_removed(model, removed):
            kept = [i for i in range(n_layers) if i not in removed]
            summary = summarize_scores(score_items(model, items, all_layers=True, batch_size=args.batch_size))
        lens[f"d{k}"] = {"removed": removed, "after_layer": [-1] + kept, **summary}
        print(f"[lens d{k}] removed {removed}: final logp " + ", ".join(
            f"{c} {last(summary, c):.3f} (top1 {last(summary, c, 'top1'):.2f})" for c in CATEGORIES)
            + f"  [{time.perf_counter() - t0:.0f}s]", flush=True)
    write_json(out / "logit_lens.json", {"model": args.model, "n_items": len(items), "numbers": counts,
                                         "configs": lens, "environment": environment()})
    if args.skip_ablation:
        return

    # ---- E7: remove one layer at a time ---------------------------------------------------------
    base = lens.get("d0") or summarize_scores(score_items(model, items, batch_size=args.batch_size))
    dev_ids = load_split(problems)["dev"][: args.gen_limit] if args.gen_limit else []
    base_acc = cot_accuracy(model, tok, problems, dev_ids, args.gen_batch_size) if dev_ids else None
    if base_acc:
        print(f"[ablate none] dev cot accuracy {base_acc['acc']:.3f}", flush=True)
    singles = []
    for layer in range(n_layers):
        t0 = time.perf_counter()
        with layers_removed(model, [layer]):
            s = summarize_scores(score_items(model, items, batch_size=args.batch_size))
            acc = cot_accuracy(model, tok, problems, dev_ids, args.gen_batch_size) if dev_ids else None
        rec = {"layer": layer, "block_influence": bi[layer]}
        for c in CATEGORIES:
            drop = paired_diff_ci(base[c]["per_item_logp_last"], s[c]["per_item_logp_last"])
            rec[c] = {"logp": last(s, c), "top1": last(s, c, "top1"),
                      "logp_drop": {"mean": drop[0], "ci95": [drop[1], drop[2]]},
                      "per_item_logp": s[c]["per_item_logp_last"]}
        if acc:
            d = paired_diff_ci(base_acc["per_problem"], acc["per_problem"])
            rec["cot_accuracy"] = {k: acc[k] for k in ("acc", "ci95", "n")}
            rec["accuracy_drop"] = {"mean": d[0], "ci95": [d[1], d[2]]}
        singles.append(rec)
        print(f"[ablate {layer:2d}] BI {bi[layer]:.4f} | logp drop " + ", ".join(
            f"{c} {rec[c]['logp_drop']['mean']:+.3f}" for c in CATEGORIES)
            + (f" | dev acc {acc['acc']:.2f}" if acc else "") + f"  [{time.perf_counter() - t0:.0f}s]", flush=True)

    # does Block Influence predict the damage? (low BI = "unimportant", so expect a positive correlation)
    def corr(key_fn, layers):
        xs = [bi[r["layer"]] for r in singles if r["layer"] in layers]
        ys = [key_fn(r) for r in singles if r["layer"] in layers]
        return spearman(np.array(xs), np.array(ys))  # None if either side is constant
    every, inner = list(range(n_layers)), list(range(1, n_layers - 1))
    spear = {}
    for name, fn in [(f"{c}_logp_drop", (lambda c: lambda r: r[c]["logp_drop"]["mean"])(c)) for c in CATEGORIES] + (
            [("accuracy_drop", lambda r: r["accuracy_drop"]["mean"])] if dev_ids else []):
        spear[name] = {"all_layers": corr(fn, every), "without_first_and_last": corr(fn, inner)}

    # additivity: is removing k layers together worse than the sum of removing each alone?
    additivity = {}
    for name, cfg in lens.items():
        if len(cfg["removed"]) < 2:
            continue
        additivity[name] = {}
        for c in CATEGORIES:
            joint = last(base, c) - cfg[c]["logp"][-1]
            summed = sum(next(r for r in singles if r["layer"] == L)[c]["logp_drop"]["mean"] for L in cfg["removed"])
            additivity[name][c] = {"joint_drop": joint, "sum_of_single_drops": summed,
                                   "ratio": joint / summed if summed else None}

    write_json(out / "ablation.json", {
        "model": args.model, "n_items": len(items), "baseline": {c: {"logp": last(base, c), "top1": last(base, c, "top1")}
                                                                  for c in CATEGORIES},
        "baseline_dev_accuracy": {k: base_acc[k] for k in ("acc", "ci95", "n")} if base_acc else None,
        "singles": singles, "spearman_bi_vs_damage": spear, "additivity": additivity, "environment": environment()})
    print("Spearman(BI, damage):", json.dumps(
        {k: {kk: None if vv is None else round(vv, 3) for kk, vv in v.items()} for k, v in spear.items()}))
    print("additivity (joint / sum of singles):", json.dumps(
        {k: {c: round(v[c]["ratio"], 2) if v[c]["ratio"] else None for c in CATEGORIES} for k, v in additivity.items()}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
