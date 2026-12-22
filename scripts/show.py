"""Print a compact table of everything run so far (layer ranking, perplexity, experiment summaries).

    python scripts/show.py            # dev split
    python scripts/show.py --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt(m):
    return "-" if not m else f"{m['acc']:.3f} [{m['ci95'][0]:.2f},{m['ci95'][1]:.2f}] n={m['n']}"


def config_key(name: str):
    """d<k> (Block Influence order) first, then r<layers> (chosen layers), then rand<seed>_d<k>."""
    if name.startswith("rand"):
        seed, k = name[len("rand"):].split("_d")
        return (2, [int(seed), int(k)])
    return (0 if name[0] == "d" else 1, [int(x) for x in name[1:].split("_")])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()

    order = ROOT / "results" / "layers" / "order.json"
    if order.exists():
        o = json.loads(order.read_text())
        print("removal order:", o["order"])
        print("cuts:", {k: v for k, v in o["cuts"].items() if int(k) <= 4})
        print("seed agreement:", json.dumps(o["seed_agreement"]))
        print("Dhoka cuts:", o["dhoka_cuts"], "overlap:", o["overlap_with_dhoka"])
    ppl = ROOT / "results" / "perplexity.json"
    if ppl.exists():
        print("perplexity:", ", ".join(f"{r['config']} {r['perplexity']:.2f}" for r in json.loads(ppl.read_text())["results"]))

    runs = sorted((ROOT / "results" / "runs" / args.split).glob("[dr]*/*.summary.json"),
                  key=lambda p: (config_key(p.parent.name), p.name))
    print(f"\n{'config':6} {'condition':20} {'data':8} {'main result':34} {'other':60}")
    for p in runs:
        s = json.loads(p.read_text())
        c = s["condition"]
        if c.startswith("expr"):
            main = fmt(s["formulation"])
            other = (f"valid {s['valid_rate']:.2f} has_op {s['has_operator_rate']:.2f} "
                     f"only_problem_numbers {s.get('only_problem_numbers_rate', float('nan')):.2f}")
        elif c == "own_compute":
            main = "calc " + fmt(s["calculator_branch"])
            other = (f"model {fmt(s['model_branch'])} | on right exprs {fmt(s['model_branch_on_correct_expressions'])}"
                     f" | model=calc {fmt(s['model_matches_calculator'])}")
        else:
            main, other = fmt(s["accuracy"]), ""
        extra = " ".join(f"{k.split('_')[0]} {s[k]:.2f}" for k in ("boxed_rate", "hit_cap_rate") if k in s)
        if "mean_calculator_calls" in s:
            other = f"calls/problem {s['mean_calculator_calls']:.1f} pauses/problem {s.get('mean_rounds', float('nan')):.1f}"
        tps = f"{s['tokens_per_second']:.0f} tok/s" if s.get("tokens_per_second") else ""
        print(f"{p.parent.name:<6} {c:20} {s['dataset']:8} {main:34} {other} {extra} {tps}")


if __name__ == "__main__":
    main()
