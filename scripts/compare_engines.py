"""Compare the single-pass calculator (cot_calc_fast) with the round-based one (cot_calc), problem by problem.

Both run the same calculator on the same prompts. They differ in how generation is organised and in
which '=' tokens make the calculator fire (rorc.generate.CalculatorWriter), so the single-pass engine
is treated as a variant of its own: E8 uses it for every method and baseline, and this script shows how
far its results are from the round-based calculator's.

For every configuration named with --configs, both results must exist, hold the same complete set of
problem ids with no duplicates, and have the same saved settings apart from the engine (model and
revision, removed layers, prompt, token cap, calculator format, split and ids). The script prints both
accuracies; the paired difference with a 95% bootstrap CI; the problems only one engine got right,
with the exact McNemar test; agreement; identical text; and calculator calls. It fails unless the CI of
every difference lies within +-max-diff: equal accuracy alone does not show the engines agree.

    python scripts/compare_engines.py --split dev --configs d0,d1              # a development check
    python scripts/compare_engines.py --split test --configs d0,d1,r21,r22     # the check that gated E8

The E8 gate ran on the test split before this check existed in this form; it chose nothing (it only
decided whether E8 ran), and its numbers are reported as they are.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rorc.io import read_jsonl, write_json  # noqa: E402
from rorc.metrics import mcnemar_p, paired_diff_ci  # noqa: E402

ENGINE_KEYS = {"condition", "engine"}  # the only settings that may differ between the two results


def load(run_dir: Path, cond: str, dataset: str) -> tuple[list[dict], dict]:
    path, spath = run_dir / f"{cond}_{dataset}.jsonl", run_dir / f"{cond}_{dataset}.summary.json"
    if not (path.exists() and spath.exists()):
        raise ValueError(f"{path.name} or its summary is missing")
    meta = json.loads(spath.read_text()).get("meta")
    if not meta:
        raise ValueError(f"{spath.name} has no saved settings")
    return read_jsonl(path), meta


def check_pair(ref: list[dict], ref_meta: dict, fast: list[dict], fast_meta: dict) -> list[str]:
    """Why the two results cannot be compared (empty if they can)."""
    problems = []
    for name, rows, meta in (("round-based", ref, ref_meta), ("single-pass", fast, fast_meta)):
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            problems.append(f"{name}: {len(ids) - len(set(ids))} duplicate ids")
        if len(ids) != meta.get("n_items"):
            problems.append(f"{name}: {len(ids)} rows, {meta.get('n_items')} expected (incomplete)")
        missing = [r["id"] for r in rows if "response" not in r]
        if missing:
            problems.append(f"{name}: {len(missing)} rows without a response")
    if {r["id"] for r in ref} != {r["id"] for r in fast}:
        problems.append("the two results hold different problems")
    if fast_meta.get("engine") != "single-pass" or ref_meta.get("engine") is not None:
        problems.append(f"engines are {ref_meta.get('engine')} and {fast_meta.get('engine')}, "
                        "expected round-based and single-pass")
    diff = {k: (ref_meta.get(k), fast_meta.get(k)) for k in set(ref_meta) | set(fast_meta)
            if k not in ENGINE_KEYS and ref_meta.get(k) != fast_meta.get(k)}
    if diff:
        problems.append("settings differ: " + json.dumps(diff, default=str))
    return problems


def compare(ref: list[dict], fast: list[dict], seed: int = 0) -> dict:
    by_id = {r["id"]: r for r in fast}
    pairs = [(r, by_id[r["id"]]) for r in ref]
    a = [float(x["correct"]) for x, _ in pairs]
    b = [float(y["correct"]) for _, y in pairs]
    diff, lo, hi = paired_diff_ci(b, a, seed=seed)
    n = len(pairs)
    return {"n": n,
            "acc_round_based": sum(a) / n,
            "acc_single_pass": sum(b) / n,
            "diff_single_minus_round": diff, "diff_ci95": [lo, hi],
            "right_only_round_based": sum(1 for x, y in zip(a, b) if x and not y),
            "right_only_single_pass": sum(1 for x, y in zip(a, b) if y and not x),
            "mcnemar_p": mcnemar_p(b, a),
            "agreement": sum(x == y for x, y in zip(a, b)) / n,
            "identical_responses": sum(x["response"] == y["response"] for x, y in pairs) / n,
            "calls_round_based": sum(len(x["calls"]) for x, _ in pairs) / n,
            "calls_single_pass": sum(len(y["calls"]) for _, y in pairs) / n}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--configs", required=True, help="comma-separated configurations, e.g. d0,d1,r21,r22")
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--max-diff", type=float, default=0.03,
                    help="the 95%% CI of every paired difference must lie within +-max-diff")
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    args = ap.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    out, errors, outside = {}, [], []
    for cfg in configs:
        run_dir = Path(args.runs, args.split, cfg)
        try:
            ref, ref_meta = load(run_dir, "cot_calc", args.dataset)
            fast, fast_meta = load(run_dir, "cot_calc_fast", args.dataset)
        except ValueError as exc:
            errors.append(f"{cfg}: {exc}")
            continue
        problems = check_pair(ref, ref_meta, fast, fast_meta)
        if problems:
            errors += [f"{cfg}: {p}" for p in problems]
            continue
        c = compare(ref, fast)
        out[cfg] = c
        lo, hi = c["diff_ci95"]
        print(f"{cfg:6s} round-based {c['acc_round_based']:.3f}  single-pass {c['acc_single_pass']:.3f}  "
              f"diff {c['diff_single_minus_round']:+.3f} [{lo:+.3f}, {hi:+.3f}]  right only in one: "
              f"{c['right_only_round_based']} / {c['right_only_single_pass']} (McNemar p {c['mcnemar_p']:.2g})  "
              f"agree {c['agreement']:.3f}  identical text {c['identical_responses']:.3f}  "
              f"calls {c['calls_round_based']:.2f} / {c['calls_single_pass']:.2f}  n={c['n']}")
        if lo < -args.max_diff or hi > args.max_diff:
            outside.append(cfg)
    if errors:
        raise SystemExit("cannot compare:\n  " + "\n  ".join(errors))
    write_json(Path(args.runs, args.split, f"engine_check_{args.dataset}.json"),
               {"configs": configs, "max_diff": args.max_diff, "results": out})
    if outside:
        raise SystemExit(f"the 95% CI of the accuracy difference leaves +-{args.max_diff} for {outside}")
    print(f"engines agree: every 95% CI of the difference lies within +-{args.max_diff}")


if __name__ == "__main__":
    main()
