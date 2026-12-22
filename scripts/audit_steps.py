"""Arithmetic error audit of saved step-by-step answers (no GPU).

Finds every '<arithmetic> = <number>' step the model wrote itself and checks the number with the
calculator. Per configuration (d<k>: k layers removed; r<i>: layer i removed), condition and dataset it reports the step error rate, how many answers contain
at least one wrong step, and accuracy with and without a wrong step.

    python scripts/audit_steps.py --split dev
    python scripts/audit_steps.py --split dev --examples 25   # also show '=' the parser did not check
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rorc.io import read_jsonl, write_json  # noqa: E402
from rorc.metrics import bootstrap_ci  # noqa: E402
from rorc.stepcalc import audit_steps, trailing_arithmetic  # noqa: E402

AUDITED = ("cot", "cot_loop", "gold_compute", "own_compute")


def ci(xs: list[float]) -> dict | None:
    if not xs:
        return None
    m, lo, hi = bootstrap_ci(xs)
    return {"rate": round(m, 6), "ci95": [round(lo, 6), round(hi, 6)], "n": len(xs)}


def audit_file(path: Path) -> dict:
    rows = [r for r in read_jsonl(path) if "response" in r]
    correct_key = "model_correct" if rows and "model_correct" in rows[0] else "correct"
    per_problem, step_ok = [], []
    for r in rows:
        steps = audit_steps(r["response"])
        step_ok += [s["correct"] for s in steps]
        per_problem.append({"id": r["id"], "n_steps": len(steps), "n_wrong": sum(not s["correct"] for s in steps),
                            "final_correct": bool(r.get(correct_key))})
    with_err = [p for p in per_problem if p["n_wrong"]]
    clean = [p for p in per_problem if p["n_steps"] and not p["n_wrong"]]
    return {
        "n_answers": len(rows),
        "n_steps": len(step_ok),
        "steps_per_answer": round(len(step_ok) / max(len(rows), 1), 3),
        "step_error_rate": ci([float(not ok) for ok in step_ok]),
        "answers_with_a_wrong_step": ci([float(p["n_wrong"] > 0) for p in per_problem]),
        "accuracy_if_a_step_is_wrong": ci([float(p["final_correct"]) for p in with_err]),
        "accuracy_if_all_steps_right": ci([float(p["final_correct"]) for p in clean]),
        "answers_without_checkable_steps": sum(p["n_steps"] == 0 for p in per_problem),
    }


def unchecked_equals(path: Path, limit: int) -> tuple[int, int, list[str]]:
    """'=' signs with digits just before them that the parser could not read as arithmetic."""
    total = checked = 0
    examples = []
    for r in read_jsonl(path):
        text = r.get("response", "")
        for m in re.finditer(r"(?<![=<>!])=(?!=)", text):
            total += 1
            if trailing_arithmetic(text[: m.start()]):
                checked += 1
            elif re.search(r"\d", text[max(0, m.start() - 40): m.start()]) and len(examples) < limit:
                examples.append(text[max(0, m.start() - 70): m.end() + 12].replace("\n", " | "))
    return total, checked, examples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test", "confirm"], default="dev")
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--examples", type=int, default=0,
                    help="print this many '=' contexts (full model, cot, gsm8k) the parser did not check")
    args = ap.parse_args()

    base = Path(args.runs) / args.split
    results = []
    configs = [d for d in base.iterdir() if d.is_dir() and re.fullmatch(r"[dr]\d+(?:_\d+)*", d.name)]
    for d in sorted(configs, key=lambda p: (p.name[0] != "d", [int(x) for x in p.name[1:].split("_")])):
        for cond in AUDITED:
            for path in sorted(d.glob(f"{cond}_*.jsonl")):
                dataset = path.stem[len(cond) + 1:]
                if "_" in dataset:  # e.g. gold_compute_direct when auditing gold_compute
                    continue
                results.append({"config": d.name, "condition": cond, "dataset": dataset,
                                **audit_file(path)})
    write_json(base / "step_audit.json", results)

    def f(x):
        return "-" if x is None else f"{x['rate']:.3f} (n={x['n']})"
    print(f"{'config':6} {'condition':13} {'data':8} {'steps/ans':>9} {'step error':>18} "
          f"{'answers w/ error':>18} {'acc | error':>18} {'acc | clean':>18}")
    for r in results:
        print(f"{r['config']:<6} {r['condition']:13} {r['dataset']:8} {r['steps_per_answer']:9.2f} "
              f"{f(r['step_error_rate']):>18} {f(r['answers_with_a_wrong_step']):>18} "
              f"{f(r['accuracy_if_a_step_is_wrong']):>18} {f(r['accuracy_if_all_steps_right']):>18}")
    print(f"wrote {base / 'step_audit.json'}")
    if args.examples:
        path = base / "d0" / "cot_gsm8k.jsonl"
        total, checked, examples = unchecked_equals(path, args.examples)
        print(f"\n{path.relative_to(base)}: {checked}/{total} '=' signs follow arithmetic the parser reads; "
              f"unread ones with digits just before them:")
        for e in examples:
            print("   ", e)


if __name__ == "__main__":
    main()
