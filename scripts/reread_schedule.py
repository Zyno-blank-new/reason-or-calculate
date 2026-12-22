"""Read gold_sched results made with an earlier scheduler again with this version's reading rule (no GPU).

For every problem, rorc.schedule.reread says whether its replies are read the same way ('same'), whether
the new rule only rejects a reply or changes the last value, so rescoring gives what a new run would
('rescored'), or whether an earlier value changes, so later operations would have shown the model other
numbers and only a new run gives the result ('regenerate'). The script prints, per configuration, these
counts and the final-answer accuracy under both rules, and writes results/analysis/schedule_reread.json.

    python scripts/reread_schedule.py --runs results/archive/gold_sched_v2/test
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rorc.io import read_jsonl, write_json  # noqa: E402
from rorc.parse import answer_correct  # noqa: E402
from rorc.schedule import SCHEDULER_VERSION, reread  # noqa: E402


def reread_rows(rows: list[dict]) -> dict:
    counts = {"same": 0, "rescored": 0, "regenerate": 0}
    old_right = new_right = 0
    reasons: dict[str, int] = {}
    changed = []
    done = [r for r in rows if not r.get("skipped")]
    for r in done:
        status, steps, fail = reread(r["steps"], r["n_operations"])
        counts[status] += 1
        old_right += bool(r["final_correct"])
        if status == "regenerate":  # unknown under the new rule: counted as before
            new_right += bool(r["final_correct"])
            changed.append({"id": r["id"], "status": status})
            continue
        complete = fail is None and len(steps) == r["n_operations"] and all(st.get("written") for st in steps)
        final = float(Fraction(steps[-1]["written"])) if complete else None
        right = answer_correct(final, r["gold"])
        new_right += right
        if status == "rescored":
            why = (fail or "last value").split(": ", 1)[-1]
            reasons[why] = reasons.get(why, 0) + 1
            changed.append({"id": r["id"], "status": status, "why": why, "was_right": bool(r["final_correct"]),
                            "now_right": bool(right)})
    n = len(done)
    return {"n": n, **counts, "final_answer_before": old_right / n, "final_answer_after": new_right / n,
            "rescored_by_reason": dict(sorted(reasons.items())), "changed": changed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "results" / "archive" / "gold_sched_v2" / "test"))
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis" / "schedule_reread.json"))
    args = ap.parse_args()

    runs = Path(args.runs).resolve()
    shown = str(runs.relative_to(ROOT)) if runs.is_relative_to(ROOT) else str(runs)  # no home paths in results
    out = {"reader": SCHEDULER_VERSION, "runs": shown, "configs": {}}
    for run_dir in sorted(p for p in Path(args.runs).iterdir() if p.is_dir()):
        path = run_dir / f"gold_sched_{args.dataset}.jsonl"
        spath = run_dir / f"gold_sched_{args.dataset}.summary.json"
        if not path.exists():
            continue
        made_with = json.loads(spath.read_text()).get("meta", {}).get("scheduler") if spath.exists() else None
        r = reread_rows(read_jsonl(path))
        out["configs"][run_dir.name] = {"made_with": made_with, **r}
        print(f"{run_dir.name:5s} made with {made_with}: same {r['same']:5d}  rescored {r['rescored']:4d}  "
              f"regenerate {r['regenerate']:3d}  final answer {100 * r['final_answer_before']:.1f}% -> "
              f"{100 * r['final_answer_after']:.1f}%  {r['rescored_by_reason']}")
    if not out["configs"]:
        raise SystemExit(f"no gold_sched results under {args.runs}")
    write_json(Path(args.out), out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
