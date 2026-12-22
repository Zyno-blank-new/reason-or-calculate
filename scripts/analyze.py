"""Tables, paired significance tests and report figures from the saved results (no GPU).

    python scripts/analyze.py            # writes results/analysis/ and results/figures/

Paired comparisons use the same problems in both conditions: the mean difference with a paired
bootstrap 95% interval (10,000 resamples of problems) and an exact McNemar test on the discordant pairs.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rorc.analysis import (count_operations, holm, matches_dropped_term, repeating_intermediate,  # noqa: E402
                           whole_expression_call)
from rorc.io import read_jsonl, write_json  # noqa: E402
from rorc.layers import spearman  # noqa: E402
from rorc.metrics import bootstrap_ci, mcnemar_p, paired_diff_ci  # noqa: E402
from rorc.schedule import SCHEDULER_VERSION  # noqa: E402

RUNS = ROOT / "results" / "runs" / "test"
CONFIRM = ROOT / "results" / "runs" / "confirm"
SEARCH = ROOT / "results" / "search"
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "results" / "figures"

MAIN_CONFIGS = ("d0", "d1", "d2", "d3", "d4", "r21", "r22")  # first round: Block Influence depths, layers 21 and 22
OPERATION_BINS = (("1-2", 1, 2), ("3", 3, 3), ("4", 4, 4), ("5+", 5, 10 ** 9))
E9_CONFIGS = ("d0", "d1", "d2", "d3", "r21", "r22")
CONFIRM_ROUND1 = ("d0", "d1", "r21", "r22")
SHORTGPT_DEPTHS = (0, 1, 2, 3, 4, 6, 8, 10)
RANDOM_SEEDS, RANDOM_DEPTHS = (0, 1), (2, 4, 6, 8)
FAST = "cot_calc_fast"

# Reference palette (light mode): categorical slots in fixed order, recessive text/grid.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#a6a6a6"
SEQ = ["#0b3a80", "#1f5fbf", "#4a8ee6", "#86b5f0", "#b8d3f7"]  # one hue, dark (0 removed) -> light (4)
DATA_NAMES = {"gsm8k": "GSM8K", "gsmhard": "GSM-Hard"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "savefig.dpi": 200,
    "font.family": "DejaVu Sans", "pdf.fonttype": 42,
})


def configs() -> list[str]:
    """First-round configurations, used by the main tables; E8's layer sets have their own section."""
    return [c for c in MAIN_CONFIGS if (RUNS / c).is_dir()]


def label(cfg: str) -> str:
    return f"{cfg[1:]} removed" if cfg[0] == "d" else "layer " + cfg[1:].replace("_", "+")


def summary(cfg: str, cond: str, ds: str) -> dict | None:
    p = RUNS / cfg / f"{cond}_{ds}.summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def correct_by_id(cfg: str, cond: str, ds: str, key: str = "correct", runs: Path | None = None) -> dict[str, float] | None:
    p = (runs or RUNS) / cfg / f"{cond}_{ds}.jsonl"
    return {r["id"]: float(bool(r[key])) for r in read_jsonl(p)} if p.exists() else None


def paired(cfg: str, ds: str, a: str, b: str, exclude: set[str] = frozenset(), runs: Path | None = None) -> dict | None:
    xa, xb = correct_by_id(cfg, a, ds, runs=runs), correct_by_id(cfg, b, ds, runs=runs)
    if xa is None or xb is None:
        return None
    ids = sorted((set(xa) & set(xb)) - set(exclude))
    va, vb = [xa[i] for i in ids], [xb[i] for i in ids]
    m, lo, hi = paired_diff_ci(va, vb)
    return {"a": a, "b": b, "n": len(ids), "acc_a": float(np.mean(va)), "acc_b": float(np.mean(vb)),
            "diff": m, "ci95": [lo, hi], "mcnemar_p": mcnemar_p(va, vb)}


def acc(cfg: str, cond: str, ds: str, field: str = "accuracy") -> dict | None:
    s = summary(cfg, cond, ds)
    return s[field] if s and s.get(field) else None


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def rows_by_id(cfg: str | None, cond: str, ds: str = "gsm8k", runs: Path | None = None) -> dict[str, dict] | None:
    if cfg is None:
        return None
    p = (runs or RUNS) / cfg / f"{cond}_{ds}.jsonl"
    return {r["id"]: r for r in read_jsonl(p)} if p.exists() else None


def rate(rows: dict, ids: list[str], key: str) -> dict:
    m, lo, hi = bootstrap_ci([float(bool(rows[i].get(key))) for i in ids])
    return {"acc": m, "ci95": [lo, hi], "n": len(ids)}


def share(rows: dict, ids, key: str) -> float | None:
    ids = list(ids)
    return sum(bool(rows[i].get(key)) for i in ids) / len(ids) if ids else None


def compare(ra: dict, ka: str, rb: dict, kb: str, ids: list[str]) -> dict:
    """Paired comparison on the same problems: a - b with a bootstrap interval, and the exact McNemar test."""
    va = [float(bool(ra[i].get(ka))) for i in ids]
    vb = [float(bool(rb[i].get(kb))) for i in ids]
    m, lo, hi = paired_diff_ci(va, vb)
    return {"n": len(ids), "acc_a": float(np.mean(va)), "acc_b": float(np.mean(vb)), "diff": m, "ci95": [lo, hi],
            "mcnemar_p": mcnemar_p(va, vb)}


def ci_text(a: dict) -> str:
    return f"{pct(a['acc'])} [{pct(a['ci95'][0])}, {pct(a['ci95'][1])}]"


def diff_text(t: dict) -> str:
    return f"{100 * t['diff']:+.1f} [{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}]"


def acc_at(runs: Path, cfg: str | None, cond: str) -> dict | None:
    """Accuracy of one E8 result; results with the calculator must all come from the single-pass engine."""
    if cfg is None:
        return None
    p = runs / cfg / f"{cond}_gsm8k.summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    if cond == FAST and (s.get("meta") or {}).get("engine") != "single-pass":
        raise SystemExit(f"{p}: E8 compares methods with one calculator engine (single-pass), this result has "
                         f"{(s.get('meta') or {}).get('engine')!r}")
    return s["accuracy"]


# ---- E9: who keeps track of the steps, and who does the arithmetic ------------------------------------
def section_e9(md: list[str], report: dict) -> list[dict]:
    """The gold expression is given. The model does everything (gold_compute), a calculator writes every value
    (gold_compute_calc), or our scheduler hands the model one operation at a time (gold_sched). All three are
    scored by the final answer with the same rule on the same problems."""
    out, missing = [], []
    for cfg in E9_CONFIGS:
        gc, gcc, gs = (rows_by_id(cfg, c) for c in ("gold_compute", "gold_compute_calc", "gold_sched"))
        if not (gc and gcc and gs):
            missing.append(cfg)
            continue
        version = (summary(cfg, "gold_sched", "gsm8k") or {}).get("meta", {}).get("scheduler")
        if version != SCHEDULER_VERSION:
            raise SystemExit(f"{cfg}: gold_sched results come from scheduler {version!r}, not {SCHEDULER_VERSION!r}; "
                             "rerun them with --overwrite")
        ids = sorted(i for i in set(gc) & set(gcc) & set(gs) if not gs[i].get("skipped"))
        steps = [st for i in ids for st in gs[i]["steps"]]

        def three(keep):
            keep = list(keep)
            return {"n": len(keep), "model": share(gc, keep, "correct"),
                    "calculator": share(gcc, keep, "correct"), "scheduler": share(gs, keep, "final_correct")}

        by_ops = {}
        for name, lo, hi in OPERATION_BINS:
            keep = [i for i in ids if lo <= gs[i]["n_operations"] <= hi]
            if keep:
                by_ops[name] = three(keep)
        reasons: dict[str, int] = {}
        for i in ids:
            if gs[i]["fail"]:
                why = gs[i]["fail"].split(": ", 1)[-1]
                reasons[why] = reasons.get(why, 0) + 1
        calls = {i: gcc[i].get("calls") or [] for i in ids}
        whole = {i for i in ids if any(whole_expression_call(c["expression"], gcc[i]["expression"]) for c in calls[i])}
        multi = {i for i in ids if any(count_operations(c["expression"]) >= 2 for c in calls[i])}
        out.append({
            "config": cfg, "n": len(ids), "skipped": sum(bool(r.get("skipped")) for r in gs.values()),
            "scheduler_failed": sum(bool(gs[i]["fail"]) for i in ids), "scheduler_failed_by_reason": reasons,
            "steps_at_cap": sum(bool(st.get("hit_cap")) for st in steps) / len(steps),
            "problems_with_value_at_cap": sum(bool(gs[i].get("hit_cap")) for i in ids),
            "step_tokens": (summary(cfg, "gold_sched", "gsm8k") or {}).get("meta", {}).get("step_tokens"),
            "by_operations": by_ops,
            "model": rate(gc, ids, "correct"), "calculator": rate(gcc, ids, "correct"),
            "scheduler": rate(gs, ids, "final_correct"), "scheduler_all_steps": rate(gs, ids, "correct"),
            "scheduler_step_accuracy": sum(bool(st["correct"]) for st in steps) / len(steps),
            "calculator_vs_model": compare(gcc, "correct", gc, "correct", ids),
            "scheduler_vs_model": compare(gs, "final_correct", gc, "correct", ids),
            "no_repeating_decimals": three(i for i in ids if repeating_intermediate(gs[i]["expression"]) is False),
            "whole_expression_calls": len(whole) / len(ids), "multi_operation_calls": len(multi) / len(ids),
            "without_whole_expression_calls": three(i for i in ids if i not in whole),
            "without_multi_operation_calls": three(i for i in ids if i not in multi)})
    fam = [e[k] for e in out for k in ("calculator_vs_model", "scheduler_vs_model")]
    for t, h in zip(fam, holm([t["mcnemar_p"] for t in fam])):
        t["holm_p"] = h
    report["e9"] = out
    if missing:
        print(f"E9 not reported for {missing}: gold_sched (scheduler {SCHEDULER_VERSION}), gold_compute or "
              "gold_compute_calc results are missing", flush=True)
        md += ["", f"E9 not reported for {', '.join(missing)}: results from scheduler {SCHEDULER_VERSION} missing."]
    if not out:
        return out
    md += ["", "## E9: which kind of help restores accuracy (gold expression given, GSM8K test)", "",
           f"Final-answer accuracy %, same exact rule, same {out[0]['n']} problems in every column (95% bootstrap CI). "
           f"Δ: paired difference from the model doing everything, then McNemar p, Holm-adjusted over the {len(fam)} "
           f"E9 tests. Scheduler {SCHEDULER_VERSION}, {out[0]['step_tokens']} tokens per operation.", "",
           "| Layers removed | Model does everything | Calculator does the arithmetic | Δ, p | Our code keeps track of the steps "
           "| Δ, p | Scheduler: every step right | Scheduler: steps right |", "|---|---|---|---|---|---|---|---|"]
    for e in out:
        tc, ts = e["calculator_vs_model"], e["scheduler_vs_model"]
        md.append(f"| {label(e['config'])} | {ci_text(e['model'])} | {ci_text(e['calculator'])} | {diff_text(tc)}, "
                  f"{tc['holm_p']:.2g} | {ci_text(e['scheduler'])} | {diff_text(ts)}, {ts['holm_p']:.2g} | "
                  f"{pct(e['scheduler_all_steps']['acc'])} | {pct(e['scheduler_step_accuracy'])} |")
    f3 = lambda t: f"{pct(t['model'])} / {pct(t['calculator'])} / {pct(t['scheduler'])}"  # noqa: E731
    md += ["", f"Not scored: {out[0]['skipped']} problems whose expression the scheduler cannot split. The scheduler "
               f"got no value it accepts from the model on {', '.join(str(e['scheduler_failed']) for e in out)} problems "
               "(counted wrong); by reason: " + "; ".join(f"{label(e['config'])}: " + (", ".join(
                   f"{k} {v}" for k, v in e['scheduler_failed_by_reason'].items()) or "none") for e in out) + ".",
           "", f"Token budget ({out[0]['step_tokens']} tokens per operation): the model used all of them on " + ", ".join(
               f"{pct(e['steps_at_cap'])}%" for e in out) + " of steps. That is expected: it keeps writing after the "
               "value, and only the leading value is read. What matters is a value that ran into the end of the "
               "budget and so may be cut off; problems with one: " + ", ".join(
                   str(e['problems_with_value_at_cap']) for e in out) + ".",
           "", "Final-answer accuracy % by number of operations in the gold expression (model / calculator / our code):",
           "", "| Layers removed | " + " | ".join(f"{name} ops (n)" for name, _, _ in OPERATION_BINS) + " |",
           "|---|" + "---|" * len(OPERATION_BINS)]
    for e in out:
        cells = [f"{f3(e['by_operations'][name])} ({e['by_operations'][name]['n']})" if name in e["by_operations"]
                 else "-" for name, _, _ in OPERATION_BINS]
        md.append(f"| {label(e['config'])} | " + " | ".join(cells) + " |")
    md += ["",
           "Robustness (accuracy %, model / calculator / our code): problems without repeating-decimal intermediate "
           "values, and problems where the model never gave the calculator the whole expression (then the calculator, "
           "not the model, kept track of the steps) or never gave it two or more operations at once.", "",
           "| Layers removed | No repeating decimals (n) | Whole-expression calls | Without them | 2+ operation calls "
           "| Without them |", "|---|---|---|---|---|---|"]
    for e in out:
        nr = e["no_repeating_decimals"]
        md.append(f"| {label(e['config'])} | {f3(nr)} ({nr['n']}) | {pct(e['whole_expression_calls'])}% | "
                  f"{f3(e['without_whole_expression_calls'])} | {pct(e['multi_operation_calls'])}% | "
                  f"{f3(e['without_multi_operation_calls'])} |")
    return out


def section_budget(md: list[str], report: dict) -> None:
    """Does the scheduler's token budget per operation matter? The same dev problems with 12 and 32 tokens."""
    root = ROOT / "results" / "budget"
    runs = {t: root / f"steps{t}" / "dev" for t in (12, 32)}
    if not all(r.exists() for r in runs.values()):
        return
    out = []
    for cfg in E9_CONFIGS:
        a, b = (rows_by_id(cfg, "gold_sched", runs=runs[t]) for t in (12, 32))
        if not (a and b):
            continue
        ids = sorted(i for i in set(a) & set(b) if not a[i].get("skipped"))
        cap = {t: sum(bool(st.get("hit_cap")) for i in ids for st in r[i]["steps"]) for t, r in ((12, a), (32, b))}
        out.append({"config": cfg, "n": len(ids), "acc_12": share(a, ids, "final_correct"),
                    "acc_32": share(b, ids, "final_correct"), "test": compare(b, "final_correct", a, "final_correct", ids),
                    "values_at_cap_12": sum(bool(a[i].get("hit_cap")) for i in ids),
                    "values_at_cap_32": sum(bool(b[i].get("hit_cap")) for i in ids),
                    "steps_at_cap_12": cap[12], "steps_at_cap_32": cap[32]})
    report["scheduler_budget"] = out
    if not out:
        return
    md += ["", f"## Scheduler token budget (dev, {out[0]['n']} problems): 12 vs 32 tokens per operation", "",
           "| Layers removed | 12 tokens | 32 tokens | Δ (32 − 12), McNemar p | values at the cap (12 / 32) |",
           "|---|---|---|---|---|"]
    for e in out:
        t = e["test"]
        md.append(f"| {label(e['config'])} | {pct(e['acc_12'])} | {pct(e['acc_32'])} | {diff_text(t)}, "
                  f"{t['mcnemar_p']:.2g} | {e['values_at_cap_12']} / {e['values_at_cap_32']} |")


def section_dropped_terms(md: list[str], report: dict) -> None:
    """How many wrong gold_compute answers equal the gold expression with one operand subtree left out."""
    out, rng = [], random.Random(0)
    for cfg in E9_CONFIGS:
        rows = rows_by_id(cfg, "gold_compute")
        wrong = [r for r in (rows or {}).values() if not r["correct"] and r.get("pred") is not None]
        if not wrong:
            continue
        hits = sum(matches_dropped_term(r["pred"], r["expression"]) for r in wrong)
        exprs, chance = [r["expression"] for r in wrong], []
        for _ in range(5):  # chance: the same answers paired with other problems' expressions
            shuffled = exprs[:]
            rng.shuffle(shuffled)
            chance.append(sum(matches_dropped_term(r["pred"], e) for r, e in zip(wrong, shuffled)) / len(wrong))
        out.append({"config": cfg, "wrong": len(wrong), "dropped_term": hits, "rate": hits / len(wrong),
                    "chance": float(np.mean(chance))})
    report["dropped_terms"] = out
    if out:
        md += ["", "## Wrong answers that leave out part of the expression (gold expression given, GSM8K test)", "",
               "A wrong answer counts when it equals the gold expression with one operand subtree dropped, e.g. "
               "`52*(1+3+2*3)` answered 208 = 52*(1+3). Chance: the same answers paired with other problems' "
               "expressions (5 shuffles).", "",
               "| Layers removed | Wrong answers | Part of the expression left out | Chance |", "|---|---|---|---|"]
        for d in out:
            md.append(f"| {label(d['config'])} | {d['wrong']} | {d['dropped_term']} ({pct(d['rate'])}%) | {pct(d['chance'])}% |")


def section_loops(md: list[str], report: dict, min_repeats: int = 3) -> None:
    """Answers that loop on an exact fraction: the model writes "a/b =" right after the calculator wrote a/b,
    gets a/b back, and does it again. Counted when the calculator returns the fraction it was given at least
    `min_repeats` times in one answer (test split, round-based calculator)."""
    def norm(s) -> str:
        return "".join(str(s).split())

    out = []
    for cfg in MAIN_CONFIGS:
        for ds in DATA_NAMES:
            rows = rows_by_id(cfg, "cot_calc", ds)
            if not rows:
                continue
            loops = [r for r in rows.values()
                     if sum(norm(c["expression"]) == norm(c["value"]) and "/" in str(c["value"])
                            for c in r.get("calls") or []) >= min_repeats]
            out.append({"config": cfg, "dataset": ds, "n": len(rows), "loops": len(loops),
                        "rate": len(loops) / len(rows), "hit_cap": sum(bool(r.get("hit_cap")) for r in loops),
                        "correct": sum(bool(r.get("correct")) for r in loops)})
    report["calculator_loops"] = {"min_repeats": min_repeats, "rows": out}
    if out:
        md += ["", f"## Answers that loop on an exact fraction (test, calculator; the calculator gets back its own "
               f"fraction at least {min_repeats} times)", "",
               "| Layers removed | Dataset | Answers | Looping | Of these: out of tokens | Of these: correct |",
               "|---|---|---|---|---|---|"]
        for d in out:
            md.append(f"| {label(d['config'])} | {DATA_NAMES[d['dataset']]} | {d['n']} | {d['loops']} "
                      f"({pct(d['rate'])}%) | {d['hit_cap']} | {d['correct']} |")


def section_variation(md: list[str], report: dict) -> None:
    """The same method run two ways: cot vs cot_loop (the loop inserts nothing) and the round-based vs the
    single-pass calculator. Differences come from how the model was run, not from the method."""
    pairs = []

    def add(split, runs, cfg, ds, a, b):
        ra, rb = rows_by_id(cfg, a, ds, runs), rows_by_id(cfg, b, ds, runs)
        if not ra or not rb:
            return
        ids = sorted(set(ra) & set(rb))
        ca, cb = [bool(ra[i].get("correct")) for i in ids], [bool(rb[i].get("correct")) for i in ids]
        pairs.append({"split": split, "config": cfg, "dataset": ds, "a": a, "b": b, "n": len(ids),
                      "acc_a": float(np.mean(ca)), "acc_b": float(np.mean(cb)), "diff": float(np.mean(cb) - np.mean(ca)),
                      "same_correctness": sum(x == y for x, y in zip(ca, cb)) / len(ids),
                      "identical_text": sum(ra[i].get("response") == rb[i].get("response") for i in ids) / len(ids)})

    for cfg in MAIN_CONFIGS:
        for ds in ("gsm8k", "gsmhard"):
            add("test", RUNS, cfg, ds, "cot", "cot_loop")
        add("test", RUNS, cfg, "gsm8k", "cot_calc", FAST)
    for cfg in CONFIRM_ROUND1:
        add("confirm", CONFIRM, cfg, "gsm8k", "cot", "cot_loop")
        add("confirm", CONFIRM, cfg, "gsm8k", "cot_calc", FAST)
    report["run_to_run_variation"] = pairs
    if not pairs:
        return
    md += ["", "## Run-to-run variation: the same method run two ways", "",
           "`cot_loop` pauses at every `=` and inserts nothing, so it is `cot` run differently: any difference comes "
           "from how the model was run (batch layout, reduced precision). `cot_calc_fast` is `cot_calc` in a single "
           "generate call that fires on slightly fewer `=` tokens and stops at 768 tokens in total, so its gaps also "
           "include these small differences in the method.", "",
           "| Pair | Runs compared | Largest accuracy gap | Same correctness | Word-for-word same text |", "|---|---|---|---|---|"]
    for a, b in (("cot", "cot_loop"), ("cot_calc", FAST)):
        ps = [p for p in pairs if (p["a"], p["b"]) == (a, b)]
        if ps:
            md.append(f"| {a} vs {b} | {len(ps)} | {100 * max(abs(p['diff']) for p in ps):.1f} points | "
                      f"{pct(min(p['same_correctness'] for p in ps))}-{pct(max(p['same_correctness'] for p in ps))}% | "
                      f"{pct(min(p['identical_text'] for p in ps))}-{pct(max(p['identical_text'] for p in ps))}% |")
    md += ["", "| Split | Config | Data | Pair | n | Accuracy a | Accuracy b | Gap | Same correctness | Same text |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for p in pairs:
        md.append(f"| {p['split']} | {label(p['config'])} | {DATA_NAMES[p['dataset']]} | {p['a']} vs {p['b']} | {p['n']} | "
                  f"{pct(p['acc_a'])} | {pct(p['acc_b'])} | {100 * p['diff']:+.1f} | {pct(p['same_correctness'])} | "
                  f"{pct(p['identical_text'])} |")


# ---- E8: which layers to remove when a calculator is available -------------------------------------------
def section_e8(md: list[str], report: dict, e7_result_drop: dict[int, float]) -> dict | None:
    paths_file = SEARCH / "paths.json"
    if not paths_file.exists():
        return None
    paths = json.loads(paths_file.read_text())

    def name_of(removed):
        return "r" + "_".join(map(str, sorted(removed)))

    greedy = {m: {0: "d0", **{s["depth"]: name_of(s["removed"]) for s in paths["methods"][m]["steps"]}}
              for m in ("tale", "tool")}
    methods = {"ShortGPT": {k: f"d{k}" for k in SHORTGPT_DEPTHS}, "TALE-style greedy": greedy["tale"],
               "Tool-aware greedy": greedy["tool"]}
    randoms = {seed: {k: f"rand{seed}_d{k}" for k in RANDOM_DEPTHS} for seed in RANDOM_SEEDS}
    curves = {name: {cond: {k: (acc_at(RUNS, cfg, cond) or {}).get("acc") for k, cfg in sets.items()}
                     for cond in ("cot", FAST)} for name, sets in methods.items()}
    random_curves = {seed: {cond: {k: (acc_at(RUNS, cfg, cond) or {}).get("acc") for k, cfg in sets.items()}
                            for cond in ("cot", FAST)} for seed, sets in randoms.items()}
    e8: dict = {"search": paths, "test": curves, "random": random_curves}

    st = paths["settings"]
    md += ["", "## E8: which layers to remove when a calculator is available", "",
           f"### Greedy layer search on {st['n_cal']} calibration problems (GSM8K train, disjoint from the confirmation split)", "",
           f"Each step removes the layer whose removal keeps calibration accuracy highest (candidates {st['candidates']}; "
           f"stop below {100 * st['floor']:.0f}%). TALE-style scores plain chain of thought; tool-aware scores it with the "
           f"calculator. No layer removed: {pct(paths['baseline']['tale'])}% / {pct(paths['baseline']['tool'])}%.", "",
           "| Step | TALE-style: layer removed, accuracy | Tool-aware: layer removed, accuracy |", "|---|---|---|"]
    steps = {m: {s["depth"]: s for s in paths["methods"][m]["steps"]} for m in ("tale", "tool")}
    for k in sorted(set(steps["tale"]) | set(steps["tool"])):
        cells = [f"{s['chosen']}, {pct(s['acc'])}%" if (s := steps[m].get(k)) else "-" for m in ("tale", "tool")]
        md.append(f"| {k} | {cells[0]} | {cells[1]} |")
    md.append("\nStopped: " + "; ".join(f"{m}: {paths['methods'][m]['stopped']}" for m in ("tale", "tool")))

    def cell(runs, cfg):
        x, y = acc_at(runs, cfg, "cot"), acc_at(runs, cfg, FAST)
        return f"{pct(x['acc']) if x else '-'} / {pct(y['acc']) if y else '-'}" if (x or y) else "-"

    for split, runs, title in (("test", RUNS, "Test set (1,219 GSM8K problems)"),
                               ("confirm", CONFIRM, "Confirmation split (500 GSM8K train problems)")):
        ks = sorted(set(SHORTGPT_DEPTHS) | set(greedy["tale"]) | set(greedy["tool"]) | set(RANDOM_DEPTHS))
        lines = []
        for k in ks:
            tale_cell = cell(runs, greedy["tale"].get(k))
            same = k > 0 and greedy["tale"].get(k) is not None and greedy["tale"].get(k) == greedy["tool"].get(k)
            row = [cell(runs, f"d{k}" if k in SHORTGPT_DEPTHS else None)]
            if split == "test":
                row += [cell(runs, randoms[s].get(k)) for s in RANDOM_SEEDS]
            row += [tale_cell, "same layers" if same and tale_cell != "-" else cell(runs, greedy["tool"].get(k))]
            if any(c not in ("-", "same layers") for c in row):
                lines.append(f"| {k} | " + " | ".join(row) + " |")
        head = ["ShortGPT"] + ([f"Random (seed {s})" for s in RANDOM_SEEDS] if split == "test" else []) + \
               ["TALE-style greedy", "Tool-aware greedy"]
        md += ["", f"### {title}: accuracy %, plain CoT / with calculator", "",
               "| Layers removed | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"] + lines

    # paired tests, Holm-adjusted over the whole E8 family
    tests = []

    def test(split, runs, k, what, cfg_a, cond_a, cfg_b, cond_b):
        ra, rb = rows_by_id(cfg_a, cond_a, runs=runs), rows_by_id(cfg_b, cond_b, runs=runs)
        if not ra or not rb:
            return
        ids = sorted(set(ra) & set(rb))
        tests.append({"split": split, "layers_removed": k, "comparison": what, "a": f"{cfg_a}/{cond_a}",
                      "b": f"{cfg_b}/{cond_b}", **compare(ra, "correct", rb, "correct", ids)})

    for split, runs, ks_short, ks_tool in (("test", RUNS, (1, 2, 3, 4), (4, 5, 6)), ("confirm", CONFIRM, (2, 4), (4, 6))):
        for k in ks_short:
            test(split, runs, k, "greedy (TALE-style) vs ShortGPT, plain CoT", greedy["tale"].get(k), "cot", f"d{k}", "cot")
        for k in ks_tool:
            if greedy["tool"].get(k) and greedy["tool"].get(k) != greedy["tale"].get(k):
                for cond, what in ((FAST, "with calculator"), ("cot", "plain CoT")):
                    test(split, runs, k, f"tool-aware vs TALE-style, {what}", greedy["tool"][k], cond, greedy["tale"][k], cond)
                for m in ("tale", "tool"):
                    test(split, runs, k, f"calculator effect on the {m} layer set", greedy[m][k], FAST, greedy[m][k], "cot")
    for t, p in zip(tests, holm([t["mcnemar_p"] for t in tests])):
        t["p_holm"] = p
    e8["tests"] = tests
    md += ["", f"### Paired tests ({len(tests)} tests; exact McNemar, Holm-adjusted over all of them)", "",
           "| Split | Layers removed | Comparison | n | A | B | Δ (A − B) [95% CI] | p | p (Holm) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for t in tests:
        md.append(f"| {t['split']} | {t['layers_removed']} | {t['comparison']} | {t['n']} | {pct(t['acc_a'])} | "
                  f"{pct(t['acc_b'])} | {diff_text(t)} | {t['mcnemar_p']:.2g} | {t['p_holm']:.2g} |")

    # ShortGPT's layer sets against the random sets of the same size (test; not part of the Holm family)
    vs_random = []
    for k in RANDOM_DEPTHS:
        for seed in RANDOM_SEEDS:
            for cond in ("cot", FAST):
                ra, rb = rows_by_id(f"d{k}", cond), rows_by_id(randoms[seed][k], cond)
                if ra and rb:
                    vs_random.append({"layers_removed": k, "seed": seed, "condition": cond,
                                      **compare(ra, "correct", rb, "correct", sorted(set(ra) & set(rb)))})
    e8["shortgpt_vs_random"] = vs_random
    if vs_random:
        md += ["", "### ShortGPT's layers against random layer sets of the same size (test; exact McNemar, not corrected)", "",
               "| Layers removed | Random seed | Condition | ShortGPT | Random | Δ (ShortGPT − random) [95% CI] | p |",
               "|---|---|---|---|---|---|---|"]
        for t in vs_random:
            md.append(f"| {t['layers_removed']} | {t['seed']} | {'with calculator' if t['condition'] == FAST else 'plain CoT'} | "
                      f"{pct(t['acc_a'])} | {pct(t['acc_b'])} | {diff_text(t)} | {t['mcnemar_p']:.2g} |")
        ahead = [t for t in vs_random if t["diff"] > 0]
        md.append(f"\nShortGPT ahead in {len(ahead)} of {len(vs_random)} comparisons; smallest p when ahead: "
                  + (f"{min(t['mcnemar_p'] for t in ahead):.2g}" if ahead else "-"))

    # how many layers each method removes while keeping a share of the full model's accuracy (test)
    iso = []
    for name in methods:
        for cond in ("cot", FAST):
            full = curves[name][cond].get(0)
            if full is None:
                continue
            row = {"method": name, "condition": cond}
            for thr in (0.9, 0.75, 0.5):
                ok = [k for k, v in curves[name][cond].items() if v is not None and v >= thr * full]
                row[f"keep_{int(100 * thr)}"] = max(ok) if ok else None
            iso.append(row)
    e8["layers_removable"] = iso
    md += ["", "### Layers removed while keeping 90 / 75 / 50% of the full model's test accuracy (same condition)", "",
           "| Method | Condition | 90% | 75% | 50% |", "|---|---|---|---|---|"]
    for r in iso:
        md.append(f"| {r['method']} | {'with calculator' if r['condition'] == FAST else 'plain CoT'} | "
                  + " | ".join(str(r[f'keep_{t}']) if r[f'keep_{t}'] is not None else '-' for t in (90, 75, 50)) + " |")

    # single-layer removals evaluated by the search (calibration set), with and without the calculator
    evals = read_jsonl(SEARCH / "evals.jsonl") if (SEARCH / "evals.jsonl").exists() else []
    single = {(r["removed"][0], r["condition"]): r["acc"] for r in evals if len(r["removed"]) == 1}
    base = {r["condition"]: r["acc"] for r in evals if not r["removed"]}
    sweep = []
    for layer in sorted({L for L, _ in single}):
        a_, b_ = single.get((layer, "cot")), single.get((layer, FAST))
        # rounded so that equal gains tie (0.705 - 0.700 and 0.710 - 0.705 differ in the last float bit)
        sweep.append({"layer": layer, "cot": a_, "calculator": b_,
                      "gain": round(b_ - a_, 9) if a_ is not None and b_ is not None else None})
    common = [s for s in sweep if s["gain"] is not None and s["layer"] in e7_result_drop]
    rho = {}
    for tag, rows in (("layers_1_27", common), ("layers_1_26", [s for s in common if s["layer"] <= 26])):
        if len(rows) > 2:
            rho[tag] = spearman([s["gain"] for s in rows], [e7_result_drop[s["layer"]] for s in rows])
    # Block Influence against the accuracy lost on the calibration problems (plain CoT, layers 1-26)
    order_file = json.loads((ROOT / "results" / "layers" / "order.json").read_text())
    bi = order_file["block_influence_mean"]
    bi_rows = [s for s in sweep if s["cot"] is not None and 1 <= s["layer"] <= 26]
    rho_bi = (spearman([bi[s["layer"]] for s in bi_rows], [round(base["cot"] - s["cot"], 9) for s in bi_rows])
              if base.get("cot") is not None and len(bi_rows) > 2 else None)
    e8.update({"single_layer": sweep, "single_layer_base": base, "spearman_gain_vs_result_logp_drop": rho,
               "spearman_bi_vs_calibration_accuracy_drop_layers_1_26": rho_bi})

    # How sure is each greedy step? The chosen layer against the runner-up on the same calibration problems,
    # and how often the chosen layer still wins when the problems are resampled (ties: lower BI rank, as in
    # search_layers.py).
    rank = {layer: i for i, layer in enumerate(order_file["order"])}
    by_key = {(r["condition"], tuple(sorted(r["removed"]))): r for r in evals}
    stability = []
    for m in ("tale", "tool"):
        cond = paths["methods"][m]["condition"]
        for s in paths["methods"][m]["steps"]:
            prev = [x for x in s["removed"] if x != s["chosen"]]
            cands = sorted((int(c) for c in s["candidates"]),
                           key=lambda c: (-s["candidates"][str(c)], rank.get(c, 10 ** 6)))
            recs = {c: by_key.get((cond, tuple(sorted(prev + [c])))) for c in cands}
            if cands[0] != s["chosen"] or len(cands) < 2 or any(r is None for r in recs.values()):
                continue
            mat = np.asarray([recs[c]["correct"] for c in cands], dtype=float)  # candidates x problems
            n = mat.shape[1]
            idx = np.random.default_rng(0).integers(0, n, size=(10_000, n))
            counts = np.stack([np.bincount(row, minlength=n) for row in idx])  # resamples x problems
            boot = mat @ counts.T / n  # candidates x resamples
            tie_break = -np.asarray([rank.get(c, 10 ** 6) for c in cands], dtype=float) * 1e-9
            wins = np.argmax(boot + tie_break[:, None], axis=0)
            d, lo, hi = paired_diff_ci(mat[0], mat[1])
            stability.append({"search": m, "step": s["depth"], "chosen": cands[0], "acc_chosen": float(mat[0].mean()),
                              "runner_up": cands[1], "acc_runner_up": float(mat[1].mean()),
                              "diff": d, "ci95": [lo, hi], "mcnemar_p": mcnemar_p(mat[0], mat[1]),
                              "chosen_again": float((wins == 0).mean()), "n": n})
    e8["step_stability"] = stability
    if sweep:
        md += ["", f"### One layer removed at a time ({st['n_cal']} calibration problems), with and without the calculator", "",
               "| Layer | Plain CoT | With calculator | Calculator gain |", "|---|---|---|---|"]
        for s in sweep:
            md.append(f"| {s['layer']} | {pct(s['cot']) if s['cot'] is not None else '-'} | "
                      f"{pct(s['calculator']) if s['calculator'] is not None else '-'} | "
                      + (f"{100 * s['gain']:+.1f} |" if s["gain"] is not None else "- |"))
        if rho:
            md.append("\nSpearman(calculator gain, E7 drop in log-probability of step results): " + "; ".join(
                f"{v:.2f} ({k.replace('layers_', 'layers ').replace('_', '-')})" for k, v in rho.items() if v is not None))
        if rho_bi is not None:
            md.append(f"\nSpearman(Block Influence, calibration accuracy lost with plain CoT), layers 1-26: {rho_bi:.2f}")
    if stability:
        md += ["", "### How sure is each greedy step? (calibration problems)", "",
               "Chosen layer against the runner-up on the same problems: paired bootstrap 95% CI and exact McNemar "
               "(not corrected for multiple tests). Chosen again: share of 10,000 resamples of the problems in which "
               "the chosen layer still wins its step (ties to the lower Block Influence rank, as in the search).", "",
               "| Search | Step | Chosen (accuracy %) | Runner-up (accuracy %) | Δ [95% CI] | p | Chosen again |",
               "|---|---|---|---|---|---|---|"]
        for t in stability:
            md.append(f"| {'TALE-style' if t['search'] == 'tale' else 'tool-aware'} | {t['step']} | "
                      f"{t['chosen']} ({pct(t['acc_chosen'])}) | {t['runner_up']} ({pct(t['acc_runner_up'])}) | "
                      f"{100 * t['diff']:+.1f} [{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}] | "
                      f"{t['mcnemar_p']:.2g} | {pct(t['chosen_again'], 0)}% |")
    report["e8"] = {k: v for k, v in e8.items() if k != "search"} | {"search_paths": {
        m: {"removed": paths["methods"][m]["removed"], "steps": [{kk: s[kk] for kk in ("depth", "chosen", "acc")}
                                                                 for s in paths["methods"][m]["steps"]],
            "stopped": paths["methods"][m]["stopped"]} for m in ("tale", "tool")}}
    e8["random_curves"] = random_curves
    return e8


# ---- figures for the second round -----------------------------------------------------------------------
def fig_e9(e9: list[dict]) -> None:
    if not e9:
        return
    names = {"d0": "none", "d1": "16", "d2": "15, 16", "d3": "14–16", "r21": "21", "r22": "22"}
    series = (("model", "Model keeps track of the steps and does the arithmetic", NEUTRAL),
              ("calculator", "Calculator does the arithmetic", BLUE),
              ("scheduler", "Our code keeps track of the steps", ORANGE))
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    w = 0.27
    for j, (key, name, color) in enumerate(series):
        xs = [i + (j - 1) * w for i in range(len(e9))]
        ys = [100 * e[key]["acc"] for e in e9]
        lo = [100 * (e[key]["acc"] - e[key]["ci95"][0]) for e in e9]
        hi = [100 * (e[key]["ci95"][1] - e[key]["acc"]) for e in e9]
        ax.bar(xs, ys, w, color=color, edgecolor="white", linewidth=0.8, label=name, yerr=[lo, hi],
               error_kw={"ecolor": TEXT, "elinewidth": 0.8, "capsize": 0})
    n_depth = sum(1 for e in e9 if e["config"][0] == "d")
    if 0 < n_depth < len(e9):
        ax.axvline(n_depth - 0.5, color=TEXT2, lw=0.8, ls=":")
    ax.set_xticks(range(len(e9)), [names.get(e["config"], e["config"]) for e in e9])
    ax.set_xlabel("Layers removed: in ShortGPT order (left), or one layer alone (right)")
    ax.set_ylabel("Final answer correct (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7)
    save(fig, "fig7_tracking_vs_arithmetic")


def fig_operations(e9: list[dict]) -> None:
    """Final-answer accuracy by the number of operations in the gold expression, for three models."""
    panels = [(c, t) for c, t in (("d0", "Full model"), ("d1", "Layer 16 removed"), ("r22", "Layer 22 removed"))
              if any(e["config"] == c for e in e9)]
    if not panels:
        return
    series = (("model", "Model does everything", NEUTRAL), ("calculator", "Calculator does the arithmetic", BLUE),
              ("scheduler", "Our code keeps track of the steps", ORANGE))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.8, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (cfg, title) in zip(axes, panels):
        e = next(x for x in e9 if x["config"] == cfg)
        names = [n for n, _, _ in OPERATION_BINS if n in e["by_operations"]]
        for key, name, color in series:
            ax.plot(range(len(names)), [100 * e["by_operations"][n][key] for n in names], color=color, lw=2,
                    marker="o", ms=4, label=name)
        ax.set_xticks(range(len(names)), names)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Operations in the expression")
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Final answer correct (%)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5 * len(panels), 1.12), ncol=3, fontsize=7)
    save(fig, "fig10_accuracy_by_operations")


def fig_e8(curves: dict, random_curves: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
    styles = (("ShortGPT", AQUA, "-", "o"), ("TALE-style greedy", BLUE, "-", "o"), ("Tool-aware greedy", ORANGE, "--", "s"))
    for ax, cond, title in zip(axes, ("cot", FAST), ("(a) Without the calculator", "(b) With the calculator")):
        for name, color, ls, marker in styles:
            pts = sorted((k, v) for k, v in curves[name][cond].items() if v is not None)
            ax.plot([k for k, _ in pts], [100 * v for _, v in pts], linestyle=ls, marker=marker, color=color,
                    label=name, markersize=4.5, lw=1.8)
        pts = [(k, v) for seed in random_curves for k, v in random_curves[seed][cond].items() if v is not None]
        ax.scatter([k for k, _ in pts], [100 * v for _, v in pts], s=18, color=NEUTRAL, edgecolor="white",
                   linewidth=0.6, zorder=3, label="Random layers (2 seeds)")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Layers removed")
        ax.set_xticks(range(0, 11, 2))
        ax.set_ylim(0, 80)
    axes[0].set_ylabel("GSM8K test accuracy (%)")
    axes[1].legend(loc="upper right", fontsize=7)
    fig.tight_layout(w_pad=1)
    save(fig, "fig8_layer_selection")


def fig_single_layer(sweep: list[dict], base: dict) -> None:
    pts = [s for s in sweep if s["gain"] is not None]
    if not pts:
        return
    layers = [s["layer"] for s in pts]
    fig, ax = plt.subplots(figsize=(6.8, 2.5))
    runs, cur = [], []  # contiguous runs of layers where the calculator wins back at least 10 points
    for s in pts:
        if s["gain"] >= 0.10 and (not cur or s["layer"] == cur[-1] + 1):
            cur.append(s["layer"])
        elif s["gain"] >= 0.10:
            runs.append(cur)
            cur = [s["layer"]]
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    for r in runs:
        ax.axvspan(r[0] - 0.5, r[-1] + 0.5, color=ORANGE, alpha=0.10, lw=0)
        ax.text((r[0] + r[-1]) / 2, 93, f"calculator repairs layers {r[0]}–{r[-1]}" if len(r) > 1 else
                f"layer {r[0]}", ha="center", fontsize=7, color=TEXT)
    ax.plot(layers, [100 * s["cot"] for s in pts], "-o", color=BLUE, label="Plain CoT", markersize=4, lw=1.6)
    ax.plot(layers, [100 * s["calculator"] for s in pts], "-s", color=ORANGE, label="With calculator", markersize=4, lw=1.6)
    if base.get("cot") is not None:
        ax.axhline(100 * base["cot"], color=TEXT2, lw=1, ls="--")
        ax.text(layers[0] - 0.4, 100 * base["cot"] + 2, "no layer removed", fontsize=7, color=TEXT2)
    ax.set_xticks(layers)
    ax.set_xlim(layers[0] - 0.7, layers[-1] + 0.7)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Layer removed (one at a time)")
    ax.set_ylabel("Calibration accuracy (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 0.0), ncol=2)
    save(fig, "fig9_single_layer_calculator")


# ---------------------------------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = configs()
    depth_cfgs = [c for c in cfgs if c[0] == "d"]
    chosen = [c for c in cfgs if c[0] == "r"]
    report: dict = {"configs": cfgs}
    md: list[str] = []

    # ---- baseline reproduction (Dhoka et al.) -----------------------------------------------------
    repro = {}
    for tag, cap in (("", 256), ("_cap512", 512), ("_cap1024", 1024)):
        p = ROOT / "results" / "repro" / f"summary{tag}.json"
        if p.exists():
            s = json.loads(p.read_text())
            repro[cap] = {r["config"]: {"acc": r["accuracy"], "ci95": r["ci95"], "hit_cap": r["hit_cap_rate"],
                                        "dhoka": r.get("dhoka", {}).get("their_accuracy"),
                                        "agreement": r.get("dhoka", {}).get("per_problem_agreement")}
                          for r in s["results"]}
    report["reproduction"] = repro
    md += ["## Baseline reproduction (Dhoka et al. 2026; 200 GSM8K problems, greedy)", "",
           "| Model | Theirs (cap 256) | Ours, cap 256 | per-problem agreement | Ours, cap 512 | Ours, cap 1024 |",
           "|---|---|---|---|---|---|"]
    for c in ("full", "cut4", "cut7"):
        r256, r512, r1024 = (repro.get(k, {}).get(c, {}) for k in (256, 512, 1024))
        if r256:
            md.append(f"| {c} | {pct(r256['dhoka'])} | {pct(r256['acc'])} [{pct(r256['ci95'][0])}, {pct(r256['ci95'][1])}] "
                      f"| {pct(r256['agreement'], 0)}% | {pct(r512.get('acc', float('nan')))} | {pct(r1024.get('acc', float('nan')))} |")

    # ---- main results: cot / cot_loop / cot_calc ------------------------------------------------
    ppl = {r["config"]: r["perplexity"] for r in json.loads((ROOT / "results" / "perplexity.json").read_text())["results"]}
    main_rows, tests = [], []
    for cfg in cfgs:
        for ds in ("gsm8k", "gsmhard"):
            row = {"config": cfg, "dataset": ds}
            for cond in ("cot", "cot_loop", "cot_calc"):
                a = acc(cfg, cond, ds)
                row[cond] = a
            s = summary(cfg, "cot_calc", ds)
            row["calls_per_problem"] = s.get("mean_calculator_calls") if s else None
            for a_, b_ in (("cot_calc", "cot_loop"), ("cot_calc", "cot"), ("cot_loop", "cot")):
                t = paired(cfg, ds, a_, b_)
                if t:
                    tests.append({"config": cfg, "dataset": ds, **t})
            main_rows.append(row)
    primary = [t for t in tests if (t["a"], t["b"]) == ("cot_calc", "cot_loop")]
    for t, h in zip(primary, holm([t["mcnemar_p"] for t in primary])):  # the calculator effect, all configs
        t["holm_p"] = h
    report["main"] = main_rows
    report["paired_tests"] = tests

    def t_of(cfg, ds, a, b):
        return next((t for t in tests if (t["config"], t["dataset"], t["a"], t["b"]) == (cfg, ds, a, b)), None)

    md += ["", "## Calculator inside chain-of-thought (test set)", "",
           "Accuracy %, 95% bootstrap CI. Δ = cot_calc − cot_loop (paired), McNemar p (Holm-adjusted over all "
           f"{len(primary)} calculator effects).", "",
           "| Config | Data | CoT | CoT, paused (control) | CoT + calculator | Δ calculator [95% CI] | p (Holm) | calls/problem |",
           "|---|---|---|---|---|---|---|---|"]
    for r in main_rows:
        if not r["cot"]:
            continue
        t = t_of(r["config"], r["dataset"], "cot_calc", "cot_loop")
        f = lambda a: f"{pct(a['acc'])} [{pct(a['ci95'][0])}, {pct(a['ci95'][1])}]" if a else "-"  # noqa: E731
        md.append(f"| {label(r['config'])} | {DATA_NAMES[r['dataset']]} | {f(r['cot'])} | {f(r['cot_loop'])} | {f(r['cot_calc'])} | "
                  + (f"{100 * t['diff']:+.1f} [{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}] | {t['mcnemar_p']:.3g} "
                     f"({t['holm_p']:.2g})" if t else "- | -")
                  + f" | {r['calls_per_problem']:.1f} |" if r["calls_per_problem"] is not None else " |")

    # recovery: share of the accuracy lost to pruning that the calculator wins back
    recovery = []
    for cfg in cfgs:
        if cfg == "d0":
            continue
        for ds in ("gsm8k", "gsmhard"):
            full, pr, calc = acc("d0", "cot", ds), acc(cfg, "cot", ds), acc(cfg, "cot_calc", ds)
            if full and pr and calc:
                lost = full["acc"] - pr["acc"]
                recovery.append({"config": cfg, "dataset": ds, "lost": lost, "recovered": calc["acc"] - pr["acc"],
                                 "fraction": (calc["acc"] - pr["acc"]) / lost if lost > 0 else None})
    report["recovery"] = recovery

    # ---- diagnosis: formulation vs computation ----------------------------------------------------
    diag = []
    audit = {(a.get("config"), a["condition"], a["dataset"]): a
             for a in json.loads((RUNS / "step_audit.json").read_text())}
    for cfg in cfgs:
        d = {"config": cfg}
        for key, cond, ds, field in (("cot", "cot", "gsm8k", "accuracy"), ("gold_compute", "gold_compute", "gsm8k", "accuracy"),
                                     ("gold_compute_direct", "gold_compute_direct", "gsm8k", "accuracy"),
                                     ("expr", "expr", "gsm8k", "formulation"), ("expr_cot", "expr_cot", "gsm8k", "formulation")):
            d[key] = acc(cfg, cond, ds, field)
        for ds in ("gsm8k", "gsmhard"):
            a = audit.get((cfg, "cot", ds))
            d[f"step_error_{ds}"] = a["step_error_rate"] if a else None
            d[f"acc_if_steps_right_{ds}"] = a["accuracy_if_all_steps_right"] if a else None
            s = summary(cfg, "own_compute", ds)
            d[f"own_right_expr_{ds}"] = s.get("model_branch_on_correct_expressions") if s else None
            d[f"own_matches_calc_{ds}"] = s.get("model_matches_calculator") if s else None
        diag.append(d)
    report["diagnosis"] = diag
    md += ["", "## Formulation vs computation (GSM8K test; % correct)", "",
           "| Config | Solve (CoT) | Compute gold expr, step by step | Compute gold expr, answer only | "
           "Write one expr (calculator evaluates) | Arithmetic step errors in own CoT (GSM8K / GSM-Hard) | CoT accuracy if all steps right |",
           "|---|---|---|---|---|---|---|"]
    for d in diag:
        if not d["cot"]:
            continue
        g = lambda k: pct(d[k]["acc"]) if d.get(k) else "-"  # noqa: E731
        se = " / ".join(pct(d[f"step_error_{ds}"]["rate"]) if d[f"step_error_{ds}"] else "-" for ds in ("gsm8k", "gsmhard"))
        cl = pct(d["acc_if_steps_right_gsm8k"]["rate"]) if d["acc_if_steps_right_gsm8k"] else "-"
        md.append(f"| {label(d['config'])} | {g('cot')} | {g('gold_compute')} | {g('gold_compute_direct')} | {g('expr')} | {se} | {cl} |")

    # ---- E6/E7 ------------------------------------------------------------------------------------
    lens = json.loads((ROOT / "results" / "probe" / "logit_lens.json").read_text())
    abl = json.loads((ROOT / "results" / "probe" / "ablation.json").read_text())
    order = json.loads((ROOT / "results" / "layers" / "order.json").read_text())
    bi = order["block_influence_mean"]
    singles = abl["singles"]
    # Spearman recomputed here with average ranks for ties (ablation.json was written by an older version)
    n_l = len(singles)

    def rho(fn, layers):
        rows = [r for r in singles if r["layer"] in layers]
        return spearman([r["block_influence"] for r in rows], [fn(r) for r in rows])
    abl["spearman_bi_vs_damage"] = {
        name: {"all_layers": rho(fn, range(n_l)), "without_first_and_last": rho(fn, range(1, n_l - 1))}
        for name, fn in [(f"{c}_logp_drop", (lambda c: lambda r: r[c]["logp_drop"]["mean"])(c))
                         for c in ("operand", "result", "answer")] + [("accuracy_drop", lambda r: r["accuracy_drop"]["mean"])]}
    report["ablation"] = {"spearman": abl["spearman_bi_vs_damage"], "additivity": abl["additivity"],
                          "baseline_dev_accuracy": abl["baseline_dev_accuracy"],
                          "singles": [{k: (v if k not in ("operand", "result", "answer") else
                                           {kk: vv for kk, vv in v.items() if kk != "per_item_logp"})
                                       for k, v in r.items()} for r in singles]}
    worst = sorted(singles, key=lambda r: r["cot_accuracy"]["acc"])[:6]
    md += ["", "## Single-layer ablation (E7; dev accuracy on 100 problems, probe log-prob drop on 300 solutions)", "",
           "| Layer | Block Influence (rank) | Dev accuracy | Δ log-prob operand | Δ log-prob result | Δ log-prob answer |",
           "|---|---|---|---|---|---|"]
    rank = {L: i + 1 for i, L in enumerate(order["order"])}
    for r in sorted(singles, key=lambda r: r["layer"]):
        md.append(f"| {r['layer']} | {r['block_influence']:.3f} ({rank.get(r['layer'], '-')}) | {pct(r['cot_accuracy']['acc'], 0)} "
                  f"| {r['operand']['logp_drop']['mean']:.3f} | {r['result']['logp_drop']['mean']:.3f} | {r['answer']['logp_drop']['mean']:.3f} |")
    md += ["", f"Spearman(Block Influence, damage): " + "; ".join(
        f"{k}: {v['all_layers']:.2f} (all), {v['without_first_and_last']:.2f} (layers 1-26)"
        for k, v in abl["spearman_bi_vs_damage"].items() if v["all_layers"] is not None)]

    # ---- selection overlap: layers 21/22 were chosen from E7, which used the dev split and teacher-forced
    # solutions of 300 test problems. Re-test them on the test problems E7 never touched.
    probe_ids = {it["id"] for it in json.loads((ROOT / "results" / "probe" / "probe_items.json").read_text())}
    held = []
    for cfg in [c for c in ("d0", "d1", "r21", "r22") if c in cfgs]:
        for ds in ("gsm8k", "gsmhard"):
            t = paired(cfg, ds, "cot_calc", "cot_loop", exclude=probe_ids)
            if t:
                held.append({"config": cfg, "dataset": ds, **t})
    for t, h in zip(held, holm([t["mcnemar_p"] for t in held])):
        t["holm_p"] = h
    report["held_out_from_selection"] = {"excluded_probe_problems": len(probe_ids), "tests": held}
    md += ["", f"## Calculator effect on test problems not used in layer selection ({len(probe_ids)} probe problems excluded)",
           "", "| Config | Data | n | CoT, paused (control) | CoT + calculator | Δ [95% CI] | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for t in held:
        md.append(f"| {label(t['config'])} | {DATA_NAMES[t['dataset']]} | {t['n']} | {pct(t['acc_b'])} | {pct(t['acc_a'])} | "
                  f"{100 * t['diff']:+.1f} [{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}] | {t['mcnemar_p']:.3g} "
                  f"({t['holm_p']:.2g}) |")

    # ---- confirmation on untouched GSM8K train problems (settings frozen before the run) -------------
    if CONFIRM.exists():
        conf = []
        for cfg in [c for c in CONFIRM_ROUND1 if (CONFIRM / c).is_dir()]:
            row = {"config": cfg}
            for cond in ("cot", "cot_loop", "cot_calc"):
                xs = correct_by_id(cfg, cond, "gsm8k", runs=CONFIRM)
                row[cond] = (sum(xs.values()) / len(xs)) if xs else None
            t = paired(cfg, "gsm8k", "cot_calc", "cot_loop", runs=CONFIRM)
            row["test"] = t
            conf.append(row)
        ts = [r["test"] for r in conf if r["test"]]
        for t, h in zip(ts, holm([t["mcnemar_p"] for t in ts])):
            t["holm_p"] = h
        report["confirmation"] = conf
        md += ["", "## Confirmation on 500 untouched GSM8K train problems (frozen layers and settings)", "",
               "| Config | CoT | CoT, paused (control) | CoT + calculator | Δ [95% CI] | p (Holm) |", "|---|---|---|---|---|---|"]
        for r in conf:
            t = r["test"]
            f = lambda x: pct(x) if x is not None else "-"  # noqa: E731
            md.append(f"| {label(r['config'])} | {f(r['cot'])} | {f(r['cot_loop'])} | {f(r['cot_calc'])} | "
                      + (f"{100 * t['diff']:+.1f} [{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}] | {t['mcnemar_p']:.3g} "
                         f"({t['holm_p']:.2g}) |"
                         if t else "- | - |"))

    # ---- second round: E9, the dropped-term analysis, run-to-run variation, E8 ------------------------
    e9 = section_e9(md, report)
    section_budget(md, report)
    section_dropped_terms(md, report)
    section_variation(md, report)
    section_loops(md, report)
    e8 = section_e8(md, report, {r["layer"]: r["result"]["logp_drop"]["mean"] for r in singles})

    write_json(OUT / "summary.json", report)
    (OUT / "tables.md").write_text("\n".join(md) + "\n")

    # ======================================= figures ==============================================
    depths = [int(c[1:]) for c in depth_cfgs]

    # Fig 1: damage vs perplexity, as % change from the full model (one axis, common base)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for ds, color in (("gsm8k", BLUE), ("gsmhard", ORANGE)):
        base = acc("d0", "cot", ds)["acc"]
        ys = [100 * (acc(c, "cot", ds)["acc"] / base - 1) for c in depth_cfgs]
        ax.plot(depths, ys, "-o", color=color, label=f"{DATA_NAMES[ds]} accuracy")
        ax.annotate(f"{ys[1]:.0f}%", (1, ys[1]), xytext=(-30, -11) if ds == "gsm8k" else (7, 3),
                    textcoords="offset points", fontsize=7.5, color=TEXT)
    p0 = ppl["ours_d0"]
    yp = [100 * (ppl[f"ours_d{k}"] / p0 - 1) for k in depths]
    ax.plot(depths, yp, "-s", color=AQUA, label="WikiText-2 perplexity")
    ax.annotate(f"+{yp[1]:.0f}%", (1, yp[1]), xytext=(4, 5), textcoords="offset points", fontsize=7.5, color=TEXT)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(depths)
    ax.set_xlabel("Layers removed (Block Influence order)")
    ax.set_ylabel("Change vs. full model (%)")
    ax.legend(loc="upper left")
    ax.set_ylim(-108, 95)
    save(fig, "fig1_damage_vs_perplexity")

    # Fig 2: calculator effect = cot_calc - cot_loop (paired), per configuration
    fig, ax = plt.subplots(figsize=(3.6 if not chosen else 4.6, 2.5))
    xs_names = depth_cfgs + chosen
    xpos = {c: i + (0.6 if c[0] == "r" else 0) for i, c in enumerate(xs_names)}
    for ds, color, off in (("gsm8k", BLUE, -0.12), ("gsmhard", ORANGE, 0.12)):
        xs, ys, lo, hi = [], [], [], []
        for c in xs_names:
            t = t_of(c, ds, "cot_calc", "cot_loop")
            if t:
                xs.append(xpos[c] + off), ys.append(100 * t["diff"])
                lo.append(100 * (t["diff"] - t["ci95"][0])), hi.append(100 * (t["ci95"][1] - t["diff"]))
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=color, ecolor=color, elinewidth=1.5, capsize=0,
                    markersize=6, markeredgecolor="white", markeredgewidth=1, label=DATA_NAMES[ds])
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks([xpos[c] for c in xs_names])
    ax.set_xticklabels([c[1:] if c[0] == "d" else "L" + c[1:].replace("_", "+") for c in xs_names])
    ax.set_xlabel("Layers removed" + ("   |   single layer removed" if chosen else ""))
    ax.set_ylabel("Calculator effect (points)")
    if chosen:
        ax.axvline((xpos[depth_cfgs[-1]] + xpos[chosen[0]]) / 2, color=GRID, lw=1)
    ax.legend(loc="upper left")
    save(fig, "fig2_calculator_effect")

    # Fig 3: what breaks: (a) retention per task, (b) arithmetic step errors
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.4))
    tasks = [("cot", "Solve the problem (CoT)", BLUE), ("gold_compute", "Compute given expression, step by step", ORANGE),
             ("gold_compute_direct", "Compute given expression, answer only", AQUA),
             ("expr", "Write the expression (calculator evaluates)", YELLOW)]
    for key, name, color in tasks:
        base = next(d for d in diag if d["config"] == "d0")[key]["acc"]
        ys = [100 * next(d for d in diag if d["config"] == c)[key]["acc"] / base for c in depth_cfgs]
        a1.plot(depths, ys, "-o", color=color, label=name)
    a1.set_xticks(depths)
    a1.set_ylim(0, 105)
    a1.set_xlabel("Layers removed")
    a1.set_ylabel("Accuracy kept (% of full model)")
    a1.set_title("(a) What survives pruning", loc="left")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=7)
    for ds, color in (("gsm8k", BLUE), ("gsmhard", ORANGE)):
        ys = [100 * next(d for d in diag if d["config"] == c)[f"step_error_{ds}"]["rate"] for c in depth_cfgs]
        a2.plot(depths, ys, "-o", color=color, label=f"Step errors, {DATA_NAMES[ds]}")
    ys = [100 * next(d for d in diag if d["config"] == c)["acc_if_steps_right_gsm8k"]["rate"] for c in depth_cfgs]
    a2.plot(depths, ys, "--o", color=TEXT2, label="GSM8K accuracy when every step is right")
    a2.set_xticks(depths)
    a2.set_ylim(0, 80)
    a2.set_xlabel("Layers removed")
    a2.set_ylabel("Percent")
    a2.set_title("(b) Arithmetic in the model's own solutions", loc="left")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=7)
    fig.subplots_adjust(bottom=0.36, wspace=0.32)
    save(fig, "fig3_what_breaks")

    # Fig 4: single-layer ablation
    layers = [r["layer"] for r in singles]
    fig, (b1, b2, b3) = plt.subplots(3, 1, figsize=(6.8, 4.6), sharex=True,
                                     gridspec_kw={"height_ratios": [1.2, 1.2, 0.8]})
    base_acc = abl["baseline_dev_accuracy"]["acc"]
    accs = [100 * r["cot_accuracy"]["acc"] for r in singles]
    colors = [BLUE if L == order["order"][0] else ORANGE if L in (20, 21, 22, 23) else NEUTRAL for L in layers]
    b1.bar(layers, accs, color=colors, width=0.72)
    b1.axhline(100 * base_acc, color=TEXT2, lw=1, ls="--")
    b1.text(27.6, 100 * base_acc + 2, "no layer removed", ha="right", fontsize=7, color=TEXT2)
    b1.set_ylabel("Dev accuracy (%)")
    b1.set_title("(a) Step-by-step accuracy after removing one layer", loc="left", pad=4)
    for L in (16, 22):
        b1.annotate(f"{accs[L]:.0f}%", (L, accs[L]), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
    from matplotlib.patches import Patch
    b1.legend(handles=[Patch(color=BLUE, label=f"layer {order['order'][0]}: lowest Block Influence (removed first)"),
                       Patch(color=ORANGE, label="layers 20-23: arithmetic band (see b)")],
              loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=2, fontsize=7)
    for c, color, name in (("operand", BLUE, "operands (what to compute)"), ("result", ORANGE, "results after '=' (arithmetic)")):
        ys = [max(r[c]["logp_drop"]["mean"], 1e-3) for r in singles]
        b2.plot(layers, ys, "-o", color=color, label=name, markersize=3.5, lw=1.6)
    b2.set_yscale("log")
    b2.set_ylabel("Log-prob drop (nats)")
    b2.set_title("(b) Damage to predicting the next number in a correct solution", loc="left")
    b2.legend(loc="upper center", ncol=2)
    b3.bar(layers, bi, color=[BLUE if L == order["order"][0] else NEUTRAL for L in layers], width=0.72)
    b3.set_yscale("log")
    b3.set_ylabel("Block Influence")
    b3.set_title("(c) ShortGPT importance score (low = 'safe to remove')", loc="left")
    b3.set_xticks(layers)
    b3.set_xlabel("Layer")
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig4_single_layer_ablation")

    # Fig 5: logit lens
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
    titles = {"operand": "Operands", "result": "Results after '='", "answer": "Final answer"}
    for ax, c in zip(axes, ("operand", "result", "answer")):
        for i, (name, cfg) in enumerate(lens["configs"].items()):
            xs = [L + 1 for L in cfg["after_layer"]]  # 0 = embeddings, k = after original layer k-1
            ax.plot(xs, [100 * v for v in cfg[c]["top1"]], "-", color=SEQ[i % len(SEQ)], lw=1.8,
                    label=f"{name[1:]} removed")
        ax.set_title(titles[c], loc="left")
        ax.set_xlim(12, 28.5)
        ax.set_xlabel("Depth (original layer)")
    axes[0].set_ylabel("Top-1 correct (%)")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout(w_pad=1)
    save(fig, "fig5_logit_lens")

    # Fig 6: Block Influence does not predict damage
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    inner = [r for r in singles if 0 < r["layer"] < len(singles) - 1]
    xs = [r["block_influence"] for r in inner]
    ys = [100 * (base_acc - r["cot_accuracy"]["acc"]) for r in inner]
    ax.scatter(xs, ys, s=28, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    for r, x, y in zip(inner, xs, ys):
        if r["layer"] in (1, 11, 16, 21, 22, 23):
            ax.annotate(str(r["layer"]), (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7)
    rho = abl["spearman_bi_vs_damage"]["accuracy_drop"]["without_first_and_last"]
    ax.set_xscale("log")
    ax.set_xlabel("Block Influence (layers 1–26)")
    ax.set_ylabel("Accuracy lost (points)")
    ax.set_title(f"Spearman ρ = {rho:.2f}", loc="left")
    save(fig, "fig6_bi_vs_damage")

    fig_e9(e9)
    fig_operations(e9)
    if e8:
        fig_e8(e8["test"], e8["random_curves"])
        fig_single_layer(e8["single_layer"], e8["single_layer_base"])

    print((OUT / "tables.md").read_text())
    print(f"figures: {sorted(p.name for p in FIG.glob('*.png'))}")


if __name__ == "__main__":
    main()
