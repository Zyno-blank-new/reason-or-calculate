"""E8: which layers to remove when a calculator is available. Greedy layer search with and without the tool.

TALE (Naim et al., Findings of ACL 2026) removes layers one at a time: at every step it tries each
remaining layer on top of those already removed, and keeps the removal with the highest task accuracy
on held-out problems. Method 'tale' scores plain chain-of-thought accuracy (cot), as TALE does.
Method 'tool' scores accuracy with the calculator writing every arithmetic result (cot_calc_fast), so
it can remove layers whose work the calculator takes over. Ties go to the layer that Block Influence
(ShortGPT) ranks less important.

The search scores 200 GSM8K *train* problems (rorc.data.load_calibration_problems), none of them in
the 500-problem confirmation set; the test split is never used here. Candidates are layers 1-27
(removing layer 0 leaves 0% accuracy). After the first step, each method keeps only the candidates
whose removal alone kept at least --pool-frac of its unpruned accuracy; this skips hopeless layers,
which are also the slowest to evaluate. A method stops after --max-depth layers, or once its best
accuracy falls below --floor.

Every evaluation is appended to results/search/evals.jsonl and reused, and the search is deterministic
given them, so an interrupted search resumes where it stopped (and re-running it with all evaluations
saved needs no GPU). Each record carries the settings it was made with (model and revision, prompt,
token budgets, engine, calculator format, final-answer rule, batch size, the calibration problems'
ids and text); a cache made with other settings is refused, never mixed in. A line cut off when a session
ended is moved to evals.fragments.txt before anything is appended. Every evaluation also saves its
answers and calculator calls (responses/<condition>/<layers>.jsonl.gz), so it can be read and rescored.
paths.json holds each method's chosen layers and every candidate's accuracy.

Our search (December 2026) ran before records carried all of these settings and before answers were
saved: its evals.jsonl keeps per-problem correctness only, and this version refuses to reuse it.

    python scripts/search_layers.py --methods tale,tool --max-depth 10
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rorc import prompts  # noqa: E402
from rorc.data import CALIBRATION_SEED, N_CALIBRATION, load_calibration_problems  # noqa: E402
from rorc.io import write_json  # noqa: E402
from rorc.model import MODEL_ID, revision_for  # noqa: E402
from rorc.generate import EXTRA_TOKENS  # noqa: E402
from rorc.parse import SCORER_VERSION, answer_correct, extract_answer  # noqa: E402
from rorc.stepcalc import CALCULATOR_FORMAT  # noqa: E402

CACHE_VERSION = 2  # 1: our December 2026 search (fewer settings recorded, no saved answers)

METHODS = {"tale": "cot", "tool": "cot_calc_fast"}  # method -> condition it scores


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def layers_key(removed) -> str:
    """File name for a set of removed layers: 'none', or '3_4_27'."""
    return "_".join(map(str, sorted(removed))) or "none"


def save_responses(path: Path, items: list[dict], gens: list[dict], preds: list, correct: list[int]) -> Path:
    """Every answer of one evaluation, with its calculator calls, so it can be read and rescored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = ("n_new_tokens", "n_forced_tokens", "hit_cap", "hit_model_cap", "hit_total_cap", "calls")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for it, g, p, c in zip(items, gens, preds, correct):
            f.write(json.dumps({"id": it["id"], "gold": it["answer"], "response": g["text"], "pred": p,
                                "correct": c, **{k: g[k] for k in keep if k in g}}) + "\n")
    return path


def parse_layers(spec: str) -> list[int]:
    """'1-27' or '1,2,5-7' -> sorted layer indices."""
    out = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += range(a, b + 1)
        else:
            out.append(int(part))
    return sorted(set(out))


def new_state(candidates: list[int]) -> dict:
    return {"removed": [], "steps": [], "pool": list(candidates), "stopped": None}


def greedy_step(state: dict, depth: int, accuracy, base_acc: float, pool_frac: float, floor: float,
                rank: dict[int, int]) -> None:
    """One greedy step of one method, in place. ``accuracy(removed) -> float``.

    Every candidate still in the pool is tried on top of ``state['removed']``; the best one is removed
    (ties: lowest Block Influence rank). After step 1 the pool shrinks to candidates that kept at least
    ``pool_frac * base_acc`` alone.
    """
    if state["stopped"]:
        return
    cands = [c for c in state["pool"] if c not in state["removed"]]
    if not cands:
        state["stopped"] = "no candidates left"
        return
    accs = {c: accuracy(sorted(state["removed"] + [c])) for c in cands}
    best = max(cands, key=lambda c: (accs[c], -rank.get(c, 10 ** 6)))
    if depth == 1:
        state["pool"] = [c for c in cands if accs[c] >= pool_frac * base_acc]
    state["removed"] = state["removed"] + [best]
    state["steps"].append({"depth": depth, "chosen": best, "removed": sorted(state["removed"]),
                           "acc": accs[best], "candidates": {str(c): accs[c] for c in cands}})
    if accs[best] < floor:
        state["stopped"] = f"best accuracy {accs[best]:.3f} below {floor}"


class Evaluator:
    """Accuracy of the model with some layers removed, on the calibration problems; cached on disk."""

    def __init__(self, items: list[dict], args, cache_path: Path):
        self.items, self.args, self.path = items, args, cache_path
        self.model = self.tok = self.switch = None
        self.texts = None
        ids = [it["id"] for it in items]
        data = [[it["id"], it["question"], it["answer"]] for it in items]
        self.meta = {cond: {"cache_version": CACHE_VERSION, "model": args.model,
                            "model_revision": revision_for(args.model), "condition": cond,
                            "prompt_sha": _sha(prompts.cot("{question}")), "max_new_tokens": prompts.CONDITIONS[cond][0],
                            "extra_tokens": EXTRA_TOKENS if cond == "cot_calc_fast" else 0, "decoding": "greedy",
                            "calculator_format": CALCULATOR_FORMAT if cond == "cot_calc_fast" else None,
                            "engine": "single-pass" if cond == "cot_calc_fast" else "generate",
                            "scorer": SCORER_VERSION, "batch_size": getattr(args, "batch_size", None),
                            "ids_sha": _sha(ids), "data_sha": _sha(data)} for cond in set(METHODS.values())}
        self.cache: dict[tuple, dict] = {}
        stale = []
        for r in self._read_cache():
            if r.get("meta") == self.meta.get(r.get("condition")):
                self.cache[(r["condition"], tuple(r["removed"]))] = r
            else:
                stale.append(r)
        if stale:
            want = self.meta.get(stale[0].get("condition"), {})
            have = stale[0].get("meta") or {}
            diff = {k: (have.get(k), want.get(k)) for k in set(have) | set(want) if have.get(k) != want.get(k)}
            raise SystemExit(f"{cache_path} holds {len(stale)} evaluations made with other settings "
                             f"(saved, now: {json.dumps(diff, default=str)[:400]}). They are not reused or "
                             f"mixed in: start a new search with another --out directory.")
        print(f"{len(self.cache)} saved evaluations reused", flush=True)

    def _read_cache(self) -> list[dict]:
        """The saved evaluations. A cut-off last line (no newline) is moved to evals.fragments.txt first."""
        if not self.path.exists():
            return []
        raw = self.path.read_text(encoding="utf-8")
        if raw and not raw.endswith("\n"):
            keep, fragment = raw[: raw.rfind("\n") + 1], raw[raw.rfind("\n") + 1:]
            with open(self.path.with_name("evals.fragments.txt"), "a", encoding="utf-8") as f:
                f.write(fragment + "\n")
            self.path.write_text(keep, encoding="utf-8")
            print(f"moved a cut-off line of {self.path.name} to evals.fragments.txt", flush=True)
            raw = keep
        out = []
        for k, line in enumerate(raw.splitlines()):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                raise SystemExit(f"{self.path}: line {k + 1} is not valid JSON; repair or move the file") from None
        return out

    def _load(self):
        from rorc.model import LayerSwitch, chat_prompt, load_model, load_tokenizer

        self.tok = load_tokenizer(self.args.model)
        self.model = load_model(self.args.model)
        self.switch = LayerSwitch(self.model)
        self.texts = [chat_prompt(self.tok, prompts.cot(it["question"])) for it in self.items]

    def __call__(self, cond: str, removed: list[int]) -> dict:
        key = (cond, tuple(sorted(removed)))
        if key in self.cache:
            return self.cache[key]
        if self.model is None:
            self._load()
        from rorc.generate import generate, generate_calc_single_pass

        self.switch.apply(list(key[1]))
        cap = prompts.CONDITIONS[cond][0]
        t0 = time.perf_counter()
        if cond == "cot":
            gens = generate(self.model, self.tok, self.texts, cap, self.args.batch_size)
        else:
            gens = generate_calc_single_pass(self.model, self.tok, self.texts, cap, self.args.batch_size)
        seconds = time.perf_counter() - t0
        preds = [extract_answer(g["text"])[0] for g in gens]
        correct = [int(answer_correct(p, it["answer"])) for p, it in zip(preds, self.items)]
        responses = save_responses(self.path.parent / "responses" / cond / f"{layers_key(key[1])}.jsonl.gz",
                                   self.items, gens, preds, correct)
        rec = {"condition": cond, "removed": list(key[1]), "acc": sum(correct) / len(correct), "n": len(correct),
               "correct": correct, "hit_cap_rate": sum(g["hit_cap"] for g in gens) / len(gens),
               "hit_total_cap_rate": (sum(g["hit_total_cap"] for g in gens) / len(gens)) if "hit_total_cap" in gens[0] else None,
               "mean_new_tokens": sum(g["n_new_tokens"] for g in gens) / len(gens),
               "mean_calculator_calls": (sum(len(g["calls"]) for g in gens) / len(gens)) if "calls" in gens[0] else None,
               "responses": str(responses.relative_to(self.path.parent)), "seconds": seconds, "meta": self.meta[cond]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.cache[key] = rec
        print(f"  [{cond}] removed {list(key[1])}: acc {rec['acc']:.3f}, hit cap {rec['hit_cap_rate']:.2f} "
              f"({seconds:.0f}s)", flush=True)
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", default="tale,tool")
    ap.add_argument("--max-depth", type=int, default=10)
    ap.add_argument("--candidates", default="1-27")
    ap.add_argument("--pool-frac", type=float, default=0.25)
    ap.add_argument("--floor", type=float, default=0.10)
    ap.add_argument("--n-cal", type=int, default=N_CALIBRATION)
    ap.add_argument("--cal-seed", type=int, default=CALIBRATION_SEED)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--order", default=str(ROOT / "results" / "layers" / "order.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "search"))
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        ap.error(f"unknown methods {bad}; choose from {list(METHODS)}")
    candidates = parse_layers(args.candidates)
    order = json.loads(Path(args.order).read_text())["order"]
    rank = {layer: i for i, layer in enumerate(order)}
    items = list(load_calibration_problems(args.n_cal, args.cal_seed).values())
    out = Path(args.out)
    evaluate = Evaluator(items, args, out / "evals.jsonl")
    print(f"{len(items)} calibration problems (GSM8K train); candidates {candidates}; methods {methods}", flush=True)

    base = {m: evaluate(METHODS[m], [])["acc"] for m in methods}
    states = {m: new_state(candidates) for m in methods}

    def save():
        write_json(out / "paths.json", {
            "model": args.model, "model_revision": revision_for(args.model),
            "calibration": {"source": "GSM8K train", "n": len(items), "seed": args.cal_seed,
                            "ids": [it["id"] for it in items]},
            "settings": {k: v for k, v in vars(args).items() if k not in ("out", "order")},
            "baseline": {m: base[m] for m in methods},
            "methods": {m: {"condition": METHODS[m], **states[m]} for m in methods}})

    for depth in range(1, args.max_depth + 1):
        for m in methods:  # interleaved, so an interrupted run leaves both methods equally far
            if states[m]["stopped"]:
                continue
            print(f"[{m}] depth {depth}: removed so far {states[m]['removed']}", flush=True)
            greedy_step(states[m], depth, lambda removed, c=METHODS[m]: evaluate(c, removed)["acc"], base[m],
                        args.pool_frac, args.floor, rank)
            if states[m]["steps"] and states[m]["steps"][-1]["depth"] == depth:
                st = states[m]["steps"][-1]
                print(f"[{m}] depth {depth}: remove {st['chosen']} -> {st['removed']}, accuracy {st['acc']:.3f}",
                      flush=True)
            save()
    save()
    print("\nchosen layers (calibration accuracy):")
    for m in methods:
        print(f"  {m:5s} base {base[m]:.3f}: " + ", ".join(f"{s['chosen']} ({s['acc']:.2f})" for s in states[m]["steps"]))
    print("done")


if __name__ == "__main__":
    main()
