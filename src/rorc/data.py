"""Datasets, pinned to fixed Hugging Face revisions, and the fixed dev/test split.

Problems are identified by their GSM8K test index ("gsm8k-<i>"). Three sources are joined on it:
  * GSM8K test (Cobbe et al. 2021, MIT): question and gold answer.
  * Disentangled GSM8K (Cheng et al. 2025): the gold numerical expression for each problem, in the
    same order as GSM8K test. No licence is stated, so the dataset is downloaded at run time; our result files keep only the
    expression of each problem they use.
  * GSM-Hard v2 (Gao et al. 2023, MIT): the same problems with much larger numbers. Its rows are NOT
    in GSM8K order, so each one is matched to its GSM8K original by comparing number-masked text.
"""
from __future__ import annotations

import difflib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .calculator import CalcError, evaluate_expression
from .parse import answer_correct

ROOT = Path(__file__).resolve().parents[2]
SPLIT_FILE = ROOT / "data" / "splits.json"

SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "gsm8k_train": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/train-00000-of-00001.parquet"),
    "dgsm8k": ("Disentangled-Math-Reasoning/disentangled-gsm8k", "82ca33228735f8406bdde25f57f21cf5f967b80c",
               "data/test-00000-of-00001.parquet"),
    "gsmhard": ("reasoning-machines/gsm-hard", "960448f73503112d4226baeb8eb41d3fb5ae2506", "gsmhardv2.jsonl"),
    "wikitext_train": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
                       "wikitext-2-raw-v1/train-00000-of-00001.parquet"),
    "wikitext_test": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
                      "wikitext-2-raw-v1/test-00000-of-00001.parquet"),
}
N_DEV = 100
SPLIT_SEED = 0
# Confirmation set: GSM8K *train* problems, never used for prompt design, layer selection or probing.
N_CONFIRM = 500
CONFIRM_SEED = 1
# Calibration set for the layer search (E8): other GSM8K train problems, disjoint from the confirmation set.
N_CALIBRATION = 200
CALIBRATION_SEED = 2
MATCH_MIN_RATIO = 0.9


def source_path(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    repo, rev, filename = SOURCES[name]
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev))


def _mask_numbers(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("$", "")
    return re.sub(r"\s+", " ", re.sub(r"\d[\d,.]*", "#", text)).strip()


def match_to_originals(variants: list[str], originals: list[str], min_ratio: float = MATCH_MIN_RATIO) -> list[int | None]:
    """For each variant question, the index of the original it was made from, or None if unsure.

    Exact matches of the number-masked text are taken first; the rest use the best fuzzy match
    and are kept only if the similarity ratio is at least ``min_ratio``. An original can be used
    at most once.
    """
    masked = [_mask_numbers(q) for q in originals]
    exact = defaultdict(list)
    for i, m in enumerate(masked):
        exact[m].append(i)
    out: list[int | None] = []
    used: set[int] = set()
    pending = []
    for j, v in enumerate(variants):
        mv = _mask_numbers(v)
        hits = [i for i in exact.get(mv, []) if i not in used]
        if len(hits) == 1:
            out.append(hits[0])
            used.add(hits[0])
        else:
            out.append(None)
            pending.append((j, mv))
    for j, mv in pending:
        best, best_ratio = None, 0.0
        for i, mo in enumerate(masked):
            if i in used:
                continue
            sm = difflib.SequenceMatcher(None, mv, mo)
            if sm.quick_ratio() < min_ratio:
                continue
            r = sm.ratio()
            if r > best_ratio:
                best, best_ratio = i, r
        if best is not None and best_ratio >= min_ratio:
            out[j] = best
            used.add(best)
    return out


def _gold_expr_ok(expr: str, answer: float) -> bool:
    try:
        return answer_correct(evaluate_expression(expr), answer)
    except CalcError:
        return False


def load_problems() -> dict[str, dict]:
    """All 1,319 GSM8K test problems with their gold expression and (if matched) GSM-Hard version."""
    g = pd.read_parquet(source_path("gsm8k"))
    d = pd.read_parquet(source_path("dgsm8k"))
    if len(g) != len(d):
        raise ValueError(f"GSM8K ({len(g)}) and disentangled GSM8K ({len(d)}) differ in length")
    same = float(np.mean(g["question"].values == d["question"].values))
    if same < 0.99:
        raise ValueError(f"disentangled GSM8K is not aligned with GSM8K test ({same:.1%} identical questions)")
    hard = [json.loads(line) for line in source_path("gsmhard").read_text(encoding="utf-8").splitlines() if line.strip()]
    hard_idx = match_to_originals([h["input"] for h in hard], list(g["question"]))
    hard_by_orig = {i: h for i, h in zip(hard_idx, hard) if i is not None}

    problems = {}
    for i, (q, a) in enumerate(zip(g["question"], g["answer"])):
        answer = float(a.split("####")[-1].strip().replace(",", ""))
        expr = d["numerical_abstraction_answer"].iloc[i].strip()
        h = hard_by_orig.get(i)
        problems[f"gsm8k-{i}"] = {
            "id": f"gsm8k-{i}", "index": i, "question": q, "answer": answer,
            "gold_expr": expr, "gold_expr_ok": _gold_expr_ok(expr, answer),
            "n_steps": int(d["n_steps"].iloc[i]),
            "hard_question": h["input"] if h else None,
            "hard_answer": float(h["target"]) if h else None,
        }
    return problems


def _train_problems(g: pd.DataFrame, idx: list[int]) -> dict[str, dict]:
    return {f"train-{i}": {"id": f"train-{i}", "index": i, "question": g["question"].iloc[i],
                           "answer": float(g["answer"].iloc[i].split("####")[-1].strip().replace(",", "")),
                           "gold_expr": None, "gold_expr_ok": False, "n_steps": None,
                           "hard_question": None, "hard_answer": None} for i in idx}


def _confirm_indices(n_rows: int, n: int = N_CONFIRM, seed: int = CONFIRM_SEED) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_rows, size=n, replace=False).tolist())


def load_confirm_problems(n: int = N_CONFIRM, seed: int = CONFIRM_SEED) -> dict[str, dict]:
    """A fixed random sample of GSM8K train problems ("train-<i>"), for confirming frozen findings.

    GSM8K only: there is no GSM-Hard or gold-expression version of the train split.
    """
    g = pd.read_parquet(source_path("gsm8k_train"))
    return _train_problems(g, _confirm_indices(len(g), n, seed))


def load_calibration_problems(n: int = N_CALIBRATION, seed: int = CALIBRATION_SEED) -> dict[str, dict]:
    """GSM8K train problems for choosing layers in the search (E8), none of them in the confirmation set."""
    g = pd.read_parquet(source_path("gsm8k_train"))
    confirm = set(_confirm_indices(len(g)))
    pool = [i for i in range(len(g)) if i not in confirm]
    rng = np.random.default_rng(seed)
    return _train_problems(g, sorted(int(x) for x in rng.choice(pool, size=n, replace=False)))


def make_split(ids: list[str], n_dev: int = N_DEV, seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    dev = sorted(rng.choice(sorted(ids, key=lambda s: int(s.split("-")[1])), size=n_dev, replace=False).tolist(),
                 key=lambda s: int(s.split("-")[1]))
    dev_set = set(dev)
    test = [i for i in sorted(ids, key=lambda s: int(s.split("-")[1])) if i not in dev_set]
    return {"seed": seed, "dev": dev, "test": test}


def load_split(problems: dict[str, dict]) -> dict[str, list[str]]:
    """The fixed dev/test split, created once and then read from data/splits.json."""
    if SPLIT_FILE.exists():
        split = json.loads(SPLIT_FILE.read_text())
    else:
        split = make_split(list(problems))
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(split, indent=1) + "\n")
    missing = [i for i in split["dev"] + split["test"] if i not in problems]
    if missing:
        raise ValueError(f"{len(missing)} split ids not in the problem set, e.g. {missing[:3]}")
    return split


def wikitext(split: str) -> str:
    """WikiText-2 (raw) as one string, joined as in the Hugging Face perplexity guide."""
    df = pd.read_parquet(source_path(f"wikitext_{split}"))
    return "\n\n".join(df["text"].tolist())
