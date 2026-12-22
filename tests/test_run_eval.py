"""The expr -> own_compute pipeline of scripts/run_eval.py, with scripted model outputs instead of a model."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_eval", ROOT / "scripts" / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)

ITEMS = [
    {"id": "gsm8k-0", "question": "Q0", "gold": 18.0},  # right expression, model computes it right
    {"id": "gsm8k-1", "question": "Q1", "gold": 30.0},  # right expression, model miscomputes it
    {"id": "gsm8k-2", "question": "Q2", "gold": 10.0},  # wrong expression
    {"id": "gsm8k-3", "question": "Q3", "gold": 5.0},   # bare number (no operation)
    {"id": "gsm8k-4", "question": "Q4", "gold": 7.0},   # no expression at all
]
EXPR_OUT = ["\\boxed{(16 - 3 - 4) \\times 2}", "\\boxed{5 * 6}", "\\boxed{2 + 2}", "\\boxed{5}", "I am not sure."]
COMPUTE_OUT = {"(16 - 3 - 4) \\times 2": "9 * 2 = 18, so \\boxed{18}", "5 * 6": "5 * 6 = 35 \\boxed{35}",
               "2 + 2": "\\boxed{4}"}


def fake_generate(responses):
    def gen(model, tok, prompts, cap, batch_size):
        return [{"text": responses(p), "n_new_tokens": 5, "hit_cap": False} for p in prompts]
    return gen


def test_expr_then_own_compute(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "chat_prompt", lambda tok, messages: messages[0]["content"])
    args = SimpleNamespace(batch_size=8)

    by_q = dict(zip([f"Q{i}" for i in range(5)], EXPR_OUT))
    monkeypatch.setattr(run_eval, "generate", fake_generate(lambda p: by_q[p.split("\n")[0]]))
    expr_rows = run_eval.run_condition("expr_cot", "gsm8k", ITEMS, None, None, args, tmp_path)
    for r in expr_rows:
        r.pop("_seconds"), r.pop("_tokens")
    run_eval.write_jsonl(tmp_path / "expr_cot_gsm8k.jsonl", expr_rows)
    got = {r["id"]: r for r in expr_rows}
    assert got["gsm8k-0"]["formulation_correct"] and got["gsm8k-0"]["calc_value"] == 18.0
    assert got["gsm8k-1"]["formulation_correct"]
    assert not got["gsm8k-2"]["formulation_correct"] and got["gsm8k-2"]["calc_value"] == 4.0
    assert got["gsm8k-3"]["formulation_correct"] and not got["gsm8k-3"]["has_operator"]
    assert got["gsm8k-4"]["calc_value"] is None and not got["gsm8k-4"]["formulation_correct"]

    def answer(prompt):
        expr = prompt.removeprefix("What is the value of ").split("?\n")[0]
        return COMPUTE_OUT[expr]
    monkeypatch.setattr(run_eval, "generate", fake_generate(answer))
    rows = {r["id"]: r for r in run_eval.run_condition("own_compute", "gsm8k", ITEMS, None, None, args, tmp_path)}
    assert rows["gsm8k-0"]["model_correct"] and rows["gsm8k-0"]["calc_correct"]
    assert not rows["gsm8k-1"]["model_correct"] and rows["gsm8k-1"]["calc_correct"]
    assert not rows["gsm8k-1"]["model_matches_calc"]
    assert not rows["gsm8k-2"]["calc_correct"] and rows["gsm8k-2"]["model_matches_calc"]
    assert rows["gsm8k-3"]["skipped"] == "no operation" and rows["gsm8k-3"]["model_correct"]
    assert rows["gsm8k-4"]["skipped"] == "invalid expression" and not rows["gsm8k-4"]["model_correct"]

    s = run_eval.summarize(list(rows.values()), "own_compute")
    assert s["calculator_branch"]["acc"] == 0.6 and s["model_branch"]["acc"] == 0.4
    assert s["model_branch_on_correct_expressions"]["acc"] == 0.5  # ids 0 and 1


def test_foreign_numbers():
    q = "Janet's ducks lay 16 eggs per day. She eats three and bakes with four. She sells the rest for $2 each."
    assert run_eval.foreign_numbers("(16 - 3 - 4) * 2", q) == []
    assert run_eval.foreign_numbers("9 * 2", q) == [9.0]
    assert run_eval.foreign_numbers("\\frac{16}{2}", q) == []
    assert run_eval.foreign_numbers(None, q) is None


def test_resume_requires_matching_settings(tmp_path):
    ids = ["gsm8k-0", "gsm8k-1"]
    meta = run_eval.run_meta("d1", [16], "cot_calc", "gsm8k", "test", None, run_eval.MODEL_ID, ids)
    assert run_eval.saved_status(tmp_path, "cot_calc", "gsm8k", meta, ids) == "missing"
    run_eval.write_jsonl(tmp_path / "cot_calc_gsm8k.jsonl", [{"id": i} for i in ids])
    assert run_eval.saved_status(tmp_path, "cot_calc", "gsm8k", meta, ids).startswith("incomplete")
    run_eval.write_json(tmp_path / "cot_calc_gsm8k.summary.json", {"n": 2})
    assert run_eval.saved_status(tmp_path, "cot_calc", "gsm8k", meta, ids).startswith("no saved settings")
    run_eval.write_json(tmp_path / "cot_calc_gsm8k.summary.json", {"n": 2, "meta": meta})
    assert run_eval.saved_status(tmp_path, "cot_calc", "gsm8k", meta, ids) == "ok"
    for change in ({"removed": [15]}, {"calculator_format": "v1-4-decimals"}, {"max_new_tokens": 256},
                   {"model_revision": "other"}, {"prompt_sha": "x"}):
        assert run_eval.saved_status(tmp_path, "cot_calc", "gsm8k", {**meta, **change}, ids).startswith("settings differ")
    other = ["gsm8k-0", "gsm8k-2"]
    meta2 = run_eval.run_meta("d1", [16], "cot_calc", "gsm8k", "test", None, run_eval.MODEL_ID, other)
    assert run_eval.saved_status(tmp_path, "cot_calc", "gsm8k", meta2, other).startswith("settings differ")  # ids hash


def test_rescore_own_compute_follows_expressions():
    source = {"a": {"expression": "2 + 3 = 6", "calc_value": None, "has_operator": True, "formulation_correct": False},
              "b": {"expression": "5", "calc_value": 5.0, "has_operator": False, "formulation_correct": True},
              "c": {"expression": "9 * 2", "calc_value": 18.0, "has_operator": True, "formulation_correct": True}}
    gen = {"n_new_tokens": 5, "hit_cap": False}
    rows = [{"id": "a", "gold": 5.0, "response": "\\boxed{5}", **gen}, {"id": "b", "gold": 5.0, "skipped": "no operation"},
            {"id": "c", "gold": 18.0, "response": "9 * 2 = 18 \\boxed{18}", **gen}]
    assert run_eval.rescore_own_compute(rows, source) == 0
    a, b, c = rows
    assert a["skipped"] == "invalid expression" and not a["model_correct"]
    assert b["model_correct"] and b["model_matches_calc"]
    assert c["model_correct"] and c["model_matches_calc"] and "skipped" not in c
    s = run_eval.summarize(rows, "own_compute")
    assert s["model_matches_calculator"]["n"] == 1  # only the row the model actually computed


GOLD_ITEMS = [
    {"id": "gsm8k-0", "question": "Q0", "gold": 18.0, "gold_expr": "(16 - 3 - 4) * 2", "gold_expr_ok": True},
    {"id": "gsm8k-1", "question": "Q1", "gold": 225.0, "gold_expr": "2*70 + (70 + 15)", "gold_expr_ok": True},
    {"id": "gsm8k-2", "question": "Q2", "gold": 8.0, "gold_expr": "2**3", "gold_expr_ok": True},
    {"id": "gsm8k-3", "question": "Q3", "gold": 1.0, "gold_expr": "broken", "gold_expr_ok": False},
]


def test_gold_sched_runs_the_schedule_and_scores_it(tmp_path, monkeypatch):
    # the chat prompt ends where the assistant's answer starts, on a new line
    monkeypatch.setattr(run_eval, "chat_prompt", lambda tok, messages: messages[0]["content"] + "\n")

    def values(prompt):
        op = prompt.split("\n")[-1].removesuffix(" =")
        return " 150" if op == "2 * 70" else " " + str(eval(op))
    monkeypatch.setattr(run_eval, "generate", fake_generate(values))
    args = SimpleNamespace(batch_size=8)
    rows = {r["id"]: r for r in run_eval.run_condition("gold_sched", "gsm8k", GOLD_ITEMS, None, None, args, tmp_path)}
    assert set(rows) == {"gsm8k-0", "gsm8k-1", "gsm8k-2"}  # no gold expression, no item
    assert rows["gsm8k-0"]["correct"] and rows["gsm8k-0"]["final_correct"] and rows["gsm8k-0"]["pred"] == 18.0
    assert rows["gsm8k-0"]["response"] == "16 - 3 = 13\n13 - 4 = 9\n9 * 2 = 18"
    assert not rows["gsm8k-1"]["correct"] and rows["gsm8k-1"]["pred"] == 235.0  # 150 + 85, error carried
    assert [s["correct"] for s in rows["gsm8k-1"]["steps"]] == [False, True, True]
    assert rows["gsm8k-2"]["skipped"].startswith("unsupported") and not rows["gsm8k-2"]["correct"]
    before = {k: (r["correct"], r["pred"], r["final_correct"]) for k, r in rows.items()}
    for r in rows.values():  # re-scoring a saved row gives the same result
        run_eval.score("gold_sched", r)
    assert before == {k: (r["correct"], r["pred"], r["final_correct"]) for k, r in rows.items()}
    s = run_eval.summarize(list(rows.values()), "gold_sched")
    assert abs(s["accuracy"]["acc"] - 1 / 3) < 1e-9 and s["skipped"] == 1 and s["step_accuracy"] == 5 / 6
    # tokens are counted per problem (3 operations x 5 tokens), not all credited to the first problem
    assert [rows[k]["n_new_tokens"] for k in ("gsm8k-0", "gsm8k-1")] == [15, 15]
    assert not any(r.get("hit_cap") for r in rows.values()) and s["steps_at_cap_rate"] == 0
    assert s["failed_by_reason"] == {} and s["mean_new_tokens"] == 15
    meta = run_eval.run_meta("d1", [16], "gold_sched", "gsm8k", "dev", None, run_eval.MODEL_ID, ["gsm8k-0"],
                             step_tokens=32)
    assert meta["step_tokens"] == 32 and meta["scheduler"] == run_eval.SCHEDULER_VERSION


def test_overwrite_moves_old_results_aside(tmp_path):
    (tmp_path / "cot_gsm8k.jsonl").write_text("old\n")
    (tmp_path / "cot_gsm8k.summary.json").write_text("{}")
    run_eval.keep_replaced(tmp_path, "cot_gsm8k")
    assert not (tmp_path / "cot_gsm8k.jsonl").exists() and not (tmp_path / "cot_gsm8k.summary.json").exists()
    moved = sorted(p.name for p in (tmp_path / "replaced").iterdir())
    assert len(moved) == 2 and all(m.startswith("cot_gsm8k.") for m in moved)
    assert moved[0].endswith(".jsonl") and moved[1].endswith(".summary.json")
    assert (tmp_path / "replaced" / moved[0]).read_text() == "old\n"
    run_eval.keep_replaced(tmp_path, "cot_gsm8k")  # nothing to move: no error


def test_new_calculator_conditions_use_their_engines_and_prompts(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "chat_prompt", lambda tok, messages: messages[0]["content"])
    seen = {}

    def fake_loop(model, tok, prompts, cap, batch_size, inject=True):
        seen["loop"] = (prompts, inject)
        return [{"text": "\\boxed{18}", "n_new_tokens": 3, "hit_cap": False, "rounds": 2, "calls": [{}],
                 "max_rounds": False} for _ in prompts]

    def fake_fast(model, tok, prompts, cap, batch_size):
        seen["fast"] = prompts
        return [{"text": "\\boxed{18}", "n_new_tokens": 3, "hit_cap": False, "calls": [{}, {}]} for _ in prompts]
    monkeypatch.setattr(run_eval, "generate_with_calculator", fake_loop)
    monkeypatch.setattr(run_eval, "generate_calc_single_pass", fake_fast)
    args = SimpleNamespace(batch_size=8)
    rows = run_eval.run_condition("gold_compute_calc", "gsm8k", GOLD_ITEMS, None, None, args, tmp_path)
    assert seen["loop"][1] is True and seen["loop"][0][0].startswith("What is the value of (16 - 3 - 4) * 2?")
    assert len(rows) == 3 and rows[0]["correct"] and run_eval.summarize(rows, "gold_compute_calc")["mean_rounds"] == 2
    rows = run_eval.run_condition("cot_calc_fast", "gsm8k", GOLD_ITEMS, None, None, args, tmp_path)
    assert seen["fast"][0].startswith("Q0\n\nPlease reason step by step") and len(rows) == 4
    s = run_eval.summarize(rows, "cot_calc_fast")
    assert s["mean_calculator_calls"] == 2 and "mean_rounds" not in s
    meta = run_eval.run_meta("d1", [16], "cot_calc_fast", "gsm8k", "test", None, run_eval.MODEL_ID, ["gsm8k-0"])
    assert meta["engine"] == "single-pass" and meta["calculator_format"] == run_eval.CALCULATOR_FORMAT
    assert run_eval.run_meta("d1", [16], "cot_calc", "gsm8k", "test", None, run_eval.MODEL_ID, ["gsm8k-0"]).get("engine") is None
