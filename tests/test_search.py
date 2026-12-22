"""The greedy layer search of E8 (scripts/search_layers.py) and the extra configs of run_eval.py."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


search = load("search_layers")
run_eval = load("run_eval")

COST = {1: 0.5, 2: 0.01, 3: 0.02, 4: 0.03, 5: 0.30, 6: 0.02}  # accuracy lost per removed layer


def acc(removed):
    return 0.8 - sum(COST[layer] for layer in removed)


def test_parse_layers():
    assert search.parse_layers("1-3,5, 7-8") == [1, 2, 3, 5, 7, 8]


def test_greedy_removes_cheapest_layers_and_shrinks_pool():
    state = search.new_state(list(COST))
    rank = {6: 0, 3: 1, 2: 2, 4: 3, 5: 4, 1: 5}
    for depth in (1, 2, 3):
        search.greedy_step(state, depth, acc, 0.8, pool_frac=0.5, floor=0.1, rank=rank)
    assert [s["chosen"] for s in state["steps"]] == [2, 6, 3]  # 3 and 6 tie at depth 2: rank prefers 6
    assert state["steps"][-1]["removed"] == [2, 3, 6]
    assert 1 not in state["pool"]  # alone it kept 0.3 < 0.5 * 0.8
    assert set(state["steps"][1]["candidates"]) == {"3", "4", "5", "6"}


def test_greedy_stops_below_floor_or_without_candidates():
    state = search.new_state([1, 5])
    search.greedy_step(state, 1, acc, 0.8, pool_frac=0.0, floor=0.6, rank={})
    assert state["steps"][0]["chosen"] == 5 and state["stopped"].startswith("best accuracy 0.500")
    search.greedy_step(state, 2, acc, 0.8, pool_frac=0.0, floor=0.6, rank={})
    assert len(state["steps"]) == 1  # a stopped method takes no more steps
    state = search.new_state([2])
    search.greedy_step(state, 1, acc, 0.8, pool_frac=0.0, floor=0.0, rank={})
    search.greedy_step(state, 2, acc, 0.8, pool_frac=0.0, floor=0.0, rank={})
    assert state["stopped"] == "no candidates left"


def test_search_configs_and_random_layers():
    paths = {"methods": {"tale": {"steps": [{"depth": 1, "removed": [3]}, {"depth": 2, "removed": [4, 3]}]},
                         "tool": {"steps": [{"depth": 1, "removed": [3]}, {"depth": 2, "removed": [22, 3]}]}}}
    assert run_eval.search_configs(paths) == [("r3", [3]), ("r3_4", [3, 4]), ("r3", [3]), ("r3_22", [3, 22])]
    assert run_eval.search_configs(paths, "2") == [("r3_4", [3, 4]), ("r3_22", [3, 22])]
    a = run_eval.random_layers(6, 0)
    assert a == run_eval.random_layers(6, 0) and a != run_eval.random_layers(6, 1)
    assert len(set(a)) == 6 and all(1 <= x <= 27 for x in a) and a == sorted(a)


def make_evaluator(path, question="q", batch_size=8):
    from types import SimpleNamespace
    items = [{"id": "train-1", "question": question, "answer": 1.0}]
    return search.Evaluator(items, SimpleNamespace(model="m", batch_size=batch_size), path)


def test_evaluator_moves_a_cut_off_line_aside(tmp_path):
    path = tmp_path / "evals.jsonl"
    ev = make_evaluator(path)
    good = {"condition": "cot", "removed": [3], "acc": 0.5, "meta": ev.meta["cot"]}
    path.write_text(search.json.dumps(good) + "\n" + '{"condition": "cot", "remo')
    ev = make_evaluator(path)
    assert ev("cot", [3])["acc"] == 0.5  # read from the file, no model needed
    assert path.read_text().endswith("\n")  # the next record starts on a line of its own ...
    assert (tmp_path / "evals.fragments.txt").read_text() == '{"condition": "cot", "remo\n'  # ... the fragment is kept


def test_evaluator_refuses_a_cache_made_with_other_settings(tmp_path):
    import pytest
    path = tmp_path / "evals.jsonl"
    ev = make_evaluator(path)
    for changed in ({"batch_size": 256}, {"scorer": "old"}, {"cache_version": 1}):
        path.write_text(search.json.dumps({"condition": "cot", "removed": [3], "acc": 0.5,
                                           "meta": {**ev.meta["cot"], **changed}}) + "\n")
        with pytest.raises(SystemExit, match="other settings"):
            make_evaluator(path)
    # the problems' text is part of the settings, not only their ids
    assert make_evaluator(tmp_path / "b.jsonl", question="q2").meta["cot"]["data_sha"] != ev.meta["cot"]["data_sha"]
    assert make_evaluator(tmp_path / "c.jsonl", batch_size=4).meta["cot"]["batch_size"] == 4


def test_answers_are_saved_for_rescoring(tmp_path):
    import gzip
    items = [{"id": "train-1", "question": "q", "answer": 18.0}]
    gens = [{"text": "so \\boxed{18}", "n_new_tokens": 5, "n_forced_tokens": 2, "hit_cap": False,
             "hit_total_cap": False, "calls": [{"expression": "9 * 2", "value": "18"}]}]
    path = search.save_responses(tmp_path / "responses" / "cot_calc_fast" / "3_27.jsonl.gz", items, gens, [18.0], [1])
    [row] = [search.json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
    assert row["response"] == "so \\boxed{18}" and row["calls"][0]["value"] == "18" and row["correct"] == 1
    assert row["n_forced_tokens"] == 2 and row["gold"] == 18.0
    assert search.layers_key([27, 3]) == "3_27" and search.layers_key([]) == "none"
