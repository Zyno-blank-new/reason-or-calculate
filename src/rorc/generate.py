"""Greedy batched generation that also records output length, whether the length cap was hit, and time."""
from __future__ import annotations

import time

import torch


def stop_token_ids(model, tok) -> set[int]:
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, (list, tuple)) else [ids] if ids is not None else [])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[dict]:
    """Return one dict per prompt, in input order: text, n_new_tokens, hit_cap, batch_seconds.

    Prompts are sorted by length before batching to reduce padding. ``hit_cap`` means the model
    produced ``max_new_tokens`` tokens without a stop token, so the answer was cut off.
    """
    stops = stop_token_ids(model, tok)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        new = gen[:, enc["input_ids"].shape[1]:].tolist()
        for row, i in zip(new, idx):
            n_tokens = next((k for k, t in enumerate(row) if t in stops), len(row))
            out[i] = {
                "text": tok.decode(row[:n_tokens], skip_special_tokens=True).strip(),
                "n_new_tokens": n_tokens,
                "hit_cap": n_tokens >= max_new_tokens,
                "batch_seconds": seconds,
                "batch_size": len(idx),
            }
    return out  # type: ignore[return-value]


# --- generation with a calculator inside the chain of thought ------------------------------------

_EQ_MASKS: dict = {}


def _equals_mask(model, tok) -> torch.Tensor:
    """Boolean vector over the vocabulary: True for tokens whose text contains '='."""
    key = (id(tok), model.device)
    if key not in _EQ_MASKS:
        size = max(len(tok), getattr(model.config, "vocab_size", 0) or 0)
        mask = torch.zeros(size, dtype=torch.bool)
        for i, piece in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))):
            if piece and "=" in piece:
                mask[i] = True
        _EQ_MASKS[key] = mask.to(model.device)
    return _EQ_MASKS[key]


class _StopAfterEquals:
    """Stopping criterion: a sequence stops right after it generates a token containing '='."""

    def __init__(self, mask: torch.Tensor):
        self.mask = mask

    def __call__(self, input_ids, scores, **kwargs):
        return self.mask[input_ids[:, -1]]


@torch.no_grad()
def _model_round(model, tok, prompts: list[str], budgets: list[int], batch_size: int) -> list[dict]:
    """Continue every prompt until it writes '=', stops, or uses its token budget.

    Returns per prompt: the new text (cut right after the last '=' when it stopped there), the number
    of generated tokens, and why it stopped: 'eq', 'eos' or 'cap'.
    """
    from transformers import StoppingCriteriaList

    stops = stop_token_ids(model, tok)
    mask = _equals_mask(model, tok)
    criteria = StoppingCriteriaList([_StopAfterEquals(mask)])
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        cap = max(budgets[i] for i in idx)
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        gen = model.generate(**enc, max_new_tokens=cap, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id, stopping_criteria=criteria)
        for row, i in zip(gen[:, enc["input_ids"].shape[1]:].tolist(), idx):
            n = next((k for k, t in enumerate(row) if t in stops), len(row))
            if n > budgets[i]:  # the batch ran longer than this prompt's remaining budget
                n, why = budgets[i], "cap"
            elif n > 0 and mask[row[n - 1]]:  # stopped by the '=' criterion (no EOS can follow it)
                why = "eq"
            elif n < len(row):
                why = "eos"
            else:
                why = "cap"
            text = tok.decode(row[:n], skip_special_tokens=True)
            if why == "eq":
                text = text[: text.rfind("=") + 1]
            out[i] = {"text": text, "n_tokens": n, "stop": why}
    return out  # type: ignore[return-value]


def generate_with_calculator(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int,
                             inject: bool = True, max_rounds: int | None = None, round_fn=None) -> list[dict]:
    """Greedy generation that pauses at every '='; with ``inject`` the calculator writes the value.

    When the text before a pause ends in arithmetic (``16 - 3 - 4 =``), the exact value is appended
    (`` 9``) and generation resumes from there, so the model never does that arithmetic itself. With
    ``inject=False`` the same pause-and-resume loop runs without the calculator (the control
    condition): any difference between the two is the calculator's effect alone.

    ``max_new_tokens`` counts tokens the model generated (not inserted values). ``round_fn`` replaces
    the model in tests: ``round_fn(prompts, budgets) -> [{"text", "n_tokens", "stop"}]``.
    """
    if max_rounds is None:  # every round generates at least one token, so the budget bounds the rounds
        max_rounds = max_new_tokens + 1
    if round_fn is None:
        def round_fn(ps, budgets):
            return _model_round(model, tok, ps, budgets, batch_size)
    from .stepcalc import calculator_call

    states = [{"text": "", "n_new_tokens": 0, "calls": [], "rounds": 0, "hit_cap": False, "done": False}
              for _ in prompts]
    while True:
        active = [i for i, s in enumerate(states) if not s["done"]]
        if not active:
            break
        results = round_fn([prompts[i] + states[i]["text"] for i in active],
                           [max_new_tokens - states[i]["n_new_tokens"] for i in active])
        for i, r in zip(active, results):
            s = states[i]
            s["text"] += r["text"]
            s["n_new_tokens"] += r["n_tokens"]
            s["rounds"] += 1
            out_of_tokens = s["n_new_tokens"] >= max_new_tokens
            if r["stop"] == "eq" and not out_of_tokens and s["rounds"] < max_rounds:
                call = calculator_call(s["text"]) if inject else None
                if call:
                    s["text"] += " " + call["value"]
                    s["calls"].append(call)
                continue
            s["done"] = True
            s["hit_cap"] = r["stop"] == "cap" or out_of_tokens
            s["max_rounds"] = s["rounds"] >= max_rounds and r["stop"] == "eq"
    return [{"text": s["text"].strip(), "n_new_tokens": s["n_new_tokens"], "hit_cap": s["hit_cap"],
             "rounds": s["rounds"], "calls": s["calls"], "max_rounds": s.get("max_rounds", False)}
            for s in states]


# --- the same calculator in a single generate() call ---------------------------------------------

EXTRA_TOKENS = 256  # room for the calculator's tokens on top of the model's own budget

class CalculatorWriter:
    """Logits processor that lets a calculator write values into the text during one generate() call.

    After the model writes a token that ends in '=' (spaces or tabs allowed after it), the processor
    computes the arithmetic in front of it with ``calculator_call`` and forces the tokens of the value on
    the next steps; the model then continues from the value, with its KV cache. It is about three times
    faster than ``generate_with_calculator`` (2.5-3.3x on the test set), but it is a variant of that calculator, not a copy: it fires
    on fewer tokens. A token with anything other than spaces after its '=' (such as '=$', '=\\n' or
    '=\\') is left alone here, while the round-based version cuts it off at the '=' and inserts the value.
    So the two can differ in how many values they write (scripts/compare_engines.py compares them); E8
    uses this engine for every method and baseline.

    ``max_model_tokens`` counts only tokens the model chose; when a row reaches it, the processor
    forces the end-of-turn token (the row hit the length cap).
    """

    def __init__(self, tok, prompt_len: int, n_rows: int, eq_mask: torch.Tensor, stops: set[int],
                 eos_id: int, max_model_tokens: int, calculator=None):
        from .stepcalc import calculator_call

        self.tok, self.prompt_len = tok, prompt_len
        self.calculator = calculator or calculator_call
        self.eq = eq_mask.tolist()
        self.stops, self.eos_id, self.cap = stops, eos_id, max_model_tokens
        self.queue: list[list[int]] = [[] for _ in range(n_rows)]
        self.forced = [False] * n_rows      # was the previous token written by the processor?
        self.model_tokens = [0] * n_rows    # tokens the model chose, counted one step late
        self.written = [0] * n_rows         # calculator tokens inserted
        self.done = [False] * n_rows
        self.capped = [False] * n_rows
        self.calls: list[list[dict]] = [[] for _ in range(n_rows)]

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1] - self.prompt_len  # tokens generated so far
        last = input_ids[:, -1].tolist()
        rows, toks = [], []
        for b, prev in enumerate(last):
            if self.done[b]:
                continue
            if t > 0:
                if prev in self.stops:
                    self.done[b] = True
                    continue
                if not self.forced[b]:
                    self.model_tokens[b] += 1
            nxt = None
            if self.queue[b]:
                nxt = self.queue[b].pop(0)
                self.written[b] += 1
            elif self.model_tokens[b] >= self.cap:
                nxt, self.capped[b] = self.eos_id, True
            elif t > 0 and not self.forced[b] and prev < len(self.eq) and self.eq[prev]:
                nxt = self._value_tokens(b, input_ids[b, self.prompt_len:])
            self.forced[b] = nxt is not None
            if nxt is not None:
                rows.append(b)
                toks.append(nxt)
        if rows:
            idx = torch.tensor(rows, device=scores.device)
            scores[idx] = float("-inf")
            scores[idx, torch.tensor(toks, device=scores.device)] = 0.0
        return scores

    def _value_tokens(self, b: int, generated: torch.Tensor) -> int | None:
        """Queue the value's tokens if the text ends in '<arithmetic> ='; return the first one."""
        text = self.tok.decode(generated.tolist(), skip_special_tokens=True)
        stripped = text.rstrip(" \t")
        if not stripped.endswith("="):
            return None
        call = self.calculator(stripped)
        if not call:
            return None
        ids = self.tok.encode((" " if stripped == text else "") + call["value"], add_special_tokens=False)
        self.calls[b].append(call)
        self.queue[b] = ids[1:]
        self.written[b] += 1
        return ids[0]


@torch.no_grad()
def generate_calc_single_pass(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int,
                              extra_tokens: int = EXTRA_TOKENS, inject: bool = True) -> list[dict]:
    """Greedy generation in which a calculator writes the value after every '<arithmetic> ='.

    Budget: at most ``max_new_tokens`` tokens chosen by the model, and at most ``max_new_tokens +
    extra_tokens`` tokens in all (the model's and the calculator's), whichever comes first. A row that
    loops (the calculator writes ``100/3`` after every ``100/3 =``) can reach the total first; it is
    then marked ``hit_total_cap``, so a shorter model budget is never silent.

    Output per prompt, as ``generate_with_calculator`` except ``rounds``: text, n_new_tokens (tokens the
    model chose), n_forced_tokens (tokens the calculator wrote), hit_model_cap, hit_total_cap, hit_cap
    (either), calls. With ``inject=False`` this is plain greedy generation (a check of the bookkeeping).
    """
    from transformers import LogitsProcessorList

    stops = stop_token_ids(model, tok)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else tok.eos_token_id
    mask = _equals_mask(model, tok)
    if not inject:
        mask = torch.zeros_like(mask)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        prompt_len = enc["input_ids"].shape[1]
        writer = CalculatorWriter(tok, prompt_len, len(idx), mask, stops, eos_id, max_new_tokens)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(**enc, max_new_tokens=max_new_tokens + extra_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id,
                             logits_processor=LogitsProcessorList([writer]))
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        for b, (row, i) in enumerate(zip(gen[:, prompt_len:].tolist(), idx)):
            n = next((k for k, t in enumerate(row) if t in stops), len(row))
            hit_total = n == len(row) and not writer.capped[b]
            out[i] = {
                "text": tok.decode(row[:n], skip_special_tokens=True).strip(),
                "n_new_tokens": n - writer.written[b],
                "n_forced_tokens": writer.written[b],
                "hit_model_cap": writer.capped[b],
                "hit_total_cap": hit_total,
                "hit_cap": writer.capped[b] or hit_total,
                "calls": writer.calls[b],
                "batch_seconds": seconds,
                "batch_size": len(idx),
            }
    return out  # type: ignore[return-value]
