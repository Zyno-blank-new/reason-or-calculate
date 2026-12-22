"""Teacher-forced probes: how well a (pruned) model predicts chosen numbers in a fixed correct solution.

The full model's own correct step-by-step answers are fed in unchanged (teacher forcing). At three kinds
of number we read the log-probability the model gives to the correct digit tokens:

* operand  - a number used in an arithmetic step (choosing what to compute: formulation)
* result   - the number written after ``<arithmetic> =`` (computing it: arithmetic)
* answer   - the number in the final ``\\boxed{}``

With ``all_layers`` the logit lens (nostalgebraist, 2020) applies the final norm and the output head to
the hidden state after every block, which shows at what depth each kind of number becomes predictable.
A number's score is the mean log-probability over its digit tokens; ``top1`` means every digit token
is the model's first choice.
"""
from __future__ import annotations

import re
from contextlib import contextmanager

import torch

from .model import get_layers, prune_layers
from .stepcalc import audit_steps

CATEGORIES = ("operand", "result", "answer")


@contextmanager
def layers_removed(model, removed: list[int]):
    """Temporarily remove decoder blocks (original indices); everything is restored on exit."""
    layers = get_layers(model)
    cfg = model.config
    n_hidden, layer_types = cfg.num_hidden_layers, getattr(cfg, "layer_types", None)
    saved_idx = [(m, m.layer_idx) for blk in layers for m in blk.modules() if hasattr(m, "layer_idx")]
    prune_layers(model, list(removed))
    try:
        yield model
    finally:
        model.model.layers = layers
        cfg.num_hidden_layers = n_hidden
        if layer_types is not None:
            cfg.layer_types = layer_types
        for m, idx in saved_idx:
            m.layer_idx = idx
        if hasattr(model, "pruned_from"):
            del model.pruned_from


def token_positions(offsets: list[tuple[int, int]], span: tuple[int, int], text: str) -> list[int]:
    """Indices of the tokens that cover the digits of ``text[span[0]:span[1]]``."""
    a, b = span
    return [i for i, (s, e) in enumerate(offsets)
            if s < b and e > a and re.search(r"\d", text[max(s, a):min(e, b)])]


def _answer_span(text: str, start: int) -> tuple[int, int] | None:
    k = text.rfind("\\boxed{", start)
    if k < 0:
        return None
    m = re.match(r"\s*\\?\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*}", text[k + 7:])
    return (k + 7 + m.start(1), k + 7 + m.end(1)) if m else None


def build_item(tok, prompt: str, response: str, item_id: str) -> dict | None:
    """Token ids of prompt + response and, per category, the token positions of each number.

    Only arithmetic steps whose written result is right are used, so every target is correct.
    """
    text = prompt + response
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    numbers = {c: [] for c in CATEGORIES}
    for step in audit_steps(response):
        if not step["correct"]:
            continue
        for a, b in step["operand_spans"]:
            numbers["operand"].append(token_positions(offsets, (len(prompt) + a, len(prompt) + b), text))
        a, b = step["result_span"]
        numbers["result"].append(token_positions(offsets, (len(prompt) + a, len(prompt) + b), text))
    ans = _answer_span(text, len(prompt))
    if ans:
        numbers["answer"].append(token_positions(offsets, ans, text))
    numbers = {c: [p for p in v if p and p[0] > 0] for c, v in numbers.items()}
    if not numbers["result"] or not numbers["answer"]:
        return None
    return {"id": item_id, "input_ids": enc["input_ids"], "numbers": numbers}


def _lens_head(model, h: torch.Tensor, is_last: bool) -> torch.Tensor:
    if not is_last:
        h = model.model.norm(h)
    return model.lm_head(h).float().log_softmax(-1)


@torch.no_grad()
def score_items(model, items: list[dict], all_layers: bool = False, batch_size: int = 16,
                chunk: int = 512) -> list[dict]:
    """Per item and category: per-number mean log-prob and top-1, at every layer or the last only.

    Returns ``[{"id", cat: {"logp": [[layers] per number], "top1": [[layers] per number]}}]``; with
    ``all_layers=False`` each inner list has one entry (the model's output).
    """
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        n = max(len(it["input_ids"]) for it in batch)
        ids = torch.zeros(len(batch), n, dtype=torch.long)
        mask = torch.zeros(len(batch), n, dtype=torch.long)
        for b, it in enumerate(batch):  # right padding: positions of real tokens are unchanged
            ids[b, :len(it["input_ids"])] = torch.tensor(it["input_ids"])
            mask[b, :len(it["input_ids"])] = 1
        res = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                    output_hidden_states=all_layers, use_cache=False)
        states = list(res.hidden_states) if all_layers else None

        # every (batch row, predicting position, target token) we need
        rows, pos, tgt, where = [], [], [], []
        for b, it in enumerate(batch):
            for cat in CATEGORIES:
                for k, toks in enumerate(it["numbers"][cat]):
                    for t in toks:
                        rows.append(b), pos.append(t - 1), tgt.append(it["input_ids"][t]), where.append((b, cat, k))
        rows_t, pos_t = torch.tensor(rows, device=device), torch.tensor(pos, device=device)
        tgt_t = torch.tensor(tgt, device=device)

        layer_logp, layer_top1 = [], []
        n_states = len(states) if all_layers else 1
        for layer in range(n_states):
            lp, t1 = [], []
            for c in range(0, len(rows), chunk):
                sl = slice(c, c + chunk)
                if all_layers:
                    logp = _lens_head(model, states[layer][rows_t[sl], pos_t[sl]], layer == n_states - 1)
                else:
                    logp = res.logits[rows_t[sl], pos_t[sl]].float().log_softmax(-1)
                lp.append(logp.gather(1, tgt_t[sl, None])[:, 0])
                t1.append(logp.argmax(-1) == tgt_t[sl])
            layer_logp.append(torch.cat(lp).cpu())
            layer_top1.append(torch.cat(t1).cpu())
        logp_all = torch.stack(layer_logp, 1)  # [targets, layers]
        top1_all = torch.stack(layer_top1, 1)

        for b, it in enumerate(batch):
            rec = {"id": it["id"]}
            for cat in CATEGORIES:
                per_num_lp, per_num_t1 = [], []
                for k in range(len(it["numbers"][cat])):
                    sel = [i for i, w in enumerate(where) if w == (b, cat, k)]
                    per_num_lp.append(logp_all[sel].mean(0).tolist())
                    per_num_t1.append(top1_all[sel].all(0).float().tolist())
                rec[cat] = {"logp": per_num_lp, "top1": per_num_t1}
            out.append(rec)
        del res, states
    return out


def summarize_scores(scores: list[dict], layer: int | None = None) -> dict:
    """Mean over items of each item's mean over its numbers, per category, at every layer (or one)."""
    out = {}
    for cat in CATEGORIES:
        per_item_lp, per_item_t1 = [], []
        for s in scores:
            nums = s[cat]
            if not nums["logp"]:
                continue
            lp = torch.tensor(nums["logp"]).mean(0)
            t1 = torch.tensor(nums["top1"]).mean(0)
            per_item_lp.append(lp if layer is None else lp[layer:layer + 1])
            per_item_t1.append(t1 if layer is None else t1[layer:layer + 1])
        lp = torch.stack(per_item_lp)
        t1 = torch.stack(per_item_t1)
        out[cat] = {"logp": lp.mean(0).tolist(), "top1": t1.mean(0).tolist(), "n_items": len(per_item_lp),
                    "n_numbers": sum(len(s[cat]["logp"]) for s in scores),
                    "per_item_logp_last": lp[:, -1].tolist(), "per_item_top1_last": t1[:, -1].tolist()}
    return out
