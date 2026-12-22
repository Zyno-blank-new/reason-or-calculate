"""ShortGPT Block Influence: BI_l = 1 - mean cos(h_in, h_out) over tokens, for each decoder layer.

A layer whose output is almost its input (BI near 0) changes the residual stream little and is the
first to remove. Following Dhoka et al. (2026), the first position (attention-sink token) is ignored
and layer 0 is never removed.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def block_influence(model, windows: torch.Tensor, batch_size: int = 16, skip_first: int = 1) -> np.ndarray:
    """windows: [N, T] token ids with no padding. Returns BI per layer (length = number of layers)."""
    layers = model.model.layers
    store: dict[tuple[str, int], torch.Tensor] = {}

    def pre(i):
        def hook(module, args, kwargs):
            store[("in", i)] = args[0] if args else kwargs["hidden_states"]
        return hook

    def post(i):
        def hook(module, args, kwargs, output):
            store[("out", i)] = output[0] if isinstance(output, (tuple, list)) else output
        return hook

    handles = [blk.register_forward_pre_hook(pre(i), with_kwargs=True) for i, blk in enumerate(layers)]
    handles += [blk.register_forward_hook(post(i), with_kwargs=True) for i, blk in enumerate(layers)]
    sums = np.zeros(len(layers))
    count = 0
    try:
        for s in range(0, len(windows), batch_size):
            ids = windows[s:s + batch_size].to(model.device)
            store.clear()
            model(input_ids=ids, use_cache=False)
            for i in range(len(layers)):
                x = store[("in", i)][:, skip_first:].float()
                y = store[("out", i)][:, skip_first:].float()
                sums[i] += (1 - F.cosine_similarity(x, y, dim=-1)).sum().item()
            count += ids.shape[0] * (ids.shape[1] - skip_first)
    finally:
        for h in handles:
            h.remove()
    return sums / max(count, 1)


def removal_order(bi: np.ndarray, protect_first: bool = True) -> list[int]:
    """Layers from least to most influential; removing the first k gives the k-layer cut (nested)."""
    return [int(i) for i in np.argsort(bi, kind="stable") if not (protect_first and i == 0)]


def average_ranks(x) -> np.ndarray:
    """Ranks 1..n; tied values share the mean of the ranks they span (as scipy.stats.rankdata)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b) -> float | None:
    """Spearman rank correlation with average ranks for ties; None if either input is constant."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("spearman needs two sequences of the same length >= 2")
    ra, rb = average_ranks(a), average_ranks(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])
