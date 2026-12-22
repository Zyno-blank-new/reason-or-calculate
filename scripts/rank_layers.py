"""Rank layers by Block Influence on WikiText-2 training text, using 3 independent calibration samples.

    python scripts/rank_layers.py

Writes results/layers/order.json: BI per layer for each sample and their mean, the removal order
(from the mean), the k-layer cuts, how much the 3 samples agree, and Dhoka et al.'s cuts for comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rorc.data import wikitext  # noqa: E402
from rorc.io import environment, write_json  # noqa: E402
from rorc.layers import block_influence, removal_order, spearman  # noqa: E402
from rorc.model import MODEL_ID, load_model, load_tokenizer  # noqa: E402


def sample_windows(ids: torch.Tensor, n: int, length: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    starts = rng.choice(len(ids) - length, size=n, replace=False)
    return torch.stack([ids[s:s + length] for s in starts])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-windows", type=int, default=128, help="windows per calibration sample")
    ap.add_argument("--length", type=int, default=256, help="tokens per window")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", default=str(ROOT / "results" / "layers" / "order.json"))
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    model = load_model(args.model)
    ids = torch.tensor(tok(wikitext("train"), add_special_tokens=False)["input_ids"])
    seeds = [int(s) for s in args.seeds.split(",")]
    bis = {}
    for seed in seeds:
        bi = block_influence(model, sample_windows(ids, args.n_windows, args.length, seed))
        bis[seed] = bi
        print(f"seed {seed}: lowest-influence layers {removal_order(bi)[:8]}", flush=True)

    mean_bi = np.mean([bis[s] for s in seeds], axis=0)
    order = removal_order(mean_bi)
    orders = {s: removal_order(bis[s]) for s in seeds}
    agreement = {f"top{k}_same_set_all_seeds": all(set(o[:k]) == set(order[:k]) for o in orders.values())
                 for k in (1, 2, 3, 4, 6, 8)}
    agreement["spearman_between_seeds"] = {f"{a}-{b}": spearman(bis[a], bis[b])
                                           for i, a in enumerate(seeds) for b in seeds[i + 1:]}
    dhoka = json.loads((ROOT / "data" / "external" / "dhoka" / "prune_specs.json").read_text())
    result = {
        "model": args.model, "calibration": f"WikiText-2 train, {args.n_windows} x {args.length} tokens per seed",
        "block_influence": {str(s): bis[s].tolist() for s in seeds}, "block_influence_mean": mean_bi.tolist(),
        "order": order, "cuts": {str(k): sorted(order[:k]) for k in range(0, 9)},
        "seed_agreement": agreement,
        "dhoka_cuts": {"cut4": dhoka["light"]["removed"], "cut7": dhoka["main"]["removed"]},
        "overlap_with_dhoka": {"cut4": len(set(order[:4]) & set(dhoka["light"]["removed"])),
                               "cut7": len(set(order[:7]) & set(dhoka["main"]["removed"]))},
        "environment": environment(),
    }
    write_json(args.out, result)
    print(f"removal order: {order}")
    print(f"cuts: {json.dumps(result['cuts'])}")
    print(f"seed agreement: {json.dumps(agreement)}")
    print(f"Dhoka cut4 {dhoka['light']['removed']} vs ours {sorted(order[:4])}; "
          f"cut7 {dhoka['main']['removed']} vs ours {sorted(order[:7])}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
