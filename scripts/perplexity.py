"""WikiText-2 test perplexity at each pruning depth (non-overlapping 1,024-token windows).

    python scripts/perplexity.py                       # depths 0-8 from results/layers/order.json
    python scripts/perplexity.py --extra-dhoka         # also Dhoka et al.'s 4- and 7-layer cuts
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from rorc.data import wikitext  # noqa: E402
from rorc.io import environment, write_json  # noqa: E402
from rorc.model import MODEL_ID, check_pruned, load_model, load_tokenizer, prune_layers  # noqa: E402


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, window: int, batch_size: int) -> float:
    n = (len(ids) // window) * window
    windows = ids[:n].view(-1, window)
    nll, count = 0.0, 0
    for s in range(0, len(windows), batch_size):
        batch = windows[s:s + batch_size].to(model.device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1),
                                                 reduction="sum")
        nll += loss.item()
        count += batch[:, 1:].numel()
    return math.exp(nll / count)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depths", default="0,1,2,3,4,5,6,7,8")
    ap.add_argument("--order", default=str(ROOT / "results" / "layers" / "order.json"))
    ap.add_argument("--extra-dhoka", action="store_true")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", default=str(ROOT / "results" / "perplexity.json"))
    args = ap.parse_args()

    order = json.loads(Path(args.order).read_text())["order"]
    configs = {f"ours_d{k}": sorted(order[:k]) for k in map(int, args.depths.split(","))}
    if args.extra_dhoka:
        dhoka = json.loads((ROOT / "data" / "external" / "dhoka" / "prune_specs.json").read_text())
        configs["dhoka_cut4"] = dhoka["light"]["removed"]
        configs["dhoka_cut7"] = dhoka["main"]["removed"]

    tok = load_tokenizer(args.model)
    ids = torch.tensor(tok(wikitext("test"), add_special_tokens=False)["input_ids"])
    rows = []
    for name, removed in configs.items():
        model = load_model(args.model)
        n = len(model.model.layers)
        prune_layers(model, removed)
        check_pruned(model, n - len(removed))
        ppl = perplexity(model, ids, args.window, args.batch_size)
        rows.append({"config": name, "removed": removed, "n_layers": n - len(removed), "perplexity": ppl})
        print(f"{name:12s} removed {removed} -> perplexity {ppl:.2f}", flush=True)
        del model
        torch.cuda.empty_cache()
    write_json(args.out, {"window": args.window, "n_tokens": len(ids), "results": rows, "environment": environment()})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
