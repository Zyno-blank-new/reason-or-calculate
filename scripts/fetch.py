"""Download everything the experiments need, so GPU jobs can run offline.

Run on a machine with internet (on the HPC: the login node):
    python scripts/fetch.py            # Dhoka et al. files, datasets and the model
    python scripts/fetch.py --no-model # only the small files (for laptop tests)
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rorc.model import MODEL_ID  # noqa: E402

# Dhoka et al. (2026), "What Breaks and What Comes Back", MIT licence. Pinned to one commit.
DHOKA_REPO = "piyushdhoka/depth-pruned-slm-recovery"
DHOKA_SHA = "07d6056a801350998264fc747a14f2f7f68381c8"
DHOKA_FILES = {
    "data/eval/math_test.jsonl": "math_test.jsonl",
    "results/qwen/diagnosis/prune_specs.json": "prune_specs.json",
    "results/qwen/diagnosis/eval_base_test.json": "eval_base_test.json",
    "results/qwen/diagnosis/eval_light_test.json": "eval_light_test.json",
    "results/qwen/diagnosis/eval_main_test.json": "eval_main_test.json",
    "LICENSE": "LICENSE",
}
DHOKA_DIR = ROOT / "data" / "external" / "dhoka"


def fetch_dhoka(force: bool = False) -> None:
    DHOKA_DIR.mkdir(parents=True, exist_ok=True)
    for src, name in DHOKA_FILES.items():
        dest = DHOKA_DIR / name
        if dest.exists() and not force:
            continue
        url = f"https://raw.githubusercontent.com/{DHOKA_REPO}/{DHOKA_SHA}/{src}"
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
    (DHOKA_DIR / "SOURCE.txt").write_text(
        f"Files from https://github.com/{DHOKA_REPO} at commit {DHOKA_SHA} (MIT licence, see LICENSE).\n")
    print(f"Dhoka et al. files in {DHOKA_DIR}")


def fetch_datasets() -> None:
    from rorc.data import SOURCES, load_problems, load_split, source_path

    from rorc.data import load_confirm_problems

    for name in SOURCES:
        print(f"dataset {name}: {source_path(name)}")
    problems = load_problems()
    split = load_split(problems)
    print(f"{len(problems)} problems, GSM-Hard matched for {sum(p['hard_question'] is not None for p in problems.values())}, "
          f"valid gold expressions {sum(p['gold_expr_ok'] for p in problems.values())}; "
          f"split dev {len(split['dev'])} / test {len(split['test'])}; confirmation set {len(load_confirm_problems())} (GSM8K train)")


def fetch_model(model_id: str) -> None:
    from huggingface_hub import snapshot_download

    from rorc.model import revision_for

    path = snapshot_download(model_id, revision=revision_for(model_id))
    print(f"model {model_id} cached at {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-model", action="store_true", help="skip the model download")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()
    fetch_dhoka(force=args.force)
    fetch_datasets()
    if not args.no_model:
        fetch_model(args.model)


if __name__ == "__main__":
    main()
