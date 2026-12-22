#!/usr/bin/env bash
# Scheduler v3 (strict reading of each value; complete replies, token counts and budget per step):
# regenerate E9's gold_sched results on the test split, then check on dev whether the budget of 12
# tokens per operation matters (the same problems with 32). About 10-15 minutes on one A100.
# The v2 results are kept: they move to results/archive/gold_sched_v2/ (as on the laptop).
#   mkdir -p logs && nohup bash hpc/rerun_sched.sh > logs/rerun_sched.log 2>&1 &
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
B=256
failed=()
run() {
    echo; echo "=== $(date '+%F %H:%M:%S') $*"
    if ! bash hpc/burst.sh "$@"; then
        echo "=== FAILED: $*"
        failed+=("$*")
        return 1
    fi
}

for c in d0 d1 d2 d3 r21 r22; do
    src=results/runs/test/$c
    if [ -f "$src/gold_sched_gsm8k.summary.json" ] && grep -q '"scheduler": "v2"' "$src/gold_sched_gsm8k.summary.json"; then
        mkdir -p "results/archive/gold_sched_v2/test/$c"
        mv "$src/gold_sched_gsm8k.jsonl" "$src/gold_sched_gsm8k.summary.json" "results/archive/gold_sched_v2/test/$c/"
        echo "kept the v2 result of $c in results/archive/gold_sched_v2/test/$c"
    fi
done

# E9 with scheduler v3 (12 tokens per operation, as before). About 5 min.
run scripts/run_eval.py --split test --depths 0,1,2,3 --remove 21 --remove 22 \
    --conditions gold_sched --datasets gsm8k --batch-size $B

# The token budget on dev: 12 and 32 tokens per operation, each in its own results folder. About 5 min.
for t in 12 32; do
    run scripts/run_eval.py --split dev --depths 0,1,2,3 --remove 21 --remove 22 \
        --conditions gold_sched --datasets gsm8k --batch-size $B --step-tokens $t --out results/budget/steps$t
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "finished with ${#failed[@]} failed step(s):"; printf '  %s\n' "${failed[@]}"
else
    echo "all done"
fi
date
