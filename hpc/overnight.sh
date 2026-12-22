#!/usr/bin/env bash
# Second round of experiments: E9 (tracking vs arithmetic) and E8 (which layers to remove when a
# calculator is available), about 3.5 A100-hours in all. Every step reuses saved results, so after
# an interruption simply start it again. A failed step is reported and the next one still runs;
# the E8 steps are skipped if the single-pass calculator does not reproduce the round-based one.
#   mkdir -p logs && nohup bash hpc/overnight.sh > logs/overnight.log 2>&1 &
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

# E9: given the gold expression, the calculator does the arithmetic (gold_compute_calc) or the
# scheduler does the tracking (gold_sched). About 25 min.
run scripts/run_eval.py --split test --depths 0,1,2,3 --remove 21 --remove 22 \
    --conditions gold_compute_calc,gold_sched --datasets gsm8k --batch-size $B

# The search uses the single-pass calculator: first check it against the round-based one. About 8 min.
run scripts/run_eval.py --split test --depths 0,1 --remove 21 --remove 22 \
    --conditions cot_calc_fast --datasets gsm8k --batch-size $B
if run scripts/compare_engines.py --split test --configs d0,d1,r21,r22; then
    # E8: greedy layer search, without (tale) and with (tool) the calculator. About 1.7 h.
    run scripts/search_layers.py --methods tale,tool --max-depth 10 --batch-size $B
    # Test accuracy of every chosen layer set, and of ShortGPT's, with and without the calculator. About 50 min.
    run scripts/run_eval.py --split test --from-search results/search/paths.json \
        --conditions cot,cot_calc_fast --datasets gsm8k --batch-size $B
    # Plain CoT at 2-4 layers removed is from the first round, so only the calculator runs there.
    run scripts/run_eval.py --split test --depths 2,3,4 \
        --conditions cot_calc_fast --datasets gsm8k --batch-size $B
    run scripts/run_eval.py --split test --depths 6,8,10 \
        --conditions cot,cot_calc_fast --datasets gsm8k --batch-size $B
    # The same on the confirmation split (500 GSM8K train problems). About 20 min.
    run scripts/run_eval.py --split confirm --from-search results/search/paths.json --search-depths 2,4,6,8,10 \
        --conditions cot,cot_calc_fast --datasets gsm8k --batch-size $B
    run scripts/run_eval.py --split confirm --depths 0,2,4 \
        --conditions cot,cot_calc_fast --datasets gsm8k --batch-size $B
    # Random layer sets. About 30 min.
    run scripts/run_eval.py --split test --random-depths 2,4,6,8 --random-seeds 0,1 \
        --conditions cot,cot_calc_fast --datasets gsm8k --batch-size $B
else
    echo "=== the single-pass calculator check failed: E8 skipped"
fi

echo
if ((${#failed[@]})); then
    echo "=== $(date '+%F %H:%M:%S') finished with ${#failed[@]} failed step(s):"
    printf '    %s\n' "${failed[@]}"
else
    echo "=== $(date '+%F %H:%M:%S') all done"
fi
