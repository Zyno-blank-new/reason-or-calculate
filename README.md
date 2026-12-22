# Reason or Calculate? Recovering mathematical accuracy in layer-pruned LLMs

Deep Learning Project 3. When transformer layers are removed from an LLM, does it lose the ability to
*formulate* a calculation or only to *execute* it, and can an external calculator recover the lost accuracy?

Model: `Qwen/Qwen2.5-1.5B-Instruct` (28 layers), pruned by ShortGPT Block Influence with no retraining.
Data: GSM8K test (1,219 test problems after a fixed 100-problem dev split) and GSM-Hard (same problems, large numbers).
Status: all experiments are done (two rounds). Results, tables and figures are in `results/`, and the notebook
[`notebooks/results_and_figures.ipynb`](notebooks/results_and_figures.ipynb) shows the main tables and the report's
figures without running anything. After a code review, E9's scheduler was rerun with its stricter v3 reading rule.
All numbers below are final.

## Main findings

| Layer(s) removed | GSM8K, CoT | Control (pauses, inserts nothing) | CoT + calculator | Calculator − control (paired; McNemar p, Holm-adjusted) | Checked arithmetic steps wrong |
|---|---|---|---|---|---|
| none | 71.9% | 71.5% | 71.2% | -0.3 (p = 1) | 1.0% |
| 16 (first in the ShortGPT order) | 22.6% | 22.8% | 23.2% | +0.4 (p = 1) | 1.7% |
| 15, 16 | 16.9% | 16.7% | 17.9% | +1.2 (p = 0.55) | 6.6% |
| 21 | 26.7% | 26.7% | 51.3% | +24.5 (p = 3.5e-63) | 26.3% |
| 22 | 2.4% | 2.6% | 48.3% | +45.7 (p = 2.5e-154) | 85.3% |

1. After removing the layers Block Influence ranks least important (16, then 15), the arithmetic steps we can
   check stay correct, yet accuracy falls; an external calculator recovers almost nothing.
2. After removing layer 21 or 22 alone, many more checked arithmetic steps are wrong (26% and 85%, against 1%
   for the full model), and a calculator inside the chain of thought recovers 54-66% of the accuracy plain CoT
   lost (calculator minus control, divided by the drop from the full model), with no retraining. We claim this
   observed recovery, not that these layers are the only place arithmetic is computed.
3. Teacher-forced probing points the same way: among layers 2-27, removing layers 20-23 lowers the
   log-probability of correct step results the most (2.23 nats for layer 22, 1.26 for layer 23; under 0.05
   for most other layers), while the drop for operands stays below 0.052 nats (removing layer 0 or 1 lowers
   both a lot). Block Influence does not predict damage (Spearman -0.35 with the accuracy lost on the 200
   calibration problems, layers 1-26).

Layers 21 and 22 were chosen after seeing E7 (dev split, plus teacher-forced solutions of 300 test
problems), so these two configurations are exploratory. The effect holds on the 919 test problems E7 never
used (`results/analysis/tables.md`), and a frozen re-run on 500 untouched GSM8K train problems
(`--split confirm`) confirms it independently:

| Layer(s) removed (confirmation, 500 GSM8K train problems) | CoT | Control | CoT + calculator | Calculator − control (Holm-adjusted p) |
|---|---|---|---|---|
| none | 80.2% | 80.4% | 79.4% | -1.0 (p = 0.78) |
| 16 | 25.0% | 24.8% | 26.0% | +1.2 (p = 0.78) |
| 21 | 28.6% | 28.4% | 58.8% | +30.4 (p = 1.1e-33) |
| 22 | 1.6% | 2.0% | 55.4% | +53.4 (p = 2.3e-78) |

### Second round: which kind of help restores accuracy, and which layers to remove

**E9.** The model is given only a problem's correct expression (not the word problem), and either computes it alone, or a
calculator writes every value, or our code hands it one operation at a time. Final-answer accuracy, same
rule, same 1,205 GSM8K test problems in every column:

| Layer(s) removed | Model does everything | Calculator does the arithmetic | Our code keeps track of the steps |
|---|---|---|---|
| none | 91.6% | 89.6% | 95.6% |
| 16 | 43.3% | 43.7% | 95.4% |
| 15, 16 | 35.5% | 39.8% | 88.7% |
| 14, 15, 16 | 25.2% | 28.0% | 86.6% |
| 21 | 36.6% | 80.4% | 29.5% |
| 22 | 2.5% | 73.5% | 2.2% |

4. After removing layer 16, the model still computes single operations as well as the full model (95.4%
   vs 95.6% when our code hands them over one at a time), but on its own it fails more the more operations
   it must keep track of (90% of problems with 1-2 operations right, 14% with 5 or more), and 62% of its
   wrong numeric answers match the expression with one part left out to within 0.005 (60% with exact
   equality, 3% with shuffled expressions, 13-15% after removing layer 21 or 22). After removing layer 21 or 22 only the calculator helps. This double dissociation holds without
   the problems that have repeating decimals and without those where the calculator received the whole
   expression. E9 compares kinds of help: handing over one operation at a time also changes the prompt,
   so it shows which help restores accuracy, not a mechanism by itself.
5. **E8.** Choosing the layers to remove by task accuracy (greedy search on 200 calibration problems) beats
   ShortGPT by 21-41 points at 1-4 layers removed, on the test set and on the confirmation split; at 2, 4, 6
   and 8 layers removed, ShortGPT's layers are about as accurate as two random sets of layers, or less. Scoring
   the search with the calculator changes which layers it removes after the third (20, 25, 26 instead of
   17, 18, 14), but those
   models are not more accurate with the calculator at 4-5 layers removed (23.5% vs 24.5%, 10.0% vs 10.3%);
   they are better only at 6 layers (8.7% vs 2.8%), where both are below 10%.
6. Removing one layer at a time, the calculator's largest gains are after removing layers 20-25 (11 to 55.5
   points; between -3 and +5.5 for every other layer), and this per-layer gain correlates with the probe's
   drop in the log-probability of step results (Spearman 0.65). No greedy step was significantly better than
   its runner-up on the 200 calibration problems (table in `results/analysis/tables.md`).

### Scoring rules

- Final answer: if the reply has a `\boxed{}`, the last one must hold one number (units, `\$`, `%`,
  thousands commas or a plain fraction allowed); arithmetic, equations or several numbers in the box
  count as no answer. Without a complete box (none, or the last one not closed, usually because the length
  cap cut it off), Dhoka et al.'s rule (`####`, "answer is", last number).
- Correct: exact equality for integer gold answers; for non-integer gold answers (some GSM-Hard problems)
  agreement to two decimals, |pred - gold| <= 0.005 (`rorc.parse.answer_correct`). No relative tolerance.
  The baseline reproduction alone uses Dhoka et al.'s own rule, to compare with their scores.
- Calculator: evaluates exactly with fractions and writes the value exactly: integers, terminating
  decimals in full, otherwise a reduced fraction such as `100/3` (`rorc.stepcalc.format_value`). An
  equation is accepted only if all its sides evaluate and agree; unknown names are rejected.
- Intermediate steps (the step audit and the scheduler's per-step score) may be rounded to the decimals the model wrote.
- Every result's settings (model revision, removed layers, prompt hash, token cap, calculator format,
  split and problem ids) are saved in its summary; reruns skip a result only if they all match.

An earlier version used a 1e-4 relative tolerance and a calculator that rounded to 4 decimals. The
relative tolerance accepted large-number arithmetic errors on GSM-Hard (e.g. 74,364,308 for 74,363,508);
all outputs were rescored, and every `cot_calc` run was regenerated with the exact calculator.

Side effect of exact fractions: when a value does not terminate, the model sometimes writes `= ` after the
calculator's fraction (`6537761/3 = `), the calculator answers the same fraction, and this repeats until the
length cap. With three or more repeats it happens on 0-1.4% of GSM8K problems and 1.3-4.7% of GSM-Hard
problems, none of them scored correct, so the calculator gains are if anything slight underestimates.

Full tables: `results/analysis/tables.md`; figures: `results/figures/`.

## Check our numbers (no GPU)

The saved results in `results/` are enough to rebuild all our tables and figures on a laptop. The layer search's
calibration runs (`results/search/evals.jsonl`) saved which problems were right but not the model's replies.
Install the packages as under "Local tests (no GPU)" below (CPU PyTorch is enough). No model or dataset
download is needed.

```bash
python scripts/audit_steps.py --split test      # step audit -> results/runs/test/step_audit.json
python scripts/audit_steps.py --split confirm   # -> results/runs/confirm/step_audit.json
python scripts/analyze.py                       # paired tests and tables (results/analysis/), figures (results/figures/)
python scripts/report_figures.py                # the report's four figures (report/figures/)
```

On a fresh clone this takes under a minute and reproduces `results/analysis/` and both step audits byte for
byte (the figure PDFs differ only in their creation date). Running new experiments needs a GPU and is
described below. Because the code changed after some runs (our saved calculator results use format
`exact-v2`, the code now writes `exact-v3`, and the layer search has a new cache format), new runs need
`--overwrite` or a new output folder, as explained after the full pipeline.

The notebook `notebooks/results_and_figures.ipynb` puts the main checks on one page. It recomputes the main table
from the saved answers and draws the report's four figures with `scripts/report_figures.py`. It is saved with its
outputs, so GitHub shows them without running anything. To rerun it, also install Jupyter (`pip install jupyter`).

## Layout

| Path | Contents |
|---|---|
| `src/rorc/model.py` | Model loading, chat prompts, layer pruning (renumbers the KV-cache layer indices) |
| `src/rorc/generate.py` | Greedy batched generation; records output length, length-cap hits, time; generation that pauses at every `=` for the calculator, and the same calculator in a single pass |
| `src/rorc/stepcalc.py` | Finds the arithmetic before an `=` in step-by-step text (calculator calls and the step audit) |
| `src/rorc/parse.py` | Answer extraction (Dhoka et al.'s rule) and correctness |
| `src/rorc/metrics.py` | Bootstrap and paired-bootstrap confidence intervals, exact McNemar test |
| `src/rorc/calculator.py` | Restricted calculator: exact arithmetic on model-written expressions, no `eval` |
| `src/rorc/data.py` | GSM8K, Cheng et al.'s gold expressions, GSM-Hard (matched to GSM8K), WikiText-2; pinned revisions; dev/test split |
| `src/rorc/prompts.py` | Prompts and length caps for each condition |
| `src/rorc/layers.py` | ShortGPT Block Influence and the removal order |
| `src/rorc/probe.py` | Teacher-forced probes: log-probability of operands, results and answers per layer (logit lens) |
| `src/rorc/schedule.py` | E9 scheduler: splits an expression into single operations and runs them, the model writing each value |
| `src/rorc/analysis.py` | Analysis helpers: dropped-term values, repeating decimals, calculator-call size, Holm correction |
| `scripts/fetch.py` | Downloads the model, datasets and Dhoka et al.'s files (all pinned) |
| `scripts/reproduce_dhoka.py` | Baseline reproduction of Dhoka et al. (2026) |
| `scripts/rank_layers.py` | Our own layer ranking on WikiText-2 train, 3 calibration samples |
| `scripts/perplexity.py` | WikiText-2 test perplexity per depth |
| `scripts/run_eval.py` | Main experiments: depth x condition x dataset |
| `scripts/audit_steps.py` | Arithmetic error rate of the steps the model wrote itself, per depth (no GPU) |
| `scripts/probe_layers.py` | E6 logit lens and E7 single-layer ablation on the full model's own correct solutions |
| `scripts/search_layers.py` | E8: greedy layer search without (TALE) and with the calculator, on GSM8K train problems |
| `scripts/compare_engines.py` | Compares the single-pass calculator with the round-based one, problem by problem |
| `scripts/reread_schedule.py` | Reads saved `gold_sched` replies of an earlier scheduler with the current rule; tells rescoring from regeneration (no GPU) |
| `scripts/report_figures.py` | The report's four figures (`report/figures/`), drawn from saved results at the report's page size: the method diagram, the kinds-of-help figure, the one-layer-at-a-time figure and the layer-search figure (no GPU; reads `results/analysis/summary.json`, so run `scripts/analyze.py` first if results change) |
| `scripts/show.py` | Prints a compact table of all results so far |
| `scripts/analyze.py` | Paired significance tests, report tables (`results/analysis/`) and figures (`results/figures/`) for both rounds, no GPU |
| `notebooks/results_and_figures.ipynb` | The main tables recomputed from the saved answers and the report's four figures, saved with outputs (no GPU) |
| `data/splits.json` | The fixed split: 100 dev problems (pilot, prompt design), 1,219 test problems |
| `hpc/` | Burst setup, interactive runner, batch job, `overnight.sh` (E8 and E9) and `rerun_sched.sh` (E9 with scheduler v3, token-budget check) |
| `tests/` | CPU tests (190): pruning on a tiny model, parsers and scoring rules, calculator loop and single-pass calculator, scheduler, layer search, step audit, probe, resume checks, metrics, analysis helpers |
| `results/` | Raw per-problem outputs (`.jsonl`) and summaries (`.json`) |

## Baseline reproduction

Dhoka et al. (2026) prune Qwen2.5-1.5B-Instruct by ShortGPT Block Influence and report GSM8K
accuracy 0.485 (full), 0.005 (4 layers removed: 15, 16, 25, 26) and 0.000 (7 removed: 13-16, 24-26)
on 200 test problems, with a zero-shot step-by-step prompt, greedy decoding and a 256-token cap.
`scripts/reproduce_dhoka.py` reruns exactly that setup and compares problem by problem with their
saved outputs. Their scoring rule is reproduced exactly: re-scoring their 600 saved responses with
`rorc.parse` gives their per-problem scores (`tests/test_parse.py`).

## Running on Burst (A100)

```bash
# 1. Copy this folder to the cluster, then open an interactive GPU session (Open OnDemand or srun).
cd ~/project3

# 2. Smoke test. The first call builds .venv inside the CUDA container, downloads the model
#    and data, and runs the tests (needs internet, about 10 minutes).
bash hpc/burst.sh scripts/reproduce_dhoka.py --limit 5 --configs full,cut4 --out results/smoke

# 3. Full reproduction: 3 configurations x 200 problems (a few minutes on an A100).
bash hpc/burst.sh scripts/reproduce_dhoka.py

# 4. Truncation check: same run with a 512-token cap.
bash hpc/burst.sh scripts/reproduce_dhoka.py --max-new-tokens 512 --tag _cap512
```

Steps 3-4 can also be submitted as batch jobs once step 2 has built the environment:
`sbatch hpc/job.slurm scripts/reproduce_dhoka.py`.

Each run prints, per configuration: accuracy with a 95% bootstrap CI, the share of answers that hit
the length cap, the share with a `####` final line, throughput, and Dhoka et al.'s accuracy and
per-problem agreement on the same problems. Full details are in `results/repro/summary{tag}.json`.

## Main experiments

Conditions (per depth and dataset): `cot` (solve step by step), `cot_calc` (the same prompt, but
whenever the model writes `<arithmetic> =` generation pauses, the calculator writes the exact value and
the model continues, as in the GSM8K calculator of Cobbe et al. 2021), `cot_loop` (the same pauses with
nothing inserted: the control for the pausing itself, which moves accuracy by at most 1.1 points; we report calculator minus control), `expr` (write one expression with no
reasoning; Cheng et al.'s formulation test), `expr_cot` (reason step by step without calculating, then
give one expression; the calculator evaluates it: "the model plans, the tool computes"), `own_compute`
(the model computes its own `expr_cot` expression: the same-expression test), `gold_compute` and
`gold_compute_direct` (the model computes the gold expression: arithmetic alone). Expressions are read
from `\boxed{}`, `####`, or the last LaTeX math span; `scripts/run_eval.py --rescore` re-applies the
parsers to saved responses without a GPU.
`scripts/audit_steps.py` checks every `<arithmetic> = <number>` step the model wrote itself in saved
step-by-step answers and reports the arithmetic error rate per depth (no GPU). GSM-Hard is GSM8K's problems with much larger numbers; its rows are
matched to GSM8K by text (1,307 of 1,319 matched reliably). 1,307 gold expressions evaluate to the GSM8K
answer; the other 12 problems are excluded from the gold-expression conditions.

### Full pipeline (in this order)

```bash
bash hpc/burst.sh scripts/fetch.py                      # model, datasets, Dhoka et al.'s files (pinned)
bash hpc/burst.sh scripts/rank_layers.py                # Block Influence -> results/layers/order.json
bash hpc/burst.sh scripts/perplexity.py --extra-dhoka   # WikiText-2 perplexity per depth
bash hpc/burst.sh scripts/run_eval.py --split dev --depths 0,1,2,3,4      # pilot on 100 dev problems

# Test set: depths 0-4, all conditions (about 3.5 A100-hours)
bash hpc/burst.sh scripts/run_eval.py --split test --depths 0,1,2,3,4 \
    --conditions cot,cot_loop,cot_calc,gold_compute,gold_compute_direct --batch-size 256
bash hpc/burst.sh scripts/run_eval.py --split test --depths 0,1,2,3,4 \
    --conditions expr,expr_cot,own_compute --batch-size 256

# E6 logit lens + E7 single-layer ablation (28 removals) on 300 correct full-model solutions
bash hpc/burst.sh scripts/probe_layers.py

# Single layers chosen from E7 (about 70 minutes)
bash hpc/burst.sh scripts/run_eval.py --split test --remove 21 --remove 22 \
    --conditions cot,cot_loop,cot_calc,gold_compute,gold_compute_direct --batch-size 256

# Frozen confirmation on 500 GSM8K train problems never used for design or selection
bash hpc/burst.sh scripts/run_eval.py --split confirm --depths 0,1 --remove 21 --remove 22 \
    --conditions cot,cot_loop,cot_calc --batch-size 256

# No GPU needed from here
python3 scripts/audit_steps.py --split test   # arithmetic error rate of the model's own steps
python3 scripts/audit_steps.py --split confirm
python3 scripts/analyze.py                    # paired tests, tables, figures
python3 scripts/show.py --split test          # compact table of every run
```

Runs are resumable: finished (configuration, condition, dataset) files are skipped unless `--overwrite`.
Exception: our saved calculator results (`cot_calc`, `cot_calc_fast`, `gold_compute_calc`) were made with
calculator format `exact-v2`; the code now writes `exact-v3`, so a rerun stops with "settings differ" on them
unless `--overwrite` is given (old files move to `<config>/replaced/`). `search_layers.py` refuses our
version-1 cache: a new search needs a new `--out` and `run_eval.py --from-search <that folder>/paths.json`.

### Second round: E9 (kinds of help) and E8 (tool-aware layer search)

Both are in `hpc/overnight.sh` (about 3.5 A100-hours; resumable; run it again after an interruption).
`hpc/rerun_sched.sh` then reruns E9's scheduler with the v3 reading rule and checks its token budget on
dev (about 7 minutes):

```bash
mkdir -p logs && nohup bash hpc/overnight.sh > logs/overnight.log 2>&1 &
mkdir -p logs && nohup bash hpc/rerun_sched.sh > logs/rerun_sched.log 2>&1 &
```

- **E9** separates the two parts of computing a given (gold) expression. In `gold_compute_calc` the
  model works through the expression itself and the calculator writes every value (the model only
  keeps track of the operations); in `gold_sched` a scheduler (`rorc/schedule.py`) writes the operations
  one at a time in evaluation order, `16 - 3 =`, and the model writes only the value, which is carried
  into the next operation (the model only does arithmetic). `gold_compute` (both by the model) is from
  the first round. The reply must start with the value: a number (units may follow) or a fraction of
  two integers in lowest terms (`200/3`, `\frac{200}{3}`). A reply that restates or continues the
  calculation (`6 / 3 = 2`, `5 + 100`), an exponent (`5e2`), or a fraction that is incomplete, unreduced
  or has a zero denominator (`5/`, `6/3`, `5/0`) is rejected, and that problem counts as wrong (scheduler
  v3; v2 read the leading number in all of these). Every step keeps the complete reply, its token count
  and whether it used its whole budget of 12 tokens. The three E9 conditions are compared on final-answer accuracy, with the
  same rule and on the same problems (`final_answer` in the `gold_sched` summaries). The stricter
  `gold_sched` score, every value the model wrote right (to the decimals it wrote), is its `accuracy`
  field and is reported as an extra, with `step_accuracy`.
- **E8** asks which layers to remove when a calculator will be available. `scripts/search_layers.py`
  removes layers greedily as TALE does (Naim et al., Findings of ACL 2026): at each step the remaining
  candidate layers are tried and the removal with the best accuracy on 200 GSM8K *train* problems
  (disjoint from the confirmation set) is kept. Unlike TALE, layer 0 is never a candidate (candidates
  1-27); after the first step only layers that kept at least 25% of the unpruned accuracy when removed
  alone stay candidates (`--pool-frac 0.25`); ties go to the layer with lower Block Influence; and a search
  stops after the first step below 10% accuracy, keeping that step (`--floor 0.10`), or at 10 layers
  (`--max-depth 10`). `tale` scores plain chain-of-thought accuracy; `tool`
  scores accuracy with the calculator (`cot_calc_fast`). Each chosen layer set is then evaluated on the
  test set and the confirmation split, with and without the calculator, next to ShortGPT's sets and
  random sets (`run_eval.py --from-search`, `--random-depths`).
- `cot_calc_fast` runs the `cot_calc` calculator inside one `generate()` call (a logits processor forces
  the value's tokens; `rorc.generate.CalculatorWriter`), about three times faster on the test set. It is a variant, not a copy:
  it fires only when the model's own token ends in `=` (spaces allowed after it), while the round-based
  version also cuts tokens such as `=$` or `=\n` at the `=` and inserts the value. E8 uses it for every
  method and baseline (`analyze.py` checks this). `scripts/compare_engines.py` compares the two engines
  problem by problem on every configuration that has both (d0-d4, r21, r22 on the test set): the same
  problems and settings apart from the engine, accuracy differences from -0.7 to +0.7 points, every 95% CI
  within +-2.1 points, no McNemar test significant (p >= 0.36). The engines differ in how many values
  they write where the text degenerates (4 layers removed: 7.5 vs 4.4 calls per problem; r21: 4.2 vs 3.7).
  Differences therefore come from bf16 numerics and from this firing rule, not only from floating point.
  The check that gated E8 ran on the test split (4 configurations); it chose nothing, only whether E8 ran.
- Budget of `cot_calc_fast`: 512 tokens chosen by the model and 768 in all, whichever comes first. A row
  that loops (`100/3 = 100/3 = ...`, the calculator writing after every `=`) can reach 768 first: 224 of
  36,913 rows (0.6%), 1 of them correct. Rows now record `hit_model_cap`, `hit_total_cap` and
  `n_forced_tokens` (older rows: `hit_cap` only).
- Every `gold_sched` summary records the scheduler version and token budget; `scripts/analyze.py` refuses
  results from any version but the current one (v3). The v2 results are kept in
  `results/archive/gold_sched_v2/`; `scripts/reread_schedule.py` reads their saved replies with the v3
  rule: no problem needs a new run (the rule only rejects replies, and a rejected reply ends the
  schedule), and final-answer accuracy moves by at most 0.8 points. The v3 rerun on the test set agrees
  with that reading to within 0.2 points.
- The scheduler's budget of 12 tokens per operation does not matter: on dev, 32 tokens give the same
  result on every problem at every configuration (6 written values differ, none changing an answer;
  `results/budget/`). The model uses all 12 tokens on almost every step because it keeps writing after the
  value, which is not read; a value ran into the end of its budget in at most 14 of 1,205 test problems.
- The calculator reads every number from its text (`exact-v3`). Our calculator results (`exact-v2`) went
  through Python floats, which changed 127 of their 245,613 calls (each has a number with 16 or more
  significant digits: 78 GSM8K test, 30 GSM-Hard and 19 confirmation calls); 9 GSM8K test problems are touched, at most 4 in any one result (0.3 points), and at most 5
  of 1,208 GSM-Hard problems in any one result. They were not regenerated.
- Our E8 search ran with the first version of its cache (`results/search/evals.jsonl`): per-problem
  correctness, no saved answers. `search_layers.py` now records the full settings with every evaluation
  (scorer, engine, budgets, batch size, a fingerprint of the problems' text), saves every answer and
  calculator call (`results/search/responses/`), moves a cut-off line aside, and refuses a cache made with
  other settings, including ours: a new search needs a new `--out` folder. The chosen layer sets were
  evaluated on the test set and the confirmation split with every answer saved.
- On our cluster copy, the ShortGPT step at 2-10 layers first stopped: the first-round CoT results at 2-4
  layers there had no saved settings (we had rescored them on a laptop). The script now runs only the
  missing parts, as we did.

### Settings and compute

- Greedy decoding (deterministic; no sampling seed). Fixed seeds only choose problems and layer sets: the
  dev/test split (`SPLIT_SEED = 0`), the confirmation and calibration problems (`CONFIRM_SEED = 1`,
  `CALIBRATION_SEED = 2` in `rorc.data`), the probe's 300 solutions (`probe_layers.py --seed 0`), the random
  layer sets (`run_eval.py --random-seeds 0,1`) and the bootstrap (seed 0).
- Length caps: 512 new tokens for step-by-step conditions, 128 for `expr`, 32 for `gold_compute_direct`.
- Statistics: 95% bootstrap CIs (10,000 resamples, not adjusted for multiple comparisons). Paired bootstrap
  and exact McNemar tests, Holm-adjusted within each family: the 14 calculator effects of the main table, the 8
  on problems outside the probe set, the 4 on the confirmation split, the 12 of E9 and the 26 of E8. The
  exploratory tests (random layer sets, each search step's choice against the runner-up) are not corrected.
- Calculator cost (wall-clock `seconds` in each test summary): on GSM8K the round-based calculator took 2.7-9.6
  times as long as plain CoT and the control 2.6-6.1 times, so the cost comes mostly from pausing and restarting
  generation. On GSM-Hard it took 7.4-20.9 times as long (the control 3.1-6.4), pausing 1.5-2.8 times as often as the control.
  The single-pass engine (`cot_calc_fast`, run on GSM8K only) took 1.1-1.6 times as long.
- Model pinned to Hugging Face commit `989aa79` (`rorc.model.MODEL_REVISION`); datasets pinned in `rorc.data.SOURCES`.
- Hardware: one NVIDIA A100-SXM4-40GB (NYU Burst), bf16. Roughly 9.5 A100-hours for the first round (test set
  about 4 h, exact-calculator rerun 3 h, confirmation 0.5 h, probe about 1 h, pilot and reproduction under 1 h); the second round adds about 3.8 (E9 0.4 h, scheduler v3 rerun and budget check 0.1 h, layer
  search 1.7 h, evaluation of the chosen, ShortGPT and random layer sets 1.6 h). Package versions: `results/pip-freeze.txt`.

### Results layout

| Path | Contents |
|---|---|
| `results/repro/` | Baseline reproduction summaries (caps 256, 512, 1024) |
| `results/layers/order.json` | Block Influence per layer and the removal order |
| `results/perplexity.json` | WikiText-2 perplexity per depth |
| `results/runs/{dev,test,confirm}/{d0..d4,r21,r22}/` | Per-problem outputs (`.jsonl`) and summaries per condition; `dN` = N layers removed, `rL` = only layer L removed (test also has `d6`, `d8`, `d10` for E8) |
| `results/runs/test/step_audit.json` | Arithmetic step error rates |
| `results/runs/{test,confirm}/r<layers>/`, `rand<seed>_d<k>/` | E8: layer sets chosen by the search (`r3_4_27` = layers 3, 4, 27 removed) and random sets |
| `results/runs/test/engine_check_gsm8k.json` | Single-pass vs round-based calculator, per configuration |
| `results/archive/gold_sched_v2/` | E9's scheduler results from v2, kept; `results/analysis/schedule_reread.json` rereads them with v3 |
| `results/budget/steps{12,32}/dev/` | Scheduler with 12 and 32 tokens per operation (dev) |
| `results/runs/test/run_log.jsonl` (`run_info.json` for dev and confirm), `<config>/replaced/` | One line per run (arguments, environment); results replaced by `--overwrite` |
| `results/search/` | E8: `evals.jsonl` (every candidate evaluation, per problem) and `paths.json` (chosen layers per step) |
| `results/probe/` | Probe items, logit lens, single-layer ablation |
| `results/analysis/` | `tables.md` (report tables) and `summary.json` (all numbers and tests) |
| `results/figures/` | Figures 1-10 (PDF and PNG); 7: E9, 8: layer selection (E8), 9: one layer removed, with and without the calculator, 10: E9 by number of operations |
| `report/` | Not in this repository: the report PDF is submitted on Brightspace. `scripts/report_figures.py` writes the report's figures to `report/figures/` |

## Local tests (no GPU)

```bash
pip install torch==2.7.1 -r requirements.txt
python scripts/fetch.py --no-model   # small files only
python -m pytest -q tests
```

## Credits

- Dhoka et al. (2026), *What Breaks and What Comes Back: Capability Damage and Recovery in
  Depth-Pruned Small Language Models*, arXiv 2611.00877. Code and data:
  github.com/piyushdhoka/depth-pruned-slm-recovery (MIT licence), commit `07d6056`. We use their 200
  GSM8K problems, prompt, removed-layer lists and saved outputs; our pruning and scoring follow their
  method and are reimplemented here.
- Cobbe et al. (2021), GSM8K. Men et al. (2024), ShortGPT.
