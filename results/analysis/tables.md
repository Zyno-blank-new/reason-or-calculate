## Baseline reproduction (Dhoka et al. 2026; 200 GSM8K problems, greedy)

| Model | Theirs (cap 256) | Ours, cap 256 | per-problem agreement | Ours, cap 512 | Ours, cap 1024 |
|---|---|---|---|---|---|
| full | 48.5 | 47.5 [40.5, 54.5] | 91% | 70.0 | 70.5 |
| cut4 | 0.5 | 0.5 [0.0, 1.5] | 99% | 1.5 | 1.5 |
| cut7 | 0.0 | 1.0 [0.0, 2.5] | 99% | 0.5 | 1.0 |

## Calculator inside chain-of-thought (test set)

Accuracy %, 95% bootstrap CI. Δ = cot_calc − cot_loop (paired), McNemar p (Holm-adjusted over all 14 calculator effects).

| Config | Data | CoT | CoT, paused (control) | CoT + calculator | Δ calculator [95% CI] | p (Holm) | calls/problem |
|---|---|---|---|---|---|---|---|
| 0 removed | GSM8K | 71.9 [69.3, 74.3] | 71.5 [69.0, 73.9] | 71.2 [68.7, 73.7] | -0.3 [-1.6, +1.0] | 0.724 (1) | 3.2 |
| 0 removed | GSM-Hard | 35.8 [33.0, 38.6] | 36.3 [33.5, 39.1] | 43.3 [40.5, 46.1] | +7.0 [+5.1, +8.8] | 6.38e-14 (6.4e-13) | 14.2 |
| 1 removed | GSM8K | 22.6 [20.3, 24.9] | 22.8 [20.5, 25.1] | 23.2 [20.8, 25.5] | +0.4 [-0.9, +1.7] | 0.635 (1) | 2.1 |
| 1 removed | GSM-Hard | 10.4 [8.7, 12.2] | 10.9 [9.2, 12.7] | 12.7 [10.8, 14.6] | +1.7 [+0.4, +3.1] | 0.0154 (0.12) | 6.6 |
| 2 removed | GSM8K | 16.9 [14.8, 19.0] | 16.7 [14.5, 18.7] | 17.9 [15.8, 20.0] | +1.2 [-0.1, +2.5] | 0.0912 (0.55) | 2.0 |
| 2 removed | GSM-Hard | 5.9 [4.6, 7.2] | 6.0 [4.6, 7.3] | 7.7 [6.2, 9.3] | +1.7 [+0.5, +3.0] | 0.00864 (0.078) | 6.4 |
| 3 removed | GSM8K | 8.6 [7.1, 10.3] | 7.5 [6.1, 8.9] | 8.6 [7.1, 10.3] | +1.1 [-0.2, +2.5] | 0.12 (0.6) | 2.0 |
| 3 removed | GSM-Hard | 2.6 [1.8, 3.6] | 2.1 [1.3, 2.9] | 2.8 [1.9, 3.8] | +0.7 [+0.0, +1.5] | 0.0784 (0.55) | 7.2 |
| 4 removed | GSM8K | 1.7 [1.1, 2.5] | 1.6 [0.9, 2.3] | 1.8 [1.1, 2.5] | +0.2 [-0.5, +1.0] | 0.678 (1) | 7.5 |
| 4 removed | GSM-Hard | 0.4 [0.1, 0.8] | 0.6 [0.2, 1.1] | 0.5 [0.2, 0.9] | -0.1 [-0.7, +0.4] | 1 (1) | 9.7 |
| layer 21 | GSM8K | 26.7 [24.3, 29.3] | 26.7 [24.3, 29.3] | 51.3 [48.5, 54.1] | +24.5 [+21.8, +27.3] | 2.91e-64 (3.5e-63) | 4.2 |
| layer 21 | GSM-Hard | 7.9 [6.5, 9.4] | 7.8 [6.3, 9.3] | 19.4 [17.1, 21.6] | +11.6 [+9.7, +13.6] | 4.85e-32 (5.3e-31) | 11.5 |
| layer 22 | GSM8K | 2.4 [1.6, 3.3] | 2.6 [1.7, 3.5] | 48.3 [45.7, 51.1] | +45.7 [+42.8, +48.6] | 1.8e-155 (2.5e-154) | 3.5 |
| layer 22 | GSM-Hard | 1.7 [1.0, 2.4] | 1.9 [1.2, 2.7] | 24.2 [21.7, 26.6] | +22.3 [+19.9, +24.8] | 3.53e-72 (4.6e-71) | 16.8 |

## Formulation vs computation (GSM8K test; % correct)

| Config | Solve (CoT) | Compute gold expr, step by step | Compute gold expr, answer only | Write one expr (calculator evaluates) | Arithmetic step errors in own CoT (GSM8K / GSM-Hard) | CoT accuracy if all steps right |
|---|---|---|---|---|---|---|
| 0 removed | 71.9 | 91.6 | 18.1 | 24.1 | 1.0 / 11.1 | 73.1 |
| 1 removed | 22.6 | 43.3 | 15.8 | 4.9 | 1.7 / 14.5 | 23.4 |
| 2 removed | 16.9 | 35.6 | 12.8 | 3.9 | 6.6 / 22.7 | 19.1 |
| 3 removed | 8.6 | 25.3 | 7.2 | 1.8 | 7.3 / 26.4 | 9.4 |
| 4 removed | 1.7 | 7.3 | 5.9 | 0.6 | 35.5 / 51.3 | 2.5 |
| layer 21 | 26.7 | 36.6 | 4.6 | - | 26.3 / 58.0 | 58.5 |
| layer 22 | 2.4 | 2.5 | 4.1 | - | 85.3 / 89.0 | 29.2 |

## Single-layer ablation (E7; dev accuracy on 100 problems, probe log-prob drop on 300 solutions)

| Layer | Block Influence (rank) | Dev accuracy | Δ log-prob operand | Δ log-prob result | Δ log-prob answer |
|---|---|---|---|---|---|
| 0 | 0.961 (-) | 0 | 8.860 | 9.351 | 9.312 |
| 1 | 0.140 (26) | 4 | 0.866 | 1.122 | 2.634 |
| 2 | 0.133 (25) | 58 | 0.037 | 0.009 | 0.002 |
| 3 | 0.116 (23) | 67 | 0.019 | 0.006 | 0.001 |
| 4 | 0.123 (24) | 64 | 0.019 | 0.005 | 0.001 |
| 5 | 0.107 (21) | 63 | 0.014 | 0.005 | 0.000 |
| 6 | 0.110 (22) | 58 | 0.015 | 0.010 | 0.002 |
| 7 | 0.102 (20) | 59 | 0.024 | 0.005 | 0.002 |
| 8 | 0.090 (19) | 57 | 0.018 | 0.027 | 0.002 |
| 9 | 0.074 (18) | 57 | 0.019 | 0.014 | 0.001 |
| 10 | 0.068 (15) | 53 | 0.023 | 0.004 | 0.004 |
| 11 | 0.066 (14) | 31 | 0.036 | 0.012 | 0.008 |
| 12 | 0.049 (7) | 49 | 0.028 | 0.012 | 0.012 |
| 13 | 0.052 (10) | 39 | 0.027 | 0.033 | 0.006 |
| 14 | 0.041 (3) | 54 | 0.020 | 0.028 | 0.004 |
| 15 | 0.038 (2) | 39 | 0.023 | 0.014 | 0.004 |
| 16 | 0.036 (1) | 27 | 0.039 | 0.040 | 0.005 |
| 17 | 0.043 (5) | 53 | 0.019 | 0.012 | 0.003 |
| 18 | 0.049 (8) | 48 | 0.027 | 0.023 | 0.002 |
| 19 | 0.068 (16) | 44 | 0.041 | 0.096 | 0.002 |
| 20 | 0.055 (11) | 33 | 0.034 | 0.364 | 0.002 |
| 21 | 0.072 (17) | 27 | 0.036 | 0.465 | 0.005 |
| 22 | 0.062 (13) | 0 | 0.052 | 2.225 | 0.009 |
| 23 | 0.056 (12) | 10 | 0.032 | 1.262 | 0.011 |
| 24 | 0.047 (6) | 42 | 0.000 | 0.172 | 0.016 |
| 25 | 0.051 (9) | 37 | 0.018 | 0.204 | 0.001 |
| 26 | 0.042 (4) | 43 | 0.042 | 0.016 | 0.000 |
| 27 | 0.249 (27) | 62 | 0.007 | 0.014 | 0.001 |

Spearman(Block Influence, damage): operand_logp_drop: -0.04 (all), -0.08 (layers 1-26); result_logp_drop: -0.18 (all), -0.30 (layers 1-26); answer_logp_drop: -0.18 (all), -0.28 (layers 1-26); accuracy_drop: -0.32 (all), -0.42 (layers 1-26)

## Calculator effect on test problems not used in layer selection (300 probe problems excluded)

| Config | Data | n | CoT, paused (control) | CoT + calculator | Δ [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|
| 0 removed | GSM8K | 919 | 63.0 | 63.3 | +0.3 [-1.3, +2.0] | 0.795 (1) |
| 0 removed | GSM-Hard | 909 | 32.0 | 38.8 | +6.8 [+4.8, +8.9] | 3.26e-11 (1.3e-10) |
| 1 removed | GSM8K | 919 | 20.3 | 20.7 | +0.3 [-1.2, +1.7] | 0.78 (1) |
| 1 removed | GSM-Hard | 909 | 10.9 | 12.1 | +1.2 [-0.2, +2.6] | 0.144 (0.43) |
| layer 21 | GSM8K | 919 | 25.2 | 46.0 | +20.8 [+17.8, +23.8] | 5.41e-40 (3.2e-39) |
| layer 21 | GSM-Hard | 909 | 7.8 | 17.9 | +10.1 [+7.9, +12.3] | 6.92e-20 (3.5e-19) |
| layer 22 | GSM8K | 919 | 2.7 | 42.8 | +40.0 [+36.8, +43.3] | 5.65e-100 (4.5e-99) |
| layer 22 | GSM-Hard | 909 | 2.0 | 22.4 | +20.5 [+17.8, +23.2] | 4.68e-50 (3.3e-49) |

## Confirmation on 500 untouched GSM8K train problems (frozen layers and settings)

| Config | CoT | CoT, paused (control) | CoT + calculator | Δ [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| 0 removed | 80.2 | 80.4 | 79.4 | -1.0 [-3.0, +0.8] | 0.424 (0.78) |
| 1 removed | 25.0 | 24.8 | 26.0 | +1.2 [-1.0, +3.6] | 0.392 (0.78) |
| layer 21 | 28.6 | 28.4 | 58.8 | +30.4 [+25.8, +35.0] | 3.64e-34 (1.1e-33) |
| layer 22 | 1.6 | 2.0 | 55.4 | +53.4 [+49.0, +57.8] | 5.69e-79 (2.3e-78) |

## E9: which kind of help restores accuracy (gold expression given, GSM8K test)

Final-answer accuracy %, same exact rule, same 1205 problems in every column (95% bootstrap CI). Δ: paired difference from the model doing everything, then McNemar p, Holm-adjusted over the 12 E9 tests. Scheduler v3, 12 tokens per operation.

| Layers removed | Model does everything | Calculator does the arithmetic | Δ, p | Our code keeps track of the steps | Δ, p | Scheduler: every step right | Scheduler: steps right |
|---|---|---|---|---|---|---|---|
| 0 removed | 91.6 [90.0, 93.1] | 89.6 [87.9, 91.3] | -2.0 [-3.3, -0.7], 0.013 | 95.6 [94.4, 96.8] | +4.0 [+2.2, +5.8], 0.00011 | 95.2 | 98.5 |
| 1 removed | 43.3 [40.5, 46.1] | 43.7 [40.8, 46.4] | +0.3 [-1.0, +1.7], 1 | 95.4 [94.1, 96.5] | +52.0 [+49.0, +55.0], 3.2e-162 | 94.7 | 98.1 |
| 2 removed | 35.5 [32.9, 38.2] | 39.8 [36.9, 42.5] | +4.2 [+2.6, +6.0], 1e-05 | 88.7 [86.9, 90.5] | +53.2 [+50.1, +56.3], 7.3e-162 | 88.0 | 96.4 |
| 3 removed | 25.2 [22.8, 27.6] | 28.0 [25.6, 30.6] | +2.8 [+0.7, +4.8], 0.022 | 86.6 [84.7, 88.5] | +61.4 [+58.5, +64.4], 6.1e-192 | 86.2 | 95.5 |
| layer 21 | 36.6 [33.9, 39.3] | 80.4 [78.2, 82.7] | +43.8 [+40.9, +46.8], 1.3e-136 | 29.5 [27.0, 32.0] | -7.1 [-9.6, -4.5], 1.9e-06 | 28.6 | 65.5 |
| layer 22 | 2.5 [1.7, 3.4] | 73.5 [71.0, 76.0] | +71.0 [+68.5, +73.6], 2e-247 | 2.2 [1.4, 3.0] | -0.3 [-1.4, +0.7], 1 | 0.4 | 17.0 |

Not scored: 2 problems whose expression the scheduler cannot split. The scheduler got no value it accepts from the model on 10, 9, 24, 29, 142, 343 problems (counted wrong); by reason: 0 removed: continues the calculation 9, no number 1; 1 removed: continues the calculation 9; 2 removed: continues the calculation 22, no number 2; 3 removed: continues the calculation 26, no number 2, fraction not in lowest terms 1; layer 21: continues the calculation 138, no number 3, fraction not in lowest terms 1; layer 22: fraction not in lowest terms 9, continues the calculation 331, no number 2, incomplete fraction 1.

Token budget (12 tokens per operation): the model used all of them on 99.9%, 99.3%, 98.5%, 95.9%, 100.0%, 99.9% of steps. That is expected: it keeps writing after the value, and only the leading value is read. What matters is a value that ran into the end of the budget and so may be cut off; problems with one: 3, 4, 4, 9, 14, 7.

Final-answer accuracy % by number of operations in the gold expression (model / calculator / our code):

| Layers removed | 1-2 ops (n) | 3 ops (n) | 4 ops (n) | 5+ ops (n) |
|---|---|---|---|---|
| 0 removed | 95.5 / 96.6 / 98.1 (266) | 96.9 / 96.3 / 96.9 (294) | 91.9 / 88.7 / 94.1 (221) | 85.4 / 81.1 / 93.9 (424) |
| 1 removed | 89.5 / 87.2 / 97.7 (266) | 55.8 / 56.1 / 96.6 (294) | 27.1 / 28.1 / 95.0 (221) | 14.2 / 15.8 / 93.2 (424) |
| 2 removed | 79.7 / 81.6 / 93.6 (266) | 48.6 / 54.4 / 91.5 (294) | 18.1 / 23.5 / 89.1 (221) | 7.8 / 11.8 / 83.5 (424) |
| 3 removed | 62.0 / 61.3 / 92.5 (266) | 29.3 / 34.4 / 89.5 (294) | 14.0 / 17.6 / 84.2 (221) | 5.2 / 8.3 / 82.3 (424) |
| layer 21 | 60.5 / 95.1 / 47.7 (266) | 42.2 / 85.7 / 36.4 (294) | 34.8 / 81.9 / 22.6 (221) | 18.6 / 66.7 / 17.0 (424) |
| layer 22 | 4.5 / 90.2 / 3.0 (266) | 3.1 / 84.7 / 2.0 (294) | 2.3 / 67.0 / 2.3 (221) | 0.9 / 58.7 / 1.7 (424) |

Robustness (accuracy %, model / calculator / our code): problems without repeating-decimal intermediate values, and problems where the model never gave the calculator the whole expression (then the calculator, not the model, kept track of the steps) or never gave it two or more operations at once.

| Layers removed | No repeating decimals (n) | Whole-expression calls | Without them | 2+ operation calls | Without them |
|---|---|---|---|---|---|
| 0 removed | 92.6 / 90.1 / 97.4 (1170) | 0.8% | 91.6 / 90.1 / 95.6 | 14.4% | 93.2 / 91.9 / 96.0 |
| 1 removed | 43.2 / 43.8 / 97.1 (1170) | 1.2% | 42.9 / 43.7 / 95.3 | 12.7% | 44.3 / 44.4 / 95.9 |
| 2 removed | 35.6 / 39.7 / 90.3 (1170) | 2.2% | 35.6 / 39.0 / 88.6 | 18.9% | 38.7 / 40.7 / 89.9 |
| 3 removed | 25.6 / 28.2 / 88.5 (1170) | 7.9% | 24.9 / 27.7 / 86.7 | 32.4% | 30.0 / 31.9 / 86.9 |
| layer 21 | 37.3 / 80.9 / 30.4 (1170) | 2.6% | 36.9 / 81.9 / 29.6 | 26.9% | 44.2 / 87.5 / 33.0 |
| layer 22 | 2.5 / 74.4 / 2.2 (1170) | 3.2% | 2.5 / 74.6 / 2.1 | 19.1% | 2.2 / 77.9 / 2.2 |

## Scheduler token budget (dev, 100 problems): 12 vs 32 tokens per operation

| Layers removed | 12 tokens | 32 tokens | Δ (32 − 12), McNemar p | values at the cap (12 / 32) |
|---|---|---|---|---|
| 0 removed | 92.0 | 92.0 | +0.0 [+0.0, +0.0], 1 | 0 / 0 |
| 1 removed | 93.0 | 93.0 | +0.0 [+0.0, +0.0], 1 | 1 / 0 |
| 2 removed | 84.0 | 84.0 | +0.0 [+0.0, +0.0], 1 | 1 / 0 |
| 3 removed | 84.0 | 84.0 | +0.0 [+0.0, +0.0], 1 | 0 / 0 |
| layer 21 | 30.0 | 30.0 | +0.0 [+0.0, +0.0], 1 | 1 / 0 |
| layer 22 | 1.0 | 1.0 | +0.0 [+0.0, +0.0], 1 | 1 / 0 |

## Wrong answers that leave out part of the expression (gold expression given, GSM8K test)

A wrong answer counts when it equals the gold expression with one operand subtree dropped, e.g. `52*(1+3+2*3)` answered 208 = 52*(1+3). Chance: the same answers paired with other problems' expressions (5 shuffles).

| Layers removed | Wrong answers | Part of the expression left out | Chance |
|---|---|---|---|
| 0 removed | 100 | 44 (44.0%) | 2.6% |
| 1 removed | 683 | 422 (61.8%) | 3.2% |
| 2 removed | 774 | 394 (50.9%) | 3.7% |
| 3 removed | 894 | 390 (43.6%) | 3.8% |
| layer 21 | 763 | 116 (15.2%) | 3.6% |
| layer 22 | 1168 | 158 (13.5%) | 5.0% |

## Run-to-run variation: the same method run two ways

`cot_loop` pauses at every `=` and inserts nothing, so it is `cot` run differently: any difference comes from how the model was run (batch layout, reduced precision). `cot_calc_fast` is `cot_calc` in a single generate call that fires on slightly fewer `=` tokens and stops at 768 tokens in total, so its gaps also include these small differences in the method.

| Pair | Runs compared | Largest accuracy gap | Same correctness | Word-for-word same text |
|---|---|---|---|---|
| cot vs cot_loop | 18 | 1.1 points | 95.4-99.7% | 18.7-61.4% |
| cot_calc vs cot_calc_fast | 8 | 0.7 points | 93.8-98.0% | 19.4-59.6% |

| Split | Config | Data | Pair | n | Accuracy a | Accuracy b | Gap | Same correctness | Same text |
|---|---|---|---|---|---|---|---|---|---|
| test | 0 removed | GSM8K | cot vs cot_loop | 1219 | 71.9 | 71.5 | -0.3 | 96.6 | 57.6 |
| test | 0 removed | GSM-Hard | cot vs cot_loop | 1208 | 35.8 | 36.3 | +0.5 | 96.4 | 49.5 |
| test | 0 removed | GSM8K | cot_calc vs cot_calc_fast | 1219 | 71.2 | 71.6 | +0.4 | 96.0 | 58.4 |
| test | 1 removed | GSM8K | cot vs cot_loop | 1219 | 22.6 | 22.8 | +0.2 | 95.4 | 38.6 |
| test | 1 removed | GSM-Hard | cot vs cot_loop | 1208 | 10.4 | 10.9 | +0.5 | 96.4 | 32.4 |
| test | 1 removed | GSM8K | cot_calc vs cot_calc_fast | 1219 | 23.2 | 23.0 | -0.2 | 95.5 | 38.9 |
| test | 2 removed | GSM8K | cot vs cot_loop | 1219 | 16.9 | 16.7 | -0.2 | 95.5 | 36.7 |
| test | 2 removed | GSM-Hard | cot vs cot_loop | 1208 | 5.9 | 6.0 | +0.1 | 97.6 | 30.9 |
| test | 2 removed | GSM8K | cot_calc vs cot_calc_fast | 1219 | 17.9 | 18.0 | +0.2 | 94.9 | 36.7 |
| test | 3 removed | GSM8K | cot vs cot_loop | 1219 | 8.6 | 7.5 | -1.1 | 95.9 | 36.8 |
| test | 3 removed | GSM-Hard | cot vs cot_loop | 1208 | 2.6 | 2.1 | -0.6 | 98.8 | 34.2 |
| test | 3 removed | GSM8K | cot_calc vs cot_calc_fast | 1219 | 8.6 | 8.5 | -0.1 | 95.2 | 36.3 |
| test | 4 removed | GSM8K | cot vs cot_loop | 1219 | 1.7 | 1.6 | -0.2 | 98.5 | 18.7 |
| test | 4 removed | GSM-Hard | cot vs cot_loop | 1208 | 0.4 | 0.6 | +0.2 | 99.7 | 34.8 |
| test | 4 removed | GSM8K | cot_calc vs cot_calc_fast | 1219 | 1.8 | 1.8 | +0.0 | 98.0 | 19.4 |
| test | layer 21 | GSM8K | cot vs cot_loop | 1219 | 26.7 | 26.7 | +0.0 | 96.1 | 39.8 |
| test | layer 21 | GSM-Hard | cot vs cot_loop | 1208 | 7.9 | 7.8 | -0.2 | 98.8 | 26.0 |
| test | layer 21 | GSM8K | cot_calc vs cot_calc_fast | 1219 | 51.3 | 50.5 | -0.7 | 93.8 | 42.2 |
| test | layer 22 | GSM8K | cot vs cot_loop | 1219 | 2.4 | 2.6 | +0.2 | 98.8 | 37.7 |
| test | layer 22 | GSM-Hard | cot vs cot_loop | 1208 | 1.7 | 1.9 | +0.2 | 99.3 | 37.2 |
| test | layer 22 | GSM8K | cot_calc vs cot_calc_fast | 1219 | 48.3 | 49.0 | +0.7 | 94.6 | 43.2 |
| confirm | 0 removed | GSM8K | cot vs cot_loop | 500 | 80.2 | 80.4 | +0.2 | 97.4 | 61.4 |
| confirm | 0 removed | GSM8K | cot_calc vs cot_calc_fast | 500 | 79.4 | 79.8 | +0.4 | 97.2 | 59.6 |
| confirm | 1 removed | GSM8K | cot vs cot_loop | 500 | 25.0 | 24.8 | -0.2 | 97.4 | 39.2 |
| confirm | layer 21 | GSM8K | cot vs cot_loop | 500 | 28.6 | 28.4 | -0.2 | 96.2 | 42.4 |
| confirm | layer 22 | GSM8K | cot vs cot_loop | 500 | 1.6 | 2.0 | +0.4 | 98.4 | 40.0 |

## Answers that loop on an exact fraction (test, calculator; the calculator gets back its own fraction at least 3 times)

| Layers removed | Dataset | Answers | Looping | Of these: out of tokens | Of these: correct |
|---|---|---|---|---|---|
| 0 removed | GSM8K | 1219 | 1 (0.1%) | 1 | 0 |
| 0 removed | GSM-Hard | 1208 | 53 (4.4%) | 53 | 0 |
| 1 removed | GSM8K | 1219 | 0 (0.0%) | 0 | 0 |
| 1 removed | GSM-Hard | 1208 | 18 (1.5%) | 18 | 0 |
| 2 removed | GSM8K | 1219 | 0 (0.0%) | 0 | 0 |
| 2 removed | GSM-Hard | 1208 | 16 (1.3%) | 16 | 0 |
| 3 removed | GSM8K | 1219 | 0 (0.0%) | 0 | 0 |
| 3 removed | GSM-Hard | 1208 | 18 (1.5%) | 18 | 0 |
| 4 removed | GSM8K | 1219 | 17 (1.4%) | 17 | 0 |
| 4 removed | GSM-Hard | 1208 | 25 (2.1%) | 24 | 0 |
| layer 21 | GSM8K | 1219 | 6 (0.5%) | 4 | 0 |
| layer 21 | GSM-Hard | 1208 | 56 (4.6%) | 40 | 0 |
| layer 22 | GSM8K | 1219 | 0 (0.0%) | 0 | 0 |
| layer 22 | GSM-Hard | 1208 | 57 (4.7%) | 57 | 0 |

## E8: which layers to remove when a calculator is available

### Greedy layer search on 200 calibration problems (GSM8K train, disjoint from the confirmation split)

Each step removes the layer whose removal keeps calibration accuracy highest (candidates 1-27; stop below 10%). TALE-style scores plain chain of thought; tool-aware scores it with the calculator. No layer removed: 80.0% / 80.0%.

| Step | TALE-style: layer removed, accuracy | Tool-aware: layer removed, accuracy |
|---|---|---|
| 1 | 27, 71.0% | 27, 73.0% |
| 2 | 3, 67.5% | 3, 67.5% |
| 3 | 4, 46.5% | 4, 50.5% |
| 4 | 17, 28.0% | 20, 30.0% |
| 5 | 18, 13.5% | 25, 14.5% |
| 6 | 14, 5.5% | 26, 9.0% |

Stopped: tale: best accuracy 0.055 below 0.1; tool: best accuracy 0.090 below 0.1

### Test set (1,219 GSM8K problems): accuracy %, plain CoT / with calculator

| Layers removed | ShortGPT | Random (seed 0) | Random (seed 1) | TALE-style greedy | Tool-aware greedy |
|---|---|---|---|---|---|
| 0 | 71.9 / 71.6 | - | - | 71.9 / 71.6 | 71.9 / 71.6 |
| 1 | 22.6 / 23.0 | - | - | 63.7 / 65.9 | same layers |
| 2 | 16.9 / 18.0 | 25.2 / 25.3 | 16.7 / 16.7 | 53.7 / 54.7 | same layers |
| 3 | 8.6 / 8.5 | - | - | 37.1 / 39.7 | same layers |
| 4 | 1.7 / 1.8 | 2.6 / 2.5 | 2.3 / 2.1 | 22.6 / 24.5 | 13.5 / 23.5 |
| 5 | - | - | - | 8.6 / 10.3 | 5.6 / 10.0 |
| 6 | 0.5 / 0.7 | 0.4 / 0.4 | 2.5 / 2.1 | 2.6 / 2.8 | 3.3 / 8.7 |
| 8 | 0.6 / 0.2 | 2.1 / 2.0 | 0.9 / 0.9 | - | - |
| 10 | 0.0 / 0.0 | - | - | - | - |

### Confirmation split (500 GSM8K train problems): accuracy %, plain CoT / with calculator

| Layers removed | ShortGPT | TALE-style greedy | Tool-aware greedy |
|---|---|---|---|
| 0 | 80.2 / 79.8 | 80.2 / 79.8 | 80.2 / 79.8 |
| 1 | 25.0 / - | - | - |
| 2 | 17.6 / 17.8 | 58.2 / 60.6 | same layers |
| 4 | 1.2 / 1.8 | 24.8 / 28.4 | 13.0 / 23.0 |
| 6 | - | 1.4 / 2.4 | 2.2 / 7.0 |

### Paired tests (26 tests; exact McNemar, Holm-adjusted over all of them)

| Split | Layers removed | Comparison | n | A | B | Δ (A − B) [95% CI] | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| test | 1 | greedy (TALE-style) vs ShortGPT, plain CoT | 1219 | 63.7 | 22.6 | +41.1 [+38.0, +44.2] | 1.7e-111 | 4.3e-110 |
| test | 2 | greedy (TALE-style) vs ShortGPT, plain CoT | 1219 | 53.7 | 16.9 | +36.8 [+33.6, +39.9] | 2.3e-94 | 5.7e-93 |
| test | 3 | greedy (TALE-style) vs ShortGPT, plain CoT | 1219 | 37.1 | 8.6 | +28.5 [+25.4, +31.4] | 3.9e-68 | 9.4e-67 |
| test | 4 | greedy (TALE-style) vs ShortGPT, plain CoT | 1219 | 22.6 | 1.7 | +20.8 [+18.5, +23.4] | 1.5e-63 | 3.5e-62 |
| test | 4 | tool-aware vs TALE-style, with calculator | 1219 | 23.5 | 24.5 | -1.1 [-3.8, +1.6] | 0.48 | 1 |
| test | 4 | tool-aware vs TALE-style, plain CoT | 1219 | 13.5 | 22.6 | -9.0 [-11.7, -6.5] | 2.9e-11 | 5e-10 |
| test | 4 | calculator effect on the tale layer set | 1219 | 24.5 | 22.6 | +2.0 [+0.4, +3.5] | 0.015 | 0.12 |
| test | 4 | calculator effect on the tool layer set | 1219 | 23.5 | 13.5 | +9.9 [+7.9, +12.0] | 1.1e-21 | 2.1e-20 |
| test | 5 | tool-aware vs TALE-style, with calculator | 1219 | 10.0 | 10.3 | -0.3 [-2.6, +2.0] | 0.83 | 1 |
| test | 5 | tool-aware vs TALE-style, plain CoT | 1219 | 5.6 | 8.6 | -3.0 [-5.1, -1.0] | 0.0044 | 0.048 |
| test | 5 | calculator effect on the tale layer set | 1219 | 10.3 | 8.6 | +1.7 [+0.6, +3.0] | 0.0065 | 0.058 |
| test | 5 | calculator effect on the tool layer set | 1219 | 10.0 | 5.6 | +4.4 [+3.0, +5.9] | 3.5e-10 | 5.2e-09 |
| test | 6 | tool-aware vs TALE-style, with calculator | 1219 | 8.7 | 2.8 | +5.9 [+4.1, +7.7] | 1.1e-10 | 1.8e-09 |
| test | 6 | tool-aware vs TALE-style, plain CoT | 1219 | 3.3 | 2.6 | +0.7 [-0.7, +2.1] | 0.41 | 1 |
| test | 6 | calculator effect on the tale layer set | 1219 | 2.8 | 2.6 | +0.2 [-0.7, +1.0] | 0.85 | 1 |
| test | 6 | calculator effect on the tool layer set | 1219 | 8.7 | 3.3 | +5.4 [+3.9, +6.9] | 2.4e-13 | 4.6e-12 |
| confirm | 2 | greedy (TALE-style) vs ShortGPT, plain CoT | 500 | 58.2 | 17.6 | +40.6 [+35.8, +45.4] | 1.3e-45 | 2.8e-44 |
| confirm | 4 | greedy (TALE-style) vs ShortGPT, plain CoT | 500 | 24.8 | 1.2 | +23.6 [+19.8, +27.6] | 1.6e-30 | 3.4e-29 |
| confirm | 4 | tool-aware vs TALE-style, with calculator | 500 | 23.0 | 28.4 | -5.4 [-9.8, -0.8] | 0.024 | 0.17 |
| confirm | 4 | tool-aware vs TALE-style, plain CoT | 500 | 13.0 | 24.8 | -11.8 [-16.2, -7.6] | 1.3e-07 | 1.8e-06 |
| confirm | 4 | calculator effect on the tale layer set | 500 | 28.4 | 24.8 | +3.6 [+1.2, +6.0] | 0.0051 | 0.051 |
| confirm | 4 | calculator effect on the tool layer set | 500 | 23.0 | 13.0 | +10.0 [+7.2, +13.0] | 1e-11 | 1.9e-10 |
| confirm | 6 | tool-aware vs TALE-style, with calculator | 500 | 7.0 | 2.4 | +4.6 [+2.2, +7.0] | 0.00043 | 0.0052 |
| confirm | 6 | tool-aware vs TALE-style, plain CoT | 500 | 2.2 | 1.4 | +0.8 [-0.6, +2.4] | 0.45 | 1 |
| confirm | 6 | calculator effect on the tale layer set | 500 | 2.4 | 1.4 | +1.0 [-0.2, +2.4] | 0.23 | 1 |
| confirm | 6 | calculator effect on the tool layer set | 500 | 7.0 | 2.2 | +4.8 [+2.8, +7.0] | 8.4e-06 | 0.00011 |

### ShortGPT's layers against random layer sets of the same size (test; exact McNemar, not corrected)

| Layers removed | Random seed | Condition | ShortGPT | Random | Δ (ShortGPT − random) [95% CI] | p |
|---|---|---|---|---|---|---|
| 2 | 0 | plain CoT | 16.9 | 25.2 | -8.3 [-11.2, -5.4] | 5.4e-08 |
| 2 | 0 | with calculator | 18.0 | 25.3 | -7.2 [-10.2, -4.2] | 2.8e-06 |
| 2 | 1 | plain CoT | 16.9 | 16.7 | +0.2 [-2.3, +2.8] | 0.9 |
| 2 | 1 | with calculator | 18.0 | 16.7 | +1.3 [-1.3, +3.9] | 0.36 |
| 4 | 0 | plain CoT | 1.7 | 2.6 | -0.9 [-2.0, +0.2] | 0.14 |
| 4 | 0 | with calculator | 1.8 | 2.5 | -0.7 [-1.8, +0.3] | 0.22 |
| 4 | 1 | plain CoT | 1.7 | 2.3 | -0.6 [-1.7, +0.5] | 0.38 |
| 4 | 1 | with calculator | 1.8 | 2.1 | -0.2 [-1.2, +0.7] | 0.75 |
| 6 | 0 | plain CoT | 0.5 | 0.4 | +0.1 [-0.4, +0.6] | 1 |
| 6 | 0 | with calculator | 0.7 | 0.4 | +0.3 [-0.2, +0.9] | 0.39 |
| 6 | 1 | plain CoT | 0.5 | 2.5 | -2.1 [-3.0, -1.1] | 4.1e-05 |
| 6 | 1 | with calculator | 0.7 | 2.1 | -1.3 [-2.2, -0.4] | 0.009 |
| 8 | 0 | plain CoT | 0.6 | 2.1 | -1.5 [-2.4, -0.6] | 0.0021 |
| 8 | 0 | with calculator | 0.2 | 2.0 | -1.7 [-2.5, -0.9] | 4.9e-05 |
| 8 | 1 | plain CoT | 0.6 | 0.9 | -0.3 [-1.0, +0.3] | 0.45 |
| 8 | 1 | with calculator | 0.2 | 0.9 | -0.7 [-1.2, -0.2] | 0.039 |

ShortGPT ahead in 4 of 16 comparisons; smallest p when ahead: 0.36

### Layers removed while keeping 90 / 75 / 50% of the full model's test accuracy (same condition)

| Method | Condition | 90% | 75% | 50% |
|---|---|---|---|---|
| ShortGPT | plain CoT | 0 | 0 | 0 |
| ShortGPT | with calculator | 0 | 0 | 0 |
| TALE-style greedy | plain CoT | 0 | 1 | 3 |
| TALE-style greedy | with calculator | 1 | 2 | 3 |
| Tool-aware greedy | plain CoT | 0 | 1 | 3 |
| Tool-aware greedy | with calculator | 1 | 2 | 3 |

### One layer removed at a time (200 calibration problems), with and without the calculator

| Layer | Plain CoT | With calculator | Calculator gain |
|---|---|---|---|
| 1 | 1.5 | 2.0 | +0.5 |
| 2 | 65.5 | 63.0 | -2.5 |
| 3 | 70.0 | 70.5 | +0.5 |
| 4 | 70.5 | 70.5 | +0.0 |
| 5 | 67.0 | 65.0 | -2.0 |
| 6 | 67.5 | 67.5 | +0.0 |
| 7 | 61.5 | 62.0 | +0.5 |
| 8 | 60.0 | 60.5 | +0.5 |
| 9 | 56.0 | 57.0 | +1.0 |
| 10 | 57.5 | 58.0 | +0.5 |
| 11 | 54.5 | 56.5 | +2.0 |
| 12 | 54.5 | 53.5 | -1.0 |
| 13 | 38.0 | 38.5 | +0.5 |
| 14 | 57.5 | 54.5 | -3.0 |
| 15 | 49.5 | 51.5 | +2.0 |
| 16 | 33.5 | 34.0 | +0.5 |
| 17 | 64.5 | 62.0 | -2.5 |
| 18 | 62.5 | 65.0 | +2.5 |
| 19 | 42.5 | 48.0 | +5.5 |
| 20 | 30.5 | 57.5 | +27.0 |
| 21 | 30.5 | 58.5 | +28.0 |
| 22 | 3.0 | 58.5 | +55.5 |
| 23 | 11.5 | 55.5 | +44.0 |
| 24 | 37.5 | 48.5 | +11.0 |
| 25 | 50.5 | 71.0 | +20.5 |
| 26 | 48.0 | 46.5 | -1.5 |
| 27 | 71.0 | 73.0 | +2.0 |

Spearman(calculator gain, E7 drop in log-probability of step results): 0.65 (layers 1-27); 0.66 (layers 1-26)

Spearman(Block Influence, calibration accuracy lost with plain CoT), layers 1-26: -0.35

### How sure is each greedy step? (calibration problems)

Chosen layer against the runner-up on the same problems: paired bootstrap 95% CI and exact McNemar (not corrected for multiple tests). Chosen again: share of 10,000 resamples of the problems in which the chosen layer still wins its step (ties to the lower Block Influence rank, as in the search).

| Search | Step | Chosen (accuracy %) | Runner-up (accuracy %) | Δ [95% CI] | p | Chosen again |
|---|---|---|---|---|---|---|
| TALE-style | 1 | 27 (71.0) | 4 (70.5) | +0.5 [-7.0, +8.0] | 1 | 36% |
| TALE-style | 2 | 3 (67.5) | 2 (60.0) | +7.5 [+0.5, +14.5] | 0.053 | 98% |
| TALE-style | 3 | 4 (46.5) | 17 (44.0) | +2.5 [-5.0, +10.0] | 0.6 | 69% |
| TALE-style | 4 | 17 (28.0) | 24 (26.5) | +1.5 [-6.0, +9.0] | 0.8 | 59% |
| TALE-style | 5 | 18 (13.5) | 26 (11.0) | +2.5 [-3.0, +8.0] | 0.47 | 70% |
| TALE-style | 6 | 14 (5.5) | 16 (5.0) | +0.5 [-4.0, +5.0] | 1 | 28% |
| tool-aware | 1 | 27 (73.0) | 25 (71.0) | +2.0 [-5.5, +9.5] | 0.69 | 48% |
| tool-aware | 2 | 3 (67.5) | 2 (60.0) | +7.5 [+0.0, +15.0] | 0.067 | 94% |
| tool-aware | 3 | 4 (50.5) | 25 (44.0) | +6.5 [-1.0, +14.0] | 0.12 | 93% |
| tool-aware | 4 | 20 (30.0) | 24 (28.5) | +1.5 [-5.5, +8.5] | 0.78 | 35% |
| tool-aware | 5 | 25 (14.5) | 9 (14.5) | +0.0 [-6.0, +6.5] | 1 | 40% |
| tool-aware | 6 | 26 (9.0) | 17 (5.5) | +3.5 [-1.5, +8.5] | 0.23 | 84% |
