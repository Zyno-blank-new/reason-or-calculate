"""Figures for the report (report/figures/), from saved results only. No GPU.

    python scripts/report_figures.py

Draws four figures sized for the report's single-column page, in Times New Roman like the text:
- fig_method: the calculator inside the chain of thought, on one real test problem with layer 22 removed
  (the model's own text from results/runs/test/r22/{cot,cot_calc,cot_loop}_gsm8k.jsonl, id gsm8k-59).
- fig_help: kinds of help (E9): the model gets the correct expression and only has to compute it;
  (a) by layers removed, (b) by number of operations with layer 16 removed.
- fig_layers: one layer removed at a time: accuracy with and without the calculator (E8's first search
  step), the probe's log-probability drops (E7), and Block Influence.
- fig8_layer_selection: layer choice by ShortGPT, random, TALE-style and tool-aware search (E8), from the
  same saved summaries and search paths as scripts/analyze.py's version.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402  (its helpers read the E8 results; its plot style is replaced below)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
STALE = ("fig2_calculator_effect", "fig7_tracking_vs_arithmetic", "fig10_accuracy_by_operations")  # old drafts

# Same palette and style as scripts/analyze.py
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, NEUTRAL, BAND = "#191919", "#666666", "#e6e6e6", "#a6a6a6", "#fdeee6"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "savefig.dpi": 200,
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42,
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def example(cond: str, pid: str = "gsm8k-59") -> dict:
    for line in open(ROOT / "results" / "runs" / "test" / "r22" / f"{cond}_gsm8k.jsonl"):
        row = json.loads(line)
        if row["id"] == pid:
            return row
    raise SystemExit(f"{pid} not found for {cond}")


def fig_method() -> None:
    """Three runs of the same problem with layer 22 removed. The text pieces are checked against the saved
    responses, so the figure cannot drift from the data. If they no longer match (for example after new
    runs), the figure is skipped with a message and the other figures are still drawn."""
    plain, calc, loop = example("cot"), example("cot_calc"), example("cot_loop")
    matches = ("6 \\times 20 = 180" in plain["response"] and plain["pred"] == 195
               and [c["value"] for c in calc["calls"]] == ["120", "187"] and calc["pred"] == 187
               and "6 \\times 20 = 180" in loop["response"] and loop["pred"] == 195
               # the control paused at each of its three "=" (4 rounds) and the model wrote "180 + 67 =" twice
               and loop["response"].count("=") == 3 and loop["rounds"] == 4
               and "180 + 67 = 180 + 67 = 195" in loop["response"])
    if not matches:
        print("skipped fig_method: the saved answers to gsm8k-59 (layer 22 removed) no longer match the drawn example")
        return
    lanes = [
        ("Plain CoT (baseline)", [("6 × 20 = 180 … 180 + 67 = 195", "model")], "answer 195 (wrong)"),
        ("CoT + calculator (ours)",
         [("6 × 20 =", "model"), ("", "pause"), ("120", "calc"), (" … 120 + 67 =", "model"), ("", "pause"),
          ("187", "calc")], "answer 187 (correct)"),
        ("Control (pauses only)",
         # short pieces: matplotlib measures long strings a little too wide, which shifts the next marker
         [("6 × 20 =", "model"), ("", "pause"), (" 180 …", "model"), (" 180 + 67 =", "model"), ("", "pause"),
          (" 180 + 67 =", "model"), ("", "pause"), (" 195", "model")], "answer 195 (wrong)"),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1)
    ax.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()

    def width(t) -> float:
        bb = t.get_window_extent(renderer=renderer)
        (x0, _), (x1, _) = to_data.transform([(bb.x0, 0), (bb.x1, 0)])
        return x1 - x0

    def pause(x: float, y: float, h: float = 0.075) -> float:
        for dx in (0.006, 0.019):
            ax.add_patch(Rectangle((x + dx, y - h / 2), 0.008, h, color=NEUTRAL, lw=0))
        return x + 0.034

    def chip(x: float, y: float, text: str) -> float:
        t = ax.text(x + 0.012, y, text, fontsize=8, va="center", ha="left", color="white", fontweight="bold",
                    zorder=3)
        w = width(t)
        ax.add_patch(FancyBboxPatch((x + 0.004, y - 0.05), w + 0.016, 0.10,
                                    boxstyle="round,pad=0,rounding_size=0.012", color=ORANGE, lw=0, zorder=2))
        return x + w + 0.024

    y = 0.95
    for label, pieces, verdict in lanes:
        ax.text(0.0, y, label, fontsize=8.2, fontweight="bold", va="center", ha="left")
        ax.text(1.0, y, verdict, fontsize=8.2, va="center", ha="right", color=TEXT)
        y -= 0.135
        x = 0.02
        for text, kind in pieces:
            if kind == "pause":
                x = pause(x, y)
            elif kind == "calc":
                x = chip(x, y, text)
            else:
                t = ax.text(x, y, text, fontsize=8, va="center", ha="left", color=TEXT)
                x += width(t)
        y -= 0.19
    # key, laid out left to right
    y = 0.04
    x = chip(0.0, y, "  ")
    t = ax.text(x + 0.012, y, "value written by the calculator", fontsize=7.4, va="center", color=TEXT2)
    x = pause(x + 0.012 + width(t) + 0.04, y)
    ax.text(x + 0.008, y, "generation pauses at \u201c=\u201d", fontsize=7.4, va="center", color=TEXT2)
    save(fig, "fig_method")


def summary() -> dict:
    return json.loads((ROOT / "results" / "analysis" / "summary.json").read_text())


def fig_help() -> None:
    """E9: final-answer accuracy when the model gets the correct expression, with three kinds of help:
    (a) by layers removed, (b) by number of operations with layer 16 removed."""
    e9 = summary()["e9"]
    names = {"d0": "none", "d1": "16", "d2": "15, 16", "d3": "14\u201316", "r21": "21", "r22": "22"}
    # orange is the calculator in every figure; blue is the model keeping track
    series = (("model", "Model does both", NEUTRAL),
              ("calculator", "Calculator does the arithmetic", ORANGE),
              ("scheduler", "Our code keeps track of the steps", BLUE))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.9, 2.2), gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.2})
    w = 0.26
    for j, (key, name, color) in enumerate(series):
        xs = [i + (j - 1) * w for i in range(len(e9))]
        ys = [100 * e[key]["acc"] for e in e9]
        lo = [100 * (e[key]["acc"] - e[key]["ci95"][0]) for e in e9]
        hi = [100 * (e[key]["ci95"][1] - e[key]["acc"]) for e in e9]
        ax.bar(xs, ys, w, color=color, edgecolor="white", linewidth=0.8, label=name, yerr=[lo, hi],
               error_kw={"ecolor": TEXT, "elinewidth": 0.8, "capsize": 0})
    n_depth = sum(1 for e in e9 if e["config"][0] == "d")
    ax.axvline(n_depth - 0.5, color=TEXT2, lw=0.8, ls=":")
    ax.set_xticks(range(len(e9)), [names[e["config"]] for e in e9])
    ax.set_xlabel("Layers removed: ShortGPT\u2019s order (left), one layer alone (right)")
    ax.set_ylabel("Correct (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.55, len(e9) - 0.45)
    ax.grid(axis="x", visible=False)
    ax.set_title("(a) By layers removed", loc="left")
    d1 = next(e for e in e9 if e["config"] == "d1")["by_operations"]
    d0 = next(e for e in e9 if e["config"] == "d0")["by_operations"]
    groups = ["1-2", "3", "4", "5+"]
    xs = list(range(len(groups)))
    for key, name, color in series:
        bx.plot(xs, [100 * d1[g][key] for g in groups], "-o", color=color, ms=3.4, lw=1.6)
    full, = bx.plot(xs, [100 * d0[g]["model"] for g in groups], "--", color=TEXT, lw=1.0,
                    label="Full model, no help")
    bx.set_xticks(xs, ["1\u20132", "3", "4", "5+"])
    bx.set_xlabel("Operations in the expression")
    bx.set_ylim(0, 100)
    bx.set_xlim(-0.3, len(groups) - 0.7)
    bx.set_yticklabels([])
    bx.set_title("(b) Layer 16 removed", loc="left")
    bx.legend(handles=[full], loc="lower left")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3)
    save(fig, "fig_help")


def fig_layers() -> None:
    """One layer removed at a time: (a) accuracy with and without the calculator, (b) the probe, (c) BI."""
    s = summary()
    sweep = {e["layer"]: e for e in s["e8"]["single_layer"]}
    base = s["e8"]["single_layer_base"]["cot"]
    singles = {e["layer"]: e for e in s["ablation"]["singles"]}
    layers = list(range(1, 28))
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(6.6, 3.4), sharex=True,
                                  gridspec_kw={"height_ratios": [1.3, 1.0, 0.6], "hspace": 0.42})
    runs = []  # contiguous runs of layers where the calculator wins back at least 10 points, as in analyze.py
    for k in layers:
        if sweep[k]["gain"] is not None and sweep[k]["gain"] >= 0.10:
            if runs and runs[-1][-1] == k - 1:
                runs[-1].append(k)
            else:
                runs.append([k])
    for ax in (a, b, c):
        for r in runs:
            ax.axvspan(r[0] - 0.5, r[-1] + 0.5, color=BAND, lw=0, zorder=0)
    cot = [100 * sweep[k]["cot"] for k in layers]
    a.plot(layers, cot, "-o", color=BLUE, ms=3.4, lw=1.5, label="Plain chain of thought")
    a.plot(layers, [100 * sweep[k]["calculator"] for k in layers], "-s", color=ORANGE, ms=3.4, lw=1.5,
           label="With the calculator")
    a.axhline(100 * base, color=TEXT2, lw=1, ls="--")
    a.text(0.7, 100 * base + 4.5, "no layer removed", fontsize=8, color=TEXT2)
    if runs:  # label the run with the largest gain
        top = max(runs, key=lambda r: max(sweep[k]["gain"] for k in r))
        span = f"layers {top[0]}\u2013{top[-1]}" if len(top) > 1 else f"layer {top[0]}"
        a.text((top[0] + top[-1]) / 2, 100 * base + 4.5, f"largest calculator gains: {span}", fontsize=8,
               color=TEXT, ha="center")
    a.annotate("ShortGPT removes layer 16 first", (16, cot[15]), xytext=(16, 7), ha="center", fontsize=8,
               color=TEXT, arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8, "shrinkB": 3})
    a.set_ylim(0, 100)
    a.set_ylabel("Accuracy (%)")
    a.set_title("(a) Accuracy with one layer removed", loc="left")
    a.legend(loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=1)
    floor = 1e-3  # log axis: drops below 0.001 nats are drawn at 0.001
    b.plot(layers, [max(singles[k]["operand"]["logp_drop"]["mean"], floor) for k in layers], "-o", color=BLUE,
           ms=3.2, lw=1.5, label="operands (what to compute)")
    b.plot(layers, [max(singles[k]["result"]["logp_drop"]["mean"], floor) for k in layers], "-o", color=ORANGE,
           ms=3.2, lw=1.5, label="results after \u201c=\u201d (the arithmetic)")
    b.set_yscale("log")
    b.set_ylabel("Drop (nats)")
    b.set_title("(b) Probe: drop in log-probability of the next number in correct solutions", loc="left")
    b.legend(loc="upper left", ncol=1, bbox_to_anchor=(0.12, 1.04))
    bi = [singles[k]["block_influence"] for k in layers]
    c.bar(layers, bi, color=[BLUE if k == 16 else NEUTRAL for k in layers], width=0.7)
    c.set_yscale("log")
    c.set_ylim(0.028, 0.32)
    c.set_ylabel("BI")
    for ax, ticks in ((b, [0.001, 0.01, 0.1, 1]), (c, [0.04, 0.1, 0.2])):
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(NullLocator())
    c.set_title("(c) ShortGPT\u2019s Block Influence (the lowest is removed first, layer 16 in blue)", loc="left")
    c.set_xticks(layers)
    c.set_xlabel("Layer removed")
    c.set_xlim(0.4, 27.6)
    save(fig, "fig_layers")


def fig_search() -> None:
    """E8: test accuracy as layers are removed, chosen by ShortGPT, by the two greedy searches, or at random.
    Same data as analyze.fig_e8: search paths from results/search/paths.json, accuracies from the saved
    test-split summaries."""
    A = analyze
    paths = json.loads((A.SEARCH / "paths.json").read_text())

    def name_of(removed) -> str:
        return "r" + "_".join(map(str, sorted(removed)))

    greedy = {m: {0: "d0", **{st["depth"]: name_of(st["removed"]) for st in paths["methods"][m]["steps"]}}
              for m in ("tale", "tool")}
    methods = {"ShortGPT": {k: f"d{k}" for k in A.SHORTGPT_DEPTHS}, "TALE-style greedy": greedy["tale"],
               "Tool-aware greedy": greedy["tool"]}
    randoms = {seed: {k: f"rand{seed}_d{k}" for k in A.RANDOM_DEPTHS} for seed in A.RANDOM_SEEDS}

    def accs(sets: dict, cond: str) -> dict:
        return {k: (A.acc_at(A.RUNS, cfg, cond) or {}).get("acc") for k, cfg in sets.items()}

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.2), sharey=True)
    styles = (("ShortGPT", AQUA, "-", "o"), ("TALE-style greedy", BLUE, "-", "o"),
              ("Tool-aware greedy", ORANGE, "--", "s"))
    for ax, cond, title in zip(axes, ("cot", A.FAST), ("(a) Without the calculator", "(b) With the calculator")):
        for name, color, ls, marker in styles:
            pts = sorted((k, v) for k, v in accs(methods[name], cond).items() if v is not None)
            ax.plot([k for k, _ in pts], [100 * v for _, v in pts], linestyle=ls, marker=marker, color=color,
                    label=name, markersize=4.5, lw=1.8)
        pts = [(k, v) for seed in randoms for k, v in accs(randoms[seed], cond).items() if v is not None]
        ax.scatter([k for k, _ in pts], [100 * v for _, v in pts], s=18, color=NEUTRAL, edgecolor="white",
                   linewidth=0.6, zorder=3, label="Random layers (2 seeds)")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Layers removed")
        ax.set_xticks(range(0, 11, 2))
        ax.set_ylim(0, 80)
    axes[0].set_ylabel("GSM8K test accuracy (%)")
    axes[1].legend(loc="upper right")
    fig.tight_layout(w_pad=1)
    save(fig, "fig8_layer_selection")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in STALE:
        for ext in ("pdf", "png"):
            (OUT / f"{name}.{ext}").unlink(missing_ok=True)
    fig_method()
    fig_help()
    fig_layers()
    fig_search()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
