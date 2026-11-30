"""Article/paper figures for Arm A. Every figure is written as PNG (web), SVG and PDF
(print), and its plotted numbers as figures/data/<name>.csv (the table view).

Palette: reference categorical slots 1-3 (validated all-pairs, light surface);
slot 3 is under 3:1 contrast, so every series is also direct-labelled.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BM = sys.argv[1] if len(sys.argv) > 1 else "calibrated"
FIG = ROOT / "figures" if BM == "calibrated" else ROOT / "figures" / f"appendix_{BM}_bm25"
DATA = FIG / "data"
DATA.mkdir(parents=True, exist_ok=True)
ARM_B = RES / "arm_b" / "base_claude-sonnet-5-5.jsonl"

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3de"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SIZES = ["native", "50", "100", "250", "500", "1000", "2000"]
_BMDESC = {"calibrated": "BM25 calibrated to the live tool (stop-words, Snowball stemming, k1=1.2, b=1.0)",
           "default": "BM25 documented-default (no stemming/stop-words, k1=1.2, b=0.75)"}[BM]
SOURCE = f"{_BMDESC} over name, description, argument names and descriptions; query = raw user turn. BFCL multi-turn base, 200 tasks."

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "legend.fontsize": 9, "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.titlepad": 14, "svg.fonttype": "none", "pdf.fonttype": 42,
})


def save(fig, name: str, table: pd.DataFrame, note: str = SOURCE) -> None:
    fig.text(0.01, -0.03, note, fontsize=7.5, color=MUTED, ha="left", va="top", wrap=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    table.to_csv(DATA / f"{name}.csv", index=False)
    print("  ", name)


def xsize(ax, native_n: float):
    xs = [native_n] + [int(s) for s in SIZES[1:]]
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.set_xticklabels([f"native\n(~{native_n:.0f})"] + SIZES[1:])
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel("Tools in catalogue (log scale)")
    return xs


def pct(ax, lo=0, hi=1):
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def label_end(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center", fontsize=9, color=INK2)


def boot_ci(df: pd.DataFrame, col: str, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Cluster bootstrap over tasks (entries): resample tasks, ratio of hits / golds."""
    rng = np.random.default_rng(seed)
    agg = df.groupby("entry")[col].agg(["sum", "count"])
    s, c = agg["sum"].to_numpy(), agg["count"].to_numpy()
    idx = rng.integers(0, len(agg), size=(n, len(agg)))
    r = s[idx].sum(1) / c[idx].sum(1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def load():
    d = pd.read_csv(RES / f"arm_a_main_{BM}.csv.gz", low_memory=False)
    d["size"] = d["size"].astype(str)
    sp = pd.read_csv(RES / f"arm_a_strip_prefix_{BM}.csv.gz", low_memory=False)
    sp["size"] = sp["size"].astype(str)
    return d, sp


def curve(g: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    g = g.assign(hit=g["rank"] <= k)
    rows = []
    for s in SIZES:
        x = g[g["size"] == s]
        lo, hi = boot_ci(x, "hit")
        per_seed = x.groupby("seed")["hit"].mean()
        rows.append(dict(size=s, recall=x["hit"].mean(), ci_lo=lo, ci_hi=hi,
                         seed_min=per_seed.min(), seed_max=per_seed.max(), n=len(x)))
    return pd.DataFrame(rows)


def fig_headline(d):
    base = d[(d.kind == "gold") & (d.split == "base") & (d.regime == "uniform")]
    nat_n = d[(d.kind == "turn") & (d.split == "base") & (d["size"] == "native")].n_cat.mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    xs = xsize(ax, nat_n)
    tables = []
    for lab, sub, c, mk in [("Intent tool (what the user asked for)", base[~base.plumbing], S1, "o"),
                            ("Plumbing tool (login, cd, id lookup)", base[base.plumbing], S2, "s")]:
        t = curve(sub)
        ax.fill_between(xs, t.ci_lo, t.ci_hi, color=c, alpha=0.13, lw=0)
        ax.plot(xs, t.recall, color=c, marker=mk, label=lab, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(f"{t.recall.iloc[0]:.0%}", (xs[0], t.recall.iloc[0]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
        label_end(ax, xs[-1], t.recall.iloc[-1], f"{t.recall.iloc[-1]:.0%}  {lab.split(' (')[0]}")
        tables.append(t.assign(series=lab))
    ax.axvspan(30, 50, color=MUTED, alpha=0.08, lw=0)
    ax.text(39, 0.985, "vendor docs: selection\n\"degrades\" past 30–50", ha="center", va="top", fontsize=7.5, color=INK2)
    pct(ax)
    ax.set_xlim(xs[0] * 0.85, xs[-1] * 1.15)
    ax.set_ylabel("Recall@5 of required tool")
    ax.set_title(f"Raw-query BM25 finds the requested tool {tables[0].recall.iloc[0]:.0%} of the time — {tables[0].recall.iloc[-1]:.0%} at 2,000 tools")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.08))
    fig.subplots_adjust(right=0.78)
    save(fig, "fig1_recall5_vs_catalogue", pd.concat(tables))


def fig_recall_at_k(d):
    g = d[(d.kind == "gold") & (d.split == "base") & (d.regime == "uniform") & (~d.plumbing)]
    ks = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rows = []
    for s, c, mk in [("native", S1, "o"), ("100", S3, "D"), ("2000", S2, "s")]:
        x = g[g["size"] == s]["rank"].to_numpy()
        y = [(x <= k).mean() for k in ks]
        ax.plot(ks, y, color=c, marker=mk, markersize=4.5, label=f"{s} tools" if s != "native" else "native catalogue (~28)")
        label_end(ax, ks[-1], y[-1], f"{y[-1]:.0%}  {s}")
        rows += [dict(size=s, k=int(k), recall=v) for k, v in zip(ks, y)]
    ax.axvline(5, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(5.3, 0.06, "default top-k = 5", fontsize=8, color=INK2)
    pct(ax)
    ax.set_xticks([1, 3, 5, 10, 15, 20])
    ax.set_xlabel("k (tools returned per search)")
    ax.set_ylabel("Recall@k, intent tools")
    ax.set_title("Returning more tools buys recall, but the gap to the native catalogue never closes")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.08))
    fig.subplots_adjust(right=0.86)
    save(fig, "fig2_recall_at_k", pd.DataFrame(rows))


def fig_turn_level(d):
    g = d[(d.kind == "gold") & (d.split == "base") & (d.regime == "uniform") & (~d.plumbing)].copy()
    g["hit"] = g["rank"] <= 5
    per = g.groupby(["size", "seed", "entry", "turn"])["hit"].agg(["all", "any"]).reset_index()
    nat_n = d[(d.kind == "turn") & (d.split == "base") & (d["size"] == "native")].n_cat.mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = xsize(ax, nat_n)
    rows = []
    for col, lab, c, mk in [("any", "At least one intent tool in top 5", S3, "D"), ("all", "Every intent tool in top 5", S1, "o")]:
        y = [per[per["size"] == s][col].mean() for s in SIZES]
        ax.plot(xs, y, color=c, marker=mk, label=lab, markeredgecolor=SURFACE, markeredgewidth=1.5)
        label_end(ax, xs[-1], y[-1], f"{y[-1]:.0%}  {'any' if col == 'any' else 'all'}")
        ax.annotate(f"{y[0]:.0%}", (xs[0], y[0]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
        rows += [dict(metric=col, size=s, value=v) for s, v in zip(SIZES, y)]
    pct(ax)
    ax.set_xlim(xs[0] * 0.85, xs[-1] * 1.15)
    ax.set_ylabel("Share of user turns")
    ax.set_title("Per turn: how often one search returns everything the turn needs")
    ax.legend(loc="lower left")
    fig.subplots_adjust(right=0.85)
    save(fig, "fig3_turn_level_success", pd.DataFrame(rows))


def fig_regime_and_prefix(d, sp):
    nat_n = d[(d.kind == "turn") & (d.split == "base") & (d["size"] == "native")].n_cat.mean()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    rows = []
    specs = [
        (axes[0], "Distractor source", [
            ("Random BFCL tools (any domain)", d[(d.split == "base") & (d.regime == "uniform")], S1, "o"),
            ("Same-suite tools first", d[(d.split == "base") & (d.regime == "in_domain_first")], S2, "s")]),
        (axes[1], "Namespace text in descriptions", [
            ("With 'This tool belongs to the X API' prefix", d[(d.split == "base") & (d.regime == "uniform")], S1, "o"),
            ("Prefix stripped", sp[sp.regime == "uniform"], S2, "s")]),
    ]
    for ax, title, series in specs:
        xs = xsize(ax, nat_n)
        for lab, x, c, mk in series:
            g = x[(x.kind == "gold") & (~x.plumbing)]
            t = curve(g)
            ax.plot(xs, t.recall, color=c, marker=mk, label=lab, markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.fill_between(xs, t.ci_lo, t.ci_hi, color=c, alpha=0.12, lw=0)
            rows.append(t.assign(panel=title, series=lab))
        ax.set_title(title, fontsize=11)
        ax.legend(loc="lower left")
        pct(ax)
    axes[0].set_ylabel("Recall@5, intent tools")
    fig.suptitle("Catalogue size drives the drop; distractor kind and the namespace prefix shift it by a few points",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.02)
    save(fig, "fig4_distractors_and_prefix", pd.concat(rows))


def fig_per_class(d):
    g = d[(d.kind == "gold") & (d.split == "base") & (d.regime == "uniform") & (~d.plumbing)].copy()
    g["cls"] = g.tool.str.split(".").str[0]
    g["hit"] = g["rank"] <= 5
    t = g[g["size"].isin(["native", "2000"])].groupby(["cls", "size"])["hit"].mean().unstack()
    n = g[g["size"] == "native"].groupby("cls").size()
    t = t.assign(n=n).sort_values("native")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y = np.arange(len(t))
    ax.hlines(y, t["2000"], t["native"], color=GRID, lw=3)
    ax.plot(t["native"], y, "o", color=S1, markersize=8, label="native catalogue", markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.plot(t["2000"], y, "s", color=S2, markersize=8, label="2,000 tools", markeredgecolor=SURFACE, markeredgewidth=1.5)
    for yi, (cls, r) in enumerate(t.iterrows()):
        ax.annotate(f"{r['native']:.0%}", (r["native"], yi), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8.5)
        ax.annotate(f"{r['2000']:.0%}", (r["2000"], yi), xytext=(-9, 0), textcoords="offset points", va="center", ha="right", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [f"{c}  (n={int(r.n)})" for c, r in t.iterrows()])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Recall@5, intent tools")
    drop = (t["native"] - t["2000"]) * 100
    ax.set_title(f"Every tool suite loses {drop.min():.0f}–{drop.max():.0f} points between its native catalogue and 2,000 tools")
    ax.legend(loc="lower right")
    save(fig, "fig5_per_suite", t.reset_index())


def fig_hard_tools(d):
    g = d[(d.kind == "gold") & (d.split == "base") & (d.regime == "uniform") & (~d.plumbing) & (d["size"] == "native")].copy()
    g["hit"] = g["rank"] <= 5
    t = g.groupby("tool")["hit"].agg(["mean", "count"]).query("count >= 5").sort_values("mean").head(15)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["mean"], color=S1, height=0.62)
    for yi, (tool, r) in zip(y, t.iterrows()):
        ax.text(r["mean"] + 0.01, yi, f"{r['mean']:.0%}  ({int(r['count'])} uses)", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [x.replace(".", " · ") for x in t.index], fontsize=8.5)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall@5 on the native catalogue")
    ax.set_title("Tools BM25 misses even with no distractors")
    save(fig, "fig6_hardest_tools", t.reset_index())


def fig_miss(d):
    m = d[(d.split == "miss_func") & (d.regime == "uniform") & (d["size"] == "native")]
    absent = m[(m.kind == "turn") & (m.is_miss)].set_index(["entry", "turn"])["top1"]
    present = m[m.kind == "miss_restored"].groupby(["entry", "turn"])["top1"].max()
    j = pd.concat({"absent": absent, "present": present}, axis=1).dropna()
    nonempty = (j["absent"] > 0).mean()
    # ROC of 'flag a miss when top-1 score < threshold'
    lab = np.r_[np.ones(len(j)), np.zeros(len(j))]
    sc = -np.r_[j["absent"], j["present"]]
    order = np.argsort(-sc)
    tpr = np.cumsum(lab[order]) / lab.sum()
    fpr = np.cumsum(1 - lab[order]) / (1 - lab).sum()
    auc = np.trapz(np.r_[0, tpr], np.r_[0, fpr])
    drop = (j["present"] - j["absent"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    bins = np.linspace(0, max(j.max()) * 1.02, 30)
    ax.hist(j["present"], bins=bins, histtype="step", lw=2, color=S1, label="required tool present")
    ax.hist(j["absent"], bins=bins, histtype="step", lw=2, color=S2, label="required tool withheld")
    ax.set_xlabel("Top-1 BM25 score for the same user turn")
    ax.set_ylabel("Turns")
    ax.set_title("Same query, tool present vs withheld", fontsize=11)
    ax.legend(loc="upper right")
    ax = axes[1]
    ax.plot(fpr, tpr, color=S1)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.text(0.55, 0.2, f"AUC = {auc:.2f}", fontsize=11, color=INK)
    ax.set_xlabel("False alarm rate (tool present, flagged missing)")
    ax.set_ylabel("Detection rate (tool withheld, flagged)")
    ax.set_title("Can a score threshold detect a miss?", fontsize=11)
    ax.grid(axis="x", visible=True)
    fig.suptitle(f"On a miss, BM25 still returns tools on {nonempty:.0%} of turns — and its score barely tells you",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.02)
    save(fig, "fig7_miss_detection", j.reset_index().assign(score_drop=drop.values),
         note=f"BFCL multi-turn miss_func, 200 withheld-tool turns, native catalogue. Paired: each turn scored with and without the withheld tool. Median score drop {drop.median():.2f}.")
    return dict(nonempty=nonempty, auc=auc)


def fig_sensitivity():
    s = pd.read_csv(RES / "sensitivity.csv")
    s["size"] = s["size"].astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.55))
    ax = axes[0]
    h = s[(s.sweep == "k1_b") & (s["size"] == "1000")].pivot(index="k1", columns="b", values="recall5")
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(h.values, cmap=cmap, aspect="auto", origin="lower", vmin=0.4, vmax=0.65)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5, color="white" if v > 0.55 else INK)
    ax.set_xticks(range(h.shape[1]), [f"{x:g}" for x in h.columns]); ax.set_yticks(range(h.shape[0]), [f"{x:g}" for x in h.index])
    ax.set_xlabel("b (length normalisation)"); ax.set_ylabel("k1 (term saturation)")
    ax.grid(False)
    ax.add_patch(plt.Rectangle((h.columns.get_loc(0.75) - 0.5, h.index.get_loc(1.2) - 0.5), 1, 1, fill=False, ec=INK, lw=1.5))
    ax.set_title("Recall@5 at 1,000 tools across BM25 settings", fontsize=11)
    ax = axes[1]
    t = s[s.sweep == "tokenizer"].pivot(index="tokenizer", columns="size", values="recall5").reindex(
        ["default", "+stopwords", "+stem", "+stopwords+stem", "no identifier split"])
    y = np.arange(len(t))[::-1]
    ax.hlines(y, t["1000"], t["native"], color=GRID, lw=3)
    ax.plot(t["native"], y, "o", color=S1, markersize=8, label="native", markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.plot(t["1000"], y, "s", color=S2, markersize=8, label="1,000 tools", markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_yticks(y, t.index)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0.4, 0.9)
    ax.set_title("Tokeniser choices (k1=1.2, b=0.75)", fontsize=11)
    ax.legend(loc="lower left")
    fig.suptitle("Undocumented BM25 settings move recall at 1,000 tools between 47% and 61% — the drop with scale holds in every setting",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.02)
    save(fig, "fig8_sensitivity", s, note="base split, uniform distractors, seeds 0-2. Boxed cell = default (k1=1.2, b=0.75).")


def bool_curve(g: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for s in SIZES:
        x = g[g["size"] == s]
        lo, hi = boot_ci(x, col)
        rows.append(dict(size=s, recall=x[col].mean(), ci_lo=lo, ci_hi=hi, n=len(x)))
    return pd.DataFrame(rows)


def fig_arm_b(d):
    a = d[(d.kind == "gold") & (d.split == "base") & (d.regime == "uniform") & (~d.plumbing)].assign(hit=lambda x: x["rank"] <= 5)
    b = pd.read_csv(RES / "arm_b" / f"{ARM_B.stem}_{BM}_scored.csv.gz")
    b["size"] = b["size"].astype(str)
    b = b[~b.plumbing]
    nat_n = d[(d.kind == "turn") & (d.split == "base") & (d["size"] == "native")].n_cat.mean()
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    xs = xsize(ax, nat_n)
    series = [("Arm A · raw user turn, top 5", a, "hit", S2, "s", "raw turn", -9),
              ("Arm B · model's first query, top 5", b, "hit_first5", S1, "o", "model, 1 query", 9),
              ("Arm B · all the model's searches that turn", b, "hit_union", S3, "D", "model, all searches", 0)]
    tabs = []
    for lab, g, col, c, mk, short, dy in series:
        t = bool_curve(g, col)
        ax.fill_between(xs, t.ci_lo, t.ci_hi, color=c, alpha=0.12, lw=0)
        ax.plot(xs, t.recall, color=c, marker=mk, label=lab, markeredgecolor=SURFACE, markeredgewidth=1.5)
        label_end(ax, xs[-1], t.recall.iloc[-1], f"{t.recall.iloc[-1]:.0%}  {short}")
        ax.annotate(f"{t.recall.iloc[0]:.0%}", (xs[0], t.recall.iloc[0]), xytext=(-14, dy), textcoords="offset points", ha="right", va="center", fontsize=9)
        tabs.append(t.assign(series=lab))
    pct(ax)
    ax.set_xlim(xs[0] * 0.7, xs[-1] * 1.15)
    ax.set_ylabel("Recall of required intent tool")
    gap0 = tabs[1].recall.iloc[0] - tabs[0].recall.iloc[0]
    gap1 = tabs[1].recall.iloc[-1] - tabs[0].recall.iloc[-1]
    ax.set_title(f"Letting the model write the query is worth +{gap0 * 100:.0f} points natively, +{gap1 * 100:.0f} at 2,000 tools")
    ax.legend(loc="lower left")
    fig.subplots_adjust(right=0.78)
    save(fig, "fig9_arm_a_vs_arm_b", pd.concat(tabs),
         note=f"{_BMDESC}. Arm B queries written by claude-sonnet-5-5 (effort medium) using the live tool_search_tool_bm25_20251119, 734 turns; replayed offline on identical catalogues.")


def fig_calibration():
    c = pd.read_csv(RES / "calibration.csv")
    c = c[(c.fields == "all") & (~c.strip_prefix)]
    pick = [("Documented default\n(no stem/stop-words, b=0.75)", (c.tokenizer == "default") & (c.k1 == 1.2) & (c.b == 0.75)),
            ("+ stop-words + crude stemmer\n(b=1.0)", (c.tokenizer == "+stopwords+stem") & (c.k1 == 1.2) & (c.b == 1.0)),
            ("Calibrated: + stop-words\n+ Snowball stemmer (b=1.0)", (c.tokenizer == "+stopwords+snowball") & (c.k1 == 1.2) & (c.b == 1.0))]
    rows = [dict(config=n.replace("\n", " "), label=n, **c[m].iloc[0][["top1", "overlap"]].to_dict()) for n, m in pick]
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    y = np.arange(len(t))[::-1]
    h = 0.34
    ax.barh(y + h / 2 + 0.02, t.top1, height=h, color=S1, label="same top-1 tool")
    ax.barh(y - h / 2 - 0.02, t.overlap, height=h, color=S3, label="overlap of returned set")
    for yi, r in zip(y, t.itertuples()):
        ax.text(r.top1 + 0.01, yi + h / 2 + 0.02, f"{r.top1:.0%}", va="center", fontsize=8.5)
        ax.text(r.overlap + 0.01, yi - h / 2 - 0.02, f"{r.overlap:.0%}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, t.label, fontsize=8.5)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 1.32)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Agreement with the live tool on identical queries and catalogues")
    ax.set_title("Calibrating against the live tool: stemming and stop-words close most of the gap")
    ax.legend(loc="upper right")
    save(fig, "fig10_live_calibration", t.drop(columns="label"),
         note="1,001 live searches from Arm B (native catalogues). The live tool's references to itself are dropped before comparing. Full grid: results/calibration.csv.")


def fig_query_behaviour():
    recs = [json.loads(l) for l in ARM_B.read_text().splitlines() if l.strip()]
    nsearch = pd.Series([len(r["searches"]) for r in recs]).value_counts().sort_index()
    qlen = [len(s["query"].split()) for r in recs for s in r["searches"] if s.get("query")]
    rlen = [len(r["query_raw"].split()) for r in recs]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    ax.bar(nsearch.index, nsearch.values / nsearch.sum(), color=S1, width=0.62)
    for x, v in zip(nsearch.index, nsearch.values / nsearch.sum()):
        ax.text(x, v + 0.015, f"{v:.0%}", ha="center", fontsize=8.5)
    ax.set_xticks(nsearch.index)
    ax.set_xlabel("Searches the model made in one turn")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of turns")
    ax.set_title("Most turns: one search; multi-step turns: 2–4", fontsize=11)
    ax = axes[1]
    bins = np.arange(0, 61, 2)
    ax.hist(rlen, bins=bins, histtype="step", lw=2, color=S2, label=f"user turn (median {np.median(rlen):.0f} words)")
    ax.hist(qlen, bins=bins, histtype="step", lw=2, color=S1, label=f"model's query (median {np.median(qlen):.0f} words)")
    ax.set_xlabel("Words")
    ax.set_ylabel("Count")
    ax.set_title("The model compresses requests into keyword queries", fontsize=11)
    ax.legend(loc="upper right")
    fig.suptitle("How the model uses tool search", x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.02)
    save(fig, "fig11_query_behaviour", pd.DataFrame(dict(n_searches=nsearch.index, turns=nsearch.values)),
         note="claude-sonnet-5-5, effort medium, 734 BFCL base turns, live tool_search_tool_bm25_20251119; first response only.")


LIVE_ORDER = [("bm25_native", "Anthropic BM25", "sees nothing; Claude writes a query"),
              ("ns_native", "OpenAI namespaced", "sees 2–4 namespace descriptions"),
              ("ns_all", "OpenAI namespaced, all 11", "sees 11 namespace descriptions"),
              ("bare", "OpenAI bare functions", "sees every tool's name + description")]


def fig_live_settings():
    d = pd.read_csv(RES / "live_comparison.csv.gz")
    summ = pd.read_csv(RES / "live_summary.csv")
    rows = []
    for cond, label, sees in LIVE_ORDER:
        x = d[d.condition == cond]
        turns = x.groupby(["entry", "turn"]).n_loaded.first()
        tok = summ[(summ.system == label) & (summ.kind == "base")].input_tokens.iloc[0]
        rows.append(dict(condition=cond, system=label, sees=sees, intent=x[~x.plumbing].hit_loaded.mean(),
                         plumbing=x[x.plumbing].hit_loaded.mean(), tools_loaded=turns.mean(), input_tokens=tok))
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    y = np.arange(len(t))[::-1]
    panels = [("intent", "Intent-tool recall", True, (0, 1.18), [0, 0.5, 1.0]),
              ("plumbing", "Plumbing-tool recall", True, (0, 1.18), [0, 0.5, 1.0]),
              ("tools_loaded", "Tools loaded per turn", False, (0, 11), [0, 5, 10]),
              ("input_tokens", "Input tokens per turn", False, (0, 4400), [0, 2000, 4000])]
    for ax, (col, title, is_pct, lim, ticks) in zip(axes, panels):
        ax.barh(y, t[col], color=S1, height=0.6)
        for yi, v in zip(y, t[col]):
            ax.text(v + lim[1] * 0.02, yi, f"{v:.0%}" if is_pct else f"{v:,.1f}" if col == "tools_loaded" else f"{v:,.0f}",
                    va="center", fontsize=8.5)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        if is_pct:
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_yticks(y, [f"{r.system}\n{r.sees}" for r in t.itertuples()], fontsize=8.5)
    fig.suptitle("Seeing every tool's name, the model loads 2.6 tools for 94% recall; blind BM25 loads 5.9 for 91%",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.04)
    save(fig, "fig12_live_settings", t,
         note="Live APIs, native BFCL catalogues, 734 turns. Anthropic: claude-sonnet-5-5 + tool_search_tool_bm25_20251119. OpenAI: gpt-6.2-sol + hosted tool_search. "
              "Models and tokenisers differ, so token counts are indicative. Recall = gold tool among the tools the search loaded that turn.")


def fig_live_miss():
    summ = pd.read_csv(RES / "live_summary.csv")
    m = summ[summ.kind == "miss"].set_index("system").reindex([l for _, l, _ in LIVE_ORDER if l != "OpenAI namespaced, all 11"])
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    y = np.arange(len(m))[::-1]
    stop = 1 - m.called_tool
    ax.barh(y, stop, color=S1, height=0.56, label="stopped and told the user")
    ax.barh(y, m.called_tool, left=stop + 0.004, color=S2, height=0.56, label="called a different tool")
    for yi, sv, cv, e in zip(y, stop, m.called_tool, m.empty_search_share):
        ax.text(sv / 2, yi, f"{sv:.0%}", ha="center", va="center", fontsize=9, color="white")
        ax.text(sv + cv / 2, yi, f"{cv:.0%}", ha="center", va="center", fontsize=9, color=INK)
        ax.text(1.03, yi, f"{e:.0%} of searches\ncame back empty", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, m.index, fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.grid(False)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("First response on the 200 turns whose required tool was withheld (BFCL miss_func)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("On a miss, search almost never comes back empty — so the model must notice the gap itself", pad=30)
    save(fig, "fig13_live_miss_behaviour", m.reset_index(),
         note="Live APIs. At most 1 of 200 miss turns per system had every search return empty; the model rephrased until something came back. Only the first response is observed.")


S4 = "#eda100"


def fig_tokens_vs_recall():
    p = pd.read_csv(RES / "tokens_recall_points.csv")
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    cur = p[p.kind == "replay"].copy()
    ax.plot(cur.saved, cur.recall, color=S1, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.5,
            label="Anthropic BM25, catalogue grown to 2,000 (replay)")
    for r in cur.itertuples():
        lab = "~28 tools" if r.size == "native" else f"{int(r.size):,}"
        off = (0, 9) if r.size == "native" else (12, 2) if r.size == "2000" else (0, -14)
        ax.annotate(lab, (r.saved, r.recall), xytext=off, textcoords="offset points",
                    ha="left" if r.size == "2000" else "center", fontsize=8, color=INK2)
    live = p[p.kind == "live"]
    marks = {"Anthropic BM25 (Claude query)": (S1, "D"), "OpenAI namespaced": (S2, "s"),
             "OpenAI namespaced, all 11": (S2, "^"), "OpenAI bare functions": (S2, "v")}
    for r in live.itertuples():
        c, m = marks[r.system]
        ax.plot(r.saved, r.recall, m, color=c, markersize=10, markeredgecolor=INK, markeredgewidth=0.8,
                label=f"{r.system}, live (~28 tools)", linestyle="none")
        off = {"OpenAI namespaced": (10, 6), "OpenAI namespaced, all 11": (-8, 12), "OpenAI bare functions": (10, -3),
               "Anthropic BM25 (Claude query)": (10, -10)}[r.system]
        ax.annotate(r.system.replace(" (Claude query)", ", live"), (r.saved, r.recall), xytext=off, textcoords="offset points",
                    fontsize=8, color=INK2, ha="left" if off[0] > 0 else "right")
    sc = RES / "scale_check.csv"
    if sc.exists():
        s2k = pd.read_csv(sc).set_index("size")
        if "2000" in s2k.index.astype(str):
            r2k = s2k.loc[[i for i in s2k.index if str(i) == "2000"][0]]
            x2k = cur[cur["size"] == "2000"].saved.iloc[0]
            ax.plot(x2k, r2k.live_recall, "D", color=S1, markersize=10, markeredgecolor=INK, markeredgewidth=0.8, linestyle="none",
                    label="Anthropic BM25, live at 2,000 tools (100-turn sample)")
            ax.annotate(f"live: {r2k.live_recall:.0%}", (x2k, r2k.live_recall), xytext=(-10, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8, color=INK2)
    ax.axvline(0.85, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(0.835, 0.755, "Anthropic docs:\n\"over 85%\" saved\n(on ~55k tokens)", fontsize=7.5, color=INK2, va="bottom", ha="right")
    ax.axvline(0, color=GRID, lw=1)
    ax.set_xlim(min(-0.1, p.saved.min() - 0.08), 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    pct(ax, 0.75, 1.0)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Input tokens saved vs loading every tool up front (negative = search costs more)")
    ax.set_ylabel("Recall of the requested tool (all searches that turn)")
    big = cur[cur["size"] == "2000"].iloc[0]
    ax.set_title(f"Savings grow with the catalogue; recall falls: at 2,000 tools {big.saved:.0%} saved, {big.recall:.0%} recall")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "fig14_recall_vs_tokens_saved", p,
         note="Tokens with search: measured live (Anthropic at ~28 and 2,000 tools, interpolated between). Baseline: counted with each vendor's token-counting endpoint. "
              "Recall beyond ~28 tools: calibrated offline replay of Claude's live queries. Input tokens only; tokenisers differ across vendors.")


def fig_latency():
    l = pd.read_csv(RES / "latency.csv")
    l = l.groupby(["system", "condition"]).agg(median_s=("median_s", "mean"), p90_s=("p90_s", "mean"), n=("n", "sum")).reset_index()
    order = [("Anthropic BM25", "no search (all tools loaded)"), ("Anthropic BM25", "search"), ("Anthropic BM25", "search, 2,000 tools"),
             ("OpenAI", "no search (all tools loaded)"), ("OpenAI namespaced", "search"), ("OpenAI bare functions", "search")]
    l = l.set_index(["system", "condition"]).reindex(order).dropna(how="all").reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    y = np.arange(len(l))[::-1]
    cols = [S1 if s.startswith("Anthropic") else S2 for s in l.system]
    ax.barh(y, l.median_s, color=cols, height=0.56)
    ax.hlines(y, l.median_s, l.p90_s, color=INK2, lw=1.2)
    ax.plot(l.p90_s, y, "|", color=INK2, markersize=10)
    for yi, r in zip(y, l.itertuples()):
        ax.text(r.p90_s + 0.15, yi, f"median {r.median_s:.1f}s · p90 {r.p90_s:.1f}s", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [f"{s.replace(' BM25', '')}: {c}" for s, c in zip(l.system, l.condition)], fontsize=8.5)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlim(0, l.p90_s.max() * 1.45)
    ax.set_xlabel("Seconds per first response (bar = median, line = 90th percentile)")
    ax.set_title("Latency of the first response, with and without tool search")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=S1, label="Anthropic (claude-sonnet-5-5)"), Patch(color=S2, label="OpenAI (gpt-6.2-sol)")], loc="lower right")
    save(fig, "fig15_latency", l, note="Fixed sample of 100 BFCL turns, 3 concurrent requests, client-side wall clock including network. Models differ, so compare within a vendor.")


def fig_taxonomy():
    b = pd.read_csv(RES / "taxonomy_bm25.csv")
    b["size"] = b["size"].astype(str)
    o = pd.read_csv(RES / "taxonomy_openai.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.2], wspace=0.35))
    ax = axes[0]
    cats = [("no shared words", S4), ("buried", S2), ("just below cut-off", S1), ("no search", MUTED)]
    groups = [("~28 tools", b[b["size"] == "native"]), ("2,000 tools", b[b["size"] == "2000"])]
    rows = []
    for gi, (lab, g) in enumerate(groups):
        left = 0.0
        for cat, c in cats:
            v = (g["mode"] == cat).mean()
            ax.barh(1 - gi, v, left=left, color=c, height=0.5, label=cat if gi == 0 else None)
            if v > 0.012:
                ax.text(left + v / 2, 1 - gi, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if c in (S1, S2) else INK)
            left += v + 0.001
            rows.append(dict(panel="bm25", group=lab, mode=cat, share_of_intent=v))
    ax.set_yticks([1, 0], [g[0] for g in groups])
    ax.set_xlim(0, 0.2)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("Share of requested tools missed, by cause")
    ax.set_title("Anthropic BM25 (Claude's queries, replay)", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    cats = [("wrong namespace", S3), ("right namespace, not loaded", S1), ("not selected by the model", "#6250d6"), ("no search", MUTED)]
    labels = {"ns_native": "Namespaced", "ns_all": "Namespaced, all 11", "bare": "Bare functions"}
    for gi, cond in enumerate(["ns_native", "ns_all", "bare"]):
        g = o[o.condition == cond]
        left = 0.0
        for cat, c in cats:
            v = (g["mode"] == cat).mean()
            ax.barh(2 - gi, v, left=left, color=c, height=0.5, label=cat if gi == 0 else None)
            if v > 0.012:
                ax.text(left + v / 2, 2 - gi, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if c in (S1, S2, "#6250d6") else INK)
            left += v + 0.001
            rows.append(dict(panel="openai", group=labels[cond], mode=cat, share_of_intent=v))
    ax.set_yticks([2, 1, 0], [labels[c] for c in ["ns_native", "ns_all", "bare"]])
    ax.set_xlim(0, 0.2)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("Share of requested tools missed, by cause")
    ax.set_title("OpenAI hosted tool_search (live, ~28 tools)", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8)
    t = b[(b["size"] == "2000") & (~b.hit) & b.outranked_by.notna()].outranked_by.value_counts(normalize=True)
    fig.suptitle(f"How retrieval misses: mostly dilution, rarely near-synonyms ({t.get('near-synonym sibling', 0):.0%} of BM25 misses at 2,000 tools)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.03)
    save(fig, "fig16_failure_taxonomy", pd.DataFrame(rows),
         note="Bar length = miss rate for requested (intent) tools. 'Buried' = ranked more than 5 places below the cut-off. Near-synonym pairs: within-suite TF-IDF cosine >= 0.5 (results/collisions.csv).")


def fig_router():
    c = pd.read_csv(RES / "router_comparison.csv")
    L = pd.read_csv(RES / "router_latency.csv")
    H = pd.read_csv(RES / "router_hybrid.csv")
    h9 = H[H.threshold == 0.9].iloc[0]
    lat = {r.arm: r.p50 for r in L[L.part == "total"].itertuples()}
    rows = [("One agent,\nall tools loaded", c.iloc[0].tool_available, c.iloc[0].first_call_ok, lat.get(c.iloc[0].arm), c.iloc[0].cost_per_turn),
            ("Tool search\n(task's namespaces)", c.iloc[1].tool_available, c.iloc[1].first_call_ok, lat.get(c.iloc[1].arm), c.iloc[1].cost_per_turn),
            ("Router + specialists", c.iloc[3].tool_available, c.iloc[3].first_call_ok, lat.get(c.iloc[3].arm), c.iloc[3].cost_per_turn),
            ("Hybrid (router ≥ 0.9,\nelse general agent)*", h9.tool_available, h9.first_call_ok, h9.p50, h9.cost_per_turn)]
    t = pd.DataFrame(rows, columns=["design", "tool_available", "first_call_ok", "p50_s", "cost_per_turn"])
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True, gridspec_kw=dict(wspace=0.14))
    y = np.arange(len(t))[::-1]
    cols = [S1, S1, S2, S3]
    panels = [("tool_available", "Needed tool available", True, (0, 1.18), [0, 0.5, 1.0]),
              ("first_call_ok", "First call correct", True, (0, 0.66), [0, 0.25, 0.5]),
              ("p50_s", "Median latency (s)", False, (0, 2.9), [0, 1, 2]),
              ("cost_per_turn", "Cost per turn, BFCL ($)", False, (0, 0.0048), [0, 0.002, 0.004])]
    for ax, (col, title, is_pct, lim, ticks) in zip(axes, panels):
        ax.barh(y, t[col], color=cols, height=0.6)
        for yi, v in zip(y, t[col]):
            ax.text(v + lim[1] * 0.02, yi, f"{v:.0%}" if is_pct else (f"{v:.2f}" if col == "p50_s" else f"{v:.4f}"), va="center", fontsize=8.5)
        ax.set_xlim(*lim); ax.set_xticks(ticks)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        if is_pct:
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_yticks(y, t.design, fontsize=8.5)
    fig.suptitle("A router alone misroutes ~11% of turns; routing only its confident turns keeps accuracy at lower cost",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.04)
    save(fig, "fig17_router_vs_alternatives", t,
         note="Live OpenAI, same 708 BFCL turns with an intent tool. Router: Decisions API (gpt-6-luna), 11 agents + 5 guardrail checks; "
              "specialists/agents: gpt-6.2-sol. Latency on the 100-turn sample. *Hybrid simulated from the measured per-turn results of the other arms.")


def fig_router_threshold():
    H = pd.read_csv(RES / "router_hybrid.csv")
    th = json.loads((RES / "router_thresholds.json").read_text())
    T = pd.DataFrame(th)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.3))
    ax = axes[0]
    ax.plot(T.threshold, T.routed, color=S2, marker="s", markeredgecolor=SURFACE, label="share of turns routed")
    ax.plot(T.threshold, T.accuracy_routed, color=S1, marker="o", markeredgecolor=SURFACE, label="accuracy among routed turns")
    pct(ax, 0.4, 1.02)
    ax.set_xlabel("Router confidence threshold")
    ax.set_title("Router confidence is informative", fontsize=11)
    ax.legend(loc="lower left")
    ax.grid(axis="x", visible=True)
    ax = axes[1]
    H2 = H[H.threshold <= 1.0]
    ax.plot(H2.threshold, H2.tool_available, color=S1, marker="o", markeredgecolor=SURFACE, label="needed tool available")
    ax.plot(H2.threshold, H2.first_call_ok, color=S3, marker="D", markeredgecolor=SURFACE, label="first call correct")
    ax.plot(H2.threshold, H2.routed_to_specialist, color=S2, marker="s", markeredgecolor=SURFACE, label="turns sent to a specialist")
    pct(ax, 0.3, 1.05)
    ax.axvline(0.9, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(0.885, 0.33, "0.9", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("Hybrid: send to a specialist when confidence ≥ threshold")
    ax.set_title("Hybrid policy: below the threshold, the general agent answers", fontsize=11)
    ax.legend(loc="center left", fontsize=8)
    ax.grid(axis="x", visible=True)
    fig.suptitle("Choosing the router threshold", x=0.01, ha="left", fontsize=12, fontweight="semibold", y=1.03)
    save(fig, "fig18_router_threshold", H, note="Left: Decisions API router on 731 BFCL turns with a known correct agent. Right: simulated from the measured per-turn results "
              "of the router arm and the all-tools arm (scripts/score_router.py).")


def summary_table(d, sp, miss):
    g = d[d.kind == "gold"].copy()
    g["r1"], g["r5"], g["r10"] = g["rank"] <= 1, g["rank"] <= 5, g["rank"] <= 10
    t = g.groupby(["split", "regime", "plumbing", "size"])[["r1", "r5", "r10"]].mean().reset_index()
    t["size"] = pd.Categorical(t["size"], SIZES, ordered=True)
    t = t.sort_values(["split", "regime", "plumbing", "size"])
    t.to_csv(RES / f"summary_recall_{BM}.csv", index=False)
    s = sp[sp.kind == "gold"].assign(r5=lambda x: x["rank"] <= 5).groupby(["regime", "plumbing", "size"])["r5"].mean()
    s.to_csv(RES / f"summary_strip_prefix_{BM}.csv")
    (RES / f"summary_miss_{BM}.txt").write_text(f"nonempty_on_miss={miss['nonempty']:.4f}\nauc_top1_score={miss['auc']:.4f}\n")


def main():
    d, sp = load()
    print("figures:")
    fig_headline(d); fig_recall_at_k(d); fig_turn_level(d); fig_regime_and_prefix(d, sp)
    fig_per_class(d); fig_hard_tools(d)
    miss = fig_miss(d)
    if BM == "default":
        fig_sensitivity()
    else:
        fig_arm_b(d); fig_calibration(); fig_query_behaviour(); fig_live_settings(); fig_live_miss()
        for f in (fig_tokens_vs_recall, fig_latency, fig_taxonomy, fig_router, fig_router_threshold):
            try:
                f()
            except FileNotFoundError as e:
                print(f"   skipped {f.__name__}: {e.filename} missing")
    summary_table(d, sp, miss)
    print(miss)


if __name__ == "__main__":
    sys.exit(main())
