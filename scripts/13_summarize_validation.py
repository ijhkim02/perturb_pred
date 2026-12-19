"""Aggregate the leave-two-cell-types-out runs: does a validation cell type pick a good model and t0?

Compares, for each target cell type, what is obtained by
  loco        - (t0, w) from the other targets' held-out results, averaged over seeds (중간점검 2절의 방식)
  val_hp      - (t0, w) chosen by the mean MMD on the validation cell type, averaged over seeds
  val_sel     - (seed, t0, w) chosen together by the MMD on the validation cell type
  oracle      - (seed, t0, w) with the lowest MMD on the target itself (not obtainable in practice)
  worst       - the highest MMD on the target, i.e. what a bad draw costs
and scores the near-zero post-processing rules on the same samples.

Inputs : results/validation_design[_from_<start>]/*/metrics.csv
Outputs: results/tables/validation_design_{selection,per_target,rank_corr,nearzero}.csv
         results/figures/validation_design.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["r2_all", "r2_top100", "mmd_top100", "var_ratio_top100"]
KEYS = ["held_out", "val_cell_type", "seed", "t0", "guidance", "postproc"]


def load(variant):
    files = sorted((ROOT / "results" / variant).glob("*/metrics.csv"))
    if not files:
        raise SystemExit(f"no runs found under results/{variant}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    h = df[df.eval_on == "heldout"].drop(columns=["eval_on", "eval_cell_type"])
    v = df[df.eval_on == "val"].drop(columns=["eval_on", "eval_cell_type"])
    merged = h.merge(v, on=KEYS, suffixes=("_h", "_v"))
    print(f"{len(files)} runs, {merged.held_out.nunique()} target cell types, "
          f"{sorted(merged.seed.unique())} seeds, {sorted(merged.postproc.unique())}")
    return merged


def seed_mean(base, h, t0, w):
    """Mean over seeds of the target's metrics at one (t0, w)."""
    sub = base[(base.held_out == h) & (base.t0 == t0) & (base.guidance == w)]
    return {f"{m}": sub[f"{m}_h"].mean() for m in METRICS} | {"n_seeds": len(sub)}


def strategies(base):
    rows = []
    for h, g in base.groupby("held_out"):
        others = base[base.held_out != h]
        loco_t0, loco_w = (others.groupby(["t0", "guidance"])["mmd_top100_h"].mean().idxmin())
        val_t0, val_w = (g.groupby(["t0", "guidance"])["mmd_top100_v"].mean().idxmin())
        sel = g.loc[g.mmd_top100_v.idxmin()]
        oracle = g.loc[g.mmd_top100_h.idxmin()]
        worst = g.loc[g.mmd_top100_h.idxmax()]
        for name, info in [
            ("loco", {"t0": loco_t0, "guidance": loco_w, "seed": np.nan, **seed_mean(base, h, loco_t0, loco_w)}),
            ("val_hp", {"t0": val_t0, "guidance": val_w, "seed": np.nan, **seed_mean(base, h, val_t0, val_w)}),
            ("val_sel", {"t0": sel.t0, "guidance": sel.guidance, "seed": sel.seed, "n_seeds": 1,
                         **{m: sel[f"{m}_h"] for m in METRICS}}),
            ("oracle", {"t0": oracle.t0, "guidance": oracle.guidance, "seed": oracle.seed, "n_seeds": 1,
                        **{m: oracle[f"{m}_h"] for m in METRICS}}),
            ("worst", {"t0": worst.t0, "guidance": worst.guidance, "seed": worst.seed, "n_seeds": 1,
                       **{m: worst[f"{m}_h"] for m in METRICS}}),
        ]:
            rows.append({"held_out": h, "val_cell_type": g.val_cell_type.iloc[0], "strategy": name, **info})
    return pd.DataFrame(rows)


def rank_corr(base):
    """Does the validation cell type rank the runs the way the target does?"""
    rows = []
    for h, g in base.groupby("held_out"):
        rho_all, p_all = spearmanr(g.mmd_top100_v, g.mmd_top100_h)
        within = []
        for (_, _), sub in g.groupby(["t0", "guidance"]):
            if sub.seed.nunique() > 2:
                within.append(spearmanr(sub.mmd_top100_v, sub.mmd_top100_h).statistic)
        rows.append({"held_out": h, "n_points": len(g), "rho_all_points": rho_all, "p_all_points": p_all,
                     "rho_across_seeds_mean": np.nanmean(within) if within else np.nan,
                     "n_settings": len(within)})
    return pd.DataFrame(rows)


def nearzero(df, sel):
    """Post-processing rules scored at each target's validation-selected model and (t0, w)."""
    rows = []
    for _, s in sel[sel.strategy == "val_sel"].iterrows():
        sub = df[(df.held_out == s.held_out) & (df.seed == s.seed)
                 & (df.t0 == s.t0) & (df.guidance == s.guidance)]
        for _, r in sub.iterrows():
            rows.append({"held_out": s.held_out, "postproc": r.postproc,
                         **{m: r[f"{m}_h"] for m in METRICS},
                         **{f"{m}_val": r[f"{m}_v"] for m in ["mmd_top100", "r2_all"]}})
    return pd.DataFrame(rows)


def figure(base, sel, nz, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    ax = axes[0]
    # the choice is made within one target, and the targets differ in how large their MMD is,
    # so each target's points are centred on that target's own mean
    for h, g in base.groupby("held_out"):
        ax.scatter(g.mmd_top100_v - g.mmd_top100_v.mean(),
                   g.mmd_top100_h - g.mmd_top100_h.mean(), s=12, alpha=0.75, label=h)
    rho = spearmanr(*zip(*[(v - g.mmd_top100_v.mean(), t - g.mmd_top100_h.mean())
                           for _, g in base.groupby("held_out")
                           for v, t in zip(g.mmd_top100_v, g.mmd_top100_h)]))[0]
    ax.axhline(0, lw=0.5, c="0.7")
    ax.axvline(0, lw=0.5, c="0.7")
    ax.set_xlabel("MMD on the validation cell type (centred)")
    ax.set_ylabel("MMD on the target cell type (centred)")
    ax.set_title(f"A  selection signal (pooled Spearman $\\rho$ = {rho:.2f})", fontsize=9, loc="left")
    ax.legend(fontsize=6, ncol=2)

    ax = axes[1]
    order = ["worst", "loco", "val_hp", "val_sel", "oracle"]
    agg = sel.groupby("strategy")[["r2_all", "mmd_top100"]].mean().reindex(order)
    x = np.arange(len(order))
    ax.bar(x - 0.2, agg.r2_all, 0.4, label="R² (all genes)", color="tab:blue")
    ax.bar(x + 0.2, agg.mmd_top100, 0.4, label="MMD (top 100 DEGs)", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=7)
    ax.set_title("B  selection strategy, mean over targets", fontsize=9, loc="left")
    ax.legend(fontsize=7)

    ax = axes[2]
    agg = nz.groupby("postproc")[["r2_all", "mmd_top100"]].mean()
    agg = agg.reindex([p for p in ["thr0", "thr0.3", "thr0.5", "thr0.7", "thr0.9", "thr1.1", "zero_rate"]
                       if p in agg.index])
    x = np.arange(len(agg))
    ax.bar(x - 0.2, agg.r2_all, 0.4, label="R² (all genes)", color="tab:blue")
    ax.bar(x + 0.2, agg.mmd_top100, 0.4, label="MMD (top 100 DEGs)", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index, fontsize=7, rotation=30)
    ax.set_title("C  near-zero handling", fontsize=9, loc="left")
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(args):
    variant = "validation_design" + ("" if args.start == "ctrl" else f"_from_{args.start}")
    df = load(variant)
    base = df[df.postproc == "thr0"].copy()
    sel = strategies(base)
    corr = rank_corr(base)
    nz = nearzero(df, sel)

    tables = ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.start == "ctrl" else f"_from_{args.start}"
    sel.to_csv(tables / f"validation_design_per_target{suffix}.csv", index=False)
    overall = sel.groupby("strategy")[METRICS].mean().reindex(["worst", "loco", "val_hp", "val_sel", "oracle"])
    overall["r2_all_min"] = sel.groupby("strategy")["r2_all"].min().reindex(overall.index)
    overall.to_csv(tables / f"validation_design_selection{suffix}.csv")
    corr.to_csv(tables / f"validation_design_rank_corr{suffix}.csv", index=False)
    nz_overall = nz.groupby("postproc")[METRICS].mean()
    nz_overall.to_csv(tables / f"validation_design_nearzero{suffix}.csv")

    figure(base, sel, nz, ROOT / "results" / "figures" / f"validation_design{suffix}.png")

    print("\n== selection strategies (mean over target cell types) ==")
    print(overall.round(4).to_string())
    print("\n== validation vs target rank correlation ==")
    print(corr.round(3).to_string(index=False))
    print("\n== near-zero handling at the validation-selected setting ==")
    print(nz_overall.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="ctrl", choices=["ctrl", "mean_shift"])
    main(parser.parse_args())
