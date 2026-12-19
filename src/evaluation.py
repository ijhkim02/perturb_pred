import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from scipy import sparse
from scipy.stats import linregress


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def top_degs(adata, cell_type, n=100):
    """Genes most up-regulated by stimulation in the real data of one cell type (Wilcoxon)."""
    sub = adata[adata.obs["cell_type"] == cell_type].copy()
    sc.tl.rank_genes_groups(sub, groupby="condition", groups=["stim"], reference="ctrl", method="wilcoxon")
    return list(sub.uns["rank_genes_groups"]["names"]["stim"][:n])


def mean_r2(pred, real):
    """R^2 between per-gene mean expression of predicted and real cells (scGen-style)."""
    return linregress(pred.mean(0), real.mean(0)).rvalue ** 2


def subsample(x, max_cells=2000, seed=0):
    if len(x) <= max_cells:
        return x
    return x[np.random.default_rng(seed).choice(len(x), max_cells, replace=False)]


def sq_dists(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T, 0)


def median_sq_dist(x):
    """Median pairwise squared distance, used as the RBF bandwidth."""
    x = subsample(x)
    d2 = sq_dists(x, x)
    return float(np.median(d2[d2 > 0]))


def mmd_rbf(x, y, scale):
    """Squared MMD with the RBF kernel exp(-d^2 / scale) (biased estimate)."""
    x, y = subsample(x, seed=1), subsample(y, seed=2)
    kxx = np.exp(-sq_dists(x, x) / scale).mean()
    kyy = np.exp(-sq_dists(y, y) / scale).mean()
    kxy = np.exp(-sq_dists(x, y) / scale).mean()
    return float(kxx + kyy - 2 * kxy)


def evaluate(preds, real_stim, var_names, degs):
    """preds: {method name: cells x genes array}. Returns one row of metrics per method."""
    idx = [list(var_names).index(g) for g in degs]
    real = dense(real_stim)
    real_top = real[:, idx]
    # one kernel for every method, with the bandwidth taken from the real stimulated cells
    scale = median_sq_dist(real_top)
    rows = []
    for name, p in preds.items():
        p = dense(p)
        rows.append({
            "method": name,
            "r2_all": mean_r2(p, real),
            "r2_top100": mean_r2(p[:, idx], real_top),
            "mmd_top100": mmd_rbf(p[:, idx], real_top, scale),
            "var_ratio_top100": float(np.median(p[:, idx].var(0) / real_top.var(0))),
            "n_pred_cells": len(p),
        })
    return rows


def plot_mean_scatter(preds, real_stim, var_names, degs, title, path, n_label=5):
    idx = [list(var_names).index(g) for g in degs]
    real_mean = dense(real_stim).mean(0)
    fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 4), squeeze=False)
    for ax, (name, p) in zip(axes[0], preds.items()):
        pred_mean = dense(p).mean(0)
        ax.scatter(pred_mean, real_mean, s=4, c="lightgray", label="all genes")
        ax.scatter(pred_mean[idx], real_mean[idx], s=6, c="tab:red", label="top 100 DEGs")
        for i in idx[:n_label]:
            ax.annotate(var_names[i], (pred_mean[i], real_mean[i]), fontsize=7)
        lim = max(pred_mean.max(), real_mean.max()) * 1.05
        ax.plot([0, lim], [0, lim], lw=0.5, c="k")
        r2_all = mean_r2(dense(p), dense(real_stim))
        r2_top = mean_r2(dense(p)[:, idx], dense(real_stim)[:, idx])
        ax.set_title(f"{name}\nR² all={r2_all:.3f}, top100={r2_top:.3f}", fontsize=9)
        ax.set_xlabel("predicted mean expression")
        ax.set_ylabel("real stimulated mean expression")
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
