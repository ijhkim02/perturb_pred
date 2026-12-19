"""Hold out the stimulated cells of one cell type, train scGen on the rest and predict them."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import scgen
import scvi
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import dense, evaluate, plot_mean_scatter, top_degs  # noqa: E402


def safe_batch_size(n_cells, train_size, batch_size):
    """scvi-tools keeps the last partial batch; a batch of one cell breaks BatchNorm, so avoid it."""
    n_train = math.ceil(train_size * n_cells)
    while n_train % batch_size == 1:
        batch_size += 1
    return batch_size


def fit_scgen(train, ct, args, out_dir):
    scgen.SCGEN.setup_anndata(train, batch_key="condition", labels_key="cell_type")
    model = scgen.SCGEN(train, n_latent=args.n_latent)
    batch_size = safe_batch_size(train.n_obs, train_size=0.9, batch_size=32)
    t0 = time.time()
    # scGen minimizes 0.5*MSE + 0.5*5e-5*KL, but scvi's logged ELBO uses the unweighted KL,
    # so it keeps rising while training improves. Early-stop on the reconstruction loss instead.
    model.train(max_epochs=args.epochs, batch_size=batch_size, train_size=0.9,
                early_stopping=True, early_stopping_patience=25, early_stopping_monitor=args.monitor)
    train_min = (time.time() - t0) / 60
    pred, _ = model.predict(ctrl_key="ctrl", stim_key="stim", celltype_to_predict=ct)

    history = model.history
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, key, label in [(axes[0], "reconstruction_loss", "reconstruction loss"), (axes[1], "kl_local", "KL (unweighted)")]:
        ax.plot(history[f"{key}_train"], label="train")
        if f"{key}_validation" in history:
            ax.plot(history[f"{key}_validation"], label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
        ax.legend()
    fig.suptitle(f"scGen training (held out: {ct} stim)")
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close(fig)

    info = {
        "cell_type": ct, "seed": args.seed, "epochs_run": len(history["elbo_train"]), "max_epochs": args.epochs,
        "train_minutes": round(train_min, 2), "n_train_cells": int(train.n_obs),
        "n_latent": args.n_latent, "batch_size": batch_size, "early_stopping_monitor": args.monitor,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    return pred, info


def plot_umap(real_ctrl, real_stim, pred, ct, path):
    combined = ad.concat({"real ctrl": real_ctrl, "real stim": real_stim, "scGen prediction": pred},
                         label="group", index_unique="-")
    sc.pp.pca(combined, n_comps=30)
    sc.pp.neighbors(combined)
    sc.tl.umap(combined, random_state=0)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sc.pl.umap(combined, color="group", ax=ax, show=False, title=f"{ct}: real vs predicted")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(args):
    scvi.settings.seed = args.seed
    adata = sc.read_h5ad(ROOT / "data" / "processed" / args.data)
    ct = args.cell_type
    tag = f"{ct.replace(' ', '_')}_seed{args.seed}"
    out_dir = ROOT / "results" / "scgen" / tag
    fig_dir = ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    is_ct = adata.obs["cell_type"] == ct
    held_out = is_ct & (adata.obs["condition"] == "stim")
    train = adata[~held_out].copy()
    real_stim = adata[held_out]
    real_ctrl = adata[is_ct & (adata.obs["condition"] == "ctrl")]
    print(f"held out: {ct} stim ({int(held_out.sum())} cells), train: {train.n_obs} cells")
    degs = top_degs(adata, ct)

    if args.eval_only:
        pred = sc.read_h5ad(out_dir / "pred.h5ad")
    else:
        pred, info = fit_scgen(train, ct, args, out_dir)
        pred.write_h5ad(out_dir / "pred.h5ad", compression="gzip")
        info.update(n_heldout_cells=int(held_out.sum()), top_degs=degs[:20])
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        print(json.dumps({k: v for k, v in info.items() if k != "top_degs"}, ensure_ascii=False))
        plot_umap(real_ctrl, real_stim, pred, ct, fig_dir / f"scgen_{tag}_umap.png")

    others = train[train.obs["cell_type"] != ct]
    shift = (dense(others[others.obs["condition"] == "stim"].X).mean(0)
             - dense(others[others.obs["condition"] == "ctrl"].X).mean(0))
    preds = {
        "control as-is": dense(real_ctrl.X),
        "gene-space mean shift": dense(real_ctrl.X) + shift,
        "scGen": dense(pred.X),
    }
    metrics = pd.DataFrame(evaluate(preds, real_stim.X, adata.var_names, degs))
    metrics.insert(0, "cell_type", ct)
    metrics.insert(1, "seed", args.seed)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))

    plot_mean_scatter(preds, real_stim.X, adata.var_names, degs,
                      title=f"Held-out cell type: {ct}",
                      path=fig_dir / f"scgen_{tag}_mean_scatter.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell_type", default="CD4 T")
    parser.add_argument("--data", default="kang_ifnb_hvg2000.h5ad")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n_latent", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--monitor", default="reconstruction_loss_validation",
                        choices=["reconstruction_loss_validation", "elbo_validation"])
    parser.add_argument("--eval_only", action="store_true",
                        help="recompute metrics from the saved pred.h5ad without retraining")
    main(parser.parse_args())
