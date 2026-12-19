"""Choose the diffusion model and SDEdit hyperparameters on a validation cell type (leave-two-cell-types-out).

05_diffusion_holdout.py holds out the stimulated cells of one cell type (the target h) and trains on
everything else. Nothing observable in such a run separated a failed model from a good one (중간점검 4.3절),
so here a second cell type (the validation cell type v) is held out as well: the trained model and (t0, w)
are selected by the MMD on v, and h is used only to report what that selection gives. The same samples are
also scored under several near-zero post-processing rules, so one sampling pass covers both open items.

Output: results/validation_design[_from_<start>]/<h>_seed<s>/{metrics.csv,run_info.json}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.diffusion import load_diffusion_holdout  # noqa: E402
from src.evaluation import dense, evaluate, top_degs  # noqa: E402

# the cell types and their order are the ones used by run_diffusion_all.py
CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]


def zero_rate_match(pred, zero_rate):
    """Zero out, for each gene, the lowest cells so that the gene's zero fraction matches `zero_rate`.

    This is the 'predict each gene's zero/non-zero state separately' option: the rate is estimated from the
    stimulated cells of the training cell types only, and the model's own ranking decides which cells get 0.
    """
    n, n_genes = pred.shape
    k = np.floor(np.clip(zero_rate, 0, 1) * n).astype(np.int64)
    srt = np.sort(pred, axis=0)
    thr = np.where(k > 0, srt[np.clip(k - 1, 0, n - 1), np.arange(n_genes)], -np.inf)
    out = pred.copy()
    out[out <= thr[None, :]] = 0.0
    return out


def main(args):
    dm = load_diffusion_holdout()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adata = sc.read_h5ad(ROOT / "data" / "processed" / args.data)

    h = args.cell_type
    if args.val_cell_type == "auto":
        v = CELL_TYPES[(CELL_TYPES.index(h) + 1) % len(CELL_TYPES)]
    else:
        v = args.val_cell_type
    if v == h:
        raise SystemExit("the validation cell type must differ from the held-out cell type")

    variant = "validation_design" + ("" if args.start == "ctrl" else f"_from_{args.start}")
    out_dir = ROOT / "results" / variant / f"{h.replace(' ', '_')}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    stim = adata.obs["condition"] == "stim"
    held_out = (adata.obs["cell_type"] == h) & stim
    val_out = (adata.obs["cell_type"] == v) & stim
    train = adata[~(held_out | val_out)]
    print(f"target {h} ({int(held_out.sum())} stim cells), validation {v} ({int(val_out.sum())} stim cells), "
          f"train {train.n_obs} cells", flush=True)

    x_train = dense(train.X)
    mu, sd = x_train.mean(0), np.maximum(x_train.std(0), 1e-3)

    def to_model_space(x):
        return torch.tensor(np.clip((x - mu) / sd, -10, 10), dtype=torch.float32, device=device)

    cell_types = list(adata.obs["cell_type"].cat.categories)
    n_ct = len(cell_types)
    ct_train = train.obs["cell_type"].cat.codes.to_numpy().astype(np.int64)
    x_model = to_model_space(x_train)
    lo, hi = x_model.min(0).values, x_model.max(0).values
    cond = torch.tensor((train.obs["condition"] == "stim").to_numpy().astype(np.int64), device=device)

    t_start = time.time()
    model, diffusion, losses = dm.train_denoiser(
        x_model, cond, torch.tensor(ct_train, device=device), n_ct, args, device)
    train_min = (time.time() - t_start) / 60
    print(f"trained in {train_min:.1f} min, final loss {losses[-1]:.4f}", flush=True)

    # per-gene zero rate of the stimulated cells that the model was trained on (never h or v)
    train_stim = train[train.obs["condition"] == "stim"]
    zero_rate = (dense(train_stim.X) == 0).mean(0)

    targets = {}
    for name, cell_type in (("heldout", h), ("val", v)):
        is_ct = adata.obs["cell_type"] == cell_type
        real_ctrl = adata[is_ct & (adata.obs["condition"] == "ctrl")]
        real_stim = adata[is_ct & stim]
        if args.start == "mean_shift":
            rest = train[train.obs["cell_type"] != cell_type]
            shift = (dense(rest[rest.obs["condition"] == "stim"].X).mean(0)
                     - dense(rest[rest.obs["condition"] == "ctrl"].X).mean(0))
            start = dense(real_ctrl.X) + shift
        else:
            start = dense(real_ctrl.X)
        targets[name] = {
            "cell_type": cell_type,
            "x_start": to_model_space(start),
            "real_stim": real_stim,
            "degs": top_degs(adata, cell_type),
            "ct_query": cell_types.index(cell_type),
        }

    rows = []
    for w in args.guidance:
        for t0 in args.t0:
            for name, tg in targets.items():
                z = diffusion.sdedit(model, tg["x_start"], t0, dm.STIM, tg["ct_query"], lo, hi, guidance=w)
                raw = z.cpu().numpy() * sd + mu
                preds = {f"thr{thr:g}": np.where(raw < thr, 0.0, raw) for thr in args.zero_below}
                preds["zero_rate"] = zero_rate_match(np.where(raw < 0, 0.0, raw), zero_rate)
                for row, postproc in zip(
                        evaluate(preds, tg["real_stim"].X, adata.var_names, tg["degs"]), preds):
                    rows.append({"held_out": h, "val_cell_type": v, "seed": args.seed, "t0": t0,
                                 "guidance": w, "eval_on": name, "eval_cell_type": tg["cell_type"],
                                 "postproc": postproc, **{k: val for k, val in row.items() if k != "method"}})
            print(f"  t0={t0} w={w:g} done ({(time.time() - t_start) / 60:.1f} min)", flush=True)

    pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses}).to_csv(
        out_dir / "loss_curve.csv", index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    base = metrics[metrics.postproc == "thr0"]
    print(base.pivot_table(index=["t0", "guidance"], columns="eval_on",
                           values=["r2_all", "mmd_top100"]).round(4).to_string(), flush=True)

    info = {
        "held_out": h, "val_cell_type": v, "seed": args.seed, "n_train_cells": int(train.n_obs),
        "n_heldout_cells": int(held_out.sum()), "n_val_cells": int(val_out.sum()),
        "train_minutes": round(train_min, 2), "total_minutes": round((time.time() - t_start) / 60, 2),
        "final_loss": round(losses[-1], 4),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "cell_type_cond": True,
        **{k: val for k, val in vars(args).items() if k not in ("cell_type", "seed", "val_cell_type")},
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell_type", default="CD4 T", help="target (held-out) cell type")
    parser.add_argument("--val_cell_type", default="auto",
                        help="validation cell type; 'auto' takes the next one in the fixed cell type order")
    parser.add_argument("--data", default="kang_ifnb_hvg2000.h5ad")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", default="ctrl", choices=["ctrl", "mean_shift"],
                        help="cells that SDEdit starts from")
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--p_uncond", type=float, default=0.1)
    parser.add_argument("--t0", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.6])
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 4.0])
    parser.add_argument("--zero_below", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7, 0.9, 1.1],
                        help="near-zero thresholds to score the same samples under (0 = clip negatives only)")
    main(parser.parse_args())
