"""Move the conditional diffusion model into a learned latent space and see whether that fixes anything.

The gene-space SDEdit model failed in a specific way: its seed-to-seed spread grows monotonically with t0,
because a long reverse trajectory leans entirely on a score that never saw the held-out cell type
stimulated. scGen does not have that problem, and the obvious difference is that it works in a VAE latent
where the stimulation effect is close to a single translation. This script separates the two things scGen
combines: a VAE is trained on the same split, and the latent is then given either scGen's arithmetic
(`latent mean shift`) or the diffusion model (`latent diffusion`, the same SDEdit as 05 but on latent
codes instead of genes).

Three controls are written beside the sweep, because a latent-space number cannot be read without them:

  vae reconstruction     real stimulated cells encoded and decoded again — what the autoencoder alone
                         does to the answer, before any prediction is attempted. Its variance ratio is how
                         much single-cell variability the decoder destroys. It is not a strict upper bound:
                         the VAE never saw this cell type stimulated either, so these cells are themselves
                         out of distribution for it, and a prediction whose latent code sits closer to the
                         training data can decode to something that scores better.
  latent mean shift      encoded control cells plus the latent shift of the other cell types, decoded.
                         scGen's mechanism on this VAE. The diffusion has to beat this to show that the
                         generative model, rather than the change of space, is doing the work.
  gene-space mean shift  the same shift applied in gene space. Already in the main tables, recomputed here
                         so one run compares the two spaces on identical cells.

Both starting points are evaluated from one trained pair of models, because they differ only in where
SDEdit begins; running them as separate jobs would retrain the VAE and the diffusion for nothing.

Results go to results/latent_diffusion_ct[_from_mean_shift]/<CellType>_seed<n>/metrics.csv in the format
07_summarize_diffusion.py reads, with the controls in baselines.csv beside them.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.diffusion import load_diffusion_holdout  # noqa: E402
from src.evaluation import dense, evaluate, top_degs  # noqa: E402

# only the space differs from 05: the same Denoiser, noise schedule and SDEdit loop run on VAE codes
dh = load_diffusion_holdout()

CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]


class VAE(nn.Module):
    """Plain unconditional VAE. The condition deliberately does not enter here: the latent is just a
    representation, and every method below is free to use it differently."""

    def __init__(self, n_genes, n_latent=100, hidden=800):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_genes, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.to_mu = nn.Linear(hidden, n_latent)
        self.to_logvar = nn.Linear(hidden, n_latent)
        self.dec = nn.Sequential(nn.Linear(n_latent, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                 nn.Linear(hidden, n_genes))

    def encode(self, x):
        h = self.enc(x)
        return self.to_mu(h), self.to_logvar(h).clamp(-10, 10)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.dec(z), mu, logvar


def train_vae(x, args, device):
    """scGen weights the KL at 5e-5 against the summed reconstruction error; keeping the same ratio is what
    leaves the latent loose enough for vector arithmetic to work in it."""
    vae = VAE(x.shape[1], n_latent=args.n_latent, hidden=args.vae_hidden).to(device)
    opt = torch.optim.AdamW(vae.parameters(), lr=args.vae_lr, weight_decay=1e-4)
    steps = args.vae_epochs * math.ceil(len(x) / args.vae_batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for _ in range(args.vae_epochs):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(x), device=device).split(args.vae_batch_size):
            xb = x[idx]
            recon, mu, logvar = vae(xb)
            mse = F.mse_loss(recon, xb, reduction="none").sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(1).mean()
            (mse + args.kl_weight * kl).backward()
            opt.step()
            opt.zero_grad()
            sched.step()
            total += mse.detach() * len(idx)
        losses.append(total.item() / len(x))
    return vae.eval(), losses


@torch.no_grad()
def encode(vae, x, batch=8192):
    return torch.cat([vae.encode(b)[0] for b in x.split(batch)])


@torch.no_grad()
def decode(vae, z, batch=8192):
    return torch.cat([vae.dec(b) for b in z.split(batch)])


def variant_name(cell_type_cond, start):
    return ("latent_diffusion" + ("_ct" if cell_type_cond else "")
            + ("" if start == "ctrl" else f"_from_{start}"))


def out_path(args, start, ct, seed):
    return ROOT / "results" / variant_name(args.cell_type_cond, start) / f"{ct.replace(' ', '_')}_seed{seed}"


def sweep_figure(metrics, base, ct, seed, start, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for w in sorted(metrics["guidance"].unique()):
        s = metrics[metrics["guidance"] == w].sort_values("t0")
        ax.plot(s["t0"], s["mmd_top100"], "o-", label=f"latent diffusion w={w:g}")
    for name, color in [("latent mean shift", "tab:orange"), ("gene-space mean shift", "tab:green"),
                        ("vae reconstruction", "k")]:
        ax.axhline(float(base.loc[base["method"] == name, "mmd_top100"].iloc[0]),
                   ls="--", lw=0.9, color=color, label=name)
    ax.set_xlabel("t0")
    ax.set_ylabel("MMD (top 100 DEGs)")
    ax.set_title(f"{ct} seed {seed}: latent SDEdit from {start}", fontsize=9)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_one(adata, ct, seed, starts, args, device):
    torch.manual_seed(seed)
    is_ct = adata.obs["cell_type"] == ct
    held_out = is_ct & (adata.obs["condition"] == "stim")
    train = adata[~held_out]
    real_stim = adata[held_out]
    real_ctrl = adata[is_ct & (adata.obs["condition"] == "ctrl")]
    print(f"held out: {ct} stim ({int(held_out.sum())} cells), train: {train.n_obs} cells", flush=True)

    x_train = dense(train.X)
    mu_g, sd_g = x_train.mean(0), np.maximum(x_train.std(0), 1e-3)

    def to_model_space(x):
        return torch.tensor(np.clip((x - mu_g) / sd_g, -10, 10), dtype=torch.float32, device=device)

    def to_expression(t):
        x = t.cpu().numpy() * sd_g + mu_g
        x[x < args.zero_below] = 0
        return x

    x_model = to_model_space(x_train)
    t_vae = time.time()
    vae, vae_losses = train_vae(x_model, args, device)
    vae_min = (time.time() - t_vae) / 60
    print(f"VAE trained in {vae_min:.1f} min, reconstruction MSE {vae_losses[-1]:.2f} "
          f"(first epoch {vae_losses[0]:.2f})", flush=True)

    z_train = encode(vae, x_model)
    z_mu, z_sd = z_train.mean(0), z_train.std(0).clamp(min=1e-3)
    zs_train = (z_train - z_mu) / z_sd
    lo, hi = zs_train.min(0).values, zs_train.max(0).values

    cell_types = list(adata.obs["cell_type"].cat.categories)
    n_ct = len(cell_types)
    ct_train = train.obs["cell_type"].cat.codes.to_numpy().astype(np.int64)
    if not args.cell_type_cond:
        ct_train[:] = n_ct
    ct_query = cell_types.index(ct) if args.cell_type_cond else n_ct
    cond = torch.tensor((train.obs["condition"] == "stim").to_numpy().astype(np.int64), device=device)

    t_diff = time.time()
    model, diffusion, losses = dh.train_denoiser(
        zs_train, cond, torch.tensor(ct_train, device=device), n_ct, args, device)
    diff_min = (time.time() - t_diff) / 60
    print(f"latent diffusion trained in {diff_min:.1f} min, final loss {losses[-1]:.4f}", flush=True)

    # the latent and gene-space shifts of every cell type except the held-out one
    is_rest = (train.obs["cell_type"] != ct).to_numpy()
    is_stim = (train.obs["condition"] == "stim").to_numpy()
    z_shift = z_train[is_rest & is_stim].mean(0) - z_train[is_rest & ~is_stim].mean(0)
    g_shift = x_train[is_rest & is_stim].mean(0) - x_train[is_rest & ~is_stim].mean(0)
    z_ctrl = encode(vae, to_model_space(dense(real_ctrl.X)))
    degs = top_degs(adata, ct)

    controls = {
        "vae reconstruction": to_expression(decode(vae, encode(vae, to_model_space(dense(real_stim.X))))),
        "latent mean shift": to_expression(decode(vae, z_ctrl + z_shift)),
        "gene-space mean shift": dense(real_ctrl.X) + g_shift,
    }
    base = pd.DataFrame(evaluate(controls, real_stim.X, adata.var_names, degs))
    base.insert(0, "seed", seed)
    base.insert(0, "cell_type", ct)
    print("\ncontrols:")
    print(base.round(4).to_string(index=False), flush=True)

    for start in starts:
        variant = variant_name(args.cell_type_cond, start)
        out_dir = out_path(args, start, ct, seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        zs_start = ((z_ctrl + z_shift if start == "mean_shift" else z_ctrl) - z_mu) / z_sd
        rows = []
        for w in args.guidance:
            for t0 in args.t0:
                zs = diffusion.sdedit(model, zs_start, t0, dh.STIM, ct_query, lo, hi, guidance=w)
                pred = to_expression(decode(vae, zs * z_sd + z_mu))
                row = evaluate({f"{variant} t0={t0} w={w:g}": pred}, real_stim.X, adata.var_names, degs)[0]
                rows.append({"cell_type": ct, "seed": seed, "t0": t0, "guidance": w, **row})
        metrics = pd.DataFrame(rows)
        metrics.to_csv(out_dir / "metrics.csv", index=False)
        base.to_csv(out_dir / "baselines.csv", index=False)
        print(f"\n{variant}:")
        print(metrics.drop(columns=["method"]).round(4).to_string(index=False), flush=True)
        sweep_figure(metrics, base, ct, seed, start,
                     ROOT / "results" / "figures" / f"{variant}_{ct.replace(' ', '_')}_seed{seed}_t0_sweep.png")
        info = {
            "cell_type": ct, "seed": seed, "start": start, "n_train_cells": int(train.n_obs),
            "n_heldout_cells": int(held_out.sum()), "vae_minutes": round(vae_min, 2),
            "vae_recon_mse": round(vae_losses[-1], 3), "diffusion_minutes": round(diff_min, 2),
            "final_loss": round(losses[-1], 4),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            **{k: v for k, v in vars(args).items() if k not in ("cell_types", "seeds", "starts")},
        }
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}", flush=True)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(ROOT / "data" / "processed" / args.data)
    jobs = [(ct, seed) for seed in args.seeds for ct in args.cell_types]
    t_all = time.time()
    for i, (ct, seed) in enumerate(jobs, 1):
        todo = [s for s in args.starts
                if args.force or not (out_path(args, s, ct, seed) / "metrics.csv").exists()]
        label = f"[{i}/{len(jobs)}] {ct} seed {seed}"
        if not todo:
            print(f"skip {label}", flush=True)
            continue
        print(f"\nrun  {label} (starts: {', '.join(todo)})", flush=True)
        t0 = time.time()
        run_one(adata, ct, seed, todo, args, device)
        print(f"done {label} in {(time.time() - t0) / 60:.1f} min "
              f"(elapsed {(time.time() - t_all) / 60:.1f} min)", flush=True)
    print(f"all finished in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell_types", nargs="+", default=CELL_TYPES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--starts", nargs="+", default=["ctrl", "mean_shift"],
                        choices=["ctrl", "mean_shift"],
                        help="where SDEdit begins; both come from one trained VAE and diffusion")
    parser.add_argument("--force", action="store_true", help="rerun even if metrics.csv already exists")
    parser.add_argument("--data", default="kang_ifnb_hvg2000.h5ad")
    parser.add_argument("--cell_type_cond", action="store_true")
    # VAE: n_latent matches the 100 that 03_scgen_holdout.py gives scGen, so the spaces are comparable
    parser.add_argument("--n_latent", type=int, default=100)
    parser.add_argument("--vae_hidden", type=int, default=800)
    parser.add_argument("--vae_epochs", type=int, default=200)
    parser.add_argument("--vae_batch_size", type=int, default=256)
    parser.add_argument("--vae_lr", type=float, default=1e-3)
    parser.add_argument("--kl_weight", type=float, default=5e-5)
    # diffusion: the settings 05_diffusion_holdout.py uses, now on n_latent dimensions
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
    parser.add_argument("--zero_below", type=float, default=0.0)
    main(parser.parse_args())
