"""Build an AnnData object from the raw GEO files, run QC, normalize and select HVGs."""
import argparse
import gzip
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SAMPLES = {
    "ctrl": ("GSM2560248_2.1.mtx.gz", "GSM2560248_barcodes.tsv.gz"),
    "stim": ("GSM2560249_2.2.mtx.gz", "GSM2560249_barcodes.tsv.gz"),
}
CELL_TYPES = {
    "B cells": "B",
    "CD14+ Monocytes": "CD14 Mono",
    "CD4 T cells": "CD4 T",
    "CD8 T cells": "CD8 T",
    "Dendritic cells": "DC",
    "FCGR3A+ Monocytes": "FCGR3A Mono",
    "Megakaryocytes": "Mk",
    "NK cells": "NK",
}


def load_condition(condition, genes):
    mtx_file, barcode_file = SAMPLES[condition]
    with gzip.open(RAW / mtx_file, "rb") as f:
        counts = mmread(f).T.tocsr().astype(np.float32)  # cells x genes
    barcodes = pd.read_csv(RAW / barcode_file, header=None)[0].to_numpy()
    adata = ad.AnnData(X=counts, obs=pd.DataFrame(index=barcodes), var=genes.copy())
    adata.obs["condition"] = condition
    return adata


def main(args):
    for d in (PROCESSED, TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    genes = pd.read_csv(RAW / "GSE96583_batch2.genes.tsv.gz", sep="\t", header=None,
                        names=["gene_id", "gene_symbol"])
    genes.index = ad.utils.make_index_unique(pd.Index(genes["gene_symbol"]))

    ctrl, stim = load_condition("ctrl", genes), load_condition("stim", genes)
    # 313 barcodes occur in both lanes; the GEO metadata renames the stim copies "<barcode>1"
    clash = stim.obs_names.isin(ctrl.obs_names)
    stim.obs_names = [f"{b}1" if c else b for b, c in zip(stim.obs_names, clash)]
    print(f"barcodes shared by both lanes: {int(clash.sum())} (stim copies renamed)")
    adata = ad.concat([ctrl, stim], merge="same")
    print(f"raw matrix: {adata.n_obs} cells x {adata.n_vars} genes")

    meta = pd.read_csv(RAW / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t", index_col=0)
    meta = meta[(meta["multiplets"] == "singlet") & meta["cell"].notna()]
    adata = adata[adata.obs_names.isin(meta.index)].copy()
    meta = meta.loc[adata.obs_names]
    assert (meta["stim"].to_numpy() == adata.obs["condition"].to_numpy()).all()
    adata.obs["cell_type"] = meta["cell"].map(CELL_TYPES).to_numpy()
    adata.obs["individual"] = meta["ind"].astype(str).to_numpy()
    print(f"annotated singlets: {adata.n_obs} cells")

    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    print(adata.obs[["n_genes_by_counts", "total_counts", "pct_counts_mt"]].describe().round(2))

    keep = (adata.obs["n_genes_by_counts"] >= args.min_genes) & (adata.obs["pct_counts_mt"] < args.max_pct_mt)
    print(f"QC removed {int((~keep).sum())} cells (min_genes={args.min_genes}, max_pct_mt={args.max_pct_mt})")
    adata = adata[keep].copy()
    sc.pp.filter_genes(adata, min_cells=args.min_cells)

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=args.n_hvg)
    adata = adata[:, adata.var["highly_variable"]].copy()
    print(f"processed: {adata.n_obs} cells x {adata.n_vars} genes")

    counts = pd.crosstab(adata.obs["cell_type"], adata.obs["condition"])
    counts.to_csv(TABLES / "cell_counts.csv")
    print(counts)

    sc.pp.pca(adata, n_comps=50)
    sc.pp.neighbors(adata)
    sc.tl.umap(adata, random_state=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sc.pl.umap(adata, color="cell_type", ax=axes[0], show=False, title="Cell type")
    sc.pl.umap(adata, color="condition", ax=axes[1], show=False, title="Condition")
    fig.tight_layout()
    fig.savefig(FIGURES / "umap_overview.png", dpi=200)

    out = PROCESSED / f"kang_ifnb_hvg{args.n_hvg}.h5ad"
    adata.write_h5ad(out, compression="gzip")
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_genes", type=int, default=200)
    parser.add_argument("--max_pct_mt", type=float, default=10.0)
    parser.add_argument("--min_cells", type=int, default=10)
    parser.add_argument("--n_hvg", type=int, default=2000)
    main(parser.parse_args())
