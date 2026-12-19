"""Run the scGen held-out experiment for every cell type (skips runs that already have results)."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]


def main(args):
    for seed in args.seeds:
        for ct in CELL_TYPES:
            cmd = [sys.executable, str(ROOT / "scripts" / "03_scgen_holdout.py"),
                   "--cell_type", ct, "--seed", str(seed)]
            if args.eval_only:
                cmd.append("--eval_only")
            elif (ROOT / "results" / "scgen" / f"{ct.replace(' ', '_')}_seed{seed}" / "metrics.csv").exists():
                print(f"skip {ct} seed {seed}")
                continue
            print(f"{'eval' if args.eval_only else 'run '} {ct} seed {seed}", flush=True)
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval_only", action="store_true",
                        help="recompute metrics of finished runs from their saved predictions")
    main(parser.parse_args())
