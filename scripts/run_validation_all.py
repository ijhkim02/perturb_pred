"""Run 12_validation_design.py for every target cell type and seed (skips runs that already finished)."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]


def main(args):
    variant = "validation_design" + ("" if args.start == "ctrl" else f"_from_{args.start}")
    jobs = [(seed, ct) for seed in args.seeds for ct in CELL_TYPES]
    t_all = time.time()
    for i, (seed, ct) in enumerate(jobs, 1):
        done = ROOT / "results" / variant / f"{ct.replace(' ', '_')}_seed{seed}" / "metrics.csv"
        label = f"[{i}/{len(jobs)}] {ct} seed {seed}"
        if done.exists() and not args.force:
            print(f"skip {label}", flush=True)
            continue
        print(f"run  {label}", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "12_validation_design.py"),
                        "--cell_type", ct, "--seed", str(seed), "--start", args.start] + args.extra,
                       check=True)
        print(f"done {label} in {(time.time() - t0) / 60:.1f} min "
              f"(elapsed {(time.time() - t_all) / 60:.1f} min)", flush=True)
    print(f"all finished in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--start", default="ctrl", choices=["ctrl", "mean_shift"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    main(parser.parse_args())
