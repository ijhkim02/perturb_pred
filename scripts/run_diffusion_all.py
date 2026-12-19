"""Run the diffusion held-out experiment for every cell type and seed (skips runs that already have results).

A variant is written as <condition>:<start>, where condition is `ct` (the model also gets the cell type
label) or `noct`, and start is where SDEdit begins (`ctrl`, `mean_shift`, `scgen`). Variants run one after
another in the order given, so the first one is finished for every cell type and seed before the next starts.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]


def parse_variant(text):
    cond, _, start = text.partition(":")
    if cond not in ("ct", "noct") or start not in ("ctrl", "mean_shift", "scgen"):
        raise argparse.ArgumentTypeError(f"bad variant {text!r}; use ct|noct : ctrl|mean_shift|scgen")
    return cond == "ct", start


def out_dir(cell_type_cond, start, ct, seed):
    variant = "diffusion" + ("_ct" if cell_type_cond else "") + ("" if start == "ctrl" else f"_from_{start}")
    return ROOT / "results" / variant / f"{ct.replace(' ', '_')}_seed{seed}"


def main(args):
    jobs = [(cond, start, seed, ct)
            for cond, start in args.variants
            for seed in args.seeds
            for ct in CELL_TYPES]
    t_all = time.time()
    for i, (cond, start, seed, ct) in enumerate(jobs, 1):
        done = out_dir(cond, start, ct, seed) / "metrics.csv"
        label = f"[{i}/{len(jobs)}] {'ct' if cond else 'noct'}:{start} {ct} seed {seed}"
        if done.exists() and not args.force:
            print(f"skip {label}", flush=True)
            continue
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / "05_diffusion_holdout.py"),
               "--cell_type", ct, "--seed", str(seed), "--start", start]
        if cond:
            cmd.append("--cell_type_cond")
        cmd += args.extra
        print(f"run  {label}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        print(f"done {label} in {(time.time() - t0) / 60:.1f} min "
              f"(elapsed {(time.time() - t_all) / 60:.1f} min)", flush=True)
    print(f"all finished in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=parse_variant, nargs="+", default=[(True, "ctrl")])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--force", action="store_true", help="rerun even if metrics.csv already exists")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="everything after this is passed on to 05_diffusion_holdout.py")
    main(parser.parse_args())
