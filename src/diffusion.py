"""Access to the gene-space diffusion model defined in scripts/05_diffusion_holdout.py.

The script cannot be imported by name because its file name starts with a digit, so it is
loaded from its path instead. Scripts 09, 10 and 12 all build on that model and reuse the
Denoiser, the noise schedule and the SDEdit loop unchanged, so that only the thing under
study differs between experiments.
"""
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "scripts" / "05_diffusion_holdout.py"


def load_diffusion_holdout():
    spec = importlib.util.spec_from_file_location("diffusion_holdout", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
