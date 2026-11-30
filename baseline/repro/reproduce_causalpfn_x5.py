# ruff: noqa: E402  (imports must follow the install-and-restart step below)
"""
Exact reproduction of CausalPFN's X5 uplift result (notebooks/qini.ipynb in
github.com/vdblm/CausalPFN), adapted to run on Kaggle (GPU T4, Internet ON).

Follows the authors' notebook:
  - X5Dataset from the repo's benchmarks package, seed=82718, n_folds=5
  - "X5 RCT (Sub)": subsample_max_rows=50_000   and   "X5 RCT": full table
  - CausalPFN: CATEEstimator(device, max_context_length=50_000), fit(X=, y=, t=)
  - EconML meta-learner baselines with hpo=False (needed only because the paper
    divides every score by the best method's score; S-Learner is that best on X5)
  - Qini: all 5 test folds pooled, get_qini_curve(normalize=True),
    then each column divided by its max (paper's normalized table)

R baselines and CATENet are not used by this notebook, so they are skipped.

HOW TO RUN ON KAGGLE
  1. Run this file once: it clones the repo and installs dependencies, then
     stops and asks you to restart the kernel (Run > Restart & clear outputs).
  2. Run it again: it reproduces the table. Finished folds are cached in
     OUTPUT_DIR, so a timed-out session resumes where it stopped.
"""

import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REPO_URL = "https://github.com/vdblm/CausalPFN.git"
REPO_DIR = "/kaggle/working/CausalPFN" if os.path.isdir("/kaggle/working") else os.path.abspath("CausalPFN")
ON_KAGGLE = os.path.isdir("/kaggle/working")
OUTPUT_DIR = "/kaggle/working/causalpfn_repro" if ON_KAGGLE else os.path.abspath("causalpfn_repro")

SEED = 82718                  # the authors' seed
N_FOLDS = 5
MAX_CONTEXT_LENGTH = 50_000   # the authors' setting

RUN_SUB = True                # "X5 RCT (Sub)" (50k rows): faster, do this first
RUN_FULL = True               # "X5 RCT" (full 200k): the 0.746 row in Table 7

# Baselines from the notebook. "Forest DR Learner" is the slowest; keep it on
# only if you have time. S-Learner must stay on: it sets the 1.000 on X5.
BASELINES_TO_RUN = ["S Learner", "T Learner", "X Learner", "DA Learner", "Forest DR Learner"]

# Paper, Table 7 (full-table runs, normalized Qini, best per dataset = 1.000)
PAPER_X5_FULL = {"S Learner": 1.000, "X Learner": 0.965, "DA Learner": 0.969,
                 "T Learner": 0.953, "CausalPFN": 0.746}


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    subprocess.check_call(cmd, shell=True)


# ---------------------------------------------------------------------------
# Step 1: clone + install (first run only)
# ---------------------------------------------------------------------------
MARKER = os.path.join(REPO_DIR, ".kaggle_setup_done")
if not os.path.exists(MARKER):
    if not os.path.isdir(REPO_DIR):
        sh(f"git clone --depth 1 {REPO_URL} {REPO_DIR}")
    try:
        sh(f'{sys.executable} -m pip install -q -e "{REPO_DIR}[dev]"')
    except subprocess.CalledProcessError:
        sh(f'{sys.executable} -m pip install -q -e "{REPO_DIR}"')
    sh(f"{sys.executable} -m pip install -q econml python-dotenv scikit-uplift")
    open(MARKER, "w").write("ok")
    print("\nSetup finished. RESTART THE KERNEL, then run this file again.")
    sys.exit(0)

# ---------------------------------------------------------------------------
# Step 2: imports, exactly as the notebook does them
# ---------------------------------------------------------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.environ["OUTPUT_DIR"] = OUTPUT_DIR          # the repo's code reads this
sys.path.insert(0, REPO_DIR)                    # notebook: sys.path.append("..")
os.chdir(REPO_DIR)

import random
import time
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

from benchmarks import X5Dataset
from benchmarks.baselines import (
    DALearnerBaseline,
    ForestDRLearnerBaseline,
    SLearnerBaseline,
    TLearnerBaseline,
    XLearnerBaseline,
)

try:
    from src.causalpfn import CATEEstimator
    from src.causalpfn.evaluation import get_qini_curve
except ImportError:
    from causalpfn import CATEEstimator
    from causalpfn.evaluation import get_qini_curve

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

ALL_BASELINES = {
    "T Learner": lambda: TLearnerBaseline(hpo=False),
    "S Learner": lambda: SLearnerBaseline(hpo=False),
    "X Learner": lambda: XLearnerBaseline(hpo=False),
    "DA Learner": lambda: DALearnerBaseline(hpo=False),
    "Forest DR Learner": lambda: ForestDRLearnerBaseline(hpo=False),
}
baselines = {name: ALL_BASELINES[name]() for name in BASELINES_TO_RUN}
methods = ["CausalPFN"] + list(baselines.keys())


def to_np(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x).reshape(-1)


def fold_path(dataset_name, method, i):
    d = os.path.join(OUTPUT_DIR, "folds", dataset_name.replace(" ", "_").replace("(", "").replace(")", ""))
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{method.replace(' ', '_')}_fold{i}.npz")


# ---------------------------------------------------------------------------
# Step 3: datasets (the repo's own X5 loader, same arguments as the notebook)
# ---------------------------------------------------------------------------
datasets = {}
if RUN_SUB:
    print("Loading X5 RCT (Sub) ... (first load can take a while)")
    datasets["X5 RCT (Sub)"] = X5Dataset(seed=SEED, n_folds=N_FOLDS, subsample_max_rows=50_000)
if RUN_FULL:
    print("Loading X5 RCT (full) ...")
    datasets["X5 RCT"] = X5Dataset(seed=SEED, n_folds=N_FOLDS)

# RCT sanity check from the notebook (standardized mean difference, first 10 features)
for name, ds in datasets.items():
    smd = []
    for qd in ds:
        for j in range(min(qd.X_test.shape[1], 10)):
            a, b = qd.X_test[qd.t_test == 1][:, j], qd.X_test[qd.t_test == 0][:, j]
            smd.append(abs((a.mean() - b.mean()) / (0.5 * (a.std() + b.std() + 1e-3))))
    print(f"{name}: {len(ds)} folds, test SMD {np.mean(smd):.4f} (should be small for an RCT)")

# ---------------------------------------------------------------------------
# Step 4: run CausalPFN and baselines fold by fold (cached, resumable)
# ---------------------------------------------------------------------------
timing = []
for dname, ds in datasets.items():
    for i in range(len(ds)):
        qd = ds[i]
        for method in methods:
            path = fold_path(dname, method, i)
            if os.path.exists(path):
                continue
            print(f"[{dname}] fold {i + 1}/{len(ds)} - {method} ...", flush=True)
            t0 = time.time()
            if method == "CausalPFN":
                est = CATEEstimator(device=device, max_context_length=MAX_CONTEXT_LENGTH)
                est.fit(X=qd.X_train, y=qd.y_train, t=qd.t_train)
                tau = est.estimate_cate(X=qd.X_test)
                del est
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                tau = baselines[method].estimate_cate(
                    X_train=qd.X_train, t_train=qd.t_train, y_train=qd.y_train, X_test=qd.X_test
                )
            secs = time.time() - t0
            np.savez(path, tau=to_np(tau), t=to_np(qd.t_test), y=to_np(qd.y_test), secs=secs)
            timing.append({"dataset": dname, "method": method, "fold": i, "seconds": round(secs, 1)})
            print(f"    done in {secs:.1f}s", flush=True)

if timing:
    pd.DataFrame(timing).to_csv(os.path.join(OUTPUT_DIR, "timing_this_session.csv"), index=False)

# ---------------------------------------------------------------------------
# Step 5: pooled Qini exactly as the notebook computes it
# ---------------------------------------------------------------------------
raw = pd.DataFrame(index=methods, columns=list(datasets.keys()), dtype=float)
for dname, ds in datasets.items():
    for method in methods:
        parts = [np.load(fold_path(dname, method, i)) for i in range(len(ds))]
        all_t = np.concatenate([p["t"] for p in parts])
        all_y = np.concatenate([p["y"] for p in parts])
        all_tau = np.concatenate([p["tau"] for p in parts])
        _, score = get_qini_curve(
            rct_treatments=all_t, rct_outcomes=all_y, estimated_cate=all_tau, normalize=True
        )
        raw.loc[method, dname] = float(score)

normalized = raw / raw.max()
raw.to_csv(os.path.join(OUTPUT_DIR, "qini_raw.csv"))
normalized.to_csv(os.path.join(OUTPUT_DIR, "qini_normalized.csv"))

print("\n=========== Raw pooled Qini (get_qini_curve, normalize=True) ===========")
print(raw.to_string(float_format=lambda v: f"{v:.5f}"))
print("\n=========== Normalized Qini (divided by best method per dataset) ===========")
print(normalized.to_string(float_format=lambda v: f"{v:.3f}"))

if "X5 RCT" in normalized.columns:
    comp = pd.DataFrame({
        "ours": normalized["X5 RCT"],
        "paper_table7": pd.Series(PAPER_X5_FULL),
    })
    comp["diff"] = comp["ours"] - comp["paper_table7"]
    comp.to_csv(os.path.join(OUTPUT_DIR, "x5_full_vs_paper.csv"))
    print("\n=========== X5 full table: ours vs paper Table 7 ===========")
    print(comp.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nReproduced if CausalPFN is close to 0.746 and S-Learner is the column max.")

print(f"\nAll outputs in {OUTPUT_DIR}")
