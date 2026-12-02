"""Fit three models added to the stable X5 study after it was scored: TabPFN, X Learner and DA Learner.

Each is fitted in the study's design, like CausalPFN: the same five folds and the confirmation inputs whose scoring
part is the 40,008 test customers, the same ten training seeds, and the four reported configurations (Original, A,
C and AC). None of the three has training epochs, so there is no checkpoint to choose: each is fitted on a fold's
train plus tune customers and scores only the held-out customers. No test outcome is read here.

* **TabPFN** is the recipe that used to be feature block B, now a model in its own right. Two TabPFN classifiers
  estimate the purchase probability with and without an SMS, cross-fitted over three inner folds, and a boosted
  regressor is fitted to the doubly robust targets (``tabular.dr_fit``). As a feature, each classifier saw a
  stratified sample of 2,048 customers. ``--context`` sets a larger sample here. The seed sets that sample, the
  inner folds and the regressor.
* **X Learner** and **DA Learner** are the CausalPFN authors' EconML wrappers with their default random forests
  (``benchmarks/baselines/econml.py``, ``hpo=False``), unchanged. The wrappers set no random state, so each fit
  seeds Python's and NumPy's global generators with the training seed.

Fits go to their own run folders in the study's layout, so ``stable_added.py`` scores them with the study's code.

    python experiments/retailhero_abcd/stable_learners.py TabPFN --context 8192 --pilot
    python experiments/retailhero_abcd/stable_learners.py TabPFN --context 8192
    python experiments/retailhero_abcd/stable_learners.py XLearner
    python experiments/retailhero_abcd/stable_learners.py DALearner
"""

import argparse
import os
import random
import sys
import types
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOSTS = ("TabPFN", "XLearner", "DALearner")
LABELS = {"TabPFN": "TabPFN", "XLearner": "X Learner", "DALearner": "DA Learner"}
RUNS = {"TabPFN": ROOT / "outputs/retailhero_stable_tabpfn",
        "XLearner": ROOT / "outputs/retailhero_stable_classical",
        "DALearner": ROOT / "outputs/retailhero_stable_classical"}
INPUTS = ROOT / "outputs/retailhero_corrected_oof"
STUDY = ROOT / "outputs/retailhero_stable_oof"
SOURCE = ROOT.parent / "causal-uplift-engine" / "outputs"
WRAPPERS = {"XLearner": "XLearnerBaseline", "DALearner": "DALearnerBaseline"}
FOLDS = range(5)


def set_sources(host):
    """Point at the pinned TabPFN packages and the CausalPFN checkout before anything imports scikit-learn."""
    os.environ.setdefault("X5_CAUSALPFN_REPO", str(ROOT.parent / "CausalPFN"))
    if host == "TabPFN":
        os.environ.setdefault("X5_TABPFN_DEPS", str(SOURCE / "retailhero_abcd/dependencies"))
        import tabular  # noqa: F401  Installs the pinned import paths, joblib included.
    else:
        # The wrappers' forests ask for every core. Threaded forests add their trees' predictions in whichever
        # order the threads finish, which changes the last bits of a score from run to run. One core per forest
        # keeps every fit reproducible bit for bit; the fits run side by side in separate processes instead.
        os.environ["LOKY_MAX_CPU_COUNT"] = "1"


def authors_wrapper(host):
    """One of the CausalPFN authors' EconML baselines, loaded without running their benchmark package."""
    import hosts

    repo = hosts.causalpfn_paths()[0].parent
    for name, path in (("benchmarks", repo / "benchmarks"), ("benchmarks.baselines", repo / "benchmarks/baselines")):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
    from benchmarks.baselines import econml

    return getattr(econml, WRAPPERS[host])(hpo=False), repo / "benchmarks/baselines/econml.py"


def stage_inputs(inputs, confirm_inputs, fold, config):
    """Training rows (train plus tune), the customers to score, the input files and the stage's labels."""
    import corrected_hosts as primary
    import numpy as np
    import stable_confirm as confirm

    if fold is None:
        data, bank, paths = confirm.load_confirm(confirm_inputs, config)
        paths, stage = {"split": confirm_inputs / "split.npz", **paths}, dict(stage="confirm")
    else:
        paths = primary.input_paths(inputs, fold, config)
        data, bank = primary.load_inputs(paths, fold, config)
        stage = dict(stage="oof", fold=fold)
    fit = {key: np.concatenate([data["train"][key], data["validation"][key]]) for key in ("id", "t", "y")}
    fit["x"] = np.vstack([bank["train"], bank["validation"]])
    return fit, bank["test"], data["test"]["id"], paths, stage


def verified_checkpoint(path, expected):
    """The checkpoint file's hash, after stopping unless the file is there and is the pinned one."""
    import run as x5

    measured = x5.sha(path) if Path(path).is_file() else None
    if measured != expected:
        raise ValueError(f"The TabPFN checkpoint is missing or is not the pinned one: {path}")
    return measured


def tabpfn_scores(fit, query, query_ids, seed, context, work):
    import numpy as np
    import tabular
    from tabpfn import TabPFNClassifier

    # ``tabular.dr_fit`` loads the checkpoint without hashing it; only ``tabular.run`` checks the file. A fit's
    # identity names the pinned hash, so the file is hashed before every fit and the measured hash is recorded.
    checkpoint = verified_checkpoint(tabular.MODEL, tabular.DIGEST)
    tabular.CONTEXT = context
    score, record = tabular.dr_fit(TabPFNClassifier, fit, np.arange(len(fit["t"])), query, query_ids, work, seed)
    inner = record.pop("inner")
    record.update(checkpoint_file_sha256=checkpoint,
                  context_rows=[log["fit_rows"] for log in inner],
                  tabpfn_fit_seconds=sum(log["fit_seconds"] for log in inner),
                  tabpfn_predict_seconds=sum(log["predict_seconds"] for log in inner),
                  gpu_reserved_bytes=max(log["reserved_bytes"] for log in inner))
    return np.asarray(score, dtype=np.float64), record


def classical_scores(host, fit, query, seed):
    import numpy as np

    wrapper, _ = authors_wrapper(host)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    score = wrapper.estimate_cate(X_train=fit["x"], t_train=fit["t"], y_train=fit["y"].astype(np.float64), X_test=query)
    return np.asarray(score, dtype=np.float64).reshape(-1), {}


def publish(folder, ids, score, record, identity, seed):
    """Atomically publish a fit with hashed predictions, or verify an existing one."""
    import run as x5

    if (folder / "complete.json").exists():
        meta = x5.read(folder / "complete.json")
        if meta["identity"] != identity or meta["seed"] != seed:
            raise ValueError(f"Existing fit has a different identity: {folder}")
        x5.checked(folder / "predictions.npz", meta["files"]["predictions.npz"])
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "fit"
        staged.mkdir()
        x5.save(staged / "predictions.npz", test=score, id_test=ids)
        x5.write(staged / "complete.json", dict(**record, identity=identity, seed=seed,
                                                files={"predictions.npz": x5.sha(staged / "predictions.npz")}))
        staged.replace(folder)


def settings(host, context=None):
    """What defines a fit of this host, recorded with every fit and in the run's design."""
    if host == "TabPFN":
        import tabular

        return dict(recipe="tabular.dr_fit", context=context, checkpoint_sha256=tabular.DIGEST,
                    checkpoint_revision=tabular.REVISION, estimators=1, batch=tabular.BATCH, inner_folds=3,
                    second_stage="HistGradientBoostingRegressor(max_iter=100, max_depth=2, learning_rate=0.05)",
                    training_rows="train plus tune customers", query="held-out customers only")
    return dict(wrapper=f"benchmarks.baselines.econml.{WRAPPERS[host]}(hpo=False)", econml=_version("econml"),
                scikit_learn=_version("scikit-learn"), seeding="random.seed and numpy.random.seed before each fit",
                forest_threads=1,
                training_rows="train plus tune customers", query="held-out customers only")


def _version(package):
    from importlib.metadata import version

    return version(package)


def sources(host):
    import run as x5

    files = [Path(__file__), HERE / "run.py"]
    files.append(HERE / "tabular.py" if host == "TabPFN" else authors_wrapper(host)[1])
    return {path.name: x5.sha(path) for path in files}


def fit_job(job):
    host, out, inputs, confirm_inputs, fold, config, seeds, context = job
    set_sources(host)
    import run as x5
    from filelock import FileLock

    fit, query, query_ids, paths, stage = stage_inputs(inputs, confirm_inputs, fold, config)
    models = out / "confirm/models" if fold is None else out / "folds" / str(fold) / "models"
    label = "Confirm" if fold is None else f"Fold {fold}"
    identity = dict(**stage, host=host, config=config, settings=settings(host, context),
                    inputs={name: x5.sha(path) for name, path in paths.items()}, sources=sources(host))
    for seed in seeds:
        folder = models / f"{host.lower()}_{seed}_{config}"
        with FileLock(str(folder) + ".lock"):
            if (folder / "complete.json").exists():
                publish(folder, None, None, None, identity, seed)
                continue
            started = perf_counter()
            if host == "TabPFN":
                with TemporaryDirectory(dir=models.parent) as work:
                    score, record = tabpfn_scores(fit, query, query_ids, seed, context, Path(work))
            else:
                score, record = classical_scores(host, fit, query, seed)
            x5.rank_policy(score, query_ids)
            record.update(runtime_seconds=perf_counter() - started, training_rows=len(fit["t"]),
                          query_rows=len(query_ids), input_width=int(query.shape[1]))
            publish(folder, query_ids, score, record, identity, seed)
        print(f"{label} {LABELS[host]} {config} seed {seed}: {record['runtime_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("--out", type=Path, help="Run folder for the fits. Defaults to the host's own.")
    parser.add_argument("--inputs", type=Path, default=INPUTS, help="The study's out-of-fold inputs run")
    parser.add_argument("--study-run", type=Path, default=STUDY, help="The study's run, for its confirmation inputs")
    parser.add_argument("--stage", choices=["oof", "confirm", "all"], default="all")
    parser.add_argument("--context", type=int, help="Customers each TabPFN purchase model sees (TabPFN only)")
    parser.add_argument("--seeds", type=int, default=10, help="How many of the study's ten training seeds to fit")
    parser.add_argument("--workers", type=int, help="Processes. TabPFN runs on the GPU and defaults to 1.")
    parser.add_argument("--pilot", type=int, nargs="?", const=1, default=0, metavar="SEEDS",
                        help="Fit only fold 0 Original, with the first SEEDS seeds (default 1)")
    args = parser.parse_args()
    host = args.host
    if (host == "TabPFN") != (args.context is not None):
        parser.error("--context is required for TabPFN and not used otherwise")
    set_sources(host)
    import run as x5
    import stable_hosts as stable
    from filelock import FileLock
    from stable_reported import REPORTED

    out = (args.out or RUNS[host]).resolve()
    inputs, confirm_inputs = args.inputs.resolve(), args.study_run.resolve() / "confirm/inputs"
    out.mkdir(parents=True, exist_ok=True)
    fitted = stable.ALL_SEEDS[:args.seeds]
    design = dict(host=host, settings=settings(host, args.context), seeds=list(fitted), folds=list(FOLDS),
                  configurations=list(REPORTED), inputs_design_sha256=x5.sha(inputs / "inputs/design.json"),
                  confirm_split_sha256=x5.sha(confirm_inputs / "split.npz"))
    path = out / f"design-{host.lower()}.json"
    if path.exists() and x5.read(path) != design:
        raise ValueError(f"Existing {LABELS[host]} run has a different design: {path}")
    x5.write(path, design)
    configs, seeds = (("Original",), stable.ALL_SEEDS[:args.pilot]) if args.pilot else (REPORTED, fitted)
    folds = [0] if args.pilot else list(FOLDS)
    jobs = []
    if args.stage in ("oof", "all"):
        jobs += [(host, out, inputs, confirm_inputs, fold, config, seeds, args.context)
                 for config in configs for fold in folds]
    if args.stage in ("confirm", "all") and not args.pilot:
        jobs += [(host, out, inputs, confirm_inputs, None, config, seeds, args.context) for config in configs]
    workers = args.workers or (1 if host == "TabPFN" else 12)
    started = perf_counter()
    with FileLock(str(out / f"{host.lower()}.lock"), timeout=0):
        if workers == 1:
            for job in jobs:
                fit_job(job)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                active = {pool.submit(fit_job, job) for job in jobs}
                while active:
                    done, active = wait(active, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
    print(f"Completed {len(jobs)} {LABELS[host]} jobs in {perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
