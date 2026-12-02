"""Limit the stable study's published tables to the feature blocks that are reported.

The study fitted Original plus every subset of four blocks. Two of them are not reported as added features, and
their fits stay as they are:

* **B**, the TabPFN uplift estimate, is reported as a model in its own right (``stable_learners.py``), fitted on a
  larger sample than the 2,048 customers each of its purchase models saw as a feature.
* **D**, four arithmetic formulas, has to be generated again before it says anything about LLM-proposed features.

That leaves two augmentations, A and C, and four configurations: Original, A, C and AC. This module names them and
does the two things that leaving a block out requires:

* **Rows.** ``keep`` and ``copy_reported`` drop every row whose configuration or reference contains such a block.
  No other value changes, so the copied text of each kept row is identical to its source.
* **Out-of-fold selection.** A simultaneous lower bound adjusts for the number of additions it covers, so the
  bounds are recalculated over the reported additions. The script first reproduces the study's own tables for
  all fitted configurations from the same customer and seed draws, and stops if any value differs.

    python experiments/retailhero_abcd/stable_reported.py

It writes ``reported_without_BD/`` inside the study's run folder. ``stable_report.py`` and ``stable_kanite_scores.py``
publish from there. ``--run`` and ``--kanite-run`` name the two run folders, and every table that is read,
compared, hashed or written comes from those folders.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .chaun_config import CORE as FITTED
else:
    from chaun_config import CORE as FITTED

UNREPORTED_BLOCKS = ("B", "D")
REPORTED = tuple(c for c in FITTED if not set(UNREPORTED_BLOCKS) & set(c))
FOLDER = "reported_without_" + "".join(UNREPORTED_BLOCKS)
UNREPORTED = frozenset(FITTED) - frozenset(REPORTED)
CONFIGURATION_COLUMNS = ("configuration", "reference")
# The pooled comparison is post hoc, so its one-sided tests are not published. Its intervals are.
POOLED_TESTS = ("joint_p", "joint_lower95", "customer_p", "customer_lower95")
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_stable_oof"
KANITE_RUN = ROOT / "outputs/retailhero_stable_kanite"
KANITE = "KANITE"
KINDS = ("joint", "customer")
ADJUSTED = ["critical", "simultaneous_lower", "eligible", "selected"]
# Each recalculated table and the saved table it starts from: the run that holds it and its path in that run.
FILES = {"configuration_scores.csv": ("study", "scoring/configuration_scores.csv"),
         "versus_causalpfn.csv": ("study", "scoring/versus_causalpfn.csv"),
         "kanite_oof_scores.csv": ("kanite", "scoring/oof_scores.csv"),
         "kanite_oof_versus_causalpfn.csv": ("kanite", "scoring/oof_versus_causalpfn.csv")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def saved_tables(run, kanite_run):
    """Where each saved table lives, given the study's run folder and KANITE's."""
    runs = dict(study=Path(run), kanite=Path(kanite_run))
    return {name: runs[owner] / path for name, (owner, path) in FILES.items()}


def keep(frame):
    """The rows of a table whose configuration and reference are both reported."""
    dropped = pd.Series(False, index=frame.index)
    for column in CONFIGURATION_COLUMNS:
        if column in frame.columns:
            dropped |= frame[column].isin(UNREPORTED)
    return frame[~dropped]


def copy_reported(source, destination, drop=()):
    """Copy a CSV table without its unreported rows, leaving the text of every kept value untouched.

    ``drop`` names columns to leave out as well.
    """
    table = pd.read_csv(source, dtype=str, keep_default_na=False, na_filter=False)
    kept = keep(table).drop(columns=list(drop))
    kept.to_csv(destination, index=False, lineterminator="\n")
    return len(table), len(kept)


@contextlib.contextmanager
def grid(scores, configurations):
    """Run ``stable_scores``'s selection rule over another list of configurations."""
    fitted = scores.CORE
    scores.CORE = tuple(configurations)
    try:
        yield
    finally:
        scores.CORE = fitted


def reported_policies(hosts):
    """Positions of the reported configurations in a cube that holds every fitted configuration of each host."""
    return [h * len(FITTED) + FITTED.index(c) for h in range(len(hosts)) for c in REPORTED]


def selection(scores, cube, hosts):
    return pd.concat([scores.selection_tables(cube["point"][0], cube[kind], kind, hosts) for kind in KINDS],
                     ignore_index=True)


def versus(scores, cube, hosts):
    return pd.concat([scores.cross_host_table(cube["point"][0], cube[kind], kind, hosts) for kind in KINDS],
                     ignore_index=True)


def reproduced(ours, path):
    """Stop unless a table recomputed for all fitted configurations equals the one the study saved."""
    saved = pd.read_csv(path)
    if list(ours.columns) != list(saved.columns) or len(ours) != len(saved):
        raise ValueError(f"{path} has another shape")
    for column in saved.columns:
        if pd.api.types.is_float_dtype(saved[column]):
            np.testing.assert_allclose(ours[column], saved[column], rtol=0, atol=1e-9, err_msg=f"{path} {column}")
        elif not (ours[column].to_numpy() == saved[column].to_numpy()).all():
            raise ValueError(f"{path} differs in {column}")
    return len(saved)


def limited_table(saved_path, recalculated):
    """The study's saved rows for the reported configurations, with only the adjusted columns replaced.

    Every other value keeps the text the study saved, so leaving the block out cannot alter it.
    """
    keys = ["bootstrap", "host", "measure", "configuration"]
    saved = keep(pd.read_csv(saved_path, dtype=str, keep_default_na=False, na_filter=False))
    numbers = keep(pd.read_csv(saved_path, float_precision="round_trip")).set_index(keys, verify_integrity=True)
    new = recalculated.set_index(keys, verify_integrity=True).reindex(numbers.index)
    adjusted = [c for c in ADJUSTED if c in saved.columns]
    for column in numbers.columns.difference(adjusted):
        if pd.api.types.is_float_dtype(numbers[column]):
            np.testing.assert_allclose(new[column], numbers[column], rtol=0, atol=1e-9, err_msg=column)
        elif not (new[column].to_numpy() == numbers[column].to_numpy()).all():
            raise ValueError(f"{saved_path} {column} changed when the blocks were left out")
    table = saved.copy()
    for column in adjusted:
        values = new[column].to_numpy()
        table[column] = [repr(v.item()) for v in values]
    return table


def rescore(run, kanite_run, inputs, reps, out):
    import stable_scores as ss

    hosts = ss.HOSTS
    cube, _, _ = ss.score_folds(run, inputs, reps, hosts)
    full = {"configuration_scores.csv": selection(ss, cube, hosts), "versus_causalpfn.csv": versus(ss, cube, hosts)}
    kanite, _, _ = ss.score_folds(kanite_run, inputs, reps, hosts=(KANITE,))
    baseline = hosts.index(ss.REFERENCE[0])
    block = slice(baseline * len(FITTED), (baseline + 1) * len(FITTED))
    pair_hosts = (KANITE, ss.REFERENCE[0])
    pair = {name: np.concatenate([kanite[name], cube[name][:, block]], axis=1) for name in kanite}
    full["kanite_oof_scores.csv"] = selection(ss, kanite, (KANITE,))
    full["kanite_oof_versus_causalpfn.csv"] = versus(ss, pair, pair_hosts)
    saved = saved_tables(run, kanite_run)
    checked = {name: reproduced(full[name], path) for name, path in saved.items()}
    print(f"Reproduced the study's tables for all {len(FITTED)} fitted configurations: {checked}", flush=True)

    def limit(values, cube_hosts):
        return {name: array[:, reported_policies(cube_hosts)] for name, array in values.items()}

    with grid(ss, REPORTED):
        tables = {"configuration_scores.csv": selection(ss, limit(cube, hosts), hosts),
                  "versus_causalpfn.csv": versus(ss, limit(cube, hosts), hosts),
                  "kanite_oof_scores.csv": selection(ss, limit(kanite, (KANITE,)), (KANITE,)),
                  "kanite_oof_versus_causalpfn.csv": versus(ss, limit(pair, pair_hosts), pair_hosts)}
    tables = {name: limited_table(path, tables[name]) for name, path in saved.items()}
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / name, index=False, lineterminator="\n")
    record = dict(
        reported=list(REPORTED), unreported_blocks=list(UNREPORTED_BLOCKS), reps=reps, reproduced=checked,
        sources={name: sha(path) for name, path in saved.items()},
        note="Simultaneous bounds, eligibility and selection are recalculated over the reported additions. "
             "The study's preregistered selection used all fitted additions.",
        files={name: sha(out / name) for name in tables})
    (out / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return tables


def reported_table(name, run=RUN, kanite_run=KANITE_RUN):
    """Path of one recalculated table, after checking it was computed from the current scores of both runs."""
    folder = Path(run) / FOLDER
    marker = folder / "complete.json"
    if not marker.is_file():
        raise FileNotFoundError("Run stable_reported.py first")
    record = json.loads(marker.read_bytes())
    if record["reported"] != list(REPORTED) or record["sources"][name] != sha(saved_tables(run, kanite_run)[name]):
        raise ValueError(f"{name} was recalculated from other scores or for other configurations")
    if record["files"][name] != sha(folder / name):
        raise ValueError(f"{name} changed after it was recalculated")
    return folder / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--kanite-run", type=Path, default=KANITE_RUN)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    import stable_scores as ss
    from numba import set_num_threads

    set_num_threads(args.threads)
    run = args.run.resolve()
    rescore(run, args.kanite_run.resolve(), (args.inputs or ss.INPUTS).resolve(), args.reps, run / FOLDER)
    for name in ("configuration_scores.csv", "kanite_oof_scores.csv"):
        chosen = pd.read_csv(run / FOLDER / name)
        chosen = chosen[chosen.bootstrap.eq("joint") & (chosen.selected | chosen.eligible)]
        print(chosen[["host", "measure", "configuration", "value", "gain", "critical", "simultaneous_lower",
                      "eligible", "selected"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
