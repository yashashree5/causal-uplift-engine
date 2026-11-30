"""Export evaluation scores for finished cells while the matched-seed study runs."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .run import REPORT, checked, policy_value, read


def snapshot(outputs):
    archive = outputs / "retailhero_matched_seeds"
    design = read(archive / "design.json")
    labels = outputs / "retailhero_removal/test_labels.npz"
    checked(labels, read(labels.with_name("data_manifest.json"))["output_sha256"][labels.name])
    with np.load(labels, allow_pickle=False) as data:
        ids, treatment, outcome = (data[key] for key in ("client_id", "t", "y"))
    rows = []
    for host, seed, config in product(design["hosts"], design["seeds"], design["configurations"]):
        folder = archive / "full/models" / f"{host}_{seed}_{config}"
        marker = folder / "complete.json"
        if not marker.is_file():
            continue
        record = read(marker)
        if (record["host"], record["seed"], record["config"]) != (host, seed, config):
            raise ValueError(f"Unexpected identity in {marker}")
        if host == "causalpfn" and record["stratifier_random_state"] != seed:
            raise ValueError(f"Unexpected context stratifier seed in {marker}")
        predictions = folder / "predictions.npz"
        checked(predictions, record["files"][predictions.name])
        with np.load(predictions, allow_pickle=False) as saved:
            np.testing.assert_array_equal(ids, saved["id_test"])
            scores = saved["test"]
        for reach in design["reaches"]:
            value = policy_value(scores, ids, treatment, outcome, reach)
            rows.append((host, seed, config, "test", reach, value))
    frame = pd.DataFrame(rows, columns=["host", "seed", "config", "split", "reach", "value"])
    destination = REPORT / "matched-seed-progress.csv"
    temp = destination.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False)
    temp.replace(destination)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    snapshot(parser.parse_args().outputs)
