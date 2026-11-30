"""Score the frozen models at 10%, 20% and 30% validation reach for the scatter plots.

Run with python -m experiments.retailhero_abcd.validation_at_10pct PATH_TO_STUDY_OUTPUTS
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .run import DESIGN, REPORT, checked, policy_value, read


def validation_scores(outputs, reaches=(.10,)):
    prepared = outputs / "retailhero_removal/prepared.npz"
    manifest = read(prepared.with_name("data_manifest.json"))
    checked(prepared, manifest["output_sha256"][prepared.name])
    with np.load(prepared, allow_pickle=False) as data:
        index = data["validation_index"]
        ids, treatment, outcome = (data[key][index] for key in ("client_id", "t", "y"))

    records = []
    for host in DESIGN["hosts"]:
        for config in DESIGN["core_configurations"]:
            values = {reach: [] for reach in reaches}
            for seed in DESIGN["host_seeds"][host]:
                model = outputs / "retailhero_abcd/full/models" / f"{host}_{seed}_{config}"
                record = read(model / "complete.json")
                archive = model / "predictions.npz"
                checked(archive, record["files"][archive.name])
                with np.load(archive, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(ids, saved["id_validation"])
                    scores = saved["validation"]
                np.testing.assert_allclose(policy_value(scores, ids, treatment, outcome, .30),
                                           record["validation_value"], rtol=0, atol=1e-8)
                for reach in reaches:
                    values[reach].append(policy_value(scores, ids, treatment, outcome, reach))
            for reach, runs in values.items():
                records.append(dict(host=host, config=config, reach=reach,
                                    validation_score=np.mean(runs)))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    scores = validation_scores(parser.parse_args().outputs, reaches=(.10, .20, .30))
    for reach, rows in scores.groupby("reach"):
        rows.to_csv(REPORT / f"validation-{round(100 * reach)}pct.csv", index=False)
