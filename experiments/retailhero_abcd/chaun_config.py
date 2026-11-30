"""Frozen CHAUN experiment settings shared by training, evaluation, and reporting."""

import json
from pathlib import Path

DESIGN = json.loads(Path(__file__).with_name("design.json").read_bytes())
SEEDS = (82718, 20261123, 20261124, 20261125, 20261126)
PRIMARY_REACH = 0.10
SECONDARY_REACHES = (0.20, 0.30)
EXPLORATORY_REACH = 0.50
REACHES = (PRIMARY_REACH, *SECONDARY_REACHES, EXPLORATORY_REACH)
CORE = tuple(DESIGN["core_configurations"])
CONFIGS = (*CORE, *DESIGN["formula_controls"])
(ARCHIVED_SEED,) = DESIGN["host_seeds"]["causalpfn"]
SELECTION_METRIC = "incremental buyers per 1,000 SMS"
REPS = 5000
BOOTSTRAP_SEED = 20261123


def selection_value(scores, validation):
    """The score maximized for both checkpoint and configuration selection."""
    if __package__:
        from .run import policy_value
    else:
        from run import policy_value
    return policy_value(scores, validation["id"], validation["t"], validation["y"], PRIMARY_REACH)


def validation_order(mean_values):
    """Rank eligible configurations, breaking ties by size then design order."""
    return sorted(CORE, key=lambda c: (-mean_values[c], 0 if c == "Original" else len(c), CORE.index(c)))
