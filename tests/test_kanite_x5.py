"""Regression checks for the X5 spline model, balancing objective and published comparisons."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

REPORT = Path(__file__).resolve().parents[1] / "reports/retailhero_abcd/kanite"


def test_spline_basis_and_effect_heads():
    torch = pytest.importorskip("torch")
    from experiments.retailhero_abcd.kanite_model import KaniteMMD

    model = KaniteMMD(3).double()
    x = torch.linspace(-1, 1, 51, dtype=torch.float64).reshape(17, 3).requires_grad_()
    basis = model.input_layer.basis(x)
    per_feature = basis.reshape(17, 3, -1)
    assert torch.all(per_feature >= 0)
    torch.testing.assert_close(per_feature.sum(-1), torch.ones_like(x))
    p, _ = model(basis)
    assert p.shape == (17, 2) and ((p > 0) & (p < 1)).all()
    p[:, 1].sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0


def test_mmd_matches_explicit_kernel_with_unequal_arms():
    torch = pytest.importorskip("torch")
    from experiments.retailhero_abcd.kanite_model import mmd_squared, objective

    z = torch.arange(15, dtype=torch.float64).reshape(5, 3) / 10
    t = torch.tensor([0, 1, 1, 0, 1], dtype=z.dtype)
    kernel = (1 + z @ z.T / z.shape[1]).square()
    mask = t.bool()
    expected = (
        kernel[mask][:, mask].mean() + kernel[~mask][:, ~mask].mean() - 2 * kernel[mask][:, ~mask].mean()
    )
    torch.testing.assert_close(mmd_squared(z, t), expected)
    torch.testing.assert_close(mmd_squared(z, t * 0), z.new_tensor(0.0))
    p = torch.full((5, 2), 0.5, dtype=z.dtype, requires_grad=True)
    objective(p, z, t, t).backward()
    assert (p.grad[torch.arange(5), (1 - t).long()] == 0).all()


def test_published_grid_and_seed_averages():
    results = json.loads((REPORT / "results.json").read_bytes())
    design = results["design"]
    assert len(design["configs"]) == 16 and len(design["seeds"]) == 3
    assert results["fit_count"] == 48
    for name, digest in results["tables_sha256"].items():
        assert hashlib.sha256((REPORT / name).read_bytes()).hexdigest() == digest
    with (REPORT / "grid.csv").open(newline="") as stream:
        grid = list(csv.DictReader(stream))
    with (REPORT / "seeds.csv").open(newline="") as stream:
        seeds = list(csv.DictReader(stream))
    assert len(grid) == 64 and len(seeds) == 192
    for row in grid:
        matches = [s for s in seeds if (s["config"], s["reach"]) == (row["config"], row["reach"])]
        assert {int(s["seed"]) for s in matches} == set(design["seeds"])
        for s in matches:
            value = 1000 * (
                int(s["sms_buyers"]) / int(s["sms_count"])
                - int(s["control_buyers"]) / int(s["control_count"])
            )
            assert value == pytest.approx(float(s["value"]))
        assert float(row["KANITE"]) == pytest.approx(np.mean([float(s["value"]) for s in matches]))
