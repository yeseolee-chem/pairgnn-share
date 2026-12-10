#!/usr/bin/env python3
"""Unit tests on synthetic inputs (CPU, no data files):  python ablation/tests/test_ablation.py   (also runs under pytest)"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arms as A  # noqa: E402
from data import within_family_pairs  # noqa: E402
from evaluate import bootstrap, holm  # noqa: E402
from model import PairModel, pair_batch, predict  # noqa: E402
from training import epoch_batches, loss_fn  # noqa: E402

I = np.array([0, 1, 2, 3, 4, 0])
J = np.array([1, 2, 3, 4, 5, 3])
SCALE = np.array([1.0, 2.0, 0.5, 3.0])


def synthetic(n_reactions=6, max_atoms=9, seed=0):
    rng = np.random.default_rng(seed)
    n_atoms = rng.integers(5, max_atoms + 1, n_reactions)
    n_atoms[0] = max_atoms
    mask = np.zeros((n_reactions, max_atoms), dtype=bool)
    edges = np.zeros((n_reactions, max_atoms, max_atoms), dtype=np.int8)
    for r, n in enumerate(n_atoms):
        mask[r, :n] = True
        for u in range(n - 1):
            edges[r, u, u + 1] = edges[r, u + 1, u] = 1
        edges[r, 0, n - 1] = edges[r, n - 1, 0] = 2
    real = mask[..., None]
    return dict(atom_features=torch.tensor(rng.normal(size=(n_reactions, max_atoms, A.TOKEN_WIDTH)) * real),
                positions=torch.tensor(rng.normal(scale=1.5, size=(n_reactions, max_atoms, 3)) * real),
                mask=torch.tensor(mask), edge_types=torch.tensor(edges), n_atoms=torch.tensor(n_atoms),
                global_features=torch.tensor(rng.normal(size=(n_reactions, A.N_GLOBAL))))


def model_of(arm):
    torch.manual_seed(0)
    return PairModel(A.ARMS[arm], 2, 16).double().eval()


def z(arm, rows_i, rows_j):
    with torch.no_grad():
        return model_of(arm)(*pair_batch(synthetic(), rows_i, rows_j))


def test_antisymmetric_heads():
    for arm in ("base", "1", "2", "3", "5", "6"):
        assert float((z(arm, I, J) + z(arm, J, I)).abs().max()) < 1e-12, arm
        assert float(z(arm, I, I).abs().max()) == 0.0, arm
    assert float((z("4", I, J) + z("4", J, I)).abs().max()) > 1e-6


def test_score_difference_is_transitive():
    xy, yz, xz = (z("5", np.array([a]), np.array([b])) for a, b in ((0, 1), (1, 2), (0, 2)))
    assert float((xz - xy - yz).abs().max()) < 1e-12


def test_barrier_is_channel_sum():
    yhat = predict(model_of("base"), SCALE, synthetic(), I, J)
    assert yhat.shape == (len(I), 4)
    assert np.allclose(yhat[:, 3], yhat[:, :3].sum(1), atol=1e-12)


def test_loss():
    zz, y, s = torch.randn(50, 3, dtype=torch.float64), torch.randn(50, 4, dtype=torch.float64), torch.tensor(SCALE)
    yhat = zz * s[:3]
    channels = ((yhat - y[:, :3]).abs() / s[:3])
    barrier = (yhat.sum(1) - y[:, 3]).abs() / s[3]
    assert abs(float(loss_fn(zz, y, s)) - float((channels.sum(1) + barrier).mean() / 4)) < 1e-12
    assert abs(float(loss_fn(zz, y, s, barrier=False)) - float(channels.mean())) < 1e-12


def test_epoch_batches():
    batches = list(epoch_batches(np.random.default_rng(7), 300, 100))
    chosen = np.concatenate(batches)
    assert len(chosen) == 100 and len(np.unique(chosen)) == 100 and chosen.max() < 300
    assert max(len(b) for b in batches) == A.BATCH_SIZE


def test_within_family_pairs():
    families = [np.array([1, 2, 3]), np.array([3, 4]), np.array([2, 3, 5])]
    assert within_family_pairs(families, [1, 2, 3, 4]).tolist() == [[1, 2], [1, 3], [2, 3], [3, 4]]


def test_statistics():
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5])
    rng = np.random.default_rng(0)
    e, cores = rng.normal(size=200), np.repeat(np.arange(20), 10)
    s = bootstrap(e, e, cores)
    assert s["d"] == 0.0 and s["p"] == 1.0 and s["n_cores"] == 20
    s = bootstrap(e + 1.0, e, cores)
    assert s["d"] > 0 and s["p"] < 0.05


def test_arms():
    assert A.ABLATIONS == ("1", "2", "3", "4", "5", "6")
    assert len(A.ARMS["base"].grid) == 4 and len(A.ARMS["1"].grid) == 2 and len(A.ARMS["2"].grid) == 2


if __name__ == "__main__":
    failed = 0
    for name, test in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            test()
            print(f"ok    {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
