#!/usr/bin/env python3
"""Unit tests on synthetic inputs (CPU, no data files):  python ablation/tests/test_ablation.py   (also runs under pytest)"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import variants as A  # noqa: E402
from data import Tokens, within_family_pairs  # noqa: E402
from evaluate import bootstrap, holm  # noqa: E402
from model import PairModel, pair_batch, predict  # noqa: E402
from training import epoch_batches, loss_fn  # noqa: E402

I = np.array([0, 1, 2, 3, 4, 0])
J = np.array([1, 2, 3, 4, 5, 3])
SCALE = np.array([1.0, 2.0, 0.5, 3.0])


def synthetic(n_reactions=6, max_atoms=9, seed=0, n_global=len(A.GLOBAL_KEEP)):
    rng = np.random.default_rng(seed)
    n_atoms = rng.integers(5, max_atoms + 1, n_reactions)
    n_atoms[0] = max_atoms
    mask = np.zeros((n_reactions, max_atoms), dtype=bool)
    bonds = np.zeros((n_reactions, max_atoms, max_atoms), dtype=bool)
    for r, n in enumerate(n_atoms):
        mask[r, :n] = True
        for u, v in [(u, u + 1) for u in range(n - 1)] + [(0, n - 1)]:
            bonds[r, u, v] = bonds[r, v, u] = True
    real = mask[..., None]
    return dict(atom_features=torch.tensor(rng.normal(size=(n_reactions, max_atoms, A.TOKEN_WIDTH)) * real),
                positions=torch.tensor(rng.normal(scale=1.5, size=(n_reactions, max_atoms, 3)) * real),
                mask=torch.tensor(mask), bonds=torch.tensor(bonds), n_atoms=torch.tensor(n_atoms),
                global_features=torch.tensor(rng.normal(size=(n_reactions, n_global))))


def model_of(variant):
    torch.manual_seed(0)
    return PairModel(A.VARIANTS[variant], 2, 16).double().eval()


def z(variant, rows_i, rows_j):
    with torch.no_grad():
        return model_of(variant)(*pair_batch(synthetic(n_global=len(A.VARIANTS[variant].global_keep)), rows_i, rows_j))


def test_antisymmetric_heads():
    for variant in ("full", "1", "2", "3", "5", "6"):
        assert float((z(variant, I, J) + z(variant, J, I)).abs().max()) < 1e-12, variant
        assert float(z(variant, I, I).abs().max()) == 0.0, variant
    assert float((z("4", I, J) + z("4", J, I)).abs().max()) > 1e-6


def test_score_difference_is_transitive():
    xy, yz, xz = (z("5", np.array([a]), np.array([b])) for a, b in ((0, 1), (1, 2), (0, 2)))
    assert float((xz - xy - yz).abs().max()) < 1e-12


def test_barrier_is_channel_sum():
    yhat = predict(model_of("full"), SCALE, synthetic(), I, J)
    assert yhat.shape == (len(I), 4)
    assert np.allclose(yhat[:, 3], yhat[:, :3].sum(1), atol=1e-12)


def test_no_bond_type_parameter():
    for variant in A.VARIANTS:
        names = [name for name, _ in model_of(variant).named_parameters()]
        assert not any("bond_type" in name for name in names), variant


def test_token_codes_become_bonds():
    """etype 1 (covalent) and 2 (forming) both give t_uv = 1; every other pair has t_uv = 0."""
    rng, n = np.random.default_rng(1), 6
    edges = [(u, u + 1) for u in range(n - 1)] + [(0, n - 1), (1, n - 2)]
    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder) / "5.npz", Z=np.full(n, 6), bin=np.zeros((n, A.N_FLAGS)),
                 num=rng.normal(size=(n, A.TOKEN_N_NUMERIC)), pos=rng.normal(size=(n, 3)), edges=np.array(edges),
                 etype=np.array([A.TOKEN_COVALENT] * (n - 1) + [A.TOKEN_FORMING] * 2),
                 glob=rng.normal(size=A.N_GLOBAL_TOKEN))
        tokens = Tokens([5], folder)
    expected = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        expected[u, v] = expected[v, u] = True
    assert tokens.bonds.dtype == bool and np.array_equal(tokens.bonds[0], expected)
    assert tokens.numeric.shape == (1, n, A.N_NUMERIC) and tokens.globals.shape == (1, A.N_GLOBAL_TOKEN)


def test_global_inputs():
    """138 global features with the atom graph, 173 without it (variant 1); variant 3 reads none."""
    assert model_of("full").global_linear.in_features == 138
    assert model_of("1").global_linear.in_features == 173
    assert model_of("3").global_linear is None
    assert all(model_of(v).global_linear.in_features == 138 for v in ("2", "4", "5", "6"))
    assert set(A.GLOBAL_KEEP) < set(A.GLOBAL_KEEP_NO_GRAPH)
    assert set(A.GLOBAL_KEEP_NO_GRAPH) - set(A.GLOBAL_KEEP) == {k - 1 for k in A.GLOBAL_ON_GRAPH}


def test_same_inputs_as_the_pipeline_model():
    """NUMERIC_KEEP, GLOBAL_LINEAR, GLOBAL_ON_GRAPH and GLOBAL_KEEP equal those of pipeline/model."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline" / "model"))
    try:
        from pairgnn import constants as K
    except ImportError:                                          # the pipeline package is not on this machine
        assert A.NUMERIC_KEEP == (0, 1, 2, 3, 6, 7, 8, 11, 12, 13) and len(A.GLOBAL_KEEP) == 138
        return
    assert A.NUMERIC_KEEP == K.NUMERIC_KEEP and A.TOKEN_WIDTH == K.TOKEN_WIDTH
    assert A.GLOBAL_LINEAR == K.GLOBAL_LINEAR and A.GLOBAL_ON_GRAPH == K.GLOBAL_ON_GRAPH
    assert A.GLOBAL_KEEP == K.GLOBAL_KEEP and A.TOKEN_FORMING == K.TOKEN_FORMING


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


def test_variants():
    assert A.ABLATIONS == ("1", "2", "3", "4", "5", "6")
    assert len(A.VARIANTS["full"].grid) == 4 and len(A.VARIANTS["1"].grid) == 2 and len(A.VARIANTS["2"].grid) == 2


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
