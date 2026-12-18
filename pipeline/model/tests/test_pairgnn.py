#!/usr/bin/env python3
"""Unit tests on synthetic inputs (CPU, no data files):  python pipeline/model/tests/test_pairgnn.py   (also runs under pytest)"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairgnn import constants as K  # noqa: E402
from pairgnn.channels import channel_matrix, to_channels  # noqa: E402
from pairgnn.data import Reactions, Scaler, fold_split, pair_targets, within_family_pairs  # noqa: E402
from pairgnn.model import PairGNN, pair_batch, predict, scale_to_kcal  # noqa: E402
from pairgnn.training import choose_final_setting, epoch_batches, loss_fn  # noqa: E402


def synthetic(n_reactions=6, max_atoms=9, seed=0, dtype=torch.float64):
    """Random padded reactions in the layout of ``Scaler.tensors``: a chain of bonds plus two ring-closing bonds (the
    forming bonds of a token file; the model sees only that the atoms are bonded)."""
    rng = np.random.default_rng(seed)
    n_atoms = rng.integers(5, max_atoms + 1, n_reactions)
    n_atoms[0] = max_atoms
    x = np.zeros((n_reactions, max_atoms, K.TOKEN_WIDTH))
    positions = np.zeros((n_reactions, max_atoms, 3))
    mask = np.zeros((n_reactions, max_atoms), dtype=bool)
    bonds = np.zeros((n_reactions, max_atoms, max_atoms), dtype=bool)
    for r, n in enumerate(n_atoms):
        x[r, :n] = rng.normal(size=(n, K.TOKEN_WIDTH))
        positions[r, :n] = rng.normal(scale=1.5, size=(n, 3))
        mask[r, :n] = True
        for u, v in [(u, u + 1) for u in range(n - 1)] + [(0, n - 1), (1, n - 2)]:
            bonds[r, u, v] = bonds[r, v, u] = True
    return dict(atom_features=torch.tensor(x, dtype=dtype), positions=torch.tensor(positions, dtype=dtype),
                mask=torch.tensor(mask), bonds=torch.tensor(bonds), n_atoms=torch.tensor(n_atoms),
                global_features=torch.tensor(rng.normal(size=(n_reactions, K.N_GLOBAL)), dtype=dtype))


def write_token(folder, rxn_id, n=6, seed=0):
    """A token file <rxn_id>.npz with the token layout (num 14 columns, glob 182 values): a chain of covalent bonds
    (etype 1) and two forming bonds (etype 2). Returns the bonded pairs and the arrays num, glob."""
    rng = np.random.default_rng(seed)
    edges = [(u, u + 1) for u in range(n - 1)] + [(0, n - 1), (1, n - 2)]
    etype = [K.TOKEN_COVALENT] * (n - 1) + [K.TOKEN_FORMING] * 2
    num, glob = rng.normal(size=(n, len(K.TOKEN_NUMERIC_COLUMNS))), rng.normal(size=K.N_GLOBAL_TOKEN)
    np.savez(Path(folder) / f"{rxn_id}.npz", Z=np.full(n, 6), bin=np.zeros((n, len(K.FLAG_COLUMNS))), num=num,
             pos=rng.normal(scale=1.5, size=(n, 3)), edges=np.array(edges), etype=np.array(etype), glob=glob)
    return edges, num, glob


def small_model(seed=0, width=16, n_layers=2):
    torch.manual_seed(seed)
    return PairGNN(n_layers, width).double().eval()


# ------------------------------------------------------------------ model
def test_antisymmetry():
    model, tensors = small_model(), synthetic()
    rows_i, rows_j = np.array([0, 1, 2, 3, 4, 5, 0]), np.array([1, 2, 3, 4, 5, 0, 3])
    with torch.no_grad():
        z_ij = model(*pair_batch(tensors, rows_i, rows_j))
        z_ji = model(*pair_batch(tensors, rows_j, rows_i))
        z_ii = model(*pair_batch(tensors, rows_i, rows_i))
    assert float((z_ij + z_ji).abs().max()) < 1e-12
    assert float(z_ii.abs().max()) == 0.0
    assert float(z_ij.abs().max()) > 0.0


def test_shapes_and_fast_prediction():
    model, tensors = small_model(), synthetic(n_reactions=7)
    rows_i, rows_j = np.array([0, 2, 4, 6, 1]), np.array([1, 1, 3, 5, 6])
    batch, index_i, index_j = pair_batch(tensors, rows_i, rows_j)
    with torch.no_grad():
        r = model.encode(batch)
        z = model(batch, index_i, index_j)
    assert tuple(r.shape) == (7, 3 * model.width) and tuple(z.shape) == (5, 3)
    s = np.array([2.0, 1.5, 0.5, 3.0])
    yhat = predict(model, s, tensors, rows_i, rows_j, reaction_chunk=3, pair_chunk=2)
    assert yhat.shape == (5, 4)
    assert np.allclose(yhat, scale_to_kcal(z, s))
    assert np.allclose(yhat[:, 3], yhat[:, :3].sum(1))                  # barrier = sum of the channels


def test_no_bond_type_parameter():
    """The bond indicator only selects the bonded pairs: no embedding of the bond type."""
    names = [name for name, _ in small_model().named_parameters()]
    assert names and not any("bond_type" in name for name in names)


def test_token_codes_become_bonds():
    """etype 1 (covalent) and 2 (forming) both give t_uv = 1; every other pair has t_uv = 0."""
    with tempfile.TemporaryDirectory() as folder:
        edges, _, _ = write_token(folder, 7)
        reactions = Reactions([7], folder)
    expected = np.zeros((6, 6), dtype=bool)
    for u, v in edges:
        expected[u, v] = expected[v, u] = True
    assert reactions.bonds.dtype == bool and np.array_equal(reactions.bonds[0], expected)


def test_input_widths():
    """Token num 14 -> zeta_u 10 (a_u 25 wide); token glob 182 -> x^g 138, the columns of NUMERIC_KEEP / GLOBAL_KEEP."""
    left_out = {k - 1 for k in {**K.GLOBAL_LINEAR, **K.GLOBAL_ON_GRAPH}}
    assert len(K.GLOBAL_KEEP) == 138 and list(K.GLOBAL_KEEP) == sorted(set(K.GLOBAL_KEEP))
    assert not left_out & set(K.GLOBAL_KEEP) and len(left_out) == 44
    with tempfile.TemporaryDirectory() as folder:
        written = {r: write_token(folder, r, n=5 + r, seed=r) for r in (1, 2, 3)}
        reactions = Reactions([1, 2, 3], folder)
    assert reactions.numeric.shape[-1] == 10 and reactions.globals.shape == (3, 138)
    _, num, glob = written[2]
    assert np.array_equal(reactions.numeric[1, :7], num[:, list(K.NUMERIC_KEEP)])
    assert np.array_equal(reactions.globals[1], glob[list(K.GLOBAL_KEEP)])
    tensors = Scaler.fit(reactions, [0, 1, 2], np.ones((4, 4))).tensors(reactions, "cpu", torch.float64)
    assert tensors["atom_features"].shape[-1] == K.TOKEN_WIDTH == 25
    assert tuple(tensors["global_features"].shape) == (3, 138) and tensors["bonds"].dtype == torch.bool


def test_padding_does_not_change_outputs():
    """A reaction gives the same vector whether or not the batch is padded to a larger atom count."""
    model, tensors = small_model(), synthetic(n_reactions=4, max_atoms=10)
    with torch.no_grad():
        alone = model.encode(pair_batch(tensors, np.array([2]), np.array([2]))[0])
        with_big = model.encode(pair_batch(tensors, np.array([0]), np.array([2]))[0])[1:]
    assert float((alone - with_big).abs().max()) < 1e-10


# ------------------------------------------------------------------ loss and batches
def test_loss_matches_the_formula():
    z = torch.tensor([[0.5, -1.0, 0.2], [1.0, 0.0, -0.3]], dtype=torch.float64)
    y = torch.tensor([[1.0, -2.0, 0.1, -0.8], [2.0, 0.5, -0.4, 2.3]], dtype=torch.float64)
    s = torch.tensor([2.0, 1.0, 0.5, 2.5], dtype=torch.float64)
    yhat = z * s[:3]
    expected = 0.0
    for p in range(2):
        expected += sum(abs(float(yhat[p, c] - y[p, c])) / float(s[c]) for c in range(3))
        expected += abs(float(yhat[p].sum() - y[p, 3])) / float(s[3])
    expected /= 4 * 2
    assert abs(float(loss_fn(z, y, s)) - expected) < 1e-12
    exact = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    assert float(loss_fn(exact, torch.tensor([[1.0, 2.0, 3.0, 6.0]], dtype=torch.float64), torch.ones(4, dtype=torch.float64))) == 0.0


def test_epoch_batches():
    rng = np.random.default_rng(0)
    batches = list(epoch_batches(rng, n_pairs=1000, n_pick=130, batch_size=64))
    chosen = np.concatenate(batches)
    assert [len(b) for b in batches] == [64, 64, 2]
    assert len(np.unique(chosen)) == 130 and chosen.max() < 1000
    assert len(np.concatenate(list(epoch_batches(rng, n_pairs=50, n_pick=130, batch_size=64)))) == 50
    first = list(epoch_batches(np.random.default_rng(3), 500, 200, 64))
    again = list(epoch_batches(np.random.default_rng(3), 500, 200, 64))
    assert all(np.array_equal(a, b) for a, b in zip(first, again))


# ------------------------------------------------------------------ pairs, targets, folds
def toy_table():
    table = pd.DataFrame(dict(rxn_id=[11, 12, 13, 21, 22, 23, 24, 31, 32],
                              core=["A", "A", "A", "B", "B", "B", "B", "C", "C"],
                              fold=[0, 0, 0, 1, 1, 1, 1, -1, -1]))
    for name in K.TARGETS:
        table[name] = np.arange(len(table)) * (1.0 + K.TARGETS.index(name))
    return table.set_index("rxn_id")


def test_within_family_pairs_and_targets():
    families = {"A/R1": np.array([11, 12, 13]), "A/R2": np.array([11, 21]), "B/R1": np.array([21, 22, 23, 24]),
                "C": np.array([31, 32])}
    pairs = within_family_pairs(families, [11, 12, 13, 21, 22, 23, 24, 31, 32])
    assert pairs.tolist() == [[11, 12], [11, 13], [11, 21], [12, 13], [21, 22], [21, 23], [21, 24], [22, 23], [22, 24],
                              [23, 24], [31, 32]]
    assert within_family_pairs(families, [12, 13, 22]).tolist() == [[12, 13]]
    assert within_family_pairs(families, [12, 22]).shape == (0, 2)
    y = pair_targets(toy_table(), np.array([[11, 13], [22, 21]]))
    assert np.allclose(y[0], [0 - 2.0, 0 - 4.0, 0 - 6.0, 0 - 8.0]) and np.allclose(y[1], [1.0, 2.0, 3.0, 4.0])


def test_fold_split():
    cores = pd.DataFrame(dict(core=["A", "B", "C"], fold=[0, 1, -1], n_reactions=[3, 4, 2],
                              val_f0=[False, True, False], val_f1=[False, False, True])).set_index("core")
    split = fold_split(toy_table(), cores, 0)
    assert split.test.tolist() == [11, 12, 13] and split.train.tolist() == [21, 22, 23, 24, 31, 32]
    assert split.inner_val.tolist() == [21, 22, 23, 24] and split.inner_train.tolist() == [31, 32]
    split = fold_split(toy_table(), cores, 1)
    assert split.test.tolist() == [21, 22, 23, 24] and split.inner_val.tolist() == [31, 32]
    assert sorted(split.inner_train.tolist() + split.inner_val.tolist()) == split.train.tolist()


def test_channels():
    m = channel_matrix()
    assert m.shape == (3, 9) and (m.sum(0) == 1).all()                   # every DFT term in exactly one channel
    e = to_channels(np.eye(9))
    assert e[:2, 0].sum() == 2 and e[2:7, 1].sum() == 5 and e[7:, 2].sum() == 2 and e.sum() == 9


# ------------------------------------------------------------------ standardisation
def test_scaler_uses_training_reactions_only():
    rng = np.random.default_rng(0)
    n, width = 8, 5
    n_atoms = rng.integers(2, width + 1, n)
    mask = np.arange(width)[None, :] < n_atoms[:, None]
    numeric = rng.normal(size=(n, width, len(K.NUMERIC_COLUMNS))) * mask[..., None]
    numeric[:, :, 3] = 7.0 * mask                                          # a constant feature
    reactions = SimpleNamespace(numeric=numeric, mask=mask, globals=rng.normal(size=(n, 6)))
    targets = rng.normal(loc=3.0, size=(20, 4))
    train_rows = np.array([0, 1, 2, 4])
    before = Scaler.fit(reactions, train_rows, targets)
    reactions.numeric[[3, 5, 6, 7]] += 100.0
    reactions.globals[[3, 5, 6, 7]] -= 50.0
    after = Scaler.fit(reactions, train_rows, targets)
    assert np.array_equal(before.numeric_mean, after.numeric_mean) and np.array_equal(before.global_std, after.global_std)
    assert before.numeric_std[3] == 1.0
    assert np.array_equal(before.target_scale, targets.std(0))              # ddof 0, not centred
    again = Scaler.from_dict(before.as_dict())
    assert np.array_equal(again.numeric_mean, before.numeric_mean) and np.array_equal(again.target_scale, before.target_scale)


def test_choose_final_setting():
    def record(cell, epoch, vals):
        return dict(chosen=dict(cell=cell, best_epoch=epoch),
                    tuning=[dict(cell=c, val=v) for c, v in zip(K.GRID, vals)])
    a, b = K.GRID[2], K.GRID[1]
    records = [record(a, 63, [1, 1, 0.5, 1]), record(a, 165, [1, 1, 0.5, 1]), record(a, 77, [1, 1, 0.5, 1]),
               record(b, 84, [1, 0.4, 1, 1]), record(K.GRID[3], 96, [1, 1, 1, 0.3])]
    setting = choose_final_setting(records)
    assert setting["cell"] == a and setting["epochs"] == 84 and setting["best_epochs"] == [63, 77, 84, 96, 165]


# ------------------------------------------------------------------ runner
def main() -> int:
    failed = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
                print(f"PASS  {name}", flush=True)
            except Exception:                                                # report every failure
                failed += 1
                print(f"FAIL  {name}\n{traceback.format_exc(limit=4)}", flush=True)
    print(f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
