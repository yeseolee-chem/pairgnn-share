"""Inputs: reaction table, families, folds, within-family pairs and the atom tokens."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import variants as A


def read_reactions(data_dir: Path) -> pd.DataFrame:
    """rxn_id -> core, fold and the four targets (kcal/mol): e_i = M epsilon_i for the three channels, and the barrier."""
    t = pd.read_csv(Path(data_dir) / "reactions.csv").set_index("rxn_id").sort_index()
    m = np.array([[1.0 if term in A.CHANNEL_TERMS[c] else 0.0 for term in A.LABELS] for c in A.CHANNELS])
    t[list(A.CHANNELS)] = t[list(A.LABELS)].to_numpy(float) @ m.T
    return t[["core", "fold", *A.TARGETS]]


def read_families(data_dir: Path) -> list[np.ndarray]:
    f = pd.read_csv(Path(data_dir) / "families.csv")
    return [np.sort(g.rxn_id.to_numpy(int)) for _, g in f.groupby("family", sort=True)]


def within_family_pairs(families, reactions) -> np.ndarray:
    """Every (i, j), i < j, of two reactions in a common family, sorted. [n, 2]"""
    keep = {int(r) for r in reactions}
    out = set()
    for members in families:
        out.update(combinations([int(r) for r in members if int(r) in keep], 2))
    return np.array(sorted(out), dtype=int).reshape(-1, 2)


@dataclass
class Fold:
    k: int
    train: np.ndarray
    test: np.ndarray
    inner_train: np.ndarray
    inner_val: np.ndarray


@dataclass
class PairSet:
    """Pairs as token rows, with targets y_ij = e_i - e_j (kcal/mol)."""

    ids: np.ndarray        # [n, 2] rxn_ids (i, j)
    rows_i: np.ndarray
    rows_j: np.ndarray
    y: np.ndarray          # [n, 4]
    core: np.ndarray

    def __len__(self) -> int:
        return len(self.rows_i)


class Tokens:
    """Padded per-atom arrays of every reaction, one row per rxn_id in ascending order: the 10 atom columns the models
    read (token num 14 -> 10), the bonds (t_uv = 1 for covalent and forming bonds) and all 182 global features (each
    variant reads its own columns of them, see Scaler)."""

    def __init__(self, rxn_ids, token_dir: Path):
        self.rxn_ids = np.asarray(rxn_ids, dtype=int)
        self.row = {int(r): i for i, r in enumerate(self.rxn_ids)}
        files = []
        for r in self.rxn_ids:
            with np.load(Path(token_dir) / f"{r}.npz") as f:
                files.append({key: f[key] for key in ("Z", "bin", "num", "pos", "edges", "etype", "glob")})
        self.n_atoms = np.array([len(f["Z"]) for f in files])
        n, m = len(files), int(self.n_atoms.max())
        column = {z: i for i, z in enumerate(A.ELEMENTS)}
        self.onehot = np.zeros((n, m, len(A.ELEMENTS)))
        self.flags = np.zeros((n, m, A.N_FLAGS))
        self.numeric = np.zeros((n, m, A.N_NUMERIC))
        self.positions = np.zeros((n, m, 3))
        self.mask = np.zeros((n, m), dtype=bool)
        self.bonds = np.zeros((n, m, m), dtype=bool)
        self.globals = np.zeros((n, A.N_GLOBAL_TOKEN))
        for i, f in enumerate(files):
            a = len(f["Z"])
            if f["num"].shape != (a, A.TOKEN_N_NUMERIC) or f["glob"].shape != (A.N_GLOBAL_TOKEN,) \
                    or not {int(e) for e in f["etype"]} <= {A.TOKEN_COVALENT, A.TOKEN_FORMING}:
                raise ValueError(f"token file of reaction {self.rxn_ids[i]}: layout differs from variants.py")
            self.onehot[i, np.arange(a), [column[int(z)] for z in f["Z"]]] = 1.0
            self.flags[i, :a] = f["bin"]
            self.numeric[i, :a] = f["num"][:, A.NUMERIC_KEEP]
            self.positions[i, :a] = f["pos"]
            self.mask[i, :a] = True
            for u, v in f["edges"]:
                self.bonds[i, u, v] = self.bonds[i, v, u] = True
            self.globals[i] = f["glob"]

    def rows(self, rxn_ids) -> np.ndarray:
        return np.array([self.row[int(r)] for r in rxn_ids], dtype=int)


class Scaler:
    """z-scores of the atom features (atoms of the training reactions) and of the global features a variant reads
    (global_keep; training reactions); target scale s = std of the training pairs (ddof 0, mean not removed)."""

    def __init__(self, tokens: Tokens, train_rows, train_targets, global_keep=A.GLOBAL_KEEP):
        rows = np.asarray(train_rows, dtype=int)
        self.global_keep = list(global_keep)
        atoms = tokens.numeric[rows][tokens.mask[rows]]
        self.numeric_mean, self.numeric_std = atoms.mean(0), atoms.std(0)
        self.numeric_std[self.numeric_std < A.SCALE_EPS] = 1.0
        g = tokens.globals[rows][:, self.global_keep]
        self.global_mean, self.global_std = g.mean(0), g.std(0)
        self.global_std[self.global_std < A.SCALE_EPS] = 1.0
        self.target_scale = np.asarray(train_targets, dtype=float).std(0)

    def tensors(self, tokens: Tokens, device, dtype=torch.float32) -> dict:
        numeric = (tokens.numeric - self.numeric_mean) / self.numeric_std * tokens.mask[..., None]
        atom_features = np.concatenate([tokens.onehot, tokens.flags, numeric], -1)
        global_features = (tokens.globals[:, self.global_keep] - self.global_mean) / self.global_std
        return dict(positions=torch.tensor(tokens.positions, dtype=dtype, device=device),
                    mask=torch.tensor(tokens.mask, device=device),
                    bonds=torch.tensor(tokens.bonds, device=device),
                    n_atoms=torch.tensor(tokens.n_atoms, device=device),
                    atom_features=torch.tensor(atom_features, dtype=dtype, device=device),
                    global_features=torch.tensor(global_features, dtype=dtype, device=device))


class Dataset:
    def __init__(self, data_dir: Path, token_dir: Path):
        data_dir = Path(data_dir)
        self.reactions = read_reactions(data_dir)
        self.families = read_families(data_dir)
        self.cores = pd.read_csv(data_dir / "cores.csv").set_index("core")
        self.tokens = Tokens(self.reactions.index.to_numpy(), token_dir)

    def fold(self, k: int) -> Fold:
        ids = self.reactions.index.to_numpy(int)
        is_test = (self.reactions.fold == k).to_numpy()
        val_cores = set(self.cores.index[self.cores[f"val_f{k}"].astype(bool)])
        is_val = self.reactions.core.isin(val_cores).to_numpy() & ~is_test
        return Fold(k, ids[~is_test], ids[is_test], ids[~is_test & ~is_val], ids[is_val])

    def rows(self, rxn_ids) -> np.ndarray:
        return self.tokens.rows(rxn_ids)

    def scaler(self, train_ids, train_targets, global_keep=A.GLOBAL_KEEP) -> Scaler:
        return Scaler(self.tokens, self.rows(train_ids), train_targets, global_keep)

    def pairs(self, rxn_ids) -> PairSet:
        """All within-family pairs among ``rxn_ids``."""
        ids = within_family_pairs(self.families, rxn_ids)
        values = self.reactions[list(A.TARGETS)]
        y = values.loc[ids[:, 0]].to_numpy(float) - values.loc[ids[:, 1]].to_numpy(float)
        return PairSet(ids, self.rows(ids[:, 0]), self.rows(ids[:, 1]), y,
                       self.reactions.core.loc[ids[:, 0]].to_numpy(str))
