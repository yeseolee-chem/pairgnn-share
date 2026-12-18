"""Inputs of the model, the within-family pairs and the folds.

The xTB stage (TS search, atom and global features) runs outside this package. Its result is one token file
<rxn_id>.npz per reaction:

    Z [N]         atomic numbers                      pos [N, 3]      TS coordinates R‡ (angstrom)
    bin [N, 6]    0/1 flags beta_u                    edges [E, 2]    bonded atom pairs {u, v}
    num [N, 14]   continuous atom features            etype [E]       bond type (1 covalent, 2 forming)
    glob [182]    global features

The model reads 10 of the 14 continuous atom columns as zeta_u (constants.NUMERIC_KEEP), 138 of the 182 global
features as x^g_i (constants.GLOBAL_KEEP) and of the bonds only whether two atoms are bonded (t_uv = 1); the token
files keep all values. The committed tables in data/ fix the reaction set with its DFT labels, the families Phi, the
cores and the folds.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import constants as K
from .channels import to_channels

TOKEN_KEYS = ("Z", "bin", "num", "pos", "edges", "etype", "glob")


# ================================================================== the tables in data/
def read_reactions(path: Path = K.DATA / "reactions.csv") -> pd.DataFrame:
    """One row per reaction (index rxn_id): job_id, core, fold (-1 = a core that is never a test core), the nine DFT
    terms epsilon_i, the barrier dE‡, and the channels e_i = M epsilon_i (strain, inter, solv) added here."""
    table = pd.read_csv(path).set_index("rxn_id").sort_index()
    e = to_channels(table[list(K.LABELS)].to_numpy())
    for c, column in zip(K.CHANNELS, e.T):
        table[c] = column
    closure = float(np.abs(table["barrier"].to_numpy() - e.sum(1)).max())
    if closure > K.CLOSURE_TOL:
        raise ValueError(f"{path}: |barrier - (strain + inter + solv)| reaches {closure:.3f} kcal/mol")
    return table


def read_families(path: Path = K.DATA / "families.csv") -> dict[str, np.ndarray]:
    """family key -> sorted rxn_ids of its members. A reaction can sit in two families: the reaction with
    R1 = R2 = H is the H member of both the R1 series and the R2 series of its core."""
    table = pd.read_csv(path)
    return {family: np.sort(group["rxn_id"].to_numpy(int)) for family, group in table.groupby("family", sort=True)}


def read_cores(path: Path = K.DATA / "cores.csv") -> pd.DataFrame:
    """One row per core = dipole x skeleton (index core): fold, n_reactions, and val_f0 .. val_f4 (True when the core
    is an inner-validation core while fold k is the test fold)."""
    return pd.read_csv(path).set_index("core")


# ================================================================== pairs P and targets y_ij
def within_family_pairs(families: dict, reactions) -> np.ndarray:
    """P restricted to ``reactions``: every (i, j) with i < j of two reactions in a common family,
    P = {(i, j) : i < j, some family F holds both i and j}. This is not "Phi(i) = Phi(j)": a reaction with
    R1 = R2 = H sits in two families (see read_families), so Phi is not a function.
    Returns [n, 2] rxn_ids sorted by (i, j); a pair reachable through two families is counted once."""
    chosen = {int(r) for r in reactions}
    pairs = set()
    for members in families.values():
        present = [int(r) for r in members if int(r) in chosen]           # ascending, so i < j
        pairs.update(combinations(present, 2))
    return np.array(sorted(pairs), dtype=int).reshape(-1, 2)


def pair_targets(table: pd.DataFrame, pairs: np.ndarray) -> np.ndarray:
    """y_ij = e_i - e_j for the three channels and y^bar_ij = dE‡_i - dE‡_j. [n, 4] kcal/mol, columns TARGETS."""
    values = table[list(K.TARGETS)]
    return values.loc[pairs[:, 0]].to_numpy(float) - values.loc[pairs[:, 1]].to_numpy(float)


@dataclass
class PairSet:
    """Pairs as token rows, with their targets and the core they belong to."""

    ids: np.ndarray        # [n, 2] rxn_ids (i, j)
    rows_i: np.ndarray     # [n] row of i in Reactions
    rows_j: np.ndarray     # [n] row of j
    y: np.ndarray          # [n, 4] kcal/mol
    core: np.ndarray       # [n] str

    def __len__(self) -> int:
        return len(self.rows_i)


# ================================================================== folds (5-fold over cores)
@dataclass
class Fold:
    """Reaction sets (rxn_ids) of outer fold k. Test = the reactions of the fold-k cores; the training cores are split
    once more into inner-training and inner-validation cores for the grid search."""

    k: int
    train: np.ndarray
    test: np.ndarray
    inner_train: np.ndarray
    inner_val: np.ndarray


def fold_split(table: pd.DataFrame, cores: pd.DataFrame, k: int) -> Fold:
    ids = table.index.to_numpy(int)
    is_test = (table["fold"] == k).to_numpy()
    val_cores = set(cores.index[cores[f"val_f{k}"].astype(bool)])
    is_val = table["core"].isin(val_cores).to_numpy() & ~is_test
    return Fold(k, ids[~is_test], ids[is_test], ids[~is_test & ~is_val], ids[is_val])


# ================================================================== token files -> arrays (A_i, T_i, R‡, g_i)
class Reactions:
    """The TS tokens of a set of reactions as zero-padded arrays; row = position in ``rxn_ids`` (ascending).

    onehot [r, N, 9], flags [r, N, 6], numeric [r, N, 10]   the three blocks of a_u (token num 14 -> model 10)
    positions [r, N, 3] angstrom, mask [r, N], n_atoms [r]   R‡ and which rows are real atoms
    bonds [r, N, N] bool                                     t_uv = 1: u and v are bonded (covalent or forming)
    globals [r, 138]                                         x^g_i before scaling (token glob 182 -> model 138)
    """

    def __init__(self, rxn_ids, token_dir: Path = K.TOKENS):
        self.rxn_ids = np.array(sorted({int(r) for r in rxn_ids}), dtype=int)
        self.row_of = {int(r): k for k, r in enumerate(self.rxn_ids)}
        raw = []
        for r in self.rxn_ids:
            with np.load(Path(token_dir) / f"{r}.npz") as token:
                raw.append({key: np.asarray(token[key]) for key in TOKEN_KEYS})
        self.n_atoms = np.array([len(t["Z"]) for t in raw], dtype=int)
        n, width = len(raw), (int(self.n_atoms.max()) if raw else 0)
        column_of = {z: k for k, z in enumerate(K.ELEMENTS)}
        self.onehot = np.zeros((n, width, len(K.ELEMENTS)))
        self.flags = np.zeros((n, width, len(K.FLAG_COLUMNS)))
        self.numeric = np.zeros((n, width, len(K.NUMERIC_COLUMNS)))
        self.positions = np.zeros((n, width, 3))
        self.mask = np.zeros((n, width), dtype=bool)
        self.bonds = np.zeros((n, width, width), dtype=bool)
        self.globals = np.zeros((n, K.N_GLOBAL))
        for k, (r, t) in enumerate(zip(self.rxn_ids, raw)):
            m = len(t["Z"])
            problems = []
            if not {int(z) for z in t["Z"]} <= set(K.ELEMENTS):
                problems.append("an element outside H C N O F Si S Cl Br")
            if (t["bin"].shape != (m, len(K.FLAG_COLUMNS)) or t["num"].shape != (m, len(K.TOKEN_NUMERIC_COLUMNS))
                    or t["glob"].shape != (K.N_GLOBAL_TOKEN,)):
                problems.append("feature widths differ from the token layout")
            if not {int(e) for e in t["etype"]} <= {K.TOKEN_COVALENT, K.TOKEN_FORMING}:
                problems.append("a bond type other than covalent (1) or forming (2)")
            if int((t["etype"] == K.TOKEN_FORMING).sum()) != 2:
                problems.append("not exactly two forming bonds")
            if not all(np.isfinite(t[key]).all() for key in ("num", "pos", "glob")):
                problems.append("non-finite values")
            if problems:
                raise ValueError(f"token file of reaction {r}: " + "; ".join(problems))
            self.onehot[k, np.arange(m), [column_of[int(z)] for z in t["Z"]]] = 1.0
            self.flags[k, :m] = t["bin"]
            self.numeric[k, :m] = t["num"][:, K.NUMERIC_KEEP]
            self.positions[k, :m] = t["pos"]
            self.mask[k, :m] = True
            for u, v in t["edges"]:
                self.bonds[k, u, v] = self.bonds[k, v, u] = True
            self.globals[k] = t["glob"][list(K.GLOBAL_KEEP)]
        self._static: dict = {}

    def __len__(self) -> int:
        return len(self.rxn_ids)

    def static_tensors(self, device, dtype=torch.float32) -> dict:
        """The tensors that do not depend on the standardisation (cached per device)."""
        key = (str(device), dtype)
        if key not in self._static:
            self._static[key] = dict(positions=torch.tensor(self.positions, dtype=dtype, device=device),
                                     mask=torch.tensor(self.mask, device=device),
                                     bonds=torch.tensor(self.bonds, device=device),
                                     n_atoms=torch.tensor(self.n_atoms, device=device))
        return self._static[key]


# ================================================================== N and s: standardisation
class Scaler:
    """z-scores of the 10 continuous atom features (over the atoms of the training reactions) and of the 138 global
    features (over the training reactions), and the target scale s = std of the four pair targets over the training
    pairs (ddof 0; the mean is not removed, so y_ii = 0 stays 0). Everything comes from the fit's own training data.
    A feature whose std is below SCALE_EPS (a constant column) is centred but not divided."""

    def __init__(self, numeric_mean, numeric_std, global_mean, global_std, target_scale):
        self.numeric_mean = np.asarray(numeric_mean, dtype=float)
        self.numeric_std = np.asarray(numeric_std, dtype=float)
        self.global_mean = np.asarray(global_mean, dtype=float)
        self.global_std = np.asarray(global_std, dtype=float)
        self.target_scale = np.asarray(target_scale, dtype=float)

    @classmethod
    def fit(cls, reactions: Reactions, train_rows, train_targets) -> "Scaler":
        train_rows = np.asarray(train_rows, dtype=int)
        atoms = reactions.numeric[train_rows][reactions.mask[train_rows]]          # [n_atoms, 10]
        numeric_mean, numeric_std = atoms.mean(0), atoms.std(0)
        numeric_std[numeric_std < K.SCALE_EPS] = 1.0
        globals_ = reactions.globals[train_rows]
        global_mean, global_std = globals_.mean(0), globals_.std(0)
        global_std[global_std < K.SCALE_EPS] = 1.0
        return cls(numeric_mean, numeric_std, global_mean, global_std, np.asarray(train_targets, dtype=float).std(0))

    def tensors(self, reactions: Reactions, device, dtype=torch.float32) -> dict:
        """x_i of every reaction: X_i = [onehot || flags || standardised numeric] as atom_features [r, N, 25],
        x^g_i as global_features [r, 138], plus the static tensors (positions, mask, bonds, n_atoms)."""
        numeric = (reactions.numeric - self.numeric_mean) / self.numeric_std * reactions.mask[..., None]
        atom_features = np.concatenate([reactions.onehot, reactions.flags, numeric], -1)
        global_features = (reactions.globals - self.global_mean) / self.global_std
        return dict(reactions.static_tensors(device, dtype),
                    atom_features=torch.tensor(atom_features, dtype=dtype, device=device),
                    global_features=torch.tensor(global_features, dtype=dtype, device=device))

    def as_dict(self) -> dict:
        return dict(numeric_mean=self.numeric_mean.tolist(), numeric_std=self.numeric_std.tolist(),
                    global_mean=self.global_mean.tolist(), global_std=self.global_std.tolist(),
                    target_scale=self.target_scale.tolist())

    @classmethod
    def from_dict(cls, saved: dict) -> "Scaler":
        return cls(saved["numeric_mean"], saved["numeric_std"], saved["global_mean"], saved["global_std"],
                   saved["target_scale"])


# ================================================================== everything together
class Dataset:
    """The tables of data/, the families, the token arrays and the fold splits."""

    def __init__(self, data_dir: Path = K.DATA, token_dir: Path = K.TOKENS):
        data_dir = Path(data_dir)
        self.table = read_reactions(data_dir / "reactions.csv")
        self.families = read_families(data_dir / "families.csv")
        self.cores = read_cores(data_dir / "cores.csv")
        members = {int(r) for ids in self.families.values() for r in ids}
        if members != set(self.table.index.astype(int)):
            raise ValueError("families.csv and reactions.csv do not list the same reactions")
        self.reactions = Reactions(self.table.index.to_numpy(), token_dir)
        tokens = pd.read_csv(data_dir / "tokens.csv").set_index("rxn_id").loc[self.reactions.rxn_ids]
        if not np.array_equal(tokens["n_atoms"].to_numpy(int), self.reactions.n_atoms):
            raise ValueError(f"the token files in {token_dir} do not match tokens.csv (atom counts differ)")

    @property
    def rxn_ids(self) -> np.ndarray:
        return self.table.index.to_numpy(int)

    def fold(self, k: int) -> Fold:
        return fold_split(self.table, self.cores, k)

    def rows(self, rxn_ids) -> np.ndarray:
        return np.array([self.reactions.row_of[int(r)] for r in rxn_ids], dtype=int)

    def pairs(self, rxn_ids) -> PairSet:
        """All within-family pairs among ``rxn_ids`` with their targets."""
        ids = within_family_pairs(self.families, rxn_ids)
        return PairSet(ids, self.rows(ids[:, 0]), self.rows(ids[:, 1]), pair_targets(self.table, ids),
                       self.table["core"].loc[ids[:, 0]].to_numpy(str))
