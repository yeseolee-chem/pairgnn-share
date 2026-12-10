"""Constants of the model (named after the symbols in the docstrings of data.py, model.py and training.py) and the
default file locations.

Nothing here is tuned at run time; changing a value changes the model.
"""
from __future__ import annotations

import os
from pathlib import Path

# ------------------------------------------------------------------ inputs
#: onehot_9(Z_u): atomic numbers of H, C, N, O, F, Si, S, Cl, Br, in column order
ELEMENTS = (1, 6, 7, 8, 9, 14, 16, 17, 35)
#: beta_u: six 0/1 flags (fragment B; dipole atoms a / mid / b; dipolarophile atoms a / b)
FLAG_COLUMNS = ("frag_B", "dip_a", "dip_mid", "dip_b", "dph_a", "dph_b")
#: zeta_u: delta_u = bond_dist (bonds to the reaction centre, <= 8); Mulliken charge q and Wiberg valence w
#: (v_*) in the relaxed reactant / frozen fragment / TS with dist = frag - rel, int = TS - frag; |mu_TS|, f+, f-
NUMERIC_COLUMNS = ("bond_dist", "q_rel", "q_frag", "q_TS", "dq_dist", "dq_int",
                   "v_rel", "v_frag", "v_TS", "dv_dist", "dv_int", "mu_abs", "f_plus", "f_minus")
TOKEN_WIDTH = len(ELEMENTS) + len(FLAG_COLUMNS) + len(NUMERIC_COLUMNS)      # 29
#: g_i: number of global features
N_GLOBAL = 182
#: t_uv as stored in the token files: no bond / covalent bond / forming bond
EDGE_NONE, EDGE_COVALENT, EDGE_FORMING = 0, 1, 2
N_EDGE_TYPES = 3

# ------------------------------------------------------------------ targets
#: epsilon_i (kcal/mol): d1, d2 = distortion of the dipole / dipolarophile; elst, pauli, oi, disp = EDA terms;
#: ghost = separate-fragment interaction minus the EDA bonding energy (BSSE shift); cpcm, cds = SMD electrostatic /
#: non-electrostatic solvation change
LABELS = ("d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds")
#: e_i = M epsilon_i: the three channels, and which terms each one sums
CHANNELS = ("strain", "inter", "solv")
CHANNEL_TERMS = {"strain": ("d1", "d2"),
                 "inter": ("elst", "pauli", "oi", "disp", "ghost"),
                 "solv": ("cpcm", "cds")}
#: the four target columns of a pair: y_ij,c for the three channels and y_ij^bar = dE‡_i - dE‡_j
TARGETS = CHANNELS + ("barrier",)
#: |dE‡_i - (strain + inter + solv)_i| of every reaction stays below this (kcal/mol); a pair therefore closes within 2x
CLOSURE_TOL = 0.1

# ------------------------------------------------------------------ model
N_RBF = 32                       # phi(d): 32 Gaussians
RBF_MAX_ANGSTROM = 4.0           # centres on [0, 4] A
DROPOUT = 0.1
ATTENTION_MASK = -1e9            # score of a padded atom before the softmax
#: the grid L x W of the cross-validation
GRID = [dict(n_layers=L, width=W) for L in (4, 6) for W in (64, 128)]

# ------------------------------------------------------------------ training
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64                  # |B|
MAX_EPOCHS = 300                 # also the length of the cosine learning-rate schedule
PATIENCE = 30                    # early stopping
SEED = 20261019                  # the tuning fits
FINAL_SEEDS = [SEED + m for m in range(5)]       # theta_1 .. theta_5
N_FOLDS = 5
SCALE_EPS = 1e-12                # a feature whose std is below this is left unscaled
ANTISYMMETRY_TOL = 1e-4          # kcal/mol; z_ji = -z_ij and z_ii = 0 are re-checked after every final fit

# ------------------------------------------------------------------ files
PACKAGE = Path(__file__).resolve().parents[1]                 # pipeline/model
DATA = PACKAGE / "data"
_WORK = Path(__file__).resolve().parents[3] / "work"           # <repo>/work (ignored by git)
SCRATCH = Path(os.environ.get("PAIRGNN_SCRATCH", _WORK / "pairgnn"))
#: atom tokens <rxn_id>.npz (unpacked from upstream_data/tokens)
TOKENS = Path(os.environ.get("PAIRGNN_TOKENS", _WORK / "tokens"))
