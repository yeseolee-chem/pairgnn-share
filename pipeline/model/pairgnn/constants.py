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
#: the 14 continuous atom columns of the token files (`num`): bond_dist = bonds to the reaction centre (<= 8);
#: Mulliken charge q and Wiberg valence (v_*) in the relaxed reactant / frozen fragment / TS, with dist = frag - rel and
#: int = TS - frag; |mu_TS|, f+, f-
TOKEN_NUMERIC_COLUMNS = ("bond_dist", "q_rel", "q_frag", "q_TS", "dq_dist", "dq_int",
                         "v_rel", "v_frag", "v_TS", "dv_dist", "dv_int", "mu_abs", "f_plus", "f_minus")
#: zeta_u: the 10 of them the model reads. The other four are differences of two kept columns (dq_dist = q_frag - q_rel,
#: dq_int = q_TS - q_frag, dv_dist = v_frag - v_rel, dv_int = v_TS - v_frag, exactly, for every atom), so W_0 a_u + c_0
#: can form them from the kept columns, after the z-scores too: leaving them out does not narrow what Init can represent
NUMERIC_COLUMNS = ("bond_dist", "q_rel", "q_frag", "q_TS", "v_rel", "v_frag", "v_TS", "mu_abs", "f_plus", "f_minus")
NUMERIC_KEEP = tuple(TOKEN_NUMERIC_COLUMNS.index(c) for c in NUMERIC_COLUMNS)        # 0 1 2 3 6 7 8 11 12 13
TOKEN_WIDTH = len(ELEMENTS) + len(FLAG_COLUMNS) + len(NUMERIC_COLUMNS)               # a_u: 9 + 6 + 10 = 25
#: the global features of the token files (`glob`, in the order of data/global_features.csv, k = 1 .. 182)
N_GLOBAL_TOKEN = 182
#: k -> name of the global features that are constant or an exact linear combination of other global features. The
#: global path is linear (W_g x^g + c_g), so they add nothing to it:
#:   45 = dist_dipole + dist_dipolarophile; 46 = e_barrier - dist_dipole - dist_dipolarophile; 57 = interaction minus
#:   the other six interaction terms; 65 = mu_ts - mu_dip - mu_dph; 66 = 0 (every reaction is neutral);
#:   78 = mo_oi_AB + mo_oi_BA; 88 = eps_H_dA + gap_dip; 90 = eps_H_dB + gap_dph; 163 = b_ct
GLOBAL_LINEAR = {45: "xtb_sum_distortion_kcal", 46: "xtb_interaction_kcal", 57: "b_axc", 65: "dmu_complexation",
                 66: "is_charged", 78: "mo_oi_tot", 88: "eps_L_dA", 90: "eps_L_dB", 163: "gedt"}
#: k -> name of the global features that equal, in every reaction, an input of the atom or bond path: the Mulliken
#: charge or Wiberg valence of one reaction-centre atom (dip_a, dip_mid, dip_b, dph_a, dph_b) in the reactant, the
#: fragment or the TS (q_rel, q_frag, q_TS, v_rel, v_frag, v_TS of that atom), or the TS length d_uv of a token bond
#: between two of them (two covalent bonds of the dipole, one of the dipolarophile, the two forming bonds)
GLOBAL_ON_GRAPH = {5: "dist_TS_dip_ab", 6: "dist_TS_dip_bc", 8: "dist_TS_dph_ab", 9: "dist_TS_form_ad",
                   10: "dist_TS_form_be",
                   12: "mulliken_R_dip_0", 13: "mulliken_R_dip_1", 14: "mulliken_R_dip_2", 15: "mulliken_R_dph_0",
                   16: "mulliken_R_dph_1", 17: "mulliken_TSdip_0", 18: "mulliken_TSdip_1", 19: "mulliken_TSdip_2",
                   20: "mulliken_TSdph_0", 21: "mulliken_TSdph_1", 22: "mulliken_TS_0", 23: "mulliken_TS_1",
                   24: "mulliken_TS_2", 25: "mulliken_TS_3", 26: "mulliken_TS_4",
                   27: "wbo_valence_R_dip_0", 28: "wbo_valence_R_dip_1", 29: "wbo_valence_R_dip_2",
                   30: "wbo_valence_R_dph_0", 31: "wbo_valence_R_dph_1", 32: "wbo_valence_TSdip_0",
                   33: "wbo_valence_TSdip_1", 34: "wbo_valence_TSdip_2", 35: "wbo_valence_TSdph_0",
                   36: "wbo_valence_TSdph_1", 37: "wbo_valence_TS_0", 38: "wbo_valence_TS_1", 39: "wbo_valence_TS_2",
                   40: "wbo_valence_TS_3", 41: "wbo_valence_TS_4"}
#: x^g_i: the positions (counted from 0) of the global features the model reads, ascending
GLOBAL_KEEP = tuple(j for j in range(N_GLOBAL_TOKEN) if j + 1 not in GLOBAL_LINEAR and j + 1 not in GLOBAL_ON_GRAPH)
N_GLOBAL = len(GLOBAL_KEEP)                                                           # 138
#: etype of the token files: 1 covalent bond, 2 forming bond. The model reads only whether u and v are bonded
#: (t_uv = 1); the forming-bond code serves the token checks and the forming-bond QC of pipeline/tables
TOKEN_COVALENT, TOKEN_FORMING = 1, 2

assert not set(GLOBAL_LINEAR) & set(GLOBAL_ON_GRAPH)
assert len(GLOBAL_LINEAR) == 9 and len(GLOBAL_ON_GRAPH) == 35 and N_GLOBAL == 138 and TOKEN_WIDTH == 25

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
