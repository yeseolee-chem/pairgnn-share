"""The full model (= pipeline/model), its six variants 1-6 with one component removed, and the fixed training settings."""
from __future__ import annotations

from dataclasses import dataclass

LABELS = ("d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds")
CHANNEL_TERMS = {"strain": ("d1", "d2"), "inter": ("elst", "pauli", "oi", "disp", "ghost"), "solv": ("cpcm", "cds")}
CHANNELS = tuple(CHANNEL_TERMS)
TARGETS = CHANNELS + ("barrier",)

# inputs, as pipeline/model/pairgnn/constants.py: the token files hold 14 continuous atom columns and 182 global
# features; the models read 10 atom columns (the other four are differences of two kept ones) and 138 global features
# (the full model and variants 2-6) or 173 (variant 1, which has no atom graph)
ELEMENTS = (1, 6, 7, 8, 9, 14, 16, 17, 35)
N_FLAGS = 6
TOKEN_N_NUMERIC = 14
NUMERIC_KEEP = (0, 1, 2, 3, 6, 7, 8, 11, 12, 13)   # bond_dist q_rel q_frag q_TS v_rel v_frag v_TS mu_abs f_plus f_minus
N_NUMERIC = len(NUMERIC_KEEP)                       # 10
TOKEN_WIDTH = len(ELEMENTS) + N_FLAGS + N_NUMERIC   # 25
N_GLOBAL_TOKEN = 182
#: k (from 1) -> global features that are constant or an exact linear combination of other global features
GLOBAL_LINEAR = {45: "xtb_sum_distortion_kcal", 46: "xtb_interaction_kcal", 57: "b_axc", 65: "dmu_complexation",
                 66: "is_charged", 78: "mo_oi_tot", 88: "eps_L_dA", 90: "eps_L_dB", 163: "gedt"}
#: k (from 1) -> global features that equal an atom feature of a reaction-centre atom or the TS length of a token bond
#: between two reaction-centre atoms (inputs of the atom and bond paths)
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
#: positions (from 0) of the global features read with the atom graph (138) and without it (173)
GLOBAL_KEEP = tuple(j for j in range(N_GLOBAL_TOKEN) if j + 1 not in GLOBAL_LINEAR and j + 1 not in GLOBAL_ON_GRAPH)
GLOBAL_KEEP_NO_GRAPH = tuple(j for j in range(N_GLOBAL_TOKEN) if j + 1 not in GLOBAL_LINEAR)
#: etype of the token files: 1 covalent bond, 2 forming bond; the models read only whether two atoms are bonded
TOKEN_COVALENT, TOKEN_FORMING = 1, 2
SCALE_EPS = 1e-12

assert len(GLOBAL_KEEP) == 138 and len(GLOBAL_KEEP_NO_GRAPH) == 173 and TOKEN_WIDTH == 25

# model
N_RBF, RBF_MAX = 32, 4.0
DROPOUT = 0.1
ATTENTION_MASK = -1e9

# training
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-4
BATCH_SIZE = 64
MAX_EPOCHS = 300                      # also the length of the cosine learning-rate schedule
PATIENCE = 30
SEED = 20261019                       # grid search; the five final networks use SEED + 0 .. 4
N_SEEDS = 5
N_FOLDS = 5
ENCODE_CHUNK, PAIR_CHUNK = 256, 8192  # prediction: reactions per encoder call, pairs per head call

GRID = [dict(n_layers=L, width=W) for L in (4, 6) for W in (64, 128)]
GRID_NO_LAYERS = [dict(n_layers=0, width=W) for W in (64, 128)]


@dataclass(frozen=True)
class Variant:
    change: str
    atoms: bool = True                # atom graph in r_i
    message_passing: bool = True      # L in {4, 6}; False: L = 0
    global_features: bool = True      # W_g x^g_i in r_i
    head: str = "antisym"             # antisym: 1/2 [Psi(r_i || r_j) - Psi(r_j || r_i)]; plain: Psi(r_i || r_j);
                                      # diff: psi(r_i) - psi(r_j)
    barrier_loss: bool = True         # barrier term in the loss

    @property
    def grid(self) -> list[dict]:
        return GRID if self.atoms and self.message_passing else GRID_NO_LAYERS

    @property
    def global_keep(self) -> tuple[int, ...]:
        """The global features this variant reads. Without the atom graph (variant 1), the 35 global features that the
        full model receives through the atom and bond paths stay in: the information of variant 1 is then contained in
        that of the full model, and the two differ by the atom graph alone."""
        return GLOBAL_KEEP if self.atoms else GLOBAL_KEEP_NO_GRAPH


FULL = "full"
VARIANTS = {
    FULL: Variant("full model"),
    "1": Variant("atom graph removed: global features only", atoms=False),
    "2": Variant("message passing removed (L = 0)", message_passing=False),
    "3": Variant("global features removed", global_features=False),
    "4": Variant("antisymmetric form removed: Psi(r_i || r_j)", head="plain"),
    "5": Variant("difference of per-reaction scores: psi(r_i) - psi(r_j)", head="diff"),
    "6": Variant("barrier term removed from the loss", barrier_loss=False),
}
ABLATIONS = tuple(v for v in VARIANTS if v != FULL)
