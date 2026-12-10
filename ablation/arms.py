"""The current model (base = pipeline/model), its six ablations 1-6 and the fixed training settings."""
from __future__ import annotations

from dataclasses import dataclass

LABELS = ("d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds")
CHANNEL_TERMS = {"strain": ("d1", "d2"), "inter": ("elst", "pauli", "oi", "disp", "ghost"), "solv": ("cpcm", "cds")}
CHANNELS = tuple(CHANNEL_TERMS)
TARGETS = CHANNELS + ("barrier",)

# inputs
ELEMENTS = (1, 6, 7, 8, 9, 14, 16, 17, 35)
N_FLAGS, N_NUMERIC, N_GLOBAL = 6, 14, 182
TOKEN_WIDTH = len(ELEMENTS) + N_FLAGS + N_NUMERIC
N_EDGE_TYPES = 3                      # no bond, covalent bond, forming bond
SCALE_EPS = 1e-12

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
class Arm:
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


BASE = "base"
ARMS = {
    BASE: Arm("current model"),
    "1": Arm("atom graph removed: global features only", atoms=False),
    "2": Arm("message passing removed (L = 0)", message_passing=False),
    "3": Arm("global features removed", global_features=False),
    "4": Arm("antisymmetric form removed: Psi(r_i || r_j)", head="plain"),
    "5": Arm("difference of per-reaction scores: psi(r_i) - psi(r_j)", head="diff"),
    "6": Arm("barrier term removed from the loss", barrier_loss=False),
}
ABLATIONS = tuple(a for a in ARMS if a != BASE)
