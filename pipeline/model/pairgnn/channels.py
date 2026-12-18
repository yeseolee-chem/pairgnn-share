"""epsilon_i (nine DFT terms) -> e_i (three channels): the 0/1 matrix M."""
from __future__ import annotations

import numpy as np

from .constants import CHANNEL_TERMS, CHANNELS, LABELS


def channel_matrix() -> np.ndarray:
    """M of shape [3, 9]: M[c, k] = 1 when DFT term k belongs to channel c.

        strain = d1 + d2
        inter  = elst + pauli + oi + disp + ghost
        solv   = cpcm + cds
    """
    return np.array([[1.0 if term in CHANNEL_TERMS[c] else 0.0 for term in LABELS] for c in CHANNELS])


def to_channels(labels) -> np.ndarray:
    """e = M epsilon for every row. labels [n, 9] -> [n, 3], kcal/mol."""
    labels = np.asarray(labels, dtype=float)
    if labels.shape[-1] != len(LABELS):
        raise ValueError(f"expected {len(LABELS)} label columns, got {labels.shape[-1]}")
    return labels @ channel_matrix().T
