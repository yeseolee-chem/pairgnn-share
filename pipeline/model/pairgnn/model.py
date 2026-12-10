"""The network: Enc_theta(x_i) = Read(MP^(L-1) o ... o MP^(0) o Init(X_i); x^g_i), the pair head Pi_theta and R.

    r_i   = Enc_theta(x_i)                              one vector per reaction; Read also takes the global features x^g_i
    z_ij  = Pi_theta(r_i, r_j) = 1/2 [Psi(r_i || r_j) - Psi(r_j || r_i)]   antisymmetric (exactly in eval mode, see PairGNN)
    y^_ij = R(z_ij) = s * z_ij,  y^bar_ij = sum_c y^_ij,c                   kcal/mol
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import constants as K


# ================================================================== building blocks
def radial_basis(d: torch.Tensor) -> torch.Tensor:
    """phi(d): 32 Gaussians exp(-gamma (d - d_nu)^2), centres d_nu = (nu - 1) Delta_d on [0, 4] A, gamma = Delta_d^-2.
    d [...] -> [..., 32]"""
    centres = torch.linspace(0.0, K.RBF_MAX_ANGSTROM, K.N_RBF, device=d.device, dtype=d.dtype)
    gamma = 1.0 / (centres[1] - centres[0]) ** 2
    return torch.exp(-gamma * (d.unsqueeze(-1) - centres) ** 2)


def distances(positions: torch.Tensor) -> torch.Tensor:
    """D_i: d_uv = sqrt(|R_u - R_v|^2 + 1e-12). positions [r, N, 3] -> [r, N, N]"""
    difference = positions.unsqueeze(2) - positions.unsqueeze(1)
    return torch.sqrt((difference ** 2).sum(-1) + 1e-12)


class MessagePassing(nn.Module):
    """One layer MP^(l).

        xi_uv     = W_t t_uv + MLP_e(phi(d_uv))                                   bond vector
        m_u       = sum over bonded v of  W_o Dropout(SiLU(W_h h_v + c_h + W_e xi_uv)) + c_o
        h_u^(l+1) = LN(h_u + MLP_u([h_u || m_u]))
    """

    def __init__(self, width: int, dropout: float = K.DROPOUT):
        super().__init__()
        self.bond_type = nn.Embedding(K.N_EDGE_TYPES, width)                                   # W_t t_uv
        self.bond_distance = nn.Sequential(nn.Linear(K.N_RBF, width), nn.SiLU(), nn.Linear(width, width))   # MLP_e
        self.w_h = nn.Linear(width, width)                                                      # W_h, c_h
        self.w_e = nn.Linear(width, width, bias=False)                                          # W_e
        self.w_o = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, width))        # W_o, c_o
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Dropout(dropout),
                                    nn.Linear(width, width))                                    # MLP_u
        self.norm = nn.LayerNorm(width)                                                         # LN

    def forward(self, h: torch.Tensor, d: torch.Tensor, t: torch.Tensor, bonded: torch.Tensor) -> torch.Tensor:
        """h [r, N, W], d [r, N, N], t [r, N, N] long, bonded [r, N, N] bool -> [r, N, W]"""
        xi = self.bond_type(t) + self.bond_distance(radial_basis(d))                 # [r, N(u), N(v), W]
        pre = self.w_h(h).unsqueeze(1) + self.w_e(xi)                                 # W_h h_v + c_h + W_e xi_uv
        m = (self.w_o(pre) * bonded.unsqueeze(-1).to(h.dtype)).sum(2)                 # sum over the bonded v
        return self.norm(h + self.update(torch.cat([h, m], -1)))


class PairGNN(nn.Module):
    """Enc_theta (shared by both reactions of a pair) and the antisymmetric head Pi_theta.

    z_ji = -z_ij and z_ii = 0 hold exactly in eval mode. In training mode the two Psi evaluations of ``pair`` draw
    independent dropout masks, so the antisymmetry holds in expectation only.
    """

    def __init__(self, n_layers: int, width: int, token_width: int = K.TOKEN_WIDTH, n_global: int = K.N_GLOBAL,
                 dropout: float = K.DROPOUT):
        super().__init__()
        self.width = width
        self.init = nn.Sequential(nn.Linear(token_width, width), nn.SiLU())            # Init: h^(0) = SiLU(W_0 x + c_0)
        self.layers = nn.ModuleList([MessagePassing(width, dropout) for _ in range(n_layers)])   # MP^(0) .. MP^(L-1)
        self.attention = nn.Linear(width, 1)                                           # w_att, c_att
        self.global_linear = nn.Linear(n_global, width)                                # W_g, c_g
        self.head = nn.Sequential(nn.Linear(6 * width, 2 * width), nn.SiLU(), nn.Dropout(dropout),
                                  nn.Linear(2 * width, 2 * width), nn.SiLU(), nn.Dropout(dropout),
                                  nn.Linear(2 * width, len(K.CHANNELS)))                # Psi: 6W -> 2W -> 2W -> 3

    def encode(self, batch: dict) -> torch.Tensor:
        """Read: r_i = [sum_u h_u || sum_u alpha_u h_u || W_g x^g_i + c_g]. -> [r, 3W]"""
        mask = batch["mask"]
        t = batch["edge_types"].long()
        bonded = (t != K.EDGE_NONE) & mask.unsqueeze(2) & mask.unsqueeze(1)
        d = distances(batch["positions"])
        h = self.init(batch["atom_features"])
        for layer in self.layers:
            h = layer(h, d, t, bonded)
        real = mask.unsqueeze(-1).to(h.dtype)
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, K.ATTENTION_MASK)
        alpha = torch.softmax(scores, dim=1) * mask.to(h.dtype)                        # AttentionPool weights
        return torch.cat([(h * real).sum(1), (alpha.unsqueeze(-1) * h).sum(1),
                          self.global_linear(batch["global_features"])], -1)

    def pair(self, r_i: torch.Tensor, r_j: torch.Tensor) -> torch.Tensor:
        """Pi: z_ij = 1/2 [Psi(r_i || r_j) - Psi(r_j || r_i)], standardised units. [n, 3W] x 2 -> [n, 3]"""
        return 0.5 * (self.head(torch.cat([r_i, r_j], -1)) - self.head(torch.cat([r_j, r_i], -1)))

    def forward(self, batch: dict, index_i: torch.Tensor, index_j: torch.Tensor) -> torch.Tensor:
        """z_ij of the pairs (index_i[p], index_j[p]) into the reactions of ``batch``."""
        r = self.encode(batch)
        return self.pair(r[index_i], r[index_j])


# ================================================================== batches and prediction
def reaction_batch(tensors: dict, rows: torch.Tensor) -> dict:
    """The input tensors of the given reaction rows, trimmed to their largest atom count."""
    n = int(tensors["n_atoms"][rows].max())
    return dict(atom_features=tensors["atom_features"][rows, :n], positions=tensors["positions"][rows, :n],
                mask=tensors["mask"][rows, :n], edge_types=tensors["edge_types"][rows, :n, :n],
                global_features=tensors["global_features"][rows])


def pair_batch(tensors: dict, rows_i, rows_j):
    """The unique reactions of a batch of pairs and the position of each pair's i and j among them."""
    device = tensors["mask"].device
    rows_i, rows_j = torch.as_tensor(rows_i, device=device), torch.as_tensor(rows_j, device=device)
    unique, inverse = torch.unique(torch.cat([rows_i, rows_j]), return_inverse=True)
    return reaction_batch(tensors, unique), inverse[:len(rows_i)], inverse[len(rows_i):]


def scale_to_kcal(z: torch.Tensor, target_scale) -> np.ndarray:
    """R: y^_ij = s * z_ij for the three channels and y^bar_ij = sum_c y^_ij,c. z [n, 3] -> numpy [n, 4] kcal/mol"""
    yhat = z.detach().double().cpu().numpy() * np.asarray(target_scale, dtype=float)[:len(K.CHANNELS)]
    return np.concatenate([yhat, yhat.sum(1, keepdims=True)], 1)


@torch.no_grad()
def predict(model: PairGNN, target_scale, tensors: dict, rows_i, rows_j, reaction_chunk: int = 256,
            pair_chunk: int = 8192) -> np.ndarray:
    """y^_ij (kcal/mol, [n, 4]) of many pairs in eval mode: every reaction is encoded once, the head runs per pair."""
    model.eval()
    rows_i, rows_j = np.asarray(rows_i, dtype=int), np.asarray(rows_j, dtype=int)
    if len(rows_i) == 0:
        return np.zeros((0, len(K.TARGETS)))
    device = tensors["mask"].device
    unique = np.unique(np.concatenate([rows_i, rows_j]))
    r = torch.cat([model.encode(reaction_batch(tensors, torch.as_tensor(unique[k:k + reaction_chunk], device=device)))
                   for k in range(0, len(unique), reaction_chunk)])
    index_i = torch.as_tensor(np.searchsorted(unique, rows_i), device=device)
    index_j = torch.as_tensor(np.searchsorted(unique, rows_j), device=device)
    z = torch.cat([model.pair(r[index_i[k:k + pair_chunk]], r[index_j[k:k + pair_chunk]])
                   for k in range(0, len(rows_i), pair_chunk)])
    return scale_to_kcal(z, target_scale)
