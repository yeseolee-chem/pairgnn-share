"""The pair model r_i = Enc(x_i), z_ij = Pi(r_i, r_j) of pipeline/model, with the parts the variants remove."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

import variants as A


def radial_basis(d: torch.Tensor) -> torch.Tensor:
    centres = torch.linspace(0.0, A.RBF_MAX, A.N_RBF, device=d.device, dtype=d.dtype)
    gamma = 1.0 / (centres[1] - centres[0]) ** 2
    return torch.exp(-gamma * (d.unsqueeze(-1) - centres) ** 2)


def distances(positions: torch.Tensor) -> torch.Tensor:
    difference = positions.unsqueeze(2) - positions.unsqueeze(1)
    return torch.sqrt((difference ** 2).sum(-1) + 1e-12)


def mlp(n_in: int, hidden: int, n_out: int, n_hidden: int = 1) -> nn.Sequential:
    layers, width = [], n_in
    for _ in range(n_hidden):
        layers += [nn.Linear(width, hidden), nn.SiLU(), nn.Dropout(A.DROPOUT)]
        width = hidden
    return nn.Sequential(*layers, nn.Linear(width, n_out))


class MessagePassing(nn.Module):
    """xi_uv = MLP_e(phi(d_uv)); m_u sums over the v with t_uv = 1 (bonded, covalent or forming)."""

    def __init__(self, width: int):
        super().__init__()
        self.bond_distance = nn.Sequential(nn.Linear(A.N_RBF, width), nn.SiLU(), nn.Linear(width, width))
        self.w_h = nn.Linear(width, width)
        self.w_e = nn.Linear(width, width, bias=False)
        self.w_o = nn.Sequential(nn.SiLU(), nn.Dropout(A.DROPOUT), nn.Linear(width, width))
        self.update = mlp(2 * width, width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, h, d, bonded):
        xi = self.bond_distance(radial_basis(d))
        pre = self.w_h(h).unsqueeze(1) + self.w_e(xi)
        m = (self.w_o(pre) * bonded.unsqueeze(-1).to(h.dtype)).sum(2)
        return self.norm(h + self.update(torch.cat([h, m], -1)))


class PairModel(nn.Module):
    """r_i = [sum_u h_u || sum_u alpha_u h_u || W_g x^g_i] after L message-passing layers (full model); z_ij has three
    channels. W_g reads the global features of variant.global_keep (138 with the atom graph, 173 without)."""

    def __init__(self, variant: A.Variant, n_layers: int, width: int):
        super().__init__()
        self.variant = variant
        self.init = nn.Sequential(nn.Linear(A.TOKEN_WIDTH, width), nn.SiLU()) if variant.atoms else None
        n_layers = n_layers if variant.atoms and variant.message_passing else 0
        self.layers = nn.ModuleList([MessagePassing(width) for _ in range(n_layers)])
        self.attention = nn.Linear(width, 1) if variant.atoms else None
        self.global_linear = nn.Linear(len(variant.global_keep), width) if variant.global_features else None
        rw = (2 * width if variant.atoms else 0) + (width if variant.global_features else 0)
        self.head = mlp(rw if variant.head == "diff" else 2 * rw, 2 * width, len(A.CHANNELS), n_hidden=2)

    def encode(self, batch: dict) -> torch.Tensor:
        parts = []
        if self.init is not None:
            mask = batch["mask"]
            bonded = batch["bonds"] & mask.unsqueeze(2) & mask.unsqueeze(1)
            d = distances(batch["positions"])
            h = self.init(batch["atom_features"])
            for layer in self.layers:
                h = layer(h, d, bonded)
            scores = self.attention(h).squeeze(-1).masked_fill(~mask, A.ATTENTION_MASK)
            alpha = torch.softmax(scores, dim=1) * mask.to(h.dtype)
            parts += [(h * mask.unsqueeze(-1).to(h.dtype)).sum(1), (alpha.unsqueeze(-1) * h).sum(1)]
        if self.global_linear is not None:
            parts.append(self.global_linear(batch["global_features"]))
        return torch.cat(parts, -1)

    def pair(self, r_i: torch.Tensor, r_j: torch.Tensor) -> torch.Tensor:
        if self.variant.head == "plain":
            return self.head(torch.cat([r_i, r_j], -1))
        if self.variant.head == "diff":
            return self.head(r_i) - self.head(r_j)
        return 0.5 * (self.head(torch.cat([r_i, r_j], -1)) - self.head(torch.cat([r_j, r_i], -1)))

    def forward(self, batch: dict, index_i: torch.Tensor, index_j: torch.Tensor) -> torch.Tensor:
        r = self.encode(batch)
        return self.pair(r[index_i], r[index_j])


def reaction_batch(tensors: dict, rows: torch.Tensor) -> dict:
    n = int(tensors["n_atoms"][rows].max())
    return dict(atom_features=tensors["atom_features"][rows, :n], positions=tensors["positions"][rows, :n],
                mask=tensors["mask"][rows, :n], bonds=tensors["bonds"][rows, :n, :n],
                global_features=tensors["global_features"][rows])


def pair_batch(tensors: dict, rows_i, rows_j):
    device = tensors["mask"].device
    rows_i, rows_j = torch.as_tensor(rows_i, device=device), torch.as_tensor(rows_j, device=device)
    unique, inverse = torch.unique(torch.cat([rows_i, rows_j]), return_inverse=True)
    return reaction_batch(tensors, unique), inverse[:len(rows_i)], inverse[len(rows_i):]


def scale_to_kcal(z: torch.Tensor, target_scale) -> np.ndarray:
    """y^_ij = s * z_ij for the three channels and y^bar_ij = sum_c y^_ij,c. -> [n, 4] kcal/mol"""
    yhat = z.detach().double().cpu().numpy() * np.asarray(target_scale, dtype=float)[:len(A.CHANNELS)]
    return np.concatenate([yhat, yhat.sum(1, keepdims=True)], 1)


@torch.no_grad()
def predict(model: PairModel, target_scale, tensors: dict, rows_i, rows_j) -> np.ndarray:
    """y^_ij (kcal/mol, [n, 4]) in eval mode; every reaction is encoded once."""
    model.eval()
    rows_i, rows_j = np.asarray(rows_i, dtype=int), np.asarray(rows_j, dtype=int)
    if len(rows_i) == 0:
        return np.zeros((0, len(A.TARGETS)))
    device = tensors["mask"].device
    unique = np.unique(np.concatenate([rows_i, rows_j]))
    r = torch.cat([model.encode(reaction_batch(tensors, torch.as_tensor(unique[k:k + A.ENCODE_CHUNK], device=device)))
                   for k in range(0, len(unique), A.ENCODE_CHUNK)])
    index_i = torch.as_tensor(np.searchsorted(unique, rows_i), device=device)
    index_j = torch.as_tensor(np.searchsorted(unique, rows_j), device=device)
    z = torch.cat([model.pair(r[index_i[k:k + A.PAIR_CHUNK]], r[index_j[k:k + A.PAIR_CHUNK]])
                   for k in range(0, len(rows_i), A.PAIR_CHUNK)])
    return scale_to_kcal(z, target_scale)
