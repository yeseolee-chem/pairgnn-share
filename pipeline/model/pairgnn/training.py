"""Training: the loss L, one fit, the cross-validation of one fold and the final networks.

Rules: AdamW (lr 1e-3, weight decay 1e-4), 64 pairs per step, dropout 0.1; the grid L x W is tuned on the inner split
of each fold with early stopping (patience 30), the winning cell is then trained with five seeds on all training
reactions of the fold and the test prediction is the mean of the five networks. One epoch draws as many pairs from
P_tr as there are training reactions (a new random draw every epoch), and the learning rate follows a cosine schedule
of length 300 epochs.
"""
from __future__ import annotations

import copy
import json
import os
import socket
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import constants as K
from .data import Dataset, Fold, PairSet, Scaler
from .model import PairGNN, pair_batch, predict

torch.backends.cudnn.deterministic = True          # the same seed gives the same numbers on the same GPU
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Diverged(RuntimeError):
    """The training loss or the validation error became non-finite."""

    def __init__(self, message: str, epoch: int, history: list):
        super().__init__(message)
        self.epoch, self.history = epoch, history


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ================================================================== loss and batches
def loss_fn(z: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """L = 1/(4|B|) sum_(i,j) [ sum_c |y^_c - y_c| / s_c  +  |y^bar - y^bar| / s_bar ],  y^ = s * z, y^bar = sum_c y^_c.

    z [B, 3] standardised model output, y [B, 4] targets in kcal/mol (three channels, barrier), s [4] target scale.
    """
    yhat = z * s[:len(K.CHANNELS)]
    channel_terms = (yhat - y[:, :len(K.CHANNELS)]).abs() / s[:len(K.CHANNELS)]
    barrier_term = (yhat.sum(-1) - y[:, -1]).abs() / s[-1]
    return torch.cat([channel_terms, barrier_term.unsqueeze(-1)], -1).mean()


def epoch_batches(rng: np.random.Generator, n_pairs: int, n_pick: int, batch_size: int = K.BATCH_SIZE):
    """One epoch: ``n_pick`` pairs drawn at random (without replacement) from the ``n_pairs`` training pairs, in
    mini-batches of ``batch_size``. Yields index arrays into the training pairs."""
    order = rng.choice(n_pairs, size=min(n_pick, n_pairs), replace=False)
    for start in range(0, len(order), batch_size):
        yield order[start:start + batch_size]


# ================================================================== one fit
@dataclass
class Fit:
    """One trained network with the standardisation it was trained with."""

    model: PairGNN
    scaler: Scaler
    tensors: dict
    cell: dict
    best_epoch: int
    best_val: float
    history: list
    seconds: float


def fit(dataset: Dataset, cell: dict, train_ids, val_ids=None, seed: int = K.SEED, n_epochs: int = K.MAX_EPOCHS,
        patience: int = K.PATIENCE, batch_size: int = K.BATCH_SIZE, log_every: int | None = None,
        device=DEVICE) -> Fit:
    """Train one network on P_tr = the within-family pairs of ``train_ids`` (rxn_ids).

    With ``val_ids`` the error on their within-family pairs (mean standardised MAE of the four targets) is evaluated
    after every epoch; training stops once it has not improved for ``patience`` epochs and the best weights are kept.
    Without ``val_ids`` the network trains for exactly ``n_epochs`` epochs (the final fits).
    """
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    train = dataset.pairs(train_ids)
    if len(train) == 0:
        raise ValueError("no training pairs among the given reactions")
    scaler = Scaler.fit(dataset.reactions, dataset.rows(train_ids), train.y)
    tensors = scaler.tensors(dataset.reactions, device)
    s = torch.tensor(scaler.target_scale, dtype=torch.float32, device=device)
    y = torch.tensor(train.y, dtype=torch.float32, device=device)
    val = dataset.pairs(val_ids) if val_ids is not None else None
    if val is not None and len(val) == 0:
        raise ValueError("no validation pairs among the given reactions")
    model = PairGNN(int(cell["n_layers"]), int(cell["width"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=K.LEARNING_RATE, weight_decay=K.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=K.MAX_EPOCHS)
    history, best = [], dict(val=np.inf, epoch=0, state=None)
    start = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        losses = []
        for chosen in epoch_batches(rng, len(train), len(train_ids), batch_size):
            batch, index_i, index_j = pair_batch(tensors, train.rows_i[chosen], train.rows_j[chosen])
            loss = loss_fn(model(batch, index_i, index_j), y[torch.as_tensor(chosen, device=device)], s)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        schedule.step()
        record = dict(epoch=epoch, loss=float(np.mean(losses)), seconds=time.time() - start)
        if not np.isfinite(record["loss"]):
            raise Diverged(f"loss not finite at epoch {epoch} (cell {cell})", epoch, history)
        if val is not None:
            yhat = predict(model, scaler.target_scale, tensors, val.rows_i, val.rows_j)
            record["val"] = float((np.abs(yhat - val.y) / scaler.target_scale).mean())
            if not np.isfinite(record["val"]):
                raise Diverged(f"validation error not finite at epoch {epoch} (cell {cell})", epoch, history)
            if record["val"] < best["val"]:
                best = dict(val=record["val"], epoch=epoch, state=copy.deepcopy(model.state_dict()))
        history.append(record)
        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"    epoch {epoch}: loss {record['loss']:.4f}"
                  + (f"  val {record['val']:.4f}" if val is not None else ""), flush=True)
        if val is not None and epoch - best["epoch"] >= patience:
            break
    if val is not None:
        model.load_state_dict(best["state"])
    return Fit(model, scaler, tensors, dict(cell), best["epoch"] if val is not None else n_epochs, best["val"],
               history, time.time() - start)


def antisymmetry(fitted: Fit, pairs: PairSet, n: int = 200, seed: int = K.SEED) -> dict:
    """Re-check z_ji = -z_ij and z_ii = 0 in eval mode on ``n`` random pairs: max |y^_ij + y^_ji| and
    max |y^_ii| in kcal/mol."""
    if len(pairs) == 0:
        raise ValueError("no pairs to check")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(pairs), size=min(n, len(pairs)), replace=False)
    i, j = pairs.rows_i[chosen], pairs.rows_j[chosen]

    def f(a, b):
        return predict(fitted.model, fitted.scaler.target_scale, fitted.tensors, a, b)
    anti, self_ = float(np.abs(f(i, j) + f(j, i)).max()), float(np.abs(f(i, i)).max())
    return dict(n=int(len(chosen)), max_anti=anti, max_self=self_,
                ok=bool(anti <= K.ANTISYMMETRY_TOL and self_ <= K.ANTISYMMETRY_TOL))


# ================================================================== files
def save_model(path: Path, fitted: Fit, extra: dict) -> None:
    """One network with its standardisation and the token layout, written atomically."""
    payload = dict(state=fitted.model.state_dict(), cell=fitted.cell, scaler=fitted.scaler.as_dict(),
                   layout=dict(elements=list(K.ELEMENTS), flags=list(K.FLAG_COLUMNS), numeric=list(K.NUMERIC_COLUMNS),
                               n_global=K.N_GLOBAL, global_keep_k=[k + 1 for k in K.GLOBAL_KEEP]),
                   targets=list(K.TARGETS), **extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(handle)
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_model(path: Path, device=DEVICE):
    """-> (model in eval mode, Scaler, the saved payload)"""
    payload = torch.load(path, map_location=device)
    model = PairGNN(int(payload["cell"]["n_layers"]), int(payload["cell"]["width"])).to(device)
    model.load_state_dict(payload["state"])
    model.eval()
    return model, Scaler.from_dict(payload["scaler"]), payload


def write_json(path: Path, record) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, indent=1, default=_json_default) + "\n")
    os.replace(temporary, path)


def write_npy(path: Path, values: np.ndarray) -> None:
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    np.save(temporary, np.ascontiguousarray(values))
    os.replace(temporary, path)


def _json_default(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def environment() -> dict:
    return dict(torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"))


def prediction_frame(pairs: PairSet, fold: int, mean: np.ndarray, sd: np.ndarray) -> pd.DataFrame:
    """One row per test pair: i_rxn, j_rxn, core, fold, then y_<t>, yhat_<t> (mean of the seeds), sd_<t> per target."""
    frame = pd.DataFrame(dict(i_rxn=pairs.ids[:, 0], j_rxn=pairs.ids[:, 1], core=pairs.core, fold=int(fold)))
    for t, target in enumerate(K.TARGETS):
        frame[f"y_{target}"] = pairs.y[:, t]
        frame[f"yhat_{target}"] = mean[:, t]
        frame[f"sd_{target}"] = sd[:, t]
    return frame


# ================================================================== cross-validation of one fold
def run_fold(dataset: Dataset, split: Fold, out_dir: Path, grid=K.GRID, seeds=K.FINAL_SEEDS, tune_seed: int = K.SEED,
             n_epochs: int = K.MAX_EPOCHS, log_every: int | None = 50) -> dict:
    """Grid search on the inner split, five seeds on all training reactions, predictions of every test pair.

    Writes into ``out_dir``: fold<k>_tune<c>.json per grid cell, fold<k>_seed<m>.pt / .npy / .json per seed,
    fold<k>.parquet (test predictions) and fold<k>.json (the record). Parts that exist are not recomputed, so the
    same command can be resubmitted after a time limit.
    """
    out_dir, k = Path(out_dir), split.k
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / f"fold{k}.json"
    if record_path.is_file():
        print(f"fold {k}: already done ({record_path})", flush=True)
        return json.loads(record_path.read_text())
    started = time.time()
    # 1. grid search: inner-training reactions -> inner-validation reactions
    tuning = []
    for c, cell in enumerate(grid):
        path = out_dir / f"fold{k}_tune{c}.json"
        if path.is_file():
            tuning.append(json.loads(path.read_text()))
            continue
        print(f"fold {k}: tuning cell {cell}", flush=True)
        try:
            fitted = fit(dataset, cell, split.inner_train, split.inner_val, seed=tune_seed, n_epochs=n_epochs,
                         log_every=log_every)
            result = dict(cell=cell, best_epoch=fitted.best_epoch, val=fitted.best_val, epochs_run=len(fitted.history),
                          seconds=fitted.seconds, target_scale=fitted.scaler.target_scale.tolist(), diverged=False,
                          history=fitted.history)
            del fitted
        except Diverged as error:
            result = dict(cell=cell, best_epoch=None, val=float("inf"), epochs_run=error.epoch, seconds=None,
                          diverged=True, error=str(error), history=error.history)
            print(f"fold {k}: cell {cell} diverged at epoch {error.epoch}; excluded from the choice", flush=True)
        write_json(path, result)
        tuning.append(result)
    best = min(range(len(tuning)), key=lambda c: (tuning[c]["val"], c))          # ties: earlier grid cell
    if not np.isfinite(tuning[best]["val"]):
        raise RuntimeError(f"fold {k}: every grid cell diverged")
    cell, best_epoch = tuning[best]["cell"], int(tuning[best]["best_epoch"])
    # 2. five seeds on all training reactions, predictions of the test pairs
    test = dataset.pairs(split.test)
    predictions, finals = [], []
    for m, seed in enumerate(seeds):
        files = [out_dir / f"fold{k}_seed{m}{suffix}" for suffix in (".pt", ".npy", ".json")]
        if all(f.is_file() for f in files):
            predictions.append(np.load(files[1]))
            finals.append(json.loads(files[2].read_text()))
            continue
        print(f"fold {k}: seed {seed}, cell {cell}, {best_epoch} epochs", flush=True)
        fitted = fit(dataset, cell, split.train, None, seed=seed, n_epochs=best_epoch, log_every=log_every)
        check = antisymmetry(fitted, test, seed=seed)
        if not check["ok"]:
            raise RuntimeError(f"fold {k} seed {seed}: antisymmetry check failed: {check}")
        yhat = predict(fitted.model, fitted.scaler.target_scale, fitted.tensors, test.rows_i, test.rows_j)
        info = dict(seed=seed, cell=cell, epochs=best_epoch, seconds=fitted.seconds,
                    target_scale=fitted.scaler.target_scale.tolist(), antisymmetry=check,
                    loss_tail=[h["loss"] for h in fitted.history[-3:]])
        save_model(files[0], fitted, dict(fold=k, seed=seed, epochs=best_epoch))
        write_npy(files[1], yhat)
        write_json(files[2], info)
        predictions.append(yhat)
        finals.append(info)
        del fitted
    stacked = np.stack(predictions)                                                # [seeds, n_test, 4] kcal/mol
    frame = prediction_frame(test, k, stacked.mean(0), stacked.std(0))
    parquet = out_dir / f"fold{k}.parquet"
    temporary = parquet.with_name(f".{parquet.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, parquet)
    record = dict(fold=k, chosen=dict(cell=cell, best_epoch=best_epoch),
                  tuning=[{key: value for key, value in t.items() if key != "history"} for t in tuning],
                  final=finals,
                  n_reactions=dict(train=int(len(split.train)), test=int(len(split.test)),
                                   inner_train=int(len(split.inner_train)), inner_val=int(len(split.inner_val))),
                  n_pairs=dict(train=int(len(dataset.pairs(split.train))), test=int(len(test))),
                  seconds=time.time() - started, environment=environment())
    write_json(record_path, record)
    return record


# ================================================================== the final networks (all reactions)
def choose_final_setting(records: list[dict]) -> dict:
    """The cell chosen by most folds (ties: lower mean tuning error, then grid order) and the median best epoch."""
    def key(cell):
        return int(cell["n_layers"]), int(cell["width"])
    counts = Counter(key(r["chosen"]["cell"]) for r in records)
    order = {key(c): i for i, c in enumerate(K.GRID)}

    def mean_val(c):
        return float(np.mean([t["val"] for r in records for t in r["tuning"] if key(t["cell"]) == c]))
    best = max(counts, key=lambda c: (counts[c], -mean_val(c), -order.get(c, len(order))))
    epochs = sorted(int(r["chosen"]["best_epoch"]) for r in records)
    return dict(cell=dict(n_layers=best[0], width=best[1]), epochs=int(np.median(epochs)),
                cell_counts={f"{c[0]}x{c[1]}": n for c, n in counts.items()}, best_epochs=epochs)


def train_final(dataset: Dataset, setting: dict, out_dir: Path, seeds=K.FINAL_SEEDS, log_every: int | None = 10) -> dict:
    """Five networks of ``setting`` (cell, epochs) trained on every reaction; final_seed<m>.pt and final.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ids = dataset.rxn_ids
    all_pairs = dataset.pairs(all_ids)
    finals = []
    for m, seed in enumerate(seeds):
        pt, meta = out_dir / f"final_seed{m}.pt", out_dir / f"final_seed{m}.json"
        if pt.is_file() and meta.is_file():
            finals.append(json.loads(meta.read_text()))
            continue
        print(f"final: seed {seed}, cell {setting['cell']}, {setting['epochs']} epochs", flush=True)
        fitted = fit(dataset, setting["cell"], all_ids, None, seed=seed, n_epochs=int(setting["epochs"]),
                     log_every=log_every)
        check = antisymmetry(fitted, all_pairs, seed=seed)
        if not check["ok"]:
            raise RuntimeError(f"final seed {seed}: antisymmetry check failed: {check}")
        info = dict(seed=seed, cell=setting["cell"], epochs=int(setting["epochs"]), seconds=fitted.seconds,
                    target_scale=fitted.scaler.target_scale.tolist(), antisymmetry=check,
                    loss_tail=[h["loss"] for h in fitted.history[-3:]])
        save_model(pt, fitted, dict(fold="all", seed=seed, epochs=int(setting["epochs"])))
        write_json(meta, info)
        finals.append(info)
        del fitted
    report = dict(setting=setting, n_reactions=int(len(all_ids)), n_pairs=int(len(all_pairs)), seeds=finals,
                  environment=environment())
    write_json(out_dir / "final.json", report)
    return report
