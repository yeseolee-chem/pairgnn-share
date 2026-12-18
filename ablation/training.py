"""Training (the procedure of pipeline/model): loss, epochs, one fit with early stopping, and one unit (variant x fold)."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import variants as A
from data import Dataset
from model import PairModel, pair_batch, predict

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Diverged(RuntimeError):
    pass


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loss_fn(z: torch.Tensor, y: torch.Tensor, s: torch.Tensor, barrier: bool = True) -> torch.Tensor:
    """mean of sum_c |y^_c - y_c| / s_c (+ |y^bar - y^bar| / s_bar) with y^ = s z, y^bar = sum_c y^_c; y in kcal/mol."""
    n = len(A.CHANNELS)
    yhat = z * s[:n]
    terms = (yhat - y[:, :n]).abs() / s[:n]
    if barrier:
        terms = torch.cat([terms, ((yhat.sum(-1) - y[:, -1]).abs() / s[-1]).unsqueeze(-1)], -1)
    return terms.mean()


def epoch_batches(rng, n_pairs: int, n_pick: int):
    """One epoch: n_pick of the n_pairs training pairs drawn without replacement, in batches of 64."""
    order = rng.choice(n_pairs, size=min(n_pick, n_pairs), replace=False)
    for start in range(0, len(order), A.BATCH_SIZE):
        yield order[start:start + A.BATCH_SIZE]


def fit(data: Dataset, variant: A.Variant, cell: dict, train_ids, val_ids=None, seed: int = A.SEED,
        n_epochs: int = A.MAX_EPOCHS, log_every: int | None = None) -> dict:
    """One network on the within-family pairs of train_ids. With val_ids: early stopping on the mean standardised MAE of
    the four targets over their within-family pairs, best weights returned."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    train = data.pairs(train_ids)
    scaler = data.scaler(train_ids, train.y, variant.global_keep)
    tensors = scaler.tensors(data.tokens, DEVICE)
    s = torch.tensor(scaler.target_scale, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(train.y, dtype=torch.float32, device=DEVICE)
    val = data.pairs(val_ids) if val_ids is not None else None
    model = PairModel(variant, int(cell["n_layers"]), int(cell["width"])).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=A.LEARNING_RATE, weight_decay=A.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=A.MAX_EPOCHS)
    history, best = [], dict(val=np.inf, epoch=0, state=None)
    start = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        losses = []
        for chosen in epoch_batches(rng, len(train), len(train_ids)):
            batch, index_i, index_j = pair_batch(tensors, train.rows_i[chosen], train.rows_j[chosen])
            loss = loss_fn(model(batch, index_i, index_j), y[torch.as_tensor(chosen, device=DEVICE)], s, variant.barrier_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        schedule.step()
        record = dict(epoch=epoch, loss=float(np.mean(losses)))
        if not np.isfinite(record["loss"]):
            raise Diverged(f"loss not finite at epoch {epoch}")
        if val is not None:
            yhat = predict(model, scaler.target_scale, tensors, val.rows_i, val.rows_j)
            record["val"] = float((np.abs(yhat - val.y) / scaler.target_scale).mean())
            if not np.isfinite(record["val"]):
                raise Diverged(f"validation error not finite at epoch {epoch}")
            if record["val"] < best["val"]:
                best = dict(val=record["val"], epoch=epoch, state=copy.deepcopy(model.state_dict()))
        history.append(record)
        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"    epoch {epoch} {record}", flush=True)
        if val is not None and epoch - best["epoch"] >= A.PATIENCE:
            break
    if val is not None:
        model.load_state_dict(best["state"])
    return dict(model=model, scaler=scaler, tensors=tensors, history=history, seconds=time.time() - start,
                best_epoch=best["epoch"] if val is not None else n_epochs, best_val=best["val"])


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    os.replace(tmp, path)


def run_unit(data: Dataset, variant_name: str, k: int, out: Path, log_every: int | None = 50) -> dict:
    """Grid search on the inner split, five final networks on all training reactions, predictions f(i, j), f(j, i) of
    the test pairs and f(i, i) of the test reactions. Finished fits are cached in out/<unit>/ so that a rerun resumes."""
    variant = A.VARIANTS[variant_name]
    name = f"{variant_name}__f{k}"
    out = Path(out)
    record_path = out / f"{name}.json"
    if record_path.is_file():
        return json.loads(record_path.read_text())
    cache = out / name
    cache.mkdir(parents=True, exist_ok=True)
    fold = data.fold(k)
    started = time.time()

    tuning = []
    for c, cell in enumerate(variant.grid):
        path = cache / f"tune_{c}.json"
        if path.is_file():
            tuning.append(json.loads(path.read_text()))
            continue
        try:
            f = fit(data, variant, cell, fold.inner_train, fold.inner_val, seed=A.SEED, log_every=log_every)
            result = dict(cell=cell, best_epoch=f["best_epoch"], val=f["best_val"], epochs=len(f["history"]),
                          seconds=f["seconds"], history=f["history"])
        except Diverged as error:
            result = dict(cell=cell, best_epoch=None, val=float("inf"), diverged=str(error))
        write_json(path, result)
        tuning.append(result)
        print(f"{name} cell {cell}: val {result['val']:.4f} at epoch {result['best_epoch']}", flush=True)
    best = min(range(len(tuning)), key=lambda c: (tuning[c]["val"], c))
    if not np.isfinite(tuning[best]["val"]):
        raise RuntimeError(f"{name}: every grid cell diverged")
    cell, epochs = tuning[best]["cell"], int(tuning[best]["best_epoch"])

    test = data.pairs(fold.test)
    test_rows = data.rows(fold.test)
    runs = []
    for m in range(A.N_SEEDS):
        path = cache / f"final_{m}.npz"
        if not path.is_file():
            f = fit(data, variant, cell, fold.train, seed=A.SEED + m, n_epochs=epochs, log_every=log_every)
            kcal = lambda i, j: predict(f["model"], f["scaler"].target_scale, f["tensors"], i, j)  # noqa: E731
            tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
            np.savez(tmp, ij=kcal(test.rows_i, test.rows_j), ji=kcal(test.rows_j, test.rows_i),
                     ii=kcal(test_rows, test_rows), seconds=f["seconds"])
            os.replace(tmp, path)
            del f
        with np.load(path) as z:
            runs.append({key: z[key] for key in ("ij", "ji", "ii", "seconds")})
        print(f"{name} seed {A.SEED + m}: done", flush=True)

    ij, ji, ii = (np.stack([r[key] for r in runs]) for key in ("ij", "ji", "ii"))
    if not all(np.isfinite(x).all() for x in (ij, ji, ii)):
        raise Diverged(f"{name}: test predictions not finite")
    pairs = pd.DataFrame(dict(i_rxn=test.ids[:, 0], j_rxn=test.ids[:, 1], core=test.core, fold=k))
    for c, t in enumerate(A.TARGETS):
        pairs[f"y_{t}"] = test.y[:, c]
        pairs[f"yhat_{t}"] = ij[:, :, c].mean(0)
        pairs[f"sd_{t}"] = ij[:, :, c].std(0)
        pairs[f"rev_{t}"] = ji[:, :, c].mean(0)
    self_pairs = pd.DataFrame(dict(rxn_id=fold.test))
    for c, t in enumerate(A.TARGETS):
        self_pairs[f"self_{t}"] = ii[:, :, c].mean(0)
    for frame, suffix in ((pairs, ""), (self_pairs, "_self")):
        path = out / f"{name}{suffix}.parquet"
        tmp = path.with_name(f".{path.name}.{os.getpid()}")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    record = dict(unit=name, variant=variant_name, fold=k, cell=cell, best_epoch=epochs,
                  tuning=[{key: v for key, v in t.items() if key != "history"} for t in tuning],
                  seconds_final=[float(r["seconds"]) for r in runs], wall_seconds=time.time() - started,
                  n_pairs=dict(train=len(data.pairs(fold.train)), test=len(test)),
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", torch=torch.__version__)
    write_json(record_path, record)
    return record
