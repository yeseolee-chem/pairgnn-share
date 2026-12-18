#!/usr/bin/env python3
"""ef_train.py — the Espley-type pair models (baseline `EB`: Scale, kernels, grid cells, Ridge / KRR / SVR fits, the
antisymmetric NN and its Hyperband tuning) trained on the within-family pair pool of every fit.

  python ef_train.py list                    # the units of the selected group(s) (ESPF_GROUP, ESPF_MODELS)
  python ef_train.py run <i> <n>             # slice i of n of those units (idempotent; exit 3 = STOP)
  python ef_train.py nn <stage> <json>       # internal: one NN stage in a fresh process (tune | cv | fit)

Data: pairs = the pools C.pool_path("train", k) (training) and C.pool_path("test", k) (test, every pair predicted),
targets strain / inter / solv / barrier = value(a) - value(b) in pool direction (a_rxn < b_rxn); features = `ESPLEY46`
(C.X46); inner fold of a pool row = the inner fold of its core (C.P_INNER, GroupKFold(4, core)): inner fit j trains on
the rows of the other cores, V_fam_j = the rows of inner fold j.
Scale on the WHOLE pool of the fit; pairs used for training: Ridge = the whole pool;
KRR / SVR = ef_common.kernel_sample (m = N_fit rows, rng([SAMPLE_SEED, k, j]), the same sample for every model and
target of a (k, j)); NN = a fresh sample of N_fit rows every epoch (rng([SAMPLE_SEED, k, j, seed]), 500 epochs of 1,
batch 32, shuffle off, the same model object). No order flip. NN tune: inner fold 0, fixed sample = the kernel sample of
(k, 0), validation = 10,000 random V_fam_0 pairs (rng([SAMPLE_SEED, k, 0, 99])). Scores and predictions in chunks of
20,000 pairs; the V_fam / test kernels are computed per chunk from the z arrays (same sqd / dist3 / kern arithmetic as a
full matrix), the training distance matrix is memmapped.
Sensitivity units: S1-Ridge = the main unit's alpha on the m = N sample of the final fit; S2-KRR / S2-SVR = the
main unit's cell on the m = 2 N sample rng([SAMPLE_SEED, k, 5]); final fits only. ESPF_GROUP = main | s1 | s2 (joined
by +), ESPF_MODELS = model names joined by +, ESPF_SMOKE=1 = 2 grid cells / 2 epochs into $EF/smoke (never a result).
SAMPLE_SEED is ef_common.SAMPLE_SEED.
Per-unit checks: a cached unit must carry the same input fingerprint, and the unit keys gate_A2_finite .. gate_A6_sample
record the others; outputs C.UNITS/<name>.{json,parquet}; `run` first calls the pre-registration check prereg.gate()
(prereg.py is not part of this vendored copy).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ef_common as C  # noqa: E402

C.path_setup()
CODE_VERSION = "espf-1"
SMOKE = os.environ.get("ESPF_SMOKE") == "1"
UNITS = (C.EF / "smoke" / "units") if SMOKE else C.UNITS
NN_WORK = (C.EF / "smoke" / "nn") if SMOKE else C.NN_WORK
N_JOBS = int(os.environ.get("ESPF_NJOBS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
NN_EPOCHS = 2 if SMOKE else C.NN_EPOCHS
_C = {}


# ================================================================ inputs
def data():
    """(X46 indexed by rxn_id, P_inner_folds table, sha dict of every input)."""
    if "d" in _C:
        return _C["d"]
    X = pd.read_parquet(C.X46).set_index("rxn_id")
    inner = pd.read_csv(C.P_INNER)
    sha = {"X46": C.sha256(C.X46), "P_inner_folds": C.sha256(C.P_INNER), "P_reactions": C.sha256(C.P_REACTIONS),
           **{f"fam_{kind}_f{k}": C.sha256(C.pool_path(kind, k)) for k in range(C.N_FOLDS) for kind in ("train", "test")}}
    _C["d"] = (X, inner, sha)
    return _C["d"]


def pool(k):
    """Fold k: the pool tables and their feature arrays. dict(train, test, core_inner, xa, xb, txa, txb). Leak checks
    (unit key gate_A3_leak): every pool core has an inner fold, no test reaction is a training reaction."""
    key = ("pool", k)
    if key in _C:
        return _C[key]
    X, inner, _ = data()
    T, E = pd.read_parquet(C.pool_path("train", k)), pd.read_parquet(C.pool_path("test", k))
    jmap = inner[inner.outer_fold == k].set_index("core").inner_fold
    ci = T.core.map(jmap)
    if ci.isna().any():
        raise SystemExit(f"STOP (A-3): fold {k}: {int(ci.isna().sum())} pool rows whose core has no inner fold")
    rtr = set(T.a_rxn.astype(int)) | set(T.b_rxn.astype(int))
    rte = set(E.a_rxn.astype(int)) | set(E.b_rxn.astype(int))
    if rtr & rte:
        raise SystemExit(f"STOP (A-3): fold {k}: {len(rtr & rte)} test reactions are also training reactions")
    missing = sorted((rtr | rte) - set(X.index))
    if missing:
        raise SystemExit(f"STOP: fold {k}: {len(missing)} pool reactions without ESPLEY46 features: {missing[:5]}")
    _C[key] = dict(train=T, test=E, core_inner=ci.to_numpy(int),
                   xa=X.loc[T.a_rxn].to_numpy(float), xb=X.loc[T.b_rxn].to_numpy(float),
                   txa=X.loc[E.a_rxn].to_numpy(float), txb=X.loc[E.b_rxn].to_numpy(float))
    return _C[key]


def fit_spec(k, j):
    """One fit of fold k: j = 0-3 inner fit (training pool = the other inner folds, V_fam = inner fold j), FINAL_J the final
    fit, S2_J the s2 fit. rows / val = positions into the fam_train table; sample = positions into rows (kernel sample)."""
    key = ("spec", k, j)
    if key in _C:
        return _C[key]
    P = pool(k)
    rows, val = C.fit_rows(P["core_inner"], j)
    T = P["train"]
    n_fit = C.n_reactions(T.a_rxn.to_numpy()[rows], T.b_rxn.to_numpy()[rows])
    size = 2 * n_fit if j == C.S2_J else n_fit
    sample = C.kernel_sample(k, j, len(rows), size)
    _C[key] = dict(k=k, j=j, rows=rows, val=val, n_fit=n_fit, m_pool=int(len(rows)), m_sample=int(len(sample)),
                   sample=sample, sample_sha256=C.sample_sha(sample), n_vfam=0 if val is None else int(len(val)))
    return _C[key]


def spec_info(spec):
    return {key: spec[key] for key in ("k", "j", "n_fit", "m_pool", "m_sample", "sample_sha256", "n_vfam")}


def p_fits_check(spec):
    """Sample check (unit key gate_A6_sample): the fit's N, m and sample sha256 equal C.P_FITS (written by prep from the
    same rules)."""
    if "pfits" not in _C:
        _C["pfits"] = pd.read_csv(C.P_FITS).set_index(["fold", "j"]) if C.P_FITS.is_file() else None
    table = _C["pfits"]
    if table is None:
        raise SystemExit(f"STOP (A-6): {C.P_FITS} missing (run prep first)")
    row = table.loc[(spec["k"], spec["j"])]
    ok = int(row.n_fit) == spec["n_fit"] and int(row.m_sample) == spec["m_sample"] and str(row.sample_sha256) == spec["sample_sha256"]
    if not ok:
        raise SystemExit(f"STOP (A-6): fit (k={spec['k']}, j={spec['j']}) differs from P_fits.csv: "
                         f"{spec_info(spec)} vs {row.to_dict()}")
    return True


# ================================================================ units
def group_of(u):
    return u.get("group", "main")


def unit_list():
    groups = [g for g in os.environ.get("ESPF_GROUP", "main").split("+") if g]
    only = [m for m in os.environ.get("ESPF_MODELS", "").split("+") if m]
    out = []
    if "main" in groups:
        out += [dict(arm="EB", group="main", model=m, target=t, fold=k) for m in C.MODELS for t in C.CHANNELS for k in range(C.N_FOLDS)]
    if "s1" in groups:
        out += [dict(arm="EB", group="s1", model="Ridge", target=t, fold=k) for t in C.CHANNELS for k in range(C.N_FOLDS)]
    if "s2" in groups:
        out += [dict(arm="EB", group="s2", model=m, target=t, fold=k) for m in C.S2_MODELS for t in C.CHANNELS for k in range(C.N_FOLDS)]
    if only:
        out = [u for u in out if u["model"] in only]
    if SMOKE:
        out = [u for u in out if u["target"] == "barrier" and u["fold"] == 0]
    rank = {m: i for i, m in enumerate(["NN4", "NN2", "SVR", "KRR", "Ridge"])}       # long ones first
    grank = {"main": 0, "s1": 1, "s2": 2}
    return sorted(out, key=lambda u: (grank[group_of(u)], rank[u["model"]], C.CHANNELS.index(u["target"]), u["fold"]))


def uname(u):
    prefix = {"main": "EB", "s1": C.S1_PREFIX, "s2": C.S2_PREFIX}[group_of(u)]
    return f"{prefix}-{u['model']}__{u['target']}__f{u['fold']}"


def main_unit_record(u):
    """The main unit whose chosen cell an S1 / S2 unit reuses (must be finished first)."""
    f = UNITS / f"EB-{u['model']}__{u['target']}__f{u['fold']}.json"
    if not f.is_file():
        raise SystemExit(f"STOP: {uname(u)} needs the main unit {f.name} first")
    return json.loads(f.read_text())


# ================================================================ scaling on the pool
class Scale:
    def __init__(self, xa, xb, y):
        d, m = xa - xb, (xa + xb) / 2
        self.sd = d.std(axis=0)
        self.mu, self.s = m.mean(axis=0), m.std(axis=0)
        self.kd, self.km = self.sd >= C.SCALE_EPS, self.s >= C.SCALE_EPS
        self.sy = float(np.std(y))

    def z(self, xa, xb):
        d, m = xa - xb, (xa + xb) / 2
        return d[:, self.kd] / self.sd[self.kd], (m[:, self.km] - self.mu[self.km]) / self.s[self.km]

    def info(self):
        return dict(n_dropped_delta=int((~self.kd).sum()), n_dropped_xbar=int((~self.km).sum()), s_y=self.sy)


def prep_fit(spec, target):
    """Scale on the fit's whole pool. Returns (sc, (zd, zm, y_std, y) of the pool, (vd, vm, y_val) of V_fam or None)."""
    P = pool(spec["k"])
    rows, val = spec["rows"], spec["val"]
    y_all = P["train"][target].to_numpy(float)
    xa, xb, y = P["xa"][rows], P["xb"][rows], y_all[rows]
    sc = Scale(xa, xb, y)
    zd, zm = sc.z(xa, xb)
    vfam = None
    if val is not None:
        vd, vm = sc.z(P["xa"][val], P["xb"][val])
        vfam = (vd, vm, y_all[val])
    return sc, (zd, zm, y / sc.sy, y), vfam


def test_z(k, sc, target):
    P = pool(k)
    td, tm = sc.z(P["txa"], P["txb"])
    return td, tm, P["test"][target].to_numpy(float)


# ================================================================ kernels
def sqd(A, B):
    an, bn = (A * A).sum(1), (B * B).sum(1)
    return np.maximum(an[:, None] + bn[None, :] - 2.0 * (A @ B.T), 0.0)


def dist3(zd1, zm1, zd2, zm2):
    """(|d1 - d2|^2, |d1 + d2|^2, |m1 - m2|^2) for the antisymmetric kernel."""
    return sqd(zd1, zd2), sqd(zd1, -zd2), sqd(zm1, zm2)


def kern(D, gd, gm):
    Dm, Dp, Dx = D
    return (np.exp(-gd * Dm) - np.exp(-gd * Dp)) * np.exp(-gm * Dx)


def predict_chunks(g, zd, zm, chunk=C.CHUNK):
    """g over (zd, zm) in chunks of ``chunk`` pairs."""
    if len(zd) == 0:
        return np.zeros(0)
    return np.concatenate([np.asarray(g(zd[i:i + chunk], zm[i:i + chunk]), float) for i in range(0, len(zd), chunk)])


def kern_query(qd, qm, zd, zm, gd, gm):
    """Kernel between query pairs (qd, qm) and the training pairs (zd, zm): kern(dist3(...)) per chunk."""
    return kern(dist3(qd, qm, zd, zm), gd, gm)


# ================================================================ grid workers (one inner fold x one gamma pair; chunked scores)
def _krr_cell(Dtr, zd, zm, vd, vm, ytr_s, yv, sy, gd, gm, alphas):
    from sklearn.kernel_ridge import KernelRidge
    Ktr = kern(Dtr, gd, gm)
    models = [KernelRidge(alpha=a, kernel="precomputed").fit(Ktr, ytr_s) for a in alphas]
    err = np.zeros(len(alphas))
    for i in range(0, len(vd), C.CHUNK):
        Kq = kern_query(vd[i:i + C.CHUNK], vm[i:i + C.CHUNK], zd, zm, gd, gm)
        for a, m in enumerate(models):
            err[a] += np.abs(m.predict(Kq) * sy - yv[i:i + C.CHUNK]).sum()
    return (err / len(vd)).tolist()


def _svr_group(Dtr, zd, zm, vd, vm, ytr_s, yv, sy, gd, gm, cs, epss):
    """the 12 (C, epsilon) cells of one gamma pair on one inner fold (the V_fam kernel is computed once per chunk for the
    12 models)."""
    from sklearn.svm import SVR
    K = kern(Dtr, gd, gm)
    K2 = np.block([[K, -K], [-K, K]])
    y2 = np.r_[ytr_s, -ytr_s]
    models = [SVR(kernel="precomputed", C=c, epsilon=e, cache_size=2000).fit(K2, y2) for c in cs for e in epss]
    err = np.zeros(len(models))
    for i in range(0, len(vd), C.CHUNK):
        Kq = kern_query(vd[i:i + C.CHUNK], vm[i:i + C.CHUNK], zd, zm, gd, gm)
        Kp, Kn = np.c_[Kq, -Kq], np.c_[-Kq, Kq]
        for a, m in enumerate(models):
            g = 0.5 * (m.predict(Kp) - m.predict(Kn))
            err[a] += np.abs(g * sy - yv[i:i + C.CHUNK]).sum()
    return (err / len(vd)).tolist()


def grid_cells(model):
    if model == "Ridge":
        cells = [dict(alpha=a) for a in C.EB_RIDGE_ALPHA]
    elif model == "KRR":
        cells = [dict(alpha=a, gamma_delta=gd, gamma_xbar=gm) for gd in C.GAMMAS for gm in C.GAMMAS for a in C.EB_KRR_ALPHA]
    elif model == "SVR":
        cells = [dict(C=c, epsilon=e, gamma_delta=gd, gamma_xbar=gm) for gd in C.GAMMAS for gm in C.GAMMAS for c in C.SVR_C
                 for e in C.SVR_EPS]
    else:
        raise KeyError(model)
    return cells[:2] if SMOKE else cells


def gamma_pairs():
    pairs = [(gd, gm) for gd in C.GAMMAS for gm in C.GAMMAS]
    return pairs[:1] if SMOKE else pairs


_MMDIR = []


def mm(arrs):
    """write arrays to .npy files in the current temp folder (under C.MM_DIR) and reopen them as read-only np.memmap."""
    out = []
    for a in arrs:
        f = os.path.join(_MMDIR[-1], f"m{len(os.listdir(_MMDIR[-1]))}.npy")
        np.save(f, np.ascontiguousarray(a))
        out.append(np.load(f, mmap_mode="r"))
    return tuple(out)


def tune_grid(u):
    C.MM_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(C.MM_DIR), prefix=f"efm_{os.environ.get('SLURM_JOB_ID', 'x')}_") as d:
        _MMDIR.append(d)
        try:
            return _tune_grid(u)
        finally:
            _MMDIR.pop()


def _tune_grid(u):
    """inner GroupKFold(4) V_fam MAE of every grid cell -> (cells, mean MAE per cell, per-fold MAEs, per-fold fit info)."""
    from joblib import Parallel, delayed
    cells = grid_cells(u["model"])
    k, t = u["fold"], u["target"]
    per_fold, fits = [], []
    if u["model"] == "SVR":
        folds = []
        for j in range(C.N_INNER):
            spec = fit_spec(k, j)
            p_fits_check(spec)
            sc, (zd, zm, ys, _), (vd, vm, yv) = prep_fit(spec, t)
            s = spec["sample"]
            zs, ms = mm((zd[s], zm[s]))
            Dtr = mm(dist3(zd[s], zm[s], zd[s], zm[s]))
            vdm, vmm = mm((vd, vm))
            folds.append((Dtr, zs, ms, vdm, vmm, ys[s], yv, sc.sy))
            fits.append(spec_info(spec))
        gp = gamma_pairs()
        cs, es = (C.SVR_C[:1], C.SVR_EPS[:2]) if SMOKE else (C.SVR_C, C.SVR_EPS)
        res = Parallel(n_jobs=N_JOBS, max_nbytes="1M")(
            delayed(_svr_group)(*folds[j], gd, gm, cs, es) for j in range(len(folds)) for gd, gm in gp)
        pf = np.asarray(res, float).reshape(len(folds), len(gp) * len(cs) * len(es))[:, :len(cells)]
        return cells, pf.mean(axis=0), pf, fits
    for j in range(C.N_INNER):
        spec = fit_spec(k, j)
        p_fits_check(spec)
        sc, (zd, zm, ys, _), (vd, vm, yv) = prep_fit(spec, t)
        fits.append(spec_info(spec))
        if u["model"] == "Ridge":                                 # the whole pool
            from sklearn.linear_model import Ridge
            row = []
            for c in cells:
                m = Ridge(alpha=c["alpha"], fit_intercept=False).fit(zd, ys)
                row.append(float(np.mean(np.abs(predict_chunks(lambda a, b: m.predict(a), vd, vm) * sc.sy - yv))))
            per_fold.append(row)
        elif u["model"] == "KRR":                                 # the kernel sample m = N
            s = spec["sample"]
            zs, ms = mm((zd[s], zm[s]))
            Dtr = mm(dist3(zd[s], zm[s], zd[s], zm[s]))
            vdm, vmm = mm((vd, vm))
            alphas = C.EB_KRR_ALPHA[:2] if SMOKE else C.EB_KRR_ALPHA
            res = Parallel(n_jobs=N_JOBS, max_nbytes="1M")(
                delayed(_krr_cell)(Dtr, zs, ms, vdm, vmm, ys[s], yv, sc.sy, gd, gm, alphas) for gd, gm in gamma_pairs())
            per_fold.append([v for r in res for v in r][:len(cells)])   # order = grid_cells order
        else:
            raise KeyError(u["model"])
    pf = np.asarray(per_fold)
    return cells, pf.mean(axis=0), pf, fits


# ================================================================ final fit
def training_rows(u, spec):
    """positions into the fit pool used for the gradient-free fits: Ridge main = every row, else the kernel sample."""
    if u["model"] == "Ridge" and group_of(u) == "main":
        return np.arange(spec["m_pool"])
    return spec["sample"]


def fit_final(u, best, j):
    """fit the best cell on the fit (k, j); returns (test predictions kcal/mol, train MAE on the rows used, antisymmetry
    check (max |g(d, m) + g(-d, m)|, max |g(0, m)|), scale info, the dict of the fit (k, j))."""
    k, t = u["fold"], u["target"]
    spec = fit_spec(k, j)
    p_fits_check(spec)
    sc, (zd, zm, ys, y), _ = prep_fit(spec, t)
    s = training_rows(u, spec)
    zs, ms, yss = zd[s], zm[s], ys[s]
    td, tm, _ = test_z(k, sc, t)
    rng = np.random.default_rng(C.SEED + int(hashlib.sha256(uname(u).encode()).hexdigest()[:8], 16) % 10**6)
    kk = rng.choice(len(td), size=min(C.ANTISYM_N, len(td)), replace=False)
    sd, sm = td[kk], tm[kk]
    if u["model"] == "Ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=best["alpha"], fit_intercept=False).fit(zs, yss)
        g = lambda a, b: m.predict(a)                                # noqa: E731
    elif u["model"] in ("KRR", "SVR"):
        K = kern(dist3(zs, ms, zs, ms), best["gamma_delta"], best["gamma_xbar"])
        if u["model"] == "KRR":
            from sklearn.kernel_ridge import KernelRidge
            m = KernelRidge(alpha=best["alpha"], kernel="precomputed").fit(K, yss)
            g = lambda a, b: m.predict(kern_query(a, b, zs, ms, best["gamma_delta"], best["gamma_xbar"]))   # noqa: E731
        else:
            from sklearn.svm import SVR
            m = SVR(kernel="precomputed", C=best["C"], epsilon=best["epsilon"], cache_size=2000).fit(
                np.block([[K, -K], [-K, K]]), np.r_[yss, -yss])

            def g(a, b):
                Ka = kern_query(a, b, zs, ms, best["gamma_delta"], best["gamma_xbar"])
                return 0.5 * (m.predict(np.c_[Ka, -Ka]) - m.predict(np.c_[-Ka, Ka]))
    else:
        raise KeyError(u["model"])
    gte = predict_chunks(g, td, tm) * sc.sy
    gtr = predict_chunks(g, zs, ms) * sc.sy
    anti = np.abs(g(sd, sm) + g(-sd, sm)) * sc.sy
    zero = np.abs(g(np.zeros_like(sd), sm)) * sc.sy
    return gte, float(np.mean(np.abs(gtr - y[s]))), dict(max_sum=float(anti.max()) if len(kk) else 0.0,
                                                          max_zero=float(zero.max()) if len(kk) else 0.0, n=int(len(kk))), sc.info(), spec


# ================================================================ NN
def nn_model(n_in_d, n_in_m, size, get, target):
    import espley_nn as NN
    from keras import layers, models
    from keras.optimizers import Adam
    from tensorflow import keras
    D = n_in_d + n_in_m
    hin = keras.Input(shape=(D,), name="h_input")
    h = models.Model(hin, NN._layers(hin, size, get, target)["out_lay"], name="h")
    inp = keras.Input(shape=(D,), name="input")
    sign = np.r_[-np.ones(n_in_d), np.ones(n_in_m)].astype("float32")
    neg = layers.Lambda(lambda t: t * sign, name="flip_dx")(inp)
    out = layers.Subtract(name="g")([h(inp), h(neg)])
    model = models.Model(inp, out)
    model.compile(optimizer=Adam(learning_rate=get("learning_rate")), loss="mean_absolute_error",
                  metrics=["mean_absolute_error"])
    return model


def nn_builder(n_in_d, n_in_m, size, target):
    """espley_nn.make_builder's hyperparameter definitions (same names, values and order) around the antisymmetric model."""
    import espley_nn as NN

    def builder(hp):
        spec = {}
        for k in range(1, size + 1):
            for key in NN.HP_STORAGE:
                if key == "learning_rate":
                    spec[key] = hp.Choice(key, values=NN.HP_STORAGE[key])
                else:
                    spec[f"{key}_{k}"] = hp.Choice(f"{key}_{k}", values=NN.HP_STORAGE[key])
        return nn_model(n_in_d, n_in_m, size, spec.__getitem__, target)
    return builder


def train_epochs(model, zd, zm, ys, n_fit, rng, epochs=None):
    """Every epoch a fresh sample of n_fit pool pairs (rng.choice without replacement), one fit of one epoch on the
    same model object (batch 32, shuffle off; the optimizer state continues)."""
    import espley_nn as NN
    x = np.c_[zd, zm]
    fit_kw = dict(NN.FIT, epochs=1)
    history = []
    for _ in range(NN_EPOCHS if epochs is None else epochs):
        pick = rng.choice(len(x), size=min(int(n_fit), len(x)), replace=False)
        h = model.fit(x=x[pick], y=ys[pick], **fit_kw)
        history.append(float(h.history["loss"][-1]))
    return history


def nn_stage(stage, payload):
    import espley_nn as NN
    u = payload["u"]
    k, t = u["fold"], u["target"]
    size = C.NN_SIZE[u["model"]]
    tname = f"dd_{t}"
    P = lambda m, a, b: predict_chunks(lambda x1, x2: m.predict(np.c_[x1, x2], verbose=0, batch_size=256).ravel(), a, b)   # noqa: E731
    if stage == "tune":
        NN.set_seeds(NN.TUNE_SEED)
        import keras_tuner as kt
        spec = fit_spec(k, 0)
        p_fits_check(spec)
        sc, (zd, zm, ys, _), (vd, vm, yv) = prep_fit(spec, t)
        s = spec["sample"]
        rv = C.sample_rng(k, 0, C.TUNE_VAL_TAG).choice(len(vd), size=min(C.TUNE_VAL_N, len(vd)), replace=False)
        hb = dict(NN.HB, max_epochs=2) if SMOKE else NN.HB
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
            tuner = kt.Hyperband(nn_builder(zd.shape[1], zm.shape[1], size, tname), project_name="kt", directory=d, **hb)
            tuner.search(x=np.c_[zd[s], zm[s]], y=ys[s], validation_data=(np.c_[vd[rv], vm[rv]], yv[rv] / sc.sy),
                         epochs=2 if SMOKE else NN.SEARCH_EPOCHS, verbose=0)
            best = tuner.get_best_hyperparameters(num_trials=1)[0]
        return dict(hps=dict(best.values), n_tune_train=int(len(s)), n_tune_val=int(len(rv)), sample_sha256=spec["sample_sha256"])
    hps = payload["hps"]
    if stage == "cv":
        NN.set_seeds(C.CV_SEED)
        errs, fits = [], []
        for j in range(C.N_INNER):
            spec = fit_spec(k, j)
            p_fits_check(spec)
            sc, (zd, zm, ys, _), (vd, vm, yv) = prep_fit(spec, t)
            m = nn_model(zd.shape[1], zm.shape[1], size, hps.__getitem__, tname)
            train_epochs(m, zd, zm, ys, spec["n_fit"], C.sample_rng(k, j, C.CV_SEED))
            errs.append(float(np.mean(np.abs(P(m, vd, vm) * sc.sy - yv))))
            fits.append(spec_info(spec))
        return dict(cv_fold_mae=errs, val_mae=float(np.mean(errs)), fits=fits)
    if stage == "fit":
        seed = int(payload["seed"])
        NN.set_seeds(seed)
        spec = fit_spec(k, C.FINAL_J)
        p_fits_check(spec)
        sc, (zd, zm, ys, y), _ = prep_fit(spec, t)
        m = nn_model(zd.shape[1], zm.shape[1], size, hps.__getitem__, tname)
        hist = train_epochs(m, zd, zm, ys, spec["n_fit"], C.sample_rng(k, C.FINAL_J, seed))
        td, tm, _ = test_z(k, sc, t)
        rng = np.random.default_rng(C.SEED + int(hashlib.sha256(uname(u).encode()).hexdigest()[:8], 16) % 10**6)
        kk = rng.choice(len(td), size=min(C.ANTISYM_N, len(td)), replace=False)
        s = spec["sample"]                                                    # train MAE on the (k, 4) sample rows
        gte = P(m, td, tm) * sc.sy
        gtr = P(m, zd[s], zm[s]) * sc.sy
        anti = np.abs(P(m, td[kk], tm[kk]) + P(m, -td[kk], tm[kk])) * sc.sy
        zero = np.abs(P(m, np.zeros_like(td[kk]), tm[kk])) * sc.sy
        return dict(g_test=gte.tolist(), train_mae=float(np.mean(np.abs(gtr - y[s]))),
                    antisym=dict(max_sum=float(anti.max()), max_zero=float(zero.max()), n=int(len(kk))), scale=sc.info(),
                    final_loss=hist[-1], fit=spec_info(spec))
    raise ValueError(stage)


def nn_call(stage, payload, wd, tag=None):
    tag = tag or stage
    wd.mkdir(parents=True, exist_ok=True)
    psha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    out = wd / f"{tag}.out.json"
    if out.is_file():
        rec = json.loads(out.read_text())
        if rec.get("payload_sha") == psha:
            return rec["result"]
    inp = wd / f"{tag}.in.json"
    C.write_json_safe(inp, payload)
    env = dict(os.environ)
    if stage == "tune":
        env["TF_ENABLE_ONEDNN_OPTS"] = "0"
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / "ef_train.py"), "nn", stage, str(inp)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nn {tag} failed: {r.stderr[-3000:]}")
    res = json.loads(r.stdout.strip().splitlines()[-1])
    C.write_json_safe(out, dict(payload_sha=psha, result=res, seconds=time.time() - t0))
    return res


# ================================================================ one unit
def versions():
    from importlib.metadata import version
    return {k: version(k) for k in ("scikit-learn", "numpy", "pandas", "tensorflow", "keras", "keras_tuner", "joblib")}


def rules():
    return dict(sample_seed=C.SAMPLE_SEED, final_j=C.FINAL_J, s2_j=C.S2_J, tune_val=[C.TUNE_VAL_N, C.TUNE_VAL_TAG], chunk=C.CHUNK,
                nn_epochs=NN_EPOCHS, nn_batch=C.NN_BATCH, scale="whole pool", ridge="whole pool", kernel="sample m = N",
                nn="resample N per epoch", flip=False, smoke=SMOKE)


def fingerprint(u, base_fp=None):
    X, _, sha = data()
    k = u["fold"]
    nn = u["model"].startswith("NN")
    js = [C.FINAL_J] if group_of(u) == "s1" else ([C.S2_J] if group_of(u) == "s2" else list(range(C.N_INNER)) + [C.FINAL_J])
    fits = {str(j): spec_info(fit_spec(k, j)) for j in js}
    grid = "nn" if nn else repr(grid_cells(u["model"]))
    return hashlib.sha256(json.dumps(dict(u=u, sha={key: v for key, v in sha.items() if key in ("X46", "P_inner_folds", "P_reactions",
                                                                                                f"fam_train_f{k}", f"fam_test_f{k}")},
                                          cols=list(X.columns), grid=grid, fits=fits, rules=rules(), base_fp=base_fp,
                                          seeds=list(C.NN_FINAL_SEEDS) if nn else None, versions=versions(), code=CODE_VERSION),
                                     sort_keys=True).encode()).hexdigest()


def cached(u, fp):
    f = UNITS / f"{uname(u)}.json"
    if not (f.is_file() and f.with_suffix(".parquet").is_file()):
        return False
    rec = json.loads(f.read_text())
    if rec.get("fingerprint") != fp:
        print(f"STOP (A-1): cached unit {f.name} was made from other inputs; move {f.parent} away", file=sys.stderr)
        sys.exit(3)
    if any(rec.get(g) is False for g in ("gate_A2_finite", "gate_A3_leak", "gate_A4_M1", "gate_A5_seeds", "gate_A6_sample")):
        raise SystemExit(f"STOP: {f.stem} records a failed gate (cached failure): "
                         + ", ".join(f"{g}={rec.get(g)}" for g in ("gate_A2_finite", "gate_A3_leak", "gate_A4_M1", "gate_A5_seeds", "gate_A6_sample")))
    return True


def run_unit(u):
    k, t = u["fold"], u["target"]
    P = pool(k)                                                               # the leak checks run here
    base = None
    if group_of(u) != "main":
        base = main_unit_record(u)
    fp = fingerprint(u, None if base is None else base["fingerprint"])
    if cached(u, fp):
        return "cached"
    t0 = time.time()
    E = P["test"]
    y_te = E[t].to_numpy(float)
    info = dict(n_train_pool=int(len(P["train"])), n_test_pool=int(len(E)),
                n_train_reactions=C.n_reactions(P["train"].a_rxn, P["train"].b_rxn), n_test_reactions=C.n_reactions(E.a_rxn, E.b_rxn))
    seed_cols = {}
    nn = u["model"].startswith("NN")
    if nn:
        wd = NN_WORK / uname(u)
        basep = dict(u=u, fp=fp)
        tune = nn_call("tune", basep, wd)
        hps = tune["hps"]
        cv = nn_call("cv", dict(basep, hps=hps), wd)
        fits = {s: nn_call("fit", dict(basep, hps=hps, seed=s), wd, f"fit_s{s}") for s in C.NN_FINAL_SEEDS}
        gtes = {s: np.asarray(fits[s]["g_test"], float) for s in C.NN_FINAL_SEEDS}
        gte = np.mean([gtes[s] for s in C.NN_FINAL_SEEDS], axis=0)
        seed_cols = {f"yhat_s{s}": gtes[s] for s in C.NN_FINAL_SEEDS}
        anti = dict(max_sum=float(np.max([fits[s]["antisym"]["max_sum"] for s in C.NN_FINAL_SEEDS])),
                    max_zero=float(np.max([fits[s]["antisym"]["max_zero"] for s in C.NN_FINAL_SEEDS])),
                    n=fits[C.NN_FINAL_SEEDS[0]]["antisym"]["n"], per_seed={str(s): fits[s]["antisym"] for s in C.NN_FINAL_SEEDS})
        scl = fits[C.NN_FINAL_SEEDS[0]]["scale"]
        final_spec = fits[C.NN_FINAL_SEEDS[0]]["fit"]
        info.update(best_params=hps, inner_cv_mae=cv["val_mae"], inner_fold_mae=cv["cv_fold_mae"], inner_fits=cv["fits"],
                    tune=dict(n_train=tune["n_tune_train"], n_val=tune["n_tune_val"], sample_sha256=tune["sample_sha256"]),
                    seeds=list(C.NN_FINAL_SEEDS), final_loss_per_seed={str(s): fits[s]["final_loss"] for s in C.NN_FINAL_SEEDS},
                    train_mae_per_seed={str(s): fits[s]["train_mae"] for s in C.NN_FINAL_SEEDS},
                    train_mae=float(np.mean([fits[s]["train_mae"] for s in C.NN_FINAL_SEEDS])))
    elif group_of(u) == "main":
        cells, mean, pf, inner_fits = tune_grid(u)
        b = int(np.argmin(mean))
        best = cells[b]
        gte, train_mae, anti, scl, spec = fit_final(u, best, C.FINAL_J)
        final_spec = spec_info(spec)
        edge = {}
        for key, v in best.items():
            vals = sorted({c[key] for c in cells})
            edge[key] = bool(len(vals) > 1 and v in (vals[0], vals[-1]))
        info.update(best_params=best, inner_cv_mae=float(mean[b]), inner_fold_mae=pf[:, b].tolist(), inner_fits=inner_fits,
                    edge_hits=edge, grid_mae=[round(float(v), 6) for v in mean], grid_fold_mae=[[round(float(v), 6) for v in row] for row in pf],
                    n_cells=len(cells), train_mae=train_mae)
    else:                                                                     # S1 / S2: the main unit's cell, final fit only
        best = base["best_params"]
        gte, train_mae, anti, scl, spec = fit_final(u, best, C.FINAL_J if group_of(u) == "s1" else C.S2_J)
        final_spec = spec_info(spec)
        info.update(best_params=best, base_unit=f"EB-{u['model']}__{t}__f{k}", base_fingerprint=base["fingerprint"],
                    inner_cv_mae=None, inner_fold_mae=None, train_mae=train_mae)
    info.update(antisym=anti, scale=scl, final_fit=final_spec, m_train_rows=int(final_spec["m_pool"] if (u["model"] == "Ridge" and group_of(u) == "main")
                                                                               else final_spec["m_sample"]))
    finite = bool(np.isfinite(gte).all() and all(np.isfinite(v).all() for v in seed_cols.values())
                  and (info.get("inner_fold_mae") is None or np.isfinite(info["inner_fold_mae"]).all()))
    m1 = bool(anti["max_sum"] <= C.ANTISYM_TOL and anti["max_zero"] <= C.ANTISYM_TOL)
    seeds_ok = (not nn) or len(seed_cols) == len(C.NN_FINAL_SEEDS)
    rows_ok = len(gte) == len(E)
    pred = pd.DataFrame(dict(a_rxn=E.a_rxn.to_numpy(int), b_rxn=E.b_rxn.to_numpy(int), fold=k, arm=uname(u).split("-")[0],
                             model=u["model"], target=t, y=y_te, yhat=gte, core=E.core.to_numpy(str), **seed_cols))
    rec = dict(u, name=uname(u), fingerprint=fp, **info, gate_A2_finite=finite, gate_A3_leak=True, gate_A4_M1=m1,
               gate_A5_seeds=bool(seeds_ok and rows_ok), gate_A6_sample=True,
               test_mae_T_fam=float(np.mean(np.abs(gte - y_te))), seconds=time.time() - t0, host=os.uname().nodename,
               versions=versions(), code=CODE_VERSION, smoke=SMOKE)
    C.write_atomic(UNITS / f"{uname(u)}.parquet", lambda p: pred.to_parquet(p, index=False))
    C.write_json_safe(UNITS / f"{uname(u)}.json", rec)
    if not m1:
        raise SystemExit(f"STOP (A-4): gate M-1 {uname(u)}: {anti}")
    if not finite:
        raise SystemExit(f"STOP (A-2): {uname(u)} has NaN / inf predictions or inner MAE")
    if not (seeds_ok and rows_ok):
        raise SystemExit(f"STOP (A-5): {uname(u)} misses a seed prediction or test rows ({len(gte)} vs {len(E)})")
    return f"done T_fam {rec['test_mae_T_fam']:.3f}"


def _worker(u):
    t0 = time.time()
    try:
        return uname(u), run_unit(u), time.time() - t0
    except SystemExit as e:
        return uname(u), f"STOP {e.code}", time.time() - t0


def cmd_run(i, n):
    if not SMOKE:
        prereg = C.espf_module("prereg")                                         # analysis/espf/prereg.py, loaded by path
        prereg.gate()
        print(f"  pre-registration gate ok ({prereg.__file__})", flush=True)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    us = unit_list()[i::n]
    if os.environ.get("ESPF_ORDER") == "reverse":
        us = us[::-1]
    workers = int(os.environ.get("ESPF_WORKERS", "1"))
    print(f"[EF {i}/{n}] {len(us)} units, {workers} workers x n_jobs {N_JOBS}, smoke {SMOKE}; {versions()}", flush=True)
    stop = []
    if workers == 1:
        for u in us:
            nm, st, dt = _worker(u)
            print(f"  {nm}: {st} ({dt:.0f} s)", flush=True)
            if st.startswith("STOP"):
                stop.append(nm)
                break
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_worker, u) for u in us]
            for fu in as_completed(futs):
                nm, st, dt = fu.result()
                print(f"  {nm}: {st} ({dt:.0f} s)", flush=True)
                if st.startswith("STOP"):
                    stop.append(nm)
                    ex.shutdown(wait=True, cancel_futures=True)
                    break
    return 3 if stop else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "nn":
        print(json.dumps(nn_stage(a[1], json.loads(Path(a[2]).read_text()))))
        sys.exit(0)
    if cmd == "list":
        for u in unit_list():
            print(uname(u))
        sys.exit(0)
    if cmd == "run":
        sys.exit(cmd_run(int(a[1]), int(a[2])))
    raise SystemExit(__doc__)
