#!/usr/bin/env python3
"""Draw the comparison figure: the pair GNN ("Our model") against the Espley-type baseline ("Baseline model").

    python pipeline/figures/make_figure.py [--cv DIR] [--metrics CSV] [--baseline-eval DIR]
                                           [--out DIR] [--name NAME] [--figsize W H] [--size PT] [--opaque]

Panel a  MAE of the pair differences y_ij (kcal/mol) per target, our model vs the baseline, with core-bootstrap 95 %
         intervals, on every within-family test pair (set "all" of pipeline/model/scripts/evaluate.py).
Panel b  parity plots of our model on the same pairs, coloured by point density.

Inputs: the pairgnn CV folder (fold<k>.parquet / .json from train_cv.py, metrics.csv from evaluate.py; default
$PAIRGNN_SCRATCH/cv), the baseline evaluation (metrics.csv, eval_report.json; default $PAIRGNN_WORK/baseline/eval) and
pipeline/model/data. The pair set comes from evaluate.py (pair_sets). Before drawing, the script stops (exit 3; exit 2 for a
missing input) unless the fold files match pipeline/model/data/reactions.csv, metrics.csv matches the fold files (n and MAE,
bit for bit), and the baseline evaluation was made from the current tables on the same number of pairs.

Writes into --out (default $PAIRGNN_WORK/figures): <name>.png (300 dpi), <name>.pdf, <name>.csv (plotted numbers),
<name>_points.parquet (parity points) and <name>.json (inputs and outputs with sha256, versions), each atomically.
Python: conda env reactot (needs matplotlib).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                       # pipeline/figures
sys.path.insert(0, str(HERE.parent))
import paths as P  # noqa: E402  (pipeline/paths.py: REPO, UPSTREAM, WORK)

EVALUATE = P.REPO / "pipeline" / "model" / "scripts" / "evaluate.py"

TARGETS = ("strain", "inter", "solv", "barrier")                 # = pairgnn.constants.TARGETS (checked)
LABELS = {"strain": "Strain", "inter": "Interaction", "solv": "Solvation", "barrier": "Barrier"}
MODELS = {"ours": "Our model", "baseline": "Baseline model"}
SCHEMA = ("set", "target", "n", "mae", "mae_lo", "mae_hi")
SET_ALIASES = {"T_fam": "all"}                                     # set name of evaluate_baseline.py -> evaluate.py
COLUMN_ALIASES = {"ci_lo": "mae_lo", "ci_hi": "mae_hi"}
BASELINE_TABLES = ("reactions.csv", "families.csv")               # must be among the recorded tables

FONT, FONT_SIZE, FIGSIZE = "DejaVu Sans", 9.0, (7.0, 3.6)
GNN, ESP, GREY, INK = "#eb6834", "#2a78d6", "#6b6b6b", "#1a1a1a"   # our model, baseline, axes, text
EDGE = 2 * 72 / 300                                                # bar edge: 2 px at 300 dpi, in points
DENSITY_BINS = 60                                                  # grid of the point density (per axis)
LIGHT, DARK = "#f8cbb5", "#8f3511"                                 # ends of the orange density map (middle = #eb6834)


# ---------------------------------------------------------------- small helpers
def stop(message: str, code: int = 3):
    print(f"STOP: {message}", file=sys.stderr, flush=True)
    sys.exit(code)


def sha256(path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path: Path, writer) -> None:
    """writer(temporary_path) writes the file; it is renamed to ``path`` only when complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(handle)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "pyarrow", "matplotlib"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


# ---------------------------------------------------------------- imported code, style
def load_evaluate():
    """pipeline/model/scripts/evaluate.py as a module (pair_sets, bootstrap_mae, K)."""
    spec = importlib.util.spec_from_file_location("pairgnn_evaluate", EVALUATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.K.TARGETS) != TARGETS:
        stop(f"pairgnn targets {module.K.TARGETS} differ from {TARGETS}")
    return module


def style(size: float, family: str = FONT) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": family, "font.size": size, "axes.titlesize": size, "axes.labelsize": size,
                         "xtick.labelsize": size, "ytick.labelsize": size, "legend.fontsize": size,
                         "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "lines.linewidth": 1.0, "axes.linewidth": 0.6})
    return family


# ---------------------------------------------------------------- metrics tables
def read_metrics(path: Path, who: str) -> pd.DataFrame:
    """A scores table in the schema set,target,n,mae,mae_lo,mae_hi (the names of evaluate_baseline.py accepted)."""
    path = Path(path)
    if not path.is_file():
        stop(f"{who}: {path} does not exist", 2)
    table = pd.read_csv(path, float_precision="round_trip")         # the exact doubles to_csv wrote
    for old, new in COLUMN_ALIASES.items():
        if old in table.columns and new not in table.columns:
            table = table.rename(columns={old: new})
    missing = [c for c in SCHEMA if c not in table.columns]
    if missing:
        stop(f"{who}: {path} lacks the columns {missing} (schema {','.join(SCHEMA)})")
    table["set"] = table["set"].astype(str).replace(SET_ALIASES)
    table["target"] = table["target"].astype(str)
    return table


def set_rows(table: pd.DataFrame, name: str, who: str) -> pd.DataFrame:
    """The rows of one set, one per target, indexed by target in TARGETS order."""
    rows = table[table["set"] == name]
    if rows.target.duplicated().any() or sorted(rows.target) != sorted(TARGETS):
        stop(f"{who}: set {name} must have exactly one row per target {TARGETS}; found {sorted(rows.target)}")
    return rows.set_index("target").loc[list(TARGETS)]


def bar_rows(rows: pd.DataFrame, key: str, source: str) -> list:
    out = []
    for target, r in rows.iterrows():
        out.append(dict(key=key, target=target, n=int(r["n"]), mae=float(r["mae"]), mae_lo=float(r["mae_lo"]),
                        mae_hi=float(r["mae_hi"]), mae_zero=float(r["mae_zero"]) if "mae_zero" in r.index else np.nan,
                        source=source))
    return out


def parity_stats(points: pd.DataFrame) -> dict:
    """target -> (n, MAE, Pearson r) of the parity points; r as evaluate.py (np.corrcoef)."""
    out = {}
    for target in TARGETS:
        f = points[points.target == target]
        y, yhat = f.y.to_numpy(float), f.yhat.to_numpy(float)
        if len(y) == 0 or not (np.isfinite(y).all() and np.isfinite(yhat).all()):
            stop(f"parity points of {target}: empty or not finite")
        r = float(np.corrcoef(y, yhat)[0, 1]) if len(y) > 2 else np.nan
        out[target] = (int(len(y)), float(np.abs(yhat - y).mean()), r)
    return out


# ---------------------------------------------------------------- checks of the inputs
def check_tables(every: pd.DataFrame, reactions_path: Path) -> None:
    """The fold files were made from ``reactions_path``: y_barrier of every pair = barrier(i) - barrier(j), bit for bit."""
    if not reactions_path.is_file():
        stop(f"{reactions_path} does not exist (pipeline/tables/make_tables.py)", 2)
    barrier = pd.read_csv(reactions_path, usecols=["rxn_id", "barrier"]).set_index("rxn_id")["barrier"]
    i, j = every.i_rxn.to_numpy(np.int64), every.j_rxn.to_numpy(np.int64)
    unknown = np.setdiff1d(np.union1d(i, j), barrier.index.to_numpy(np.int64))
    if len(unknown):
        stop(f"{len(unknown)} reactions of the fold files are not in {reactions_path} (e.g. {unknown[:5].tolist()}): the "
             "CV was trained on other tables; rerun pipeline/model/scripts/train_cv.py and evaluate.py")
    want = barrier.reindex(i).to_numpy(float) - barrier.reindex(j).to_numpy(float)
    differ = int((every["y_barrier"].to_numpy(float) != want).sum())
    if differ:
        stop(f"{differ:,} of {len(want):,} fold-file pairs have y_barrier != barrier(i) - barrier(j) of {reactions_path}: "
             "the CV was trained on other tables; rerun pipeline/model/scripts/train_cv.py and evaluate.py")


def baseline_metrics(folder: Path, data_dir: Path) -> tuple:
    """(scores table, {path: sha256}) of evaluate_baseline.py in ``folder``; stops unless it matches the current tables."""
    metrics_path, report_path = folder / "metrics.csv", folder / "eval_report.json"
    for path in (metrics_path, report_path):
        if not path.is_file():
            stop(f"baseline: {path} does not exist: run pipeline/baseline (jobs/train.slurm prep, svr, nn, eval)", 2)
    report = json.loads(report_path.read_text())
    digest = sha256(metrics_path)
    recorded = {Path(p).name: s for p, s in (report.get("outputs") or {}).items()}
    if recorded.get("metrics.csv") != digest:
        stop(f"baseline: {metrics_path} (sha256 {digest}) is not the file {report_path} recorded: rerun evaluate_baseline.py")
    tables = report.get("tables") or {}
    absent = [name for name in BASELINE_TABLES if name not in tables]
    if absent:
        stop(f"baseline: {report_path} records no sha256 of {absent}: rerun evaluate_baseline.py")
    changed = sorted(name for name, s in tables.items() if not (data_dir / name).is_file() or sha256(data_dir / name) != s)
    if changed:
        stop(f"baseline: {changed} in {data_dir} changed since the baseline prep: rerun pipeline/baseline (prep .. eval)")
    return read_metrics(metrics_path, "baseline"), {str(metrics_path): digest, str(report_path): sha256(report_path)}


# ---------------------------------------------------------------- inputs
def read_inputs(args) -> dict:
    E = load_evaluate()
    cv = Path(args.cv) if args.cv else E.K.SCRATCH / "cv"
    metrics_path = Path(args.metrics) if args.metrics else cv / "metrics.csv"
    baseline_dir = Path(args.baseline_eval) if args.baseline_eval else P.WORK / "baseline" / "eval"
    folds = [cv / f"fold{k}.parquet" for k in range(E.K.N_FOLDS)]
    missing = [str(f) for f in folds if not f.is_file()]
    if missing:
        stop(f"CV folder {cv}: missing {missing} (pipeline/model/scripts/train_cv.py not finished)", 2)
    ours = read_metrics(metrics_path, "our model")
    baseline, baseline_inputs = baseline_metrics(baseline_dir, E.K.DATA)
    every = E.pair_sets(cv)["all"]                                # evaluate.py's own set definition
    check_tables(every, E.K.DATA / "reactions.csv")
    ours_all = set_rows(ours, "all", "our model")
    base_all = set_rows(baseline, "all", "baseline")
    for target in TARGETS:
        if int(ours_all.loc[target, "n"]) != len(every):
            stop(f"{metrics_path} ({target}: n all {ours_all.loc[target, 'n']}) does not belong to the fold files of {cv} "
                 f"({len(every)} pairs): rerun evaluate.py")
        mae = float(np.abs(every[f"yhat_{target}"].to_numpy(float) - every[f"y_{target}"].to_numpy(float)).mean())
        if mae != float(ours_all.loc[target, "mae"]):
            stop(f"{metrics_path}: MAE all/{target} {ours_all.loc[target, 'mae']} but the fold files give {mae}: rerun evaluate.py")
        if int(base_all.loc[target, "n"]) != len(every):
            stop(f"baseline {baseline_dir}: set T_fam/{target} has n = {base_all.loc[target, 'n']}, our model {len(every)}; "
                 "the bars must be scored on the same pairs")
    i, j = every.i_rxn.to_numpy(np.int64), every.j_rxn.to_numpy(np.int64)
    points = pd.concat([pd.DataFrame(dict(target=target, a_rxn=i, b_rxn=j,
                                          y=every[f"y_{target}"].to_numpy(float),
                                          yhat=every[f"yhat_{target}"].to_numpy(float))) for target in TARGETS],
                       ignore_index=True)
    stats = parity_stats(points)
    for target in TARGETS:
        mae = stats[target][1]
        if mae != float(ours_all.loc[target, "mae"]):
            stop(f"{metrics_path}: MAE all/{target} {ours_all.loc[target, 'mae']}, the points give {mae}")
    bars = pd.DataFrame(bar_rows(ours_all, "ours", str(metrics_path)) + bar_rows(base_all, "baseline", str(baseline_dir / "metrics.csv")))
    records = [cv / f"fold{k}.json" for k in range(E.K.N_FOLDS)]
    chosen = {k: json.loads(f.read_text()).get("chosen") for k, f in enumerate(records) if f.is_file()}
    inputs = {str(p): sha256(p) for p in folds + [f for f in records if f.is_file()]
              + [metrics_path, E.K.DATA / "reactions.csv", EVALUATE]}
    inputs.update(baseline_inputs)
    return dict(bars=bars, points=points, n_all=int(len(every)), parity_source=str(cv),
                inputs=inputs, chosen=chosen, note=f"our model: {cv} (evaluate.py set all); baseline: {baseline_dir}")


# ---------------------------------------------------------------- drawing
def square_limits(*arrays, pad: float = 0.04):
    lo = min(float(np.min(a)) for a in arrays)
    hi = max(float(np.max(a)) for a in arrays)
    span = (hi - lo) or 1.0
    return lo - pad * span, hi + pad * span


def density(x, y, lo, hi, bins: int = DENSITY_BINS):
    """Number of points in the grid cell of each point (bins x bins cells over [lo, hi]^2)."""
    edges = np.linspace(lo, hi, bins + 1)
    counts, _, _ = np.histogram2d(x, y, bins=[edges, edges])
    ix = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    iy = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, bins - 1)
    return np.maximum(counts[ix, iy], 1.0)


def draw(data: dict, size: float, figsize):
    """-> (figure, table of the plotted numbers)"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    rows = []
    fig = plt.figure(figsize=figsize, layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.0, 1.08], wspace=0.02)
    # ---- panel a: bars with the core-bootstrap 95 % interval
    ax = left.subplots()
    x = np.arange(len(TARGETS))
    top = 0.0
    bars = data["bars"]
    for key, offset, colour in (("ours", -0.19, GNN), ("baseline", 0.19, ESP)):
        part = bars[bars["key"] == key].set_index("target").loc[list(TARGETS)]
        values = part.mae.to_numpy(float)
        low, high = part.mae_lo.to_numpy(float), part.mae_hi.to_numpy(float)
        ax.bar(x + offset, values, width=0.36, color=colour, edgecolor="white", linewidth=EDGE, zorder=3)
        ax.errorbar(x + offset, values, yerr=[np.clip(values - low, 0, None), np.clip(high - values, 0, None)], fmt="none",
                    ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
        for xi, v, h in zip(x + offset, values, high):
            ax.text(xi, max(h, v) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=size - 1, color=INK, zorder=5)
        top = max(top, float(np.max(np.maximum(high, values))))
        for target, r in part.iterrows():
            rows.append(dict(panel="a", key=key, model=MODELS[key], set="all", target=target, label=LABELS[target],
                             n=int(r["n"]), mae=float(r["mae"]), mae_lo=float(r["mae_lo"]), mae_hi=float(r["mae_hi"]),
                             mae_zero=float(r["mae_zero"]), source=str(r["source"])))
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[t] for t in TARGETS])
    ax.set_xlim(-0.6, len(TARGETS) - 0.4)
    ax.set_ylim(0, top * 1.35)                                        # room for the value labels and the legend
    ax.set_ylabel(r"MAE of $y_{ij}$ (kcal/mol)")
    ax.legend(handles=[Patch(facecolor=GNN, edgecolor="white", label=MODELS["ours"]),
                       Patch(facecolor=ESP, edgecolor="white", label=MODELS["baseline"])],
              frameon=False, loc="upper left", ncol=2, handlelength=1.2, columnspacing=1.2, borderaxespad=0.3)
    left.suptitle(rf"$\mathbf{{a}}$  All within-family test pairs (n = {data['n_all']:,})", x=0.0, ha="left", fontsize=size)
    # ---- panel b: parity of our model on the same pairs
    cmap = LinearSegmentedColormap.from_list("our_model_density", [LIGHT, GNN, DARK])
    axes = right.subplots(2, 2)
    points = data["points"]
    stats = parity_stats(points)
    for ax, target in zip(axes.ravel(), TARGETS):
        f = points[points.target == target]
        y, yhat = f.y.to_numpy(float), f.yhat.to_numpy(float)
        lo, hi = square_limits(y, yhat)
        d = density(y, yhat, lo, hi)
        order = np.argsort(d, kind="mergesort")                       # dense points on top
        ax.plot([lo, hi], [lo, hi], color=GREY, linewidth=0.8, linestyle=(0, (4, 2.5)), zorder=1)
        ax.scatter(y[order], yhat[order], c=np.log10(d[order]), cmap=cmap, vmin=0.0, vmax=max(float(np.log10(d.max())), 1.0),
                   s=3, linewidths=0, rasterized=True, zorder=2)
        n, mae, r = stats[target]
        ax.text(0.04, 0.96, f"MAE {mae:.2f}\nr = {r:.3f}", transform=ax.transAxes, ha="left", va="top", fontsize=size - 2,
                color=INK, zorder=5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=size - 2, pad=1.5)
        ax.set_title(LABELS[target], loc="left", fontsize=size - 1, pad=2, color=INK)
        rows.append(dict(panel="b", key="ours", model=MODELS["ours"], set="all", target=target, label=LABELS[target], n=n,
                         mae=mae, r=r, axis_lo=lo, axis_hi=hi, density_max=float(d.max()), source=data["parity_source"]))
    right.supxlabel(r"DFT $y_{ij}$ (kcal/mol)", fontsize=size)
    right.supylabel(r"Predicted $\hat{y}_{ij}$ (kcal/mol)", fontsize=size)
    right.suptitle(rf"$\mathbf{{b}}$  {MODELS['ours']}, all within-family test pairs (n = {data['n_all']:,})", x=0.0, ha="left",
                   fontsize=size)
    columns = ["panel", "key", "model", "set", "target", "label", "n", "mae", "mae_lo", "mae_hi", "mae_zero", "r", "axis_lo",
               "axis_hi", "density_max", "source"]
    return fig, pd.DataFrame(rows).reindex(columns=columns)


def save(fig, out: Path, name: str, table: pd.DataFrame, points: pd.DataFrame, transparent: bool) -> dict:
    import matplotlib.pyplot as plt
    files = {}
    for ext in ("png", "pdf"):
        path = out / f"{name}.{ext}"
        write_atomic(path, lambda tmp, ext=ext: fig.savefig(tmp, format=ext, dpi=300, bbox_inches="tight", transparent=transparent))
        files[ext] = path
    plt.close(fig)
    files["csv"] = out / f"{name}.csv"
    write_atomic(files["csv"], lambda tmp: table.to_csv(tmp, index=False))
    files["points"] = out / f"{name}_points.parquet"
    write_atomic(files["points"], lambda tmp: points.to_parquet(tmp, index=False))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv", type=Path, default=None, help="pairgnn CV folder (default $PAIRGNN_SCRATCH/cv)")
    ap.add_argument("--metrics", type=Path, default=None, help="our scores (default <cv>/metrics.csv)")
    ap.add_argument("--baseline-eval", type=Path, default=None,
                    help="evaluate_baseline.py output folder (default $PAIRGNN_WORK/baseline/eval)")
    ap.add_argument("--out", type=Path, default=None, help="default $PAIRGNN_WORK/figures")
    ap.add_argument("--name", default="figure", help="file name stem (default figure)")
    ap.add_argument("--figsize", type=float, nargs=2, default=FIGSIZE, metavar=("W", "H"), help="inches (default 7.0 3.6)")
    ap.add_argument("--size", type=float, default=FONT_SIZE, help="font size in pt (default 9)")
    ap.add_argument("--opaque", action="store_true", help="white instead of transparent background")
    args = ap.parse_args(argv)
    t0 = time.time()
    data = read_inputs(args)
    family = style(args.size)
    fig, table = draw(data, args.size, tuple(args.figsize))
    out = Path(args.out) if args.out else P.work("figures")
    files = save(fig, out, args.name, table, data["points"], transparent=not args.opaque)
    report = dict(stage="pipeline/figures make_figure", note=data["note"], written=time.strftime("%Y-%m-%d %H:%M:%S"),
                  slurm_job=os.environ.get("SLURM_JOB_ID"), wall_s=round(time.time() - t0, 1), n_all=data["n_all"],
                  chosen=data["chosen"], font=family, font_size=args.size, figsize=list(args.figsize),
                  transparent=not args.opaque, inputs=data["inputs"], versions=versions(),
                  outputs={str(p): sha256(p) for p in files.values()}, plotted=table.to_dict(orient="records"))
    write_atomic(out / f"{args.name}.json", lambda tmp: Path(tmp).write_text(json.dumps(report, indent=1, default=str) + "\n"))
    print(data["note"])
    print("| panel | model | target | n | MAE [95 % CI] | r |\n|---|---|---|---|---|---|")
    for r in table.itertuples():
        ci = f" [{r.mae_lo:.3f}, {r.mae_hi:.3f}]" if np.isfinite(r.mae_lo) else ""
        rr = f"{r.r:.3f}" if np.isfinite(r.r) else ""
        print(f"| {r.panel} | {r.model} | {r.label} | {r.n:,} | {r.mae:.3f}{ci} | {rr} |")
    print(f"-> {files['png']}, {files['pdf']}, {files['csv']}, {files['points']}, {out / f'{args.name}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
