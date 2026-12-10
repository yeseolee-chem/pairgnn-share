#!/usr/bin/env python3
"""MAE over the within-family test pairs of the current model and of the ablations 1-6; * = Holm p < 0.05
(results/comparison.csv from evaluate.py).

    python ablation/make_figure.py [--out DIR]

Writes DIR/results/figure.png, figure.pdf and table.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import arms as A  # noqa: E402

BASE_COLOR, ARM_COLOR = "#eb6834", "#9a9a9a"
TITLES = {"1": "no atom graph", "2": "no message passing", "3": "no global features",
          "4": "no antisymmetric form", "5": "score difference", "6": "no barrier term in the loss"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("ABLATION_OUT", REPO / "work" / "ablation")))
    args = ap.parse_args()
    results = args.out / "results"
    c = pd.read_csv(results / "comparison.csv", dtype={"arm": str})

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    axes[0, 0].set_ylim(0, 1.15 * c[["mae_base", "mae_arm"]].to_numpy().max())
    x = np.arange(len(A.TARGETS))
    for ax, arm in zip(axes.ravel(), A.ABLATIONS):
        rows = c[c.arm == arm].set_index("target").loc[list(A.TARGETS)]
        ax.bar(x - 0.19, rows.mae_base, 0.38, color=BASE_COLOR, label="current model")
        ax.bar(x + 0.19, rows.mae_arm, 0.38, color=ARM_COLOR, label="ablation")
        for xi, (_, r) in zip(x, rows.iterrows()):
            if r.p_holm < 0.05:
                ax.text(xi, max(r.mae_base, r.mae_arm) * 1.03, "*", ha="center", va="bottom", fontsize=11)
        ax.set_title(f"{arm}. {TITLES[arm]}", fontsize=8, loc="left")
        ax.set_xticks(x, A.TARGETS)
    for ax in axes[:, 0]:
        ax.set_ylabel("MAE (kcal/mol)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(results / f"figure.{ext}", dpi=300, bbox_inches="tight")

    table = c.assign(r_pct=100 * c.r, r_lo_pct=100 * c.r_lo, r_hi_pct=100 * c.r_hi)
    table = table[["arm", "change", "target", "mae_base", "mae_arm", "r_pct", "r_lo_pct", "r_hi_pct", "p_holm", "verdict"]]
    table.to_csv(results / "table.csv", index=False, float_format="%.4g")
    print(f"-> {results}/figure.png, table.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
