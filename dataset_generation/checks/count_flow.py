#!/usr/bin/env python3
"""count_flow.py: the numbers of the flow table in dataset_generation/README.md, counted again from the committed files.

    python count_flow.py <repo root> <out.json>       (needs pandas + pyarrow; reads labels_d1.json of the stage-1 run)
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd


def main(root, out):
    root = Path(root).resolve()
    S = root / "dataset_generation/src"
    A = S / "eda_asm/analysis"
    sys.path.insert(0, str(A / "d1_pair"))
    import d1pair_common as DP
    c = {}
    M = pd.read_csv(S / "d1_run/d1_manifest.csv", dtype=str, keep_default_na=False)
    dpp = M.skeleton.isin(DP.DPP)
    c["design"] = dict(ts=len(M), dpp=int(dpp.sum()), designed=int((~dpp).sum()),
                       src="dataset_generation/src/d1_run/d1_manifest.csv")
    lab = DP.load_d1_labels()
    second = [l.strip() for l in open(root / "pipeline/labels/second_cluster_rows.txt") if l.strip()]
    c["dft_ok"] = dict(ok=len(lab), first_cluster=len(lab) - len(second), second_cluster=len(second),
                       src=f"{DP.D1_LABELS} (sha256 checked by "
                       "d1pair_common.load_d1_labels), pipeline/labels/second_cluster_rows.txt")
    nd = [d for d in lab if d["skeleton"] not in DP.DPP]
    xg2 = pd.read_csv(A / "d1_g2/results/X_targets.csv")
    c["non_dpp"] = dict(labels=len(nd), d1_g2_X_targets=len(xg2), src="analysis/d1_g2/results/X_targets.csv")
    ref = pd.read_parquet(A / "d1_ladder/results/labels_d1_cr2.parquet")
    c["references"] = dict(rows=len(ref), src="analysis/d1_ladder/results/labels_d1_cr2.parquet")
    fl = {d["job_id"]: d.get("flags") or {} for d in nd}
    sf = sum(bool(f.get("flag_short_forming")) for f in fl.values())
    ra = sum(bool(f.get("flag_regio_ambiguous")) for f in fl.values())
    xt = pd.read_csv(A / "g2r/results/X_targets.csv")
    c["xtb_targets"] = dict(rows=len(xt), short_forming=sf, regio_ambiguous=ra, src="analysis/g2r/results/X_targets.csv")
    us = pd.read_csv(A / "g2r/results/U_usable.csv")
    fun = list(csv.DictReader(open(A / "g2r/results/U_funnel.csv")))
    c["usable"] = dict(usable=int(us.usable.astype(str).eq("True").sum()), missing=int(us.usable.astype(str).ne("True").sum()),
                       funnel={r["stage"]: int(r["removed"]) for r in fun if int(r["removed"])},
                       src="analysis/g2r/results/U_usable.csv, U_funnel.csv")
    st = pd.read_csv(A / "gnn3r2/results/B_row_status.csv")
    c["dataset"] = dict(status=st.status.value_counts().to_dict(), src="analysis/gnn3r2/results/B_row_status.csv")
    r = pd.read_csv(root / "pipeline/model/data/reactions.csv")
    fin = json.load(open(root / "pipeline/results/model_final/final.json"))
    c["qc"] = dict(reactions=len(r), pairs=fin.get("n_pairs"), src="pipeline/model/data/reactions.csv, "
                   "pipeline/results/model_final/final.json")
    json.dump(c, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(c, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
