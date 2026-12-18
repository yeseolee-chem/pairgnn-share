#!/usr/bin/env python3
"""finalize_manifest.py: make_ts_rows.py parquet -> d1_manifest.csv (adds the manifest columns the parquet lacks).

    python finalize_manifest.py <ts_rows.parquet> <d1_manifest.csv>

Every rule here was read off the committed d1_manifest.csv:
- order: (stage, dipole number, SKEL order, generator order). The generator order inside one (dipole, skeleton) is the
  R1 series then the R2 series, labels in VAR order (stage, then byte order: Ac, Bn, Br, CF3, CHO, ...), then regio and
  stereo_index, so the first rows are NO3-A_Ac_H_r1_s1, NO3-A_Bn_H_r1_s1, NO3-A_Br_H_r1_s1;
- job_id = T%05d and meta_rxn_id = 1,000,000 + n in that order (n from 1); kind = `D1`;
- n_siblings = rows with the same (cell_id, regio);
- skeleton_name: ',' -> ';', so no field needs quoting; manifest column order (COLS), Unix line ends.
"""
import sys

import pandas as pd

COLS = ["job_id", "kind", "ts_id", "cell_id", "core", "panel", "regio", "R1", "R2", "charge", "mult", "product_smiles",
        "mapped_smiles", "dipole_smiles", "dipolarophile_smiles", "n_unspec_dipole_db", "rxn_smiles", "meta_rxn_id",
        "dipole_no", "dipole", "skeleton", "skeleton_slide", "skeleton_name", "series", "varied_group", "attach", "stage",
        "face", "stereo_index", "n_siblings", "n_heavy"]


def main(src, dst):
    D = pd.read_parquet(src)
    D["_gen"] = range(len(D))
    skel = {s: i for i, s in enumerate(dict.fromkeys(D["skeleton"]))}       # SKEL order = order of the generator's jobs
    D["_skel"] = D["skeleton"].map(skel)
    D = D.sort_values(["stage", "dipole_no", "_skel", "_gen"], kind="stable").reset_index(drop=True)
    n = pd.Series(range(1, len(D) + 1))
    D["job_id"] = n.map("T{:05d}".format)
    D["kind"] = "D1"
    D["meta_rxn_id"] = 1_000_000 + n
    D["n_siblings"] = D.groupby(["cell_id", "regio"])["ts_id"].transform("size")
    D["skeleton_name"] = D["skeleton_name"].str.replace(",", ";", regex=False)
    D[COLS].to_csv(dst, index=False, lineterminator="\n")
    print("rows", len(D), "->", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
