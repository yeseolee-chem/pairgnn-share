#!/usr/bin/env python3
"""check_cells.py: the manifest regenerated per reactant combination (cell). make_ts_rows.run() stops its whole core
at the first assertion of enumerate_ts (3D checks on one ETKDG geometry), so this runs the same loop body as run() one
cell at a time, keeps going past a failing cell, and compares every generated row with the committed d1_manifest.csv
by ts_id. Report entries (as check_manifest.py): "reactants" (canonical SMILES), "design_counts", "row_labels" (regio /
face / stereo_index; n_siblings over the cells that finished), "products" (mirror-folded product keys per (cell_id,
regio)), "formed_bonds" (up to reactant automorphisms); recorded only: the same row holds the same diastereomer, string
equality, the failing cells and their assertion.

    python check_cells.py <committed d1_manifest.csv> <out.json> [workers]   (envs/d1_env.txt; exit 3 when a check fails)
"""
import collections
import json
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "design"))
sys.path.insert(0, str(HERE))
import pandas as pd  # noqa: E402
from rdkit import rdBase  # noqa: E402
import make_ts_rows as G  # noqa: E402
from check_manifest import SPEC, canon, mirror_key, same_formed  # noqa: E402


def cell(args):
    """the loop body of make_ts_rows.run() for one (v1, v2, series); -> rows or the assertion."""
    (no, dname, dt, triad, typ), (sk, slide, sname, st, bond, rule, hasR2), v1, v2, series = args
    r2lab = v2[0] if v2 else "-"
    name = f"{G.DIP_CODE[no]}{no}-{sk}_{v1[0]}_{r2lab}"
    try:
        dip = G.assemble(dt, v1[3])
        d2 = G.assemble(st, v2[3]) if hasR2 else G.assemble(st, None)
        prods = G.enumerate_products(dip, d2, typ, bond, triad)
        rows = []
        for k, p in enumerate(prods, start=1):
            tm = dict(p["tmpl"])
            if rule == "E2":
                tm["_butene"] = "trans" if sk == "AppE" else "cis"
            for j, t in enumerate(G.enumerate_ts(p["product_mapped"], tm, rule), start=1):
                rows.append(dict(ts_id=f"{name}_r{k}" + (f"_{t['label']}" if t["label"] else "") + f"_s{j}", cell_id=name,
                                 regio=f"r{k}/{len(prods)}", face=t["label"], stereo_index=str(j),
                                 product_smiles=t["smiles"], mapped_smiles=p["react_mapped"] + ">>" + t["mapped"],
                                 dipole_smiles=dip, dipolarophile_smiles=d2, stage=str((v1 if series == "R1" else v2)[4]),
                                 dipole=dname, skeleton=sk))
        return dict(cell=name, rows=rows)
    except Exception as e:
        return dict(cell=name, error=traceback.format_exception_only(type(e), e)[-1].strip()[:300])


def kind(err):
    if "cis-fused" in err:
        return "norbornene face (not cis-fused)"
    if "3D tags" in err:
        return "3D tags differ"
    if "no valid embedding" in err or "does not embed" in err:
        return "embedding"
    return "2-butene cis/trans (butene_rel)" if err.startswith("AssertionError") else err[:60]


def main(committed, out, workers=8):
    C = pd.read_csv(committed, dtype=str, keep_default_na=False)
    todo = []
    for d in G.DIPOLES:
        for s in G.SKEL:
            combos = ([(v, G.H, "R1") for v in G.VAR] + [(G.H, v, "R2") for v in G.VAR if v[0] != "H"]) if s[6] \
                else [(v, None, "R1") for v in G.VAR]
            todo += [(d, s, *c) for c in combos]
    with Pool(int(workers)) as pool:
        res = list(pool.imap(cell, todo, chunksize=4))
    err = [r for r in res if "error" in r]
    failed = {r["cell"] for r in err}
    R = pd.DataFrame([x for r in res if "rows" in r for x in r["rows"]])
    R["n_siblings"] = R.groupby(["cell_id", "regio"])["ts_id"].transform("size").astype(str)
    CI = C.set_index("ts_id")
    ok_c = C[~C.cell_id.isin(failed)]
    gates = {}
    m1 = dict(rows=len(R), cells=R.cell_id.nunique(), regio=R.groupby(["cell_id", "regio"]).ngroups,
              dipole=R.dipole.value_counts().to_dict(), skeleton=R.skeleton.value_counts().to_dict(),
              stage_cumulative=R.stage.astype(int).value_counts().sort_index().cumsum().tolist())
    gates["design_counts"] = dict(ok=all(m1[k] == SPEC[k] for k in SPEC), got=m1, spec=SPEC)
    extra = sorted(set(R.ts_id) - set(CI.index))
    missing = sorted(set(ok_c.ts_id) - set(R.ts_id))
    common = R[R.ts_id.isin(CI.index)].set_index("ts_id")
    Cc = CI.loc[common.index]
    bad0 = [t for t in common.index for col in ("dipole_smiles", "dipolarophile_smiles")
            if common.at[t, col] != Cc.at[t, col] and canon(common.at[t, col]) != canon(Cc.at[t, col])]
    gates["reactants"] = dict(ok=not bad0, n_bad=len(bad0), bad=bad0[:20],
                        string_equal={c: int((common[c] == Cc[c]).sum()) for c in ("dipole_smiles", "dipolarophile_smiles")})
    cols = ["cell_id", "regio", "face", "stereo_index", "n_siblings"]
    neq = {c: int((common[c] != Cc[c]).sum()) for c in cols}
    gates["row_labels"] = dict(ok=not extra and not missing and not any(neq.values()), rows_compared=len(common),
                        ts_id_extra=extra[:20], ts_id_missing_outside_failed_cells=missing[:20], per_column_differ=neq)
    kg, kc = collections.defaultdict(set), collections.defaultdict(set)
    rowkey = 0
    for t in common.index:
        a, b = mirror_key(common.at[t, "product_smiles"]), mirror_key(Cc.at[t, "product_smiles"])
        rowkey += a == b
        kg[(Cc.at[t, "cell_id"], Cc.at[t, "regio"])].add(a)
        kc[(Cc.at[t, "cell_id"], Cc.at[t, "regio"])].add(b)
    bad3 = [dict(cell=k[0], regio=k[1], committed=sorted(kc[k]), regenerated=sorted(kg[k])) for k in kc if kc[k] != kg[k]]
    gates["products"] = dict(ok=not bad3, groups=len(kc), n_bad=len(bad3), bad=bad3[:20])
    bad4 = [t for t in common.index if common.at[t, "mapped_smiles"] != Cc.at[t, "mapped_smiles"]
            and not same_formed(Cc.at[t, "mapped_smiles"], common.at[t, "mapped_smiles"])]
    gates["formed_bonds"] = dict(ok=not bad4, n_bad=len(bad4), bad=bad4[:20])
    gates["row_ids"] = dict(ok=False, note="job_id / meta_rxn_id need every row (finalize_manifest.py); not evaluated "
                                       "while cells fail") if err else dict(ok=True, note="all cells finished: see check_list.json")
    rep = dict(rdkit=rdBase.rdkitVersion, cells=len(todo), cells_failed=len(err),
               rows_committed_in_failed_cells=int(C.cell_id.isin(failed).sum()),
               failed_by_kind=dict(collections.Counter(kind(r["error"]) for r in err)),
               failed_cells=[dict(cell=r["cell"], kind=kind(r["error"]), error=r["error"]) for r in sorted(err, key=lambda r: r["cell"])],
               gates=gates,
               row_same_diastereomer=dict(equal=rowkey, rows=len(common)),
               string_equal={c: int((common[c] == Cc[c]).sum()) for c in ("product_smiles", "mapped_smiles")},
               ok=all(g["ok"] for g in gates.values()))
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print({k: v["ok"] for k, v in gates.items()}, "cells failed", len(err), "rows", len(R), "of", len(C))
    return 0 if rep["ok"] else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
