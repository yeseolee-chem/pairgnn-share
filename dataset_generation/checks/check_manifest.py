#!/usr/bin/env python3
"""check_manifest.py: the regenerated d1_manifest.csv against the committed one, six checks (report entries).

    python check_manifest.py <committed.csv> <regenerated.csv> <check_list.json>     (exit 3 when a check fails)

"reactants"      reactants equal as canonical SMILES (string-equal count recorded)
"design_counts"  rows and the expected design counts (below)
"row_labels"     ts_id, cell_id, regio, face, stereo_index, n_siblings row by row
"products"       mirror-folded product keys per (cell_id, regio) (a product and its mirror image share one key)
"formed_bonds"   the two formed bonds of mapped_smiles equal up to reactant automorphisms (the regenerated reactant atoms
                 are first matched onto the committed ones)
"row_ids"        job_id, meta_rxn_id
Recorded only: string equality of product_smiles / mapped_smiles / rxn_smiles and the file sha256.
"""
import collections
import hashlib
import itertools
import json
import sys

import pandas as pd
from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")
CW, CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
# expected counts of the design: rows, cells, (cell_id, regio) groups, rows per dipole and per skeleton, and the
# cumulative row counts over the stage column
SPEC = dict(rows=11596, cells=6460, regio=8226,
            dipole={"nitrile oxide": 2096, "azide": 2096, "azomethine ylide": 2334, "nitrone": 2736, "carbonyl ylide": 2334},
            skeleton={"A": 1045, "Ap": 808, "AppE": 645, "AppZ": 645, "B": 2570, "Bp": 1290, "C": 1045, "Cp": 405,
                      "D": 1045, "Dp": 808, "DppC": 645, "DppT": 645},
            stage_cumulative=[2956, 5836, 8716, 11596])
NEX = 20


def canon(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def mirror_key(s):
    m = Chem.MolFromSmiles(s)
    q = Chem.Mol(m)
    for a in q.GetAtoms():
        if a.GetChiralTag() in (CW, CCW):
            a.SetChiralTag(CCW if a.GetChiralTag() == CW else CW)
    Chem.AssignStereochemistry(q, cleanIt=True, force=True)
    return min(Chem.MolToSmiles(m), Chem.MolToSmiles(q))


def formed(mapped):
    r, p = mapped.split(">>")
    rm = [Chem.MolFromSmiles(x) for x in r.split(".")]

    def bonds(m):
        return {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))) for b in m.GetBonds()}
    return rm, bonds(Chem.MolFromSmiles(p)) - set().union(*[bonds(m) for m in rm])


def map_of(m):
    return {a.GetIdx(): a.GetAtomMapNum() for a in m.GetAtoms()}


def same_formed(cm, gm):
    """formed bonds of row gm (regenerated) and cm (committed) equal up to automorphisms of the committed reactants."""
    crm, cf = formed(cm)
    grm, gf = formed(gm)
    if len(cf) != 2 or len(gf) != 2 or len(crm) != len(grm):
        return False
    # regenerated reactant k -> committed reactant with the same canonical SMILES, atom by atom
    trans = {}
    used = set()
    for g in grm:
        gplain = Chem.Mol(g)
        for a in gplain.GetAtoms():
            a.SetAtomMapNum(0)
        hit = None
        for j, c in enumerate(crm):
            if j in used:
                continue
            cplain = Chem.Mol(c)
            for a in cplain.GetAtoms():
                a.SetAtomMapNum(0)
            if Chem.MolToSmiles(cplain) != Chem.MolToSmiles(gplain):
                continue
            mt = cplain.GetSubstructMatch(gplain, useChirality=True)
            if len(mt) == g.GetNumAtoms():
                hit = (j, mt)
                break
        if hit is None:
            return False
        used.add(hit[0])
        gmap, cmap = map_of(g), map_of(crm[hit[0]])
        for gi, ci in enumerate(hit[1]):
            trans[gmap[gi]] = cmap[ci]
    gf_c = {tuple(sorted((trans[x], trans[y]))) for x, y in gf}
    if gf_c == cf:
        return True
    autos = [c.GetSubstructMatches(c, uniquify=False, useChirality=False, maxMatches=20000) for c in crm]
    cmaps = [map_of(c) for c in crm]
    inv = [{v: k for k, v in cmaps[i].items()} for i in range(len(crm))]
    owner = {mp: i for i in range(len(crm)) for mp in cmaps[i].values()}

    def apply(mp, perm):
        i = owner[mp]
        return cmaps[i][perm[i][inv[i][mp]]]
    for perm in itertools.product(*autos):
        if {tuple(sorted((apply(x, perm), apply(y, perm)))) for x, y in gf_c} == cf:
            return True
    return False


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(committed, regen, out):
    C = pd.read_csv(committed, dtype=str, keep_default_na=False)
    G = pd.read_csv(regen, dtype=str, keep_default_na=False)
    rep = dict(rdkit=rdBase.rdkitVersion, committed=committed, regenerated=regen, rows_committed=len(C),
               rows_regenerated=len(G), sha256_committed=sha(committed), sha256_regenerated=sha(regen))
    rep["file_sha256_equal"] = rep["sha256_committed"] == rep["sha256_regenerated"]
    gates = {}
    # "design_counts": rows, cells, (cell_id, regio) groups, rows per dipole and per skeleton, and the cumulative row counts over
    # the stage column, against the expected counts
    cum = G["stage"].astype(int).value_counts().sort_index().cumsum().tolist()
    m1 = dict(rows=len(G), cells=G["cell_id"].nunique(), regio=G.groupby(["cell_id", "regio"]).ngroups,
              dipole=G["dipole"].value_counts().to_dict(), skeleton=G["skeleton"].value_counts().to_dict(),
              stage_cumulative=cum)
    gates["design_counts"] = dict(ok=all(m1[k] == SPEC[k] for k in SPEC), got=m1, spec=SPEC)
    n = min(len(C), len(G))
    C, G = C.iloc[:n].reset_index(drop=True), G.iloc[:n].reset_index(drop=True)
    # "reactants": reactant SMILES, equal as strings or as canonical SMILES
    bad0, eq_str = [], dict(dipole_smiles=0, dipolarophile_smiles=0)
    cache = {}
    for i in range(n):
        for col in ("dipole_smiles", "dipolarophile_smiles"):
            a, b = C.at[i, col], G.at[i, col]
            if a == b:
                eq_str[col] += 1
                continue
            for s in (a, b):
                if s not in cache:
                    cache[s] = canon(s)
            if cache[a] != cache[b]:
                bad0.append(dict(row=i, ts_id=C.at[i, "ts_id"], col=col, committed=a, regenerated=b))
    gates["reactants"] = dict(ok=not bad0 and len(C) == len(G), n_bad=len(bad0), bad=bad0[:NEX], string_equal=eq_str)
    # "row_labels" (ids, regio and stereo labels) and "row_ids" (job_id, meta_rxn_id), row by row
    for g, cols in (("row_labels", ["ts_id", "cell_id", "regio", "face", "stereo_index", "n_siblings"]),
                    ("row_ids", ["job_id", "meta_rxn_id"])):
        per = {c: int((C[c] != G[c]).sum()) for c in cols}
        rows = C.index[(C[cols] != G[cols]).any(axis=1)].tolist()
        gates[g] = dict(ok=not rows and len(C) == len(G), n_bad_rows=len(rows), per_column=per,
                        bad=[dict(row=i, committed=C.loc[i, cols].to_dict(), regenerated=G.loc[i, cols].to_dict())
                             for i in rows[:NEX]])
    # "products": mirror-folded product keys per (cell_id, regio)
    def keys(T):
        d = collections.defaultdict(set)
        for c, r, p in zip(T["cell_id"], T["regio"], T["product_smiles"]):
            d[(c, r)].add(mirror_key(p))
        return d
    kc, kg = keys(C), keys(G)
    bad3 = [dict(cell=k[0], regio=k[1], committed=sorted(kc.get(k, ())), regenerated=sorted(kg.get(k, ())))
            for k in sorted(set(kc) | set(kg)) if kc.get(k) != kg.get(k)]
    gates["products"] = dict(ok=not bad3, n_groups=len(kc), n_bad=len(bad3), bad=bad3[:NEX])
    # recorded: the same row holds the same diastereomer (mirror-folded); "row_labels" and "products" do not test this
    rk = [mirror_key(a) == mirror_key(b) for a, b in zip(C["product_smiles"], G["product_smiles"])]
    off = [i for i, ok in enumerate(rk) if not ok]
    bad_groups = {(b["cell"], b["regio"]) for b in bad3}
    swapped = sorted({(C.at[i, "cell_id"], C.at[i, "regio"]) for i in off} - bad_groups)
    rep["row_product_key"] = dict(equal=n - len(off), differ=len(off),
                                  differ_in_groups_with_equal_sets=len([i for i in off if (C.at[i, "cell_id"], C.at[i, "regio"]) not in bad_groups]),
                                  groups_with_equal_sets_but_rows_permuted=len(swapped),
                                  examples=[dict(ts_id=C.at[i, "ts_id"], committed=C.at[i, "product_smiles"],
                                                 regenerated=G.at[i, "product_smiles"]) for i in off[:NEX]],
                                  permuted_groups=[list(x) for x in swapped])
    # "formed_bonds": the two formed bonds equal up to reactant automorphisms
    bad4 = []
    for i in range(n):
        a, b = C.at[i, "mapped_smiles"], G.at[i, "mapped_smiles"]
        if a != b and not same_formed(a, b):
            bad4.append(dict(row=i, ts_id=C.at[i, "ts_id"], committed=a, regenerated=b))
    gates["formed_bonds"] = dict(ok=not bad4, n_bad=len(bad4), bad=bad4[:NEX])
    rep["gates"] = gates
    rep["string_equal"] = {c: int((C[c] == G[c]).sum()) for c in ("product_smiles", "mapped_smiles", "rxn_smiles")}
    rep["string_equal"]["rows"] = n
    rep["column_equal_all"] = {c: int((C[c] == G[c]).sum()) for c in C.columns if c in G.columns}
    rep["ok"] = all(g["ok"] for g in gates.values())
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print({k: v["ok"] for k, v in gates.items()}, "string_equal", rep["string_equal"], "sha_equal", rep["file_sha256_equal"])
    return 0 if rep["ok"] else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
