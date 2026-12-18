#!/usr/bin/env python3
"""check_committed_stereo.py: the stereo of the committed d1_manifest.csv checked on force-field-optimised structures,
independent of the generator.

    python check_committed_stereo.py <d1_manifest.csv> <out.json> [workers] (envs/d1_env.txt; exit 3 when a row disagrees)

Every row of the skeletons AppE, AppZ, B and Bp: the product (the product side of mapped_smiles, = product_smiles with
atom maps) is embedded with the same 10 seeds as the stereo judgement of make_ts_rows (_JUDGE_SEEDS; ETKDGv3,
enforceChirality, maxIterations 400, as make_ts_rows._embed) and each structure is optimised with MMFF94 (UFF when
MMFF94 has no parameters). The new ring is the 5-ring that holds both formed bonds; dph = its two dipolarophile atoms.
- AppE / AppZ: median |Me-C-C-Me| dihedral over the seeds: < 60 cis, > 90 trans, else undecided. AppE must be trans,
  AppZ cis (the E/Z geometry of the reactant alkene fixes the relative configuration).
  Recorded beside it (not part of the verdict): side test = the signed volume (previous ring atom, next ring atom,
  methyl) at the two ring atoms of every seed; same sign = cis; the row gets the label all seeds agree on.
- B / Bp: face() of make_ts_rows.enumerate_ts (copied unchanged) on each optimised structure; the row's label is the one
  all seeds that give exo / endo agree on (undecided when none does or they disagree); compared with the `face` column.
Also counted: seeds whose embedding does not carry the row's stereo, optimisations that change it.
"""
import collections
import csv
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms as T

RDLogger.DisableLog("rdApp.*")
SEEDS = (7, 11, 19, 31, 43, 59, 71, 83, 97, 101)
SKELETONS = ("AppE", "AppZ", "B", "Bp")


def embed(m, seed):
    mh = Chem.AddHs(m)
    p = AllChem.ETKDGv3(); p.randomSeed = seed; p.enforceChirality = True; p.maxIterations = 400
    return mh if AllChem.EmbedMolecule(mh, p) == 0 else None


def from3d(mh):
    q = Chem.Mol(mh); Chem.AssignStereochemistryFrom3D(q); return Chem.MolToSmiles(Chem.RemoveHs(q))


def optimise(mh):
    q = Chem.Mol(mh)
    if AllChem.MMFFGetMoleculeProperties(q, mmffVariant="MMFF94") is not None:
        AllChem.MMFFOptimizeMolecule(q, mmffVariant="MMFF94", maxIters=2000); return q, "MMFF94"
    AllChem.UFFOptimizeMolecule(q, maxIters=2000); return q, "UFF"


def new_ring(mapped):
    """(ring = 3 dipole atoms + dph, dph, product mol without maps, the ring in cycle order) from mapped_smiles."""
    r_str, p_str = mapped.split(">>")
    dip = Chem.MolFromSmiles(r_str.split(".")[0])
    nd = dip.GetNumAtoms()
    react = set()
    for s in r_str.split("."):
        for b in Chem.MolFromSmiles(s).GetBonds():
            react.add(frozenset((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
    prod = Chem.MolFromSmiles(p_str)
    formed = [b for b in prod.GetBonds()
              if frozenset((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())) not in react]
    assert len(formed) == 2, mapped
    dph, ends = [], []
    for b in formed:
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        if u.GetAtomMapNum() > nd: u, v = v, u
        assert u.GetAtomMapNum() <= nd < v.GetAtomMapNum(), mapped
        ends.append(u.GetIdx()); dph.append(v.GetIdx())
    cycle = next(r for r in prod.GetRingInfo().AtomRings() if len(r) == 5 and set(ends + dph) <= set(r))
    ring = [i for i in cycle if prod.GetAtomWithIdx(i).GetAtomMapNum() <= nd] + dph
    for a in prod.GetAtoms():
        a.SetAtomMapNum(0)
    return ring, dph, prod, list(cycle)


def side_rel(q, cycle, dph, e):
    """cis / trans of the two methyls from the signed volume (previous ring atom, next ring atom, methyl) at each of the
    two ring atoms: same sign = same side of the ring = cis. Reads the configuration, not the conformation."""
    X = q.GetConformer().GetPositions()
    sg = []
    for i, me in zip(dph, e):
        k = cycle.index(i)
        p, n = cycle[k - 1], cycle[(k + 1) % len(cycle)]
        sg.append(np.sign(np.dot(np.cross(X[p] - X[i], X[n] - X[i]), X[me] - X[i])))
    return "cis" if sg[0] == sg[1] else "trans"


def judge_row(row):
    ring, dph, m, cycle = new_ring(row["mapped_smiles"])
    rset = set(ring)
    rings = [set(r) for r in m.GetRingInfo().AtomRings()]
    want = Chem.MolToSmiles(m)
    mapped_differs = want != Chem.MolToSmiles(Chem.MolFromSmiles(row["product_smiles"]))   # should never happen

    # ---- copied from make_ts_rows.enumerate_ts (unchanged)
    def heavy_exo(m, i):
        return [n.GetIdx() for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() > 1 and n.GetIdx() not in rset]

    def face(mh):                                   # norbornene: exo / endo / None (not cis-fused)
        X = mh.GetConformer().GetPositions()
        bh = []
        for i in dph:
            own = set().union(*[r for r in rings if i in r and r != rset])
            bh.append([j for j in heavy_exo(mh, i) if j in own][0])
        ex = []
        for i, b in zip(dph, bh):
            c = [n.GetIdx() for n in mh.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in rset and n.GetIdx() != b]
            if len(c) != 1: return None
            ex.append(c[0])
        if abs(T.GetDihedralDeg(mh.GetConformer(), ex[0], dph[0], dph[1], ex[1])) > 60: return None
        c7 = ({n.GetIdx() for n in mh.GetAtomWithIdx(bh[0]).GetNeighbors()} &
              {n.GetIdx() for n in mh.GetAtomWithIdx(bh[1]).GetNeighbors()}) - rset
        c7 = [j for j in c7 if mh.GetAtomWithIdx(j).GetAtomicNum() == 6]
        if len(c7) != 1: return None
        c = X[[bh[0], dph[0], dph[1], bh[1]]].mean(axis=0)
        _, _, vt = np.linalg.svd(X[[bh[0], dph[0], dph[1], bh[1]]] - c); nrm = vt[2]
        s7 = np.dot(X[c7[0]] - c, nrm); sd = np.dot(X[ring[:3]].mean(axis=0) - c, nrm)
        return "exo" if np.sign(s7) == np.sign(sd) else "endo"
    # ----

    out = dict(job_id=row["job_id"], skeleton=row["skeleton"], face_committed=row["face"], ff=collections.Counter(),
               mapped_differs=mapped_differs, n_embedded=0, embed_stereo_differs=0, opt_changed=0, per_seed=[],
               side_per_seed=[])
    for sd in SEEDS:
        mh = embed(m, sd)
        if mh is None:
            out["per_seed"].append(None); continue
        out["n_embedded"] += 1
        if from3d(mh) != want:
            out["embed_stereo_differs"] += 1; out["per_seed"].append("stereo_differs"); continue
        q, ff = optimise(mh)
        out["ff"][ff] += 1
        if from3d(q) != want:
            out["opt_changed"] += 1
        if row["skeleton"] in ("AppE", "AppZ"):
            e = [heavy_exo(q, i) for i in dph]
            assert all(len(x) == 1 for x in e), row["job_id"]
            out["per_seed"].append(abs(T.GetDihedralDeg(q.GetConformer(), e[0][0], dph[0], dph[1], e[1][0])))
            out["side_per_seed"].append(side_rel(q, cycle, dph, [e[0][0], e[1][0]]))
        else:
            out["per_seed"].append(face(q))
    vals = [v for v in out["per_seed"] if v not in (None, "stereo_differs")]
    if row["skeleton"] in ("AppE", "AppZ"):
        med = statistics.median(vals) if vals else None
        out["dihedral_median"] = med
        sides = set(out["side_per_seed"])
        out["side"] = sides.pop() if len(sides) == 1 else None
        out["got"] = None if med is None else ("cis" if med < 60 else "trans" if med > 90 else None)
        out["want"] = "trans" if row["skeleton"] == "AppE" else "cis"
    else:
        labs = {v for v in vals if v in ("exo", "endo")}
        out["got"] = labs.pop() if len(labs) == 1 else None
        out["face_mixed"] = len(labs) > 1
        out["want"] = row["face"]
    out["verdict"] = "undecided" if out["got"] is None else ("match" if out["got"] == out["want"] else "mismatch")
    out["ff"] = dict(out["ff"])
    return out


def main(manifest, out, workers=16):
    rows = [r for r in csv.DictReader(open(manifest, newline="")) if r["skeleton"] in SKELETONS]
    with Pool(int(workers)) as pool:
        res = list(pool.imap(judge_row, rows, chunksize=8))
    per = {}
    for sk in SKELETONS:
        rs = [r for r in res if r["skeleton"] == sk]
        ff = collections.Counter()
        for r in rs:
            ff.update(r["ff"])
        per[sk] = dict(rows=len(rs), match=sum(r["verdict"] == "match" for r in rs),
                       mismatch=[r["job_id"] for r in rs if r["verdict"] == "mismatch"],
                       undecided=[r["job_id"] for r in rs if r["verdict"] == "undecided"],
                       want=sorted({r["want"] for r in rs}), force_field=dict(ff),
                       seeds_embedded=sum(r["n_embedded"] for r in rs),
                       embed_stereo_differs=sum(r["embed_stereo_differs"] for r in rs),
                       optimisation_changed_stereo=sum(r["opt_changed"] for r in rs),
                       mapped_product_differs_from_product_smiles=[r["job_id"] for r in rs if r["mapped_differs"]])
        if sk in ("AppE", "AppZ"):
            med = [r["dihedral_median"] for r in rs if r["dihedral_median"] is not None]
            per[sk]["dihedral_median_range"] = [min(med), max(med)] if med else None
            per[sk]["side_test"] = dict(match=sum(r["side"] == r["want"] for r in rs),
                                        mismatch=[r["job_id"] for r in rs if r["side"] not in (None, r["want"])],
                                        undecided=[r["job_id"] for r in rs if r["side"] is None],
                                        undecided_by_dihedral_but_side_matches=sum(
                                            r["verdict"] == "undecided" and r["side"] == r["want"] for r in rs))
        else:
            per[sk]["face_mixed"] = [r["job_id"] for r in rs if r.get("face_mixed")]
    flagged = sorted({j for p in per.values() for j in p["mismatch"] + p["undecided"]})
    info = {}
    if flagged:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/eda_asm/analysis/d1_pair"))
        import d1pair_common as DP
        st = {r["job_id"]: r.get("class") for r in csv.DictReader(open(DP.D1_STATUS))} if Path(DP.D1_STATUS).exists() else {}
        brs = Path(__file__).resolve().parents[1] / "src/eda_asm/analysis/gnn3r2/results/B_row_status.csv"
        bs = {r["job_id"]: r["status"] for r in csv.DictReader(open(brs))}
        info = {j: dict(d1_status_class=st.get(j), B_row_status=bs.get(j, "not a target"),
                        row=next(r for r in res if r["job_id"] == j)) for j in flagged}
    n_mis = sum(len(p["mismatch"]) for p in per.values())
    rep = dict(rdkit=rdBase.rdkitVersion, seeds=list(SEEDS), skeletons=per, flagged_rows=info, ok=n_mis == 0)
    json.dump(rep, open(out, "w"), indent=1, default=str)
    print("committed stereo", rep["ok"], {sk: (p["rows"], p["match"], len(p["mismatch"]), len(p["undecided"])) for sk, p in per.items()})
    return 0 if rep["ok"] else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
