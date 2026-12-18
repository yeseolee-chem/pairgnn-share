# -*- coding: utf-8 -*-
"""Reaction list of the dataset (H baseline, one side substituted at a time): one row per TS (diastereomer-resolved).

Design   5 dipoles x {A,B,C,D with R2 | A',A''-E,A''-Z,B',C',D', cis- and trans-3,8-dimethylcyclooctyne fixed}
         x 21 FG x {direct,p,m,o}
         R1 series: R1 = 81 variants, R2 = H;  R2 series: R2 = 80 non-H variants, R1 = H;  fixed skeletons: R1 only.
Stereo   product-level diastereomers (enantiomers merged); suprafacial on the dipolarophile (Huisgen 1963).
         One embedded geometry gives a valid reference isomer; independent stereo elements are then flipped:
           dipole-side new-ring centres (each), norbornene ring-fusion pair (together = exo/endo),
           2-butene C4/C5 pair (together; relative configuration fixed by E/Z), other ring-system centres (each).
         Norbornene bridgeheads and centres inherited from a stereo-defined reactant (the dimethylcyclooctynes) are
         never flipped.
"""
import sys, itertools
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms as T
RDLogger.DisableLog("rdApp.*")
from chem import assemble, enumerate_products
from design_lists import DIPOLES, VAR

CW, CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW


def _d2_isomers():
    """cis (meso) and trans 3,8-dimethylcyclooctyne."""
    a, b = "C[C@H]1CCCC[C@@H](C)C#C1", "C[C@H]1CCCC[C@H](C)C#C1"
    out = {}
    for s in (a, b):
        m = Chem.MolFromSmiles(s); q = Chem.Mol(m)
        for at in q.GetAtoms():
            if at.GetChiralTag() in (CW, CCW): at.SetChiralTag(CCW if at.GetChiralTag() == CW else CW)
        meso = Chem.MolToSmiles(m) == Chem.MolToSmiles(q)
        out["cis" if meso else "trans"] = Chem.MolToSmiles(m)
    assert set(out) == {"cis", "trans"}, out
    return out
D2 = _d2_isomers()

# code (file-safe), slide label, name, template, bond, stereo rule, has R2
SKEL = [("A", "A", "alkene", "C=C[*]", "double", "E", True),
        ("Ap", "A'", "2-methylpropene", "C=C(C)C", "double", "E", False),
        ("AppE", "A''", "(E)-2-butene", "C/C=C/C", "double", "E2", False),
        ("AppZ", "A''", "(Z)-2-butene", "C/C=C\\C", "double", "E2", False),
        ("B", "B", "norbornene", "C1C2CCC1C([*])=C2", "double", "N", True),
        ("Bp", "B'", "2,3-dimethylnorbornene", "CC1=C(C)C2CCC1C2", "double", "N", False),
        ("C", "C", "alkyne", "C#C[*]", "triple", "Y", True),
        ("Cp", "C'", "2-butyne", "CC#CC", "triple", "Y", False),
        ("D", "D", "cyclooctyne", "C1CCC([*])C#CCC1", "triple", "C", True),
        ("Dp", "D'", "3,3-dimethylcyclooctyne", "CC1(C)CCCCCC#C1", "triple", "C", False),
        ("DppC", "D''", "cis-3,8-dimethylcyclooctyne", D2["cis"], "triple", "C", False),
        ("DppT", "D''", "trans-3,8-dimethylcyclooctyne", D2["trans"], "triple", "C", False)]
DIP_CODE = {3: "NO", 5: "AZ", 6: "AY", 8: "NI", 11: "CY"}


def _embed(m, seeds=(7, 11, 19, 31, 43, 59, 71, 83)):
    mh = Chem.AddHs(m)
    for s in seeds:
        p = AllChem.ETKDGv3(); p.randomSeed = s; p.enforceChirality = True; p.maxIterations = 400
        if AllChem.EmbedMolecule(mh, p) == 0:
            return mh
    return None


def _from3d(mh):
    q = Chem.Mol(mh); Chem.AssignStereochemistryFrom3D(q); return Chem.RemoveHs(q)


# Stereo judgement: face() and butene_rel() judge an MMFF94-optimised copy of the embedded ETKDG structure (UFF when
# MMFF94 has no parameters); _from3d and the "3D tags differ" check use the unoptimised embedded structure. A failed
# judgement tries the next seed of _JUDGE_SEEDS before the assert stops the run. With STEREO_LOG = <folder>, every
# judgement and every optimisation is appended to <folder>/stereo.<pid>.jsonl.
import json
_JUDGE_SEEDS = (7, 11, 19, 31, 43, 59, 71, 83, 97, 101)
_STEREO_LOG = os.environ.get("STEREO_LOG")


def _jlog(**rec):
    if _STEREO_LOG:
        with open(os.path.join(_STEREO_LOG, f"stereo.{os.getpid()}.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def _opt(mh):
    q = Chem.Mol(mh)
    if AllChem.MMFFGetMoleculeProperties(q, mmffVariant="MMFF94") is not None:
        AllChem.MMFFOptimizeMolecule(q, mmffVariant="MMFF94", maxIters=2000); ff = "MMFF94"
    else:
        AllChem.UFFOptimizeMolecule(q, maxIters=2000); ff = "UFF"
    before, after = Chem.MolToSmiles(_from3d(mh)), Chem.MolToSmiles(_from3d(q))
    _jlog(k="opt", ff=ff, changed=before != after, **({"before": before, "after": after} if before != after else {}))
    return q


def _mirror_smiles(m):
    q = Chem.Mol(m)
    for a in q.GetAtoms():
        if a.GetChiralTag() in (CW, CCW): a.SetChiralTag(CCW if a.GetChiralTag() == CW else CW)
    Chem.AssignStereochemistry(q, cleanIt=True, force=True)
    return Chem.MolToSmiles(q)


def _flip(m, atoms):
    q = Chem.Mol(m)
    for i in atoms:
        a = q.GetAtomWithIdx(i)
        if a.GetChiralTag() in (CW, CCW): a.SetChiralTag(CCW if a.GetChiralTag() == CW else CW)
    Chem.AssignStereochemistry(q, cleanIt=True, force=True)
    return q


def enumerate_ts(mapped_product, tmpl, rule):
    """-> list of dict(label, smiles, mapped) : one per diastereomeric TS of this regio product."""
    mapped = Chem.MolFromSmiles(mapped_product)
    idx = {a.GetAtomMapNum(): a.GetIdx() for a in mapped.GetAtoms()}
    base = Chem.Mol(mapped)
    for a in base.GetAtoms(): a.SetAtomMapNum(0)
    base = Chem.Mol(base); Chem.AssignStereochemistry(base, cleanIt=True, force=True)
    ring = [idx[tmpl[k]] for k in (1, 2, 3, 4, 5)]; rset = set(ring)
    rings = [set(r) for r in base.GetRingInfo().AtomRings()]
    system = set(ring); grow = True
    while grow:
        grow = False
        for r in rings:
            if r & system and not r <= system: system |= r; grow = True
    cc = Chem.FindMolChiralCenters(base, includeUnassigned=True, useLegacyImplementation=False)
    cent = {i: lab for i, lab in cc if i in system and base.GetAtomWithIdx(i).GetAtomicNum() == 6}
    other = [i for i, _ in cc if i not in cent]
    assert not other, ("stereocentre outside the ring system", mapped_product, other)
    dph = [ring[3], ring[4]]

    def with_maps(m):
        q = Chem.Mol(mapped)
        for a, b in zip(q.GetAtoms(), m.GetAtoms()): a.SetChiralTag(b.GetChiralTag())
        Chem.AssignStereochemistry(q, cleanIt=True, force=True)
        return Chem.MolToSmiles(q)

    if not cent:
        s = Chem.MolToSmiles(base)
        return [dict(label="", smiles=s, mapped=Chem.MolToSmiles(mapped))]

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

    def butene_rel(mh):                             # 2-butene: cis / trans relation of the two methyls
        e = [heavy_exo(mh, i) for i in dph]
        if any(len(x) != 1 for x in e): return None
        return "cis" if abs(T.GetDihedralDeg(mh.GetConformer(), e[0][0], dph[0], dph[1], e[1][0])) < 60 else "trans"

    want_rel = None
    if rule == "E2":                                # reactant alkene geometry from the mapped product's parent: set by caller
        want_rel = tmpl["_butene"]

    def judged(m, ok, what, s=""):
        """first embedded structure (seed order of _JUDGE_SEEDS) whose optimised copy passes ok(); -> (mh, q) or None."""
        raw0, n0 = None, None
        for n, sd in enumerate(_JUDGE_SEEDS, start=1):
            mh = _embed(m, seeds=(sd,))
            if mh is None: continue
            if s: assert Chem.MolToSmiles(_from3d(mh)) == s, ("3D tags differ", s)
            if raw0 is None: raw0, n0 = ok(mh), n                  # ok() on the first unoptimised structure (logged)
            q = _opt(mh)
            if ok(q):
                _jlog(k=what, mp=mapped_product, rel=want_rel, s=s, seed=sd, n=n, n0=n0, raw_first_ok=bool(raw0))
                return mh, q
        _jlog(k=what, mp=mapped_product, rel=want_rel, s=s, seed=None, n=None, n0=n0, raw_first_ok=bool(raw0))
        return None

    # reference isomer A from one valid embedded geometry
    A = None
    for seed in (7, 11, 19, 31, 43, 59, 71, 83, 97, 101):
        mh = _embed(base, seeds=(seed,))
        if mh is None: continue
        if rule == "N" and face(_opt(mh)) is None: continue
        A = _from3d(mh); break
    assert A is not None, ("no valid embedding", mapped_product)
    if rule == "N": _jlog(k="ref_N", mp=mapped_product, seed=seed, n=_JUDGE_SEEDS.index(seed) + 1)
    assert Chem.MolToSmiles(_flip(A, [])) and all(A.GetAtomWithIdx(i).GetChiralTag() in (CW, CCW) for i in cent), mapped_product
    if rule == "E2":
        mh = _embed(A); assert mh is not None
        if butene_rel(_opt(mh)) != want_rel:
            A = _flip(A, [dph[1]])
            assert judged(A, lambda q: butene_rel(q) == want_rel, "ref_E2") is not None, mapped_product

    fixed = {i for i, lab in cent.items() if lab != "?"}            # inherited from a stereo-defined reactant
    groups = []
    for i in ring[:3]:
        if i in cent and i not in fixed: groups.append([i])
    d_c = [i for i in dph if i in cent and i not in fixed]
    if rule in ("N", "E2"):
        assert len(d_c) == 2, (rule, mapped_product)
        groups.append(d_c)
    else:
        groups += [[i] for i in d_c]
    for i in cent:
        if i in rset or i in fixed: continue
        if rule == "N": continue                                     # bridgeheads: fixed by the framework
        groups.append([i])

    seen, out = {}, []
    for k in range(len(groups) + 1):
        for sub in itertools.combinations(range(len(groups)), k):
            m = _flip(A, [i for g in sub for i in groups[g]])
            s = Chem.MolToSmiles(m); key = min(s, _mirror_smiles(m))
            if key in seen: continue
            seen[key] = 1
            mh = _embed(m)
            assert mh is not None, ("isomer does not embed", s)
            assert Chem.MolToSmiles(_from3d(mh)) == s, ("3D tags differ", s)
            lab = ""
            if rule == "N":
                j = judged(m, lambda q: face(q) in ("exo", "endo"), "iso_N", s); assert j is not None, ("not cis-fused", s)
                lab = face(j[1])
            if rule == "E2":
                assert judged(m, lambda q: butene_rel(q) == want_rel, "iso_E2", s) is not None, s
            out.append(dict(label=lab, smiles=s, mapped=with_maps(m)))
    out.sort(key=lambda d: ({"exo": 0, "endo": 1}.get(d["label"], 0), d["smiles"]))
    return out


def unspecified_db(smiles):
    m = Chem.MolFromSmiles(smiles)
    return sum(1 for s in Chem.FindPotentialStereo(m)
               if s.type == Chem.StereoType.Bond_Double and s.specified == Chem.StereoSpecified.Unspecified)


def strip_maps(rxn):
    out = []
    for side in rxn.split(">>"):
        m = Chem.MolFromSmiles(side)
        for at in m.GetAtoms(): at.SetAtomMapNum(0)
        out.append(Chem.MolToSmiles(m))
    return ">>".join(out)


H = next(v for v in VAR if v[0] == "H")


def run(job):
    (no, dname, dt, triad, typ), (sk, slide, sname, st, bond, rule, hasR2) = job
    dip = {v[0]: assemble(dt, v[3]) for v in VAR}
    combos = ([(v, H, "R1") for v in VAR] + [(H, v, "R2") for v in VAR if v[0] != "H"]) if hasR2 else [(v, None, "R1") for v in VAR]
    rows = []
    for v1, v2, series in combos:
        d2 = assemble(st, v2[3]) if hasR2 else assemble(st, None)
        prods = enumerate_products(dip[v1[0]], d2, typ, bond, triad)
        var = v1 if series == "R1" else v2
        for k, p in enumerate(prods, start=1):
            tm = dict(p["tmpl"])
            if rule == "E2": tm["_butene"] = "trans" if sk == "AppE" else "cis"
            for j, t in enumerate(enumerate_ts(p["product_mapped"], tm, rule), start=1):
                mapped = p["react_mapped"] + ">>" + t["mapped"]
                r2lab = v2[0] if v2 else "-"
                rows.append(dict(
                    ts_id=f"{DIP_CODE[no]}{no}-{sk}_{v1[0]}_{r2lab}_r{k}" + (f"_{t['label']}" if t["label"] else "") + f"_s{j}",
                    cell_id=f"{DIP_CODE[no]}{no}-{sk}_{v1[0]}_{r2lab}", core=f"{no}{sk}", panel=series, regio=f"r{k}/{len(prods)}",
                    R1=v1[0], R2=r2lab, charge=0, mult=1, product_smiles=t["smiles"], mapped_smiles=mapped,
                    dipole_smiles=dip[v1[0]], dipolarophile_smiles=d2, n_unspec_dipole_db=unspecified_db(dip[v1[0]]),
                    rxn_smiles=strip_maps(mapped), dipole_no=no, dipole=dname, skeleton=sk, skeleton_slide=slide,
                    skeleton_name=sname, series=series, varied_group=var[1], attach=var[2], stage=var[4],
                    face=t["label"], stereo_index=j, n_heavy=Chem.MolFromSmiles(dip[v1[0]] + "." + d2).GetNumHeavyAtoms()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    jobs = [(d, s) for d in DIPOLES for s in SKEL]
    dfs = []
    with Pool(2) as pool:
        for i, df in enumerate(pool.imap(run, jobs)):
            dfs.append(df); print(i, df.core.iloc[0], len(df), flush=True)
    D = pd.concat(dfs, ignore_index=True)
    D.to_parquet(sys.argv[1], index=False)
    print("TS rows", len(D), "cells", D.cell_id.nunique(), "regio rows", D.groupby(["cell_id", "regio"]).ngroups)
