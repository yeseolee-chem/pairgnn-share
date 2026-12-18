#!/usr/bin/env python3
"""test_stereo_check.py — no QM. For manifest rows that have sibling diastereomers:
embed the requested product, pull the two fragments apart so the forming bonds are TS-like (~2.2 A),
shuffle the atom order, and require   own row -> match,  mirror image -> match,  sibling row -> stereo_mismatch.

  python tests/test_stereo_check.py --manifest d1_manifest.csv --repo <repo_root> [--n 300] [--seed 1]
"""
import argparse, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stereo_check as sc


def ts_like(mapped_rxn, rng):
    """(syms, xyz, A_idx, formed_pairs) from the mapped product, atom order shuffled."""
    r_str, p_str = mapped_rxn.split(">>")
    rm = [Chem.MolFromSmiles(s) for s in r_str.split(".")]
    pm = Chem.MolFromSmiles(p_str)
    bonds = lambda m: {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))) for b in m.GetBonds()}
    formed = bonds(pm) - set().union(*[bonds(m) for m in rm])
    assert len(formed) == 2
    in_ring = {x for f in formed for x in f}
    ring_counts = [sum(a.GetAtomMapNum() in in_ring for a in m.GetAtoms()) for m in rm]
    dip_maps = {a.GetAtomMapNum() for a in rm[int(np.argmax(ring_counts))].GetAtoms()}     # dipole: 3 ring atoms... or 2+2 tie
    mh = Chem.AddHs(pm)
    p = AllChem.ETKDGv3(); p.randomSeed = 11; p.enforceChirality = True
    assert AllChem.EmbedMolecule(mh, p) == 0
    if AllChem.MMFFHasAllMoleculeParams(mh):                 # relax: raw ETKDG geometries can have contacts within
        AllChem.MMFFOptimizeMolecule(mh, maxIters=500)      # the covalent threshold (e.g. ortho-Br...N 2.33 A)
    else:
        AllChem.UFFOptimizeMolecule(mh, maxIters=500)
    X = mh.GetConformer().GetPositions().copy()
    owner = {}
    for a in mh.GetAtoms():
        h = a if a.GetAtomicNum() > 1 else a.GetNeighbors()[0]
        owner[a.GetIdx()] = h.GetAtomMapNum() in dip_maps
    idx = {a.GetAtomMapNum(): a.GetIdx() for a in mh.GetAtoms() if a.GetAtomMapNum()}
    fp = [(idx[a], idx[b]) for a, b in formed]
    A = [i for i in range(mh.GetNumAtoms()) if owner[i]]
    B = [i for i in range(mh.GetNumAtoms()) if not owner[i]]
    v = np.mean([X[j] - X[i] if owner[i] else X[i] - X[j] for i, j in fp], axis=0); v /= np.linalg.norm(v)
    X[B] += 0.75 * v                                            # forming bonds ~1.5 -> ~2.2 A
    perm = list(range(mh.GetNumAtoms())); rng.shuffle(perm)     # new order: position k holds old atom perm[k]
    inv = {old: k for k, old in enumerate(perm)}
    syms = [mh.GetAtomWithIdx(o).GetSymbol() for o in perm]
    return syms, X[perm], [inv[i] for i in A], [(inv[i], inv[j]) for i, j in fp]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo) / "analysis/espley_xtb_repro"))
    import fragmenter as fr
    fr.COV.setdefault("Si", 1.11)        # Si 1.11 A (Cordero et al. 2008, doi:10.1039/b801115j) if the table lacks Si
    M = pd.read_csv(a.manifest, keep_default_na=False)
    M = M[M.kind == "D1"]
    M["grp"] = M.cell_id + "|" + M.regio
    sib = M[M.groupby("grp").ts_id.transform("size") > 1]
    rng = random.Random(a.seed)
    groups = rng.sample(sorted(sib.grp.unique()), min(a.n, sib.grp.nunique()))
    n_own = n_mir = n_sib = 0; bad = []
    for g in groups:
        rows = sib[sib.grp == g]
        for r in rows.itertuples():
            syms, xyz, A, fp = ts_like(r.mapped_smiles, rng)
            adj, D = fr.bond_matrix(syms, xyz, 1.25)
            assert all(not adj[i, j] for i, j in fp), "forming bonds must be beyond the covalent threshold in the test geometry"
            bonds = sc.product_bonds(adj, A, fp)
            own = sc.perceive(syms, xyz, bonds, r.product_smiles)
            mir = sc.perceive(syms, xyz * np.array([-1.0, 1.0, 1.0]), bonds, r.product_smiles)
            n_own += own["status"] == "match"; n_mir += mir["status"] == "match"
            if own["status"] != "match" or mir["status"] != "match": bad.append((r.ts_id, "own/mirror", own, mir))
            for s in rows.itertuples():
                if s.ts_id == r.ts_id: continue
                o = sc.perceive(syms, xyz, bonds, s.product_smiles)
                n_sib += 1
                if o["status"] != "stereo_mismatch": bad.append((r.ts_id, "vs " + s.ts_id, o))
    print(f"groups {len(groups)}  own match {n_own}  mirror match {n_mir}  sibling comparisons {n_sib}  failures {len(bad)}")
    for b in bad[:10]: print("  FAIL", b)
    # rows without stereocentres pass trivially
    r = M[(M.product_smiles.map(sc.n_centres) == 0)].iloc[0]
    syms, xyz, A, fp = ts_like(r.mapped_smiles, rng)
    adj, _ = fr.bond_matrix(syms, xyz, 1.25)
    assert sc.perceive(syms, xyz, sc.product_bonds(adj, A, fp), r.product_smiles)["status"] == "match"
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
