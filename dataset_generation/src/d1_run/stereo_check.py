#!/usr/bin/env python3
"""stereo_check.py — stage 'stereo': is the TS the diastereomer this manifest row asked for?

  python stereo_check.py --job T00001 [--config config_run.yaml] [--manifest d1_manifest.csv]

Why: every manifest row names ONE diastereomeric TS through the relative configuration written in
its product SMILES (exo/endo on norbornene, cis/trans 3,8-dimethylcyclooctyne, E/Z 2-butene, the
dipole-side C(R1) centre). autodE builds an addition TS from the product side (autodE 1.4.5
reaction.py::locate_transition_state), so the product SMILES selects the TS. This stage checks that
the TS autodE returned really has that configuration, before any single point is spent on it.

How (no QM):
  1. product bond graph on the TS atoms = covalent bonds inside each fragment (repo fragmenter.bond_matrix,
     factor 1.25; fragments = A_idx / B_idx of ts_result.json) + the two forming bonds (formed_pairs_ts)
  2. heavy-atom graph isomorphism (labels: element, attached H count) onto the requested product
  3. TS coordinates are placed on the product template; RDKit reads every stereocentre from 3D
  4. PASS when the perceived isomer equals the requested one or its mirror image (enantiomers have the
     same energy; reactants are achiral or racemic). Products without stereocentres pass trivially.

Writes <job>/stereo_result.json and .done_stereo, or .fail_stereo ("stereo_mismatch: ..." / "graph_mismatch").
A recorded failure is scientific (the row has no TS of the requested configuration from this run); it is
never retried and the row gets no label. D0_replay jobs are skipped (their TS is from Stuyver, Jorner & Coley 2023).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from networkx.algorithms.isomorphism import GraphMatcher
from rdkit import Chem, RDLogger
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
CW, CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW


def canonical(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def mirror(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    for a in m.GetAtoms():
        if a.GetChiralTag() in (CW, CCW):
            a.SetChiralTag(CCW if a.GetChiralTag() == CW else CW)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    return Chem.MolToSmiles(m)


def n_centres(smiles: str) -> int:
    m = Chem.MolFromSmiles(smiles)
    return len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False))


def product_bonds(adj: np.ndarray, A_idx, formed_pairs) -> set:
    """Bonds of the product graph on TS indices: intra-fragment covalent bonds + the forming bonds."""
    A = set(int(i) for i in A_idx)
    n = adj.shape[0]
    bonds = {(i, j) for i in range(n) for j in range(i + 1, n) if adj[i, j] and ((i in A) == (j in A))}
    bonds |= {tuple(sorted((int(i), int(j)))) for i, j in formed_pairs}
    return bonds


def perceive(syms, xyz, bonds, product_smiles: str) -> dict:
    """Stereo isomer realised by the coordinates, on the requested product's graph."""
    req = canonical(product_smiles)
    out = dict(requested=req, requested_mirror=mirror(product_smiles), n_stereocentres=n_centres(product_smiles))
    tm = Chem.AddHs(Chem.MolFromSmiles(product_smiles))
    if tm.GetNumAtoms() != len(syms):
        return dict(out, status="graph_mismatch", detail=f"atoms {len(syms)} vs template {tm.GetNumAtoms()}")
    # heavy graphs with (element, nH) labels
    hx = [i for i, s in enumerate(syms) if s != "H"]
    nbr = {i: set() for i in range(len(syms))}
    for i, j in bonds:
        nbr[i].add(j); nbr[j].add(i)
    Gx = nx.Graph()
    for i in hx:
        Gx.add_node(i, lab=(syms[i], sum(1 for j in nbr[i] if syms[j] == "H")))
    Gx.add_edges_from((i, j) for i, j in bonds if syms[i] != "H" and syms[j] != "H")
    Gt = nx.Graph()
    for a in tm.GetAtoms():
        if a.GetAtomicNum() > 1:
            Gt.add_node(a.GetIdx(), lab=(a.GetSymbol(), sum(1 for b in a.GetNeighbors() if b.GetAtomicNum() == 1)))
    Gt.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in tm.GetBonds()
                      if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1)
    gm = GraphMatcher(Gt, Gx, node_match=lambda a, b: a["lab"] == b["lab"])
    m = next(gm.isomorphisms_iter(), None)              # any isomorphism: automorphisms give the same isomer
    if m is None:
        return dict(out, status="graph_mismatch", detail="TS product graph is not the requested product")
    full = dict(m)
    for t_heavy, x_heavy in m.items():                   # hydrogens: any assignment on the same heavy atom
        th = [b.GetIdx() for b in tm.GetAtomWithIdx(t_heavy).GetNeighbors() if b.GetAtomicNum() == 1]
        xh = sorted(j for j in nbr[x_heavy] if syms[j] == "H")
        full.update(dict(zip(th, xh)))
    if len(full) != tm.GetNumAtoms():
        return dict(out, status="graph_mismatch", detail="hydrogen assignment incomplete")
    Chem.RemoveStereochemistry(tm)
    conf = Chem.Conformer(tm.GetNumAtoms())
    for t, x in full.items():
        conf.SetAtomPosition(t, Point3D(*[float(v) for v in xyz[x]]))
    tm.RemoveAllConformers(); tm.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(tm)
    found = Chem.MolToSmiles(Chem.RemoveHs(tm))
    ok = found in (out["requested"], out["requested_mirror"])
    return dict(out, found=found, status="match" if ok else "stereo_mismatch",
                matched_as=("requested" if found == out["requested"] else "mirror") if ok else None)


def main():
    sys.path.insert(0, str(HERE.parent / "d1_autode_pilot"))
    import pilot_common as pc
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True); ap.add_argument("--config"); ap.add_argument("--manifest")
    a = ap.parse_args()
    cfg = pc.load_config(a.config); job = pc.load_job(a.job, a.manifest); jd = pc.job_dir(cfg, a.job)
    if pc.done(jd, "stereo"):
        print(f"{a.job}: stereo already done"); return
    if not pc.done(jd, "ts"):
        raise SystemExit(f"{a.job}: ts stage not done")
    if str(job["kind"]).startswith("D0"):
        pc.write_json(jd / "stereo_result.json", dict(job_id=a.job, status="skipped_d0"))
        pc.mark_done(jd, "stereo"); return
    fr, _ = pc.import_repo_modules(cfg)
    ts_res = json.loads((jd / "ts_result.json").read_text())
    syms, xyz = pc.read_xyz(jd / "ts.xyz")
    adj, _ = fr.bond_matrix(syms, xyz, cfg["sp_stage"]["covalent_factor"])
    bonds = product_bonds(adj, ts_res["A_idx"], ts_res["formed_pairs_ts"])
    res = dict(job_id=a.job, ts_id=job["ts_id"], **perceive(syms, xyz, bonds, job["product_smiles"]))
    pc.write_json(jd / "stereo_result.json", res)
    if res["status"] != "match":
        pc.mark_fail(jd, "stereo", f"{res['status']}: requested {res['requested']} found {res.get('found', res.get('detail'))}")
        return
    pc.mark_done(jd, "stereo")
    print(f"{a.job}: stereo ok ({res['n_stereocentres']} centres, matched as {res['matched_as']})")


if __name__ == "__main__":
    main()
