"""Per-atom xTB values for the feature reactions of the dataset (stage 5: input of the atom tokens).

  python fu2/atoms.py run <i> <n>     # slice i of n of the X182_d1 reactions -> $D1PAIR_SCRATCH/fu2/atoms/<rxn_id>.npz
  python fu2/atoms.py remap <i> <n>   # convert older-version npz to ATOM_VERSION (symmetry-corrected maps, no xTB)
  python fu2/atoms.py gate            # checks (below) + extension pass rate -> results/fu2/Q_manifest.csv, Q_report.json

Checks of `gate` (names as written in Q_report.json): "Q-a" = the 30 Mulliken / WBO-valence columns of X182_d1
recomputed from the stored per-atom values (within QA_TOL; STOP when more than QA_MAX_FAIL reactions fail); "Q-b" =
charge sums of the five single points equal to the fragment / total charges (within QB_TOL), all values finite;
"Q-c" = every TS atom maps to a reactant atom of the same element, no reacting atom is remapped, and mirror_diag
agrees with sym_remap.

Run with the feature environment (rev 5 venv, jobs/g_env.sh with D1PAIR_PHASE=F; d1_g1.check_env exits 3 otherwise):
  sbatch -p cpu1,cpu2 --cpus-per-task=48 --mem=96G --array=0-3 -J d1fu2_Q --output=/path/to/work/d1_pair/fu2/logs/%x_%A_%a.out \
         --export=ALL,PYENV=venv5,D1PAIR_PHASE=F jobs/g.slurm fu2/atoms.py run @I 4

Per reaction (exactly the xtb_slice.process_one path, values kept per atom):
  g = xtb_slice.ts_fragments(label, "g1", meta)              geometry, label partition, reacting atoms
  5 single points xtb_slice.xtb_sp: gs1 = rel1 (q1), gs2 = rel2 (q2), d1 = fA (q1), d2 = fB (q2), ts = TS (q1 + q2)
  extension on the TS: ext_features.xtb_run(--sp --json) -> parse_json_sp (atomic dipoles; |mu| = norm),
                       ext_features.xtb_run(--vfukui)     -> parse_fukui (f+, f-); self-checks = the parsers' own
TS-order per-atom arrays: q/v_frag from d1 / d2 via posA / posB, q/v_TS from ts, q/v_rel from gs1 / gs2 via the maps.
Atom maps TS -> reactant (inv0 / inv1 = inverse of P.map0 / P.map1): these maps cover HEAVY atoms only, so an H
is mapped through its owner (nearest heavy atom, fragmenter.heavy_graph rule; in the TS restricted to its own fragment):
  * values: q_rel / v_rel of a TS H = mean over the H atoms owned by the mapped reactant heavy atom (H on one heavy atom
    are not distinguishable by the maps; the mean does not depend on an arbitrary choice);
  * the full bijection rel -> TS (used for the covalent edges of the token graph) pairs the owned H atoms of mapped
    heavy atoms in index order (edge set independent of that order while every H bonds only to its owner).
  A reaction whose owned-H counts differ between TS and reactant gets status 'h_map:<...>' and is excluded (reported).
Idempotent: <rid>.npz (ok) or <rid>.fail.json (status) is written atomically; existing files are skipped.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fu2_common as F  # noqa: E402

C = F.C
ATOM_VERSION = "fu2-atoms-3"   # -2: symmetry-corrected maps; -3: reflection-allowed Kabsch
ATOM_VERSION_V1 = "fu2-atoms-1"
OLD_VERSIONS = ("fu2-atoms-1", "fu2-atoms-2")        # converted by convert_v1 (sym_remap on the stored values, no xTB)
REACT = ("dip_a", "dip_mid", "dip_b", "dph_a", "dph_b")
MULLIKEN15 = ([f"mulliken_R_dip_{k}" for k in (0, 1, 2)] + [f"mulliken_R_dph_{k}" for k in (0, 1)]
              + [f"mulliken_TSdip_{k}" for k in (0, 1, 2)] + [f"mulliken_TSdph_{k}" for k in (0, 1)]
              + [f"mulliken_TS_{k}" for k in range(5)])            # = train_ml_single.MULLIKEN15
VALENCE15 = [c.replace("mulliken_", "wbo_valence_") for c in MULLIKEN15]
Q30 = MULLIKEN15 + VALENCE15
_LABELS = _META = None

# ---------------------------------------------------------------- roots of the xTB transition states of stage 4
# `atoms.py root run <i> <n> | root gate | root tokens` (D1PAIR_PHASE=FROOT) = run / gate / tokens.py build with
#   FU2_SCR (atoms / tokens write root), FU2_RES (Q_* / T_* reports), FU2_X182 (reaction ids, global token) and
#   FU2_ATOM_VERSION / FU2_TOKEN_VERSION (unset = fu2-atoms-3 / fu2-tokens-3, else <that>-<tag> with one tag; stage 4: -g2)
#   rebound in this process and in its pool workers (root_bind, _init); the rev 4-6 input roots (G1_ROOT,
#   ESPLEY_LABELS / META / PROF) from the environment (_env_root). fu2_common.py and tokens.py stay unchanged (the
#   roots are rebound at run time) because the training code (not part of this repository) hashes both into every
#   training-unit fingerprint (CODE_FILES).
#   SPLITS stays the one of the pair analysis (read only); S_splits.json is copied byte for byte into FU2_RES (tokens.py reads it
#   there); nothing is converted (OLD_VERSIONS = ()).
#   The plain commands exit 3 when D1PAIR_PHASE=FROOT or an FU2_* variable is set (they would ignore it); tokens.py
#   build itself never reads FU2_* (use `atoms.py root tokens`).
ROOT_USAGE = """D1-G2 (D1PAIR_PHASE=FROOT; FU2_SCR, FU2_RES, FU2_X182 set away from the D1PAIR ones):
  python fu2/atoms.py root run <i> <n>   # run on the FU2_X182 reactions -> $FU2_SCR/atoms/<rxn_id>.npz
  python fu2/atoms.py root gate          # gate -> $FU2_RES/Q_manifest.csv, Q_report.json (+ overrides)
  python fu2/atoms.py root tokens        # tokens.py build -> $FU2_SCR/tokens/<rxn_id>.npz, $FU2_RES/T_manifest.csv,
                                         #   T_report.json"""
FU2_ENV = ("FU2_SCR", "FU2_RES", "FU2_X182", "FU2_ATOM_VERSION", "FU2_TOKEN_VERSION")
ROOT_ENV = ("G1_ROOT", "ESPLEY_LABELS", "ESPLEY_META", "ESPLEY_PROF", "ESPLEY_OUT", "R5_SCRATCH")   # FROOT: may differ
D1PAIR_FU2 = dict(FU2_SCR=F.FU2_SCR, FU2_RES=F.FU2_RES, FU2_X182=F.X182)        # the fu2_common values
ATOM_VERSION_D1PAIR, TOKEN_VERSION_D1PAIR = ATOM_VERSION, "fu2-tokens-3"        # = tokens.TOKEN_VERSION (root tokens)
ROOT = {}                                                  # root_bind: the values in effect (Q_report "overrides")


def same_path(a, b):
    return os.path.realpath(a) == os.path.realpath(b)


def _tag(v, base):
    return "" if v == base else (v[len(base) + 1:] if v.startswith(base + "-") and len(v) > len(base) + 1 else None)


def root_bind():
    """`atoms.py root ...` and its pool workers: exit 3 unless D1PAIR_PHASE=FROOT, FU2_SCR / FU2_RES / FU2_X182 are set
    away from those of the pair analysis (none of its atoms, reports or X182_d1 are read as this run's or overwritten)
    and the versions are <pair-analysis version>[-<tag>] with one tag; then the fu2_common roots (FU2_SCR, FU2_RES,
    ATOMS, TOKENS, UNITS,
    SMOKE, X182; SPLITS kept) and ATOM_VERSION, OLD_VERSIONS = () are rebound in this process -> ROOT."""
    global ATOM_VERSION, OLD_VERSIONS
    e = {k: os.environ.get(k) or None for k in FU2_ENV}
    av, tv = e["FU2_ATOM_VERSION"] or ATOM_VERSION_D1PAIR, e["FU2_TOKEN_VERSION"] or TOKEN_VERSION_D1PAIR
    ta, tt = _tag(av, ATOM_VERSION_D1PAIR), _tag(tv, TOKEN_VERSION_D1PAIR)
    p = {k: Path(os.path.abspath(e[k])) for k in D1PAIR_FU2 if e[k]}
    ph = os.environ.get("D1PAIR_PHASE")
    bad = ([f"D1PAIR_PHASE={ph!r} (need FROOT)"] if ph != "FROOT" else []) \
        + [f"{k} not set" for k in D1PAIR_FU2 if k not in p] \
        + [f"{k} {v} = the D1PAIR one" for k, v in p.items() if same_path(v, D1PAIR_FU2[k])] \
        + ([f"FU2_ATOM_VERSION {av!r} is not {ATOM_VERSION_D1PAIR}[-<tag>]"] if ta is None else []) \
        + ([f"FU2_TOKEN_VERSION {tv!r} is not {TOKEN_VERSION_D1PAIR}[-<tag>]"] if tt is None else []) \
        + ([f"version tags differ: atoms {ta!r}, tokens {tt!r}"] if None not in (ta, tt) and ta != tt else [])
    if bad:
        print(f"STOP: atoms.py root: {'; '.join(bad)}", file=sys.stderr)
        sys.exit(3)
    F.FU2_SCR, F.FU2_RES, F.X182 = p["FU2_SCR"], p["FU2_RES"], p["FU2_X182"]
    F.ATOMS, F.TOKENS, F.UNITS, F.SMOKE = (F.FU2_SCR / n for n in ("atoms", "tokens", "units", "smoke"))
    ATOM_VERSION, OLD_VERSIONS = av, ()
    ROOT.clear()
    ROOT.update(FU2_SCR=str(F.FU2_SCR), FU2_RES=str(F.FU2_RES), FU2_X182=str(F.X182), FU2_ATOM_VERSION=av,
                FU2_TOKEN_VERSION=tv, **{k: os.environ.get(k) for k in ("D1PAIR_PHASE",) + ROOT_ENV[:4]})
    return ROOT


def _plain_guard():
    """the plain commands: exit 3 when D1PAIR_PHASE=FROOT or an FU2_* variable is set (only `atoms.py root ...` uses
    them; fu2_common has no overrides)."""
    s = [k for k in FU2_ENV if os.environ.get(k)] + (["D1PAIR_PHASE=FROOT"] if os.environ.get("D1PAIR_PHASE") == "FROOT"
                                                     else [])
    if s:
        print(f"STOP: {s} set: only `atoms.py root ...` uses them\n{ROOT_USAGE}", file=sys.stderr)
        sys.exit(3)


def _env():
    import d1_g1 as DG
    if ROOT:
        return _env_root(DG)                                  # stage 4: `atoms.py root ...`: input roots elsewhere
    _plain_guard()
    return DG.check_env()                                     # exits 3 unless the feature env + Si entries are active


def _env_root(DG):
    """`atoms.py root ...` (D1PAIR_PHASE=FROOT, after root_bind): d1_g1.check_env with the ROOT_ENV variables allowed
    elsewhere (G1_ROOT = a root in the g1 format, ESPLEY_LABELS / META / PROF = its label rows, A_idx csv and prof links;
    ESPLEY_OUT / R5_SCRATCH are not read here). Every other g_env() value, the Si entries and the rev 4-6 write guard as
    check_env; the modules must have picked up the same roots. Exit 3 otherwise."""
    bad = {k: (os.environ.get(k), v) for k, v in DG.g_env().items() if k not in ROOT_ENV and os.environ.get(k) != v}
    bad.update({k: (None, "set") for k in ROOT_ENV if not os.environ.get(k)})
    if bad:
        print(f"STOP: D1PAIR_PHASE=FROOT environment differs from g_env() outside {ROOT_ENV}: {bad}", file=sys.stderr)
        sys.exit(3)
    import fragmenter as fr
    import r6_partition as RP
    import rev5_common as R5
    import rev6_common as R6
    import xtb_slice as xs
    si = (os.environ.get("D1PAIR_SI_PATCH"), fr.COV.get("Si"), fr.Z.get("Si"), R5.BONDI.get("Si"), R5.GFN2_VALENCE.get("Si"))
    if si != ("1", 1.11, 14, 2.10, 4):
        print(f"STOP: Si element entries not active (site_si/sitecustomize.py): {si}", file=sys.stderr); sys.exit(3)
    E = {k: Path(os.environ[k]) for k in ROOT_ENV}
    same = dict(xtb_slice_g1=(xs.GEOM_ROOT["g1"], "G1_ROOT"), R5_G1_ROOT=(R5.G1_ROOT, "G1_ROOT"),
                xtb_slice_LABELS=(xs.LABELS_PATH, "ESPLEY_LABELS"), R5_LABELS=(R5.LABELS, "ESPLEY_LABELS"),
                xtb_slice_META=(xs.META, "ESPLEY_META"), R5_META=(R5.META, "ESPLEY_META"),
                R5_PROF=(R5.PROF, "ESPLEY_PROF"), r6_partition_PROF=(RP.PROF, "ESPLEY_PROF"),
                R5_SCRATCH=(R5.SCRATCH, "R5_SCRATCH"), R5_XTB_ROOT=(R5.XTB_ROOT, "ESPLEY_OUT"))
    bad = {k: (str(p), str(E[v])) for k, (p, v) in same.items() if Path(p) != E[v]}
    bad.update({k: str(p) for k, p, ok in (("G1_ROOT", E["G1_ROOT"], E["G1_ROOT"].is_dir()),
                                           ("ESPLEY_LABELS", E["ESPLEY_LABELS"], E["ESPLEY_LABELS"].is_file()),
                                           ("ESPLEY_META", E["ESPLEY_META"], E["ESPLEY_META"].is_file()),
                                           ("ESPLEY_PROF", E["ESPLEY_PROF"], E["ESPLEY_PROF"].is_dir()),
                                           ("FU2_X182", F.X182, F.X182.is_file())) if not ok})
    if bad or xs.PARTITION_MODE != "label":
        print(f"STOP: modules not on the FROOT roots / inputs missing: {bad}, partition {xs.PARTITION_MODE}", file=sys.stderr)
        sys.exit(3)
    paths = dict(xtb_slice_g1=xs.GEOM_ROOT["g1"], xtb_slice_g2=xs.GEOM_ROOT["g2"], R5_SCRATCH=R5.SCRATCH,
                 R5_XTB_ROOT=R5.XTB_ROOT, R5_G1_ROOT=R5.G1_ROOT, R6_SCRATCH=R6.SCRATCH, R6_G1_ROOT_R6=R6.G1_ROOT_R6,
                 R6_XTB_R6=R6.XTB_R6)
    for k, p in paths.items():
        C.assert_write_ok(p)
    return {k: str(v) for k, v in paths.items()}


def rxn_ids():
    return sorted(int(r) for r in pd.read_parquet(F.X182, columns=["rxn_id"]).rxn_id)


def labels():
    global _LABELS, _META
    if _LABELS is None:
        import xtb_slice as xs
        _LABELS = {int(d["rxn_id"]): d for d in json.loads(Path(os.environ["ESPLEY_LABELS"]).read_text())}
        _META = xs.load_meta()
    return _LABELS, _META


def owners(syms, xyz, allowed=None):
    """H index -> owner heavy index (nearest heavy atom = fragmenter.heavy_graph); allowed restricts the candidates."""
    import fragmenter as fr
    D = fr.dist_matrix(np.asarray(xyz, dtype=float))
    heavy = [i for i, s in enumerate(syms) if s != "H" and (allowed is None or i in allowed)]
    return {i: min(heavy, key=lambda k: D[i, k]) for i, s in enumerate(syms) if s == "H" and (allowed is None or i in allowed)}


def frag_maps(g):
    """per fragment: TS index -> reactant index (full bijection, H by owner + index order) and TS H -> list of the
    reactant H owned by the mapped heavy atom. Raises ValueError('h_map:...') on an owned-H count mismatch."""
    out = {}
    for name, idx, (rsyms, rxyz), hmap in (("A", g.A_idx, g.rel1, g.P.map0), ("B", g.B_idx, g.rel2, g.P.map1)):
        inv = {int(t): int(r) for r, t in hmap.items()}                 # TS heavy -> reactant heavy
        heavy_ts = [i for i in idx if g.ts_syms[i] != "H"]
        if sorted(inv) != sorted(heavy_ts):
            raise ValueError(f"h_map:{name}_heavy_map_incomplete")
        own_ts = owners(g.ts_syms, g.ts_xyz, allowed=set(idx))
        own_r = owners(rsyms, rxyz)
        by_ts, by_r = {}, {}
        for h, o in own_ts.items():
            by_ts.setdefault(o, []).append(h)
        for h, o in own_r.items():
            by_r.setdefault(o, []).append(h)
        full, hgroup = dict(inv), {}
        for t_heavy, r_heavy in inv.items():
            hs_t, hs_r = sorted(by_ts.get(t_heavy, [])), sorted(by_r.get(r_heavy, []))
            if len(hs_t) != len(hs_r):
                raise ValueError(f"h_map:{name}_owned_H_count_{len(hs_t)}_vs_{len(hs_r)}")
            for ht, hr in zip(hs_t, hs_r):
                full[ht] = hr
                hgroup[ht] = hs_r
        if sorted(full) != sorted(idx) or sorted(full.values()) != list(range(len(rsyms))):
            raise ValueError(f"h_map:{name}_not_a_bijection")
        out[name] = (full, hgroup, own_r)
    return out


# ---------------------------------------------------------------- symmetry-corrected maps
AUTO_MAX = 10_000
RMSD_TIE = 1e-6                                             # A: a candidate must beat the current map by more than this


class AutoLimit(Exception):
    """more than AUTO_MAX automorphisms fixing the reacting atoms (STOP)."""


def kabsch_rmsd(X, Y, reflect=False):
    """RMSD of X onto Y after optimal superposition (Kabsch, Acta Crystallogr. A 32, 922 (1976),
    doi:10.1107/S0567739476001873): proper rotation + translation, or any orthogonal map (reflection allowed;
    reflect=True)."""
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    U, _, Vt = np.linalg.svd(Xc.T @ Yc)
    d = 1.0 if reflect else np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt((((R @ Xc.T).T - Yc) ** 2).sum(1).mean()))


MIRROR_GAIN = 0.1                                           # A: "mirror fit" = reflection lowers the v2 RMSD by > this


def mirror_diag(a):
    """reflection diagnostic (does NOT change the maps): per fragment, the stored (v2) heavy map's Kabsch RMSD with and
    without reflection, and the map the symmetry rule chooses with reflections allowed (min over the same
    automorphisms x {proper, improper}; ties keep the fu2-atoms-1 map), with the q / v_rel changes that choice implies
    (heavy atoms and the H means of their owner groups). The gate uses it as an independent recomputation of the
    sym_remap choice."""
    import fragmenter as fr
    from networkx.algorithms.isomorphism import GraphMatcher
    zsym = {z: s for s, z in fr.Z.items()}
    n = int(a["n"])
    tsZ, tsP, frag = np.asarray(a["ts_Z"]), np.asarray(a["ts_pos"], dtype=float), np.asarray(a["frag"])
    out = {}
    for name, f, Zk, Pk, qk, vk, fixed in (("A", 0, "rel1_Z", "rel1_pos", "q_gs1", "v_gs1", a["r1_dip"]),
                                           ("B", 1, "rel2_Z", "rel2_pos", "q_gs2", "v_gs2", a["r2_dph"])):
        rZ, rP = np.asarray(a[Zk]), np.asarray(a[Pk], dtype=float)
        G, own_r, _, _, _ = fr.heavy_graph([zsym[int(z)] for z in rZ], rP)
        fix = {int(r): k for k, r in enumerate(fixed)}
        for v in G.nodes:
            G.nodes[v]["fix"] = fix.get(v, -1)
        hts = [i for i in range(n) if frag[i] == f and tsZ[i] != 1]
        X = tsP[hts]
        m2 = {i: int(a["rel_idx"][i]) for i in hts}
        m0 = {i: int(a["rel_idx_v1"][i]) for i in hts}
        Y2 = rP[[m2[i] for i in hts]]
        best_r = min(kabsch_rmsd(X, rP[[m0[i] for i in hts]]), kabsch_rmsd(X, rP[[m0[i] for i in hts]], True))
        best = dict(m0)
        nm = lambda p, q: p["lab"] == q["lab"] and p["fix"] == q["fix"]        # noqa: E731
        for sig in GraphMatcher(G, G, node_match=nm).isomorphisms_iter():
            cand = {i: int(sig[m0[i]]) for i in hts}
            Yc = rP[[cand[i] for i in hts]]
            r = min(kabsch_rmsd(X, Yc), kabsch_rmsd(X, Yc, True))
            if r < best_r - RMSD_TIE:
                best_r, best = r, cand
        by_r = {}
        for h, o in own_r.items():
            by_r.setdefault(o, []).append(h)
        ch = [i for i in hts if best[i] != m2[i]]
        dq = [abs(a[qk][best[i]] - a[qk][m2[i]]) for i in ch]
        dv = [abs(a[vk][best[i]] - a[vk][m2[i]]) for i in ch]
        for i in ch:                                        # H means of the owner groups follow their heavy atom
            g_new, g_old = by_r.get(best[i], []), by_r.get(m2[i], [])
            if g_new and g_old:
                dq.append(abs(np.mean(a[qk][g_new]) - np.mean(a[qk][g_old])))
                dv.append(abs(np.mean(a[vk][g_new]) - np.mean(a[vk][g_old])))
        rp, ri = kabsch_rmsd(X, Y2), kabsch_rmsd(X, Y2, True)
        out[name] = dict(rmsd_proper=rp, rmsd_improper=ri, mirror_fit=bool(ri < rp - MIRROR_GAIN), rmsd_O3_choice=best_r,
                         n_heavy_changed_O3=len(ch), dq_max_O3=float(max(dq)) if dq else 0.0,
                         dv_max_O3=float(max(dv)) if dv else 0.0, dq_O3=dq)
    return out


def sym_remap(a):
    """symmetry-corrected maps: for each fragment, enumerate the automorphisms of the reactant heavy-atom graph
    (fragmenter.heavy_graph labels (element, nH)) that fix the reacting atoms (r1_dip for A, r2_dph for B), compose
    each with the stored heavy map and keep the one with the lowest Kabsch RMSD (reflection allowed: min of proper /
    improper superposition) between the TS-fragment and mapped reactant heavy atoms (ties within RMSD_TIE keep the
    stored map). H: the owner rule of frag_maps (mean over the owned H of the -- possibly changed -- mapped heavy atom;
    edge bijection within owner groups). Pure re-indexing of stored xTB values (no xTB).
    Returns the updated arrays + the fu2-atoms-1 values (q_rel_v1, v_rel_v1, rel_idx_v1) and diagnostics."""
    import fragmenter as fr
    from networkx.algorithms.isomorphism import GraphMatcher
    zsym = {z: s for s, z in fr.Z.items()}
    n = int(a["n"])
    tsZ, tsP, frag = np.asarray(a["ts_Z"]), np.asarray(a["ts_pos"], dtype=float), np.asarray(a["frag"])
    # the fu2-atoms-1 (VF2) map and values: stored as *_v1 in fu2-atoms-2 / -3 files, as the main fields in -1 files
    v1 = "rel_idx_v1" in a
    rel_idx_v1 = np.asarray(a["rel_idx_v1"] if v1 else a["rel_idx"]).copy()
    q_rel_v1 = np.asarray(a["q_rel_v1"] if v1 else a["q_rel"], dtype=float).copy()
    v_rel_v1 = np.asarray(a["v_rel_v1"] if v1 else a["v_rel"], dtype=float).copy()
    q_rel, v_rel, rel_idx = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1, dtype=np.int64)
    diag = {}
    for name, f, Zk, Pk, qk, vk, fixed in (("A", 0, "rel1_Z", "rel1_pos", "q_gs1", "v_gs1", a["r1_dip"]),
                                           ("B", 1, "rel2_Z", "rel2_pos", "q_gs2", "v_gs2", a["r2_dph"])):
        rZ, rP = np.asarray(a[Zk]), np.asarray(a[Pk], dtype=float)
        rsyms = [zsym[int(z)] for z in rZ]
        G, own_r, _, _, _ = fr.heavy_graph(rsyms, rP)
        fix = {int(r): k for k, r in enumerate(fixed)}
        for v in G.nodes:
            G.nodes[v]["fix"] = fix.get(v, -1)
        idx = [i for i in range(n) if frag[i] == f]
        hts = [i for i in idx if tsZ[i] != 1]
        m0 = {i: int(rel_idx_v1[i]) for i in hts}
        X = tsP[hts]
        Y0 = rP[[m0[i] for i in hts]]
        rmsd_v1 = kabsch_rmsd(X, Y0)                           # proper-rotation RMSD of the VF2 map (field rmsd_v1)
        # reflection allowed (xTB values are invariant under reflection) -> candidate score =
        # min(proper, improper) Kabsch RMSD; the proper-only choice is kept for the record (n_changed_vs_proper)
        best_rmsd = min(rmsd_v1, kabsch_rmsd(X, Y0, True))
        rmsd_v1_o3, best, n_auto = best_rmsd, dict(m0), 0
        best_p_rmsd, best_p = rmsd_v1, dict(m0)
        nm = lambda p, q: p["lab"] == q["lab"] and p["fix"] == q["fix"]        # noqa: E731
        for sig in GraphMatcher(G, G, node_match=nm).isomorphisms_iter():
            n_auto += 1
            if n_auto > AUTO_MAX:
                raise AutoLimit(f"{name}: more than {AUTO_MAX} automorphisms fixing the reacting atoms")
            cand = {i: int(sig[m0[i]]) for i in hts}
            Yc = rP[[cand[i] for i in hts]]
            rp = kabsch_rmsd(X, Yc)
            r = min(rp, kabsch_rmsd(X, Yc, True))
            if r < best_rmsd - RMSD_TIE:
                best_rmsd, best = r, cand
            if rp < best_p_rmsd - RMSD_TIE:
                best_p_rmsd, best_p = rp, cand
        # H: TS owner within the fragment (TS geometry) -> mapped reactant heavy atom -> its owned H (reactant geometry)
        own_t = owners([zsym[int(z)] for z in tsZ], tsP, allowed=set(idx))
        by_t, by_r = {}, {}
        for h, o in own_t.items():
            by_t.setdefault(o, []).append(h)
        for h, o in own_r.items():
            by_r.setdefault(o, []).append(h)
        for i in hts:
            r = best[i]
            q_rel[i], v_rel[i], rel_idx[i] = a[qk][r], a[vk][r], r
            hs_t, hs_r = sorted(by_t.get(i, [])), sorted(by_r.get(r, []))
            if len(hs_t) != len(hs_r):
                raise ValueError(f"h_map:{name}_owned_H_count_{len(hs_t)}_vs_{len(hs_r)}_after_sym_remap")
            for ht, hr in zip(hs_t, hs_r):
                q_rel[ht], v_rel[ht], rel_idx[ht] = np.mean(a[qk][hs_r]), np.mean(a[vk][hs_r]), hr
        if sorted(rel_idx[idx].tolist()) != list(range(len(rZ))):
            raise ValueError(f"h_map:{name}_not_a_bijection_after_sym_remap")
        diag[name] = dict(n_auto=n_auto, rmsd_v1=rmsd_v1, rmsd_v1_o3=rmsd_v1_o3, rmsd_v2=best_rmsd,
                          rmsd_proper_choice=best_p_rmsd, n_changed=int(sum(best[i] != m0[i] for i in hts)),
                          n_changed_vs_proper=int(sum(best[i] != best_p[i] for i in hts)))
    # the covalent edges must not change (automorphisms preserve the reactant bonds)
    bonds = set()
    for f, Zk, Pk in ((0, "rel1_Z", "rel1_pos"), (1, "rel2_Z", "rel2_pos")):
        rsyms = [zsym[int(z)] for z in a[Zk]]
        adj, _ = fr.bond_matrix(rsyms, np.asarray(a[Pk], dtype=float))
        inv = {int(rel_idx[i]): i for i in range(n) if frag[i] == f}
        for u, v in zip(*np.nonzero(np.triu(adj, 1))):
            bonds.add(tuple(sorted((inv[int(u)], inv[int(v)]))))
    if bonds != {tuple(map(int, b)) for b in a["bonds"]}:
        raise ValueError("h_map:covalent_edges_changed_after_sym_remap")
    pair = lambda k: np.array([diag["A"][k], diag["B"][k]])  # noqa: E731
    return dict(q_rel=q_rel, v_rel=v_rel, rel_idx=rel_idx, q_rel_v1=q_rel_v1, v_rel_v1=v_rel_v1, rel_idx_v1=rel_idx_v1,
                n_auto=pair("n_auto"), rmsd_v1=pair("rmsd_v1"), rmsd_v1_o3=pair("rmsd_v1_o3"), rmsd_v2=pair("rmsd_v2"),
                rmsd_proper_choice=pair("rmsd_proper_choice"), n_changed=pair("n_changed"),
                n_changed_vs_proper=pair("n_changed_vs_proper"), atom_version=np.array([ATOM_VERSION]))


def compute(rid):
    """one reaction -> dict of arrays (TS order unless named otherwise) + status fields; raises on failure."""
    import ext_features as ef
    import fragmenter as fr
    import xtb_slice as xs
    lab, meta = labels()
    label = lab[rid]
    q1, q2 = int(label.get("charge1", 0) or 0), int(label.get("charge2", 0) or 0)
    g = xs.ts_fragments(label, "g1", meta)
    if isinstance(g, str):
        raise ValueError(f"ts_fragments:{g}")
    maps = frag_maps(g)
    T = {"gs1": xs.xtb_sp(*g.rel1, q1), "gs2": xs.xtb_sp(*g.rel2, q2),
         "d1": xs.xtb_sp(*g.fA, q1), "d2": xs.xtb_sp(*g.fB, q2), "ts": xs.xtb_sp(g.ts_syms, g.ts_xyz, q1 + q2)}
    n = len(g.ts_syms)
    frag = np.array([0 if i in g.P.A else 1 for i in range(n)], dtype=np.int8)
    rel_idx = np.full(n, -1, dtype=np.int64)                 # bijection TS -> own reactant index
    q_rel, v_rel = np.full(n, np.nan), np.full(n, np.nan)
    q_frag, v_frag = np.full(n, np.nan), np.full(n, np.nan)
    for name, sp_r, sp_f, pos in (("A", "gs1", "d1", g.posA), ("B", "gs2", "d2", g.posB)):
        full, hgroup, _ = maps[name]
        for i, r in full.items():
            rel_idx[i] = r
            if i in hgroup:                                   # H: mean over the owned H of the mapped heavy atom
                q_rel[i] = float(np.mean(T[sp_r]["charges"][hgroup[i]]))
                v_rel[i] = float(np.mean(T[sp_r]["valence"][hgroup[i]]))
            else:
                q_rel[i], v_rel[i] = T[sp_r]["charges"][r], T[sp_r]["valence"][r]
            q_frag[i], v_frag[i] = T[sp_f]["charges"][pos[i]], T[sp_f]["valence"][pos[i]]
    react = np.array([g.dip_a, g.dip_mid, g.dip_b, g.dph_a, g.dph_b], dtype=np.int64)
    # covalent bonds of the two reactants (bond_matrix, FACTOR 1.25) in TS numbering
    bonds = []
    for name, (rs, rx) in (("A", g.rel1), ("B", g.rel2)):
        inv_full = {r: t for t, r in maps[name][0].items()}
        adj, _ = fr.bond_matrix(rs, rx)
        own_r = maps[name][2]
        for h, o in own_r.items():                            # the within-owner H order is then irrelevant for edges
            nb = np.flatnonzero(adj[h])
            if len(nb) != 1 or int(nb[0]) != o:
                raise ValueError(f"h_map:{name}_H{h}_bonds_{nb.tolist()}_owner_{o}")
        for u, v in zip(*np.nonzero(np.triu(adj, 1))):
            a, b = inv_full[int(u)], inv_full[int(v)]
            bonds.append((min(a, b), max(a, b)))
    formed = np.array([tuple(sorted(p)) for p in g.pairs], dtype=np.int64)
    # extension: TS --sp --json (atomic dipoles) and --vfukui (f+, f-), with the parsers' self-checks
    ext = dict(ext_ok=False, ext_reason="", mu=np.full((n, 3), np.nan), fk=np.full((n, 3), np.nan),
               q_json_maxdiff=np.nan, dip_check=np.nan)
    for attempt in (1, 2):                                   # an xtb timeout / signal-killed run is retried once
        try:
            out, files = ef.xtb_run(g.ts_syms, g.ts_xyz, q1 + q2, ["--sp", "--json"], keep=("xtbout.json", "charges"))
            js = ef.parse_json_sp(out, files, g.ts_syms, g.ts_xyz, q1 + q2, "ts:json")
            fk = ef.parse_fukui(ef.xtb_run(g.ts_syms, g.ts_xyz, q1 + q2, ["--vfukui"])[0], g.ts_syms, "ts:vfukui")
            qd = float(np.abs(js["q"] - T["ts"]["charges"]).max())  # json-run charges vs the ts single point (same calc)
            if not qd <= ef.TOL_Q_JSON:
                raise ef.ParseError(f"ts: --sp --json charges differ from xtb_sp ts charges by {qd:.1e} e")
            if not (np.all(np.isfinite(js["mu"])) and np.all(np.isfinite(fk))):
                raise ef.BlockFail("nonfinite_ext")
            ext.update(ext_ok=True, ext_reason="", mu=np.asarray(js["mu"], dtype=float), fk=np.asarray(fk, dtype=float),
                       q_json_maxdiff=float(js["q_json_maxdiff"]), dip_check=float(js["dip_check"]))
            break
        except OSError:
            raise
        except Exception as e:                               # noqa: BLE001 — only the extension values are lost
            ext["ext_reason"] = (str(e) if isinstance(e, ef.BlockFail) else f"error:{type(e).__name__}:{e}")[:200]
            if not (ext["ext_reason"].startswith("xtb_timeout") or ":exit-" in ext["ext_reason"]):
                break
    if ext["ext_reason"].startswith("xtb_timeout") or ":exit-" in ext["ext_reason"]:
        raise RetryableError(f"ext_infra:{ext['ext_reason']}")
    arrs = dict(
        rxn_id=rid, n=n, q1=q1, q2=q2, ts_Z=np.array([fr.Z[s] for s in g.ts_syms], dtype=np.int64),
        ts_pos=np.asarray(g.ts_xyz, dtype=float), frag=frag, A_idx=np.array(g.A_idx), B_idx=np.array(g.B_idx),
        react=react, r1_dip=np.array(g.r1_dip), r2_dph=np.array(g.r2_dph), formed=formed,
        bonds=np.array(sorted(set(bonds)), dtype=np.int64).reshape(-1, 2), n_bonds_rel=np.array([len(bonds)]),
        rel1_Z=np.array([fr.Z[s] for s in g.rel1[0]]), rel1_pos=np.asarray(g.rel1[1], dtype=float),
        rel2_Z=np.array([fr.Z[s] for s in g.rel2[0]]), rel2_pos=np.asarray(g.rel2[1], dtype=float), rel_idx=rel_idx,
        **{f"q_{k}": np.asarray(T[k]["charges"], dtype=float) for k in T},
        **{f"v_{k}": np.asarray(T[k]["valence"], dtype=float) for k in T},
        **{f"e_{k}": np.array([T[k]["total"]]) for k in T},
        q_rel=q_rel, v_rel=v_rel, q_frag=q_frag, v_frag=v_frag, q_TS=np.asarray(T["ts"]["charges"], dtype=float),
        v_TS=np.asarray(T["ts"]["valence"], dtype=float), mu_vec=ext["mu"], mu_abs=np.linalg.norm(ext["mu"], axis=1),
        fk=ext["fk"], ext_ok=np.array([ext["ext_ok"]]), ext_reason=np.array([ext["ext_reason"]]),
        q_json_maxdiff=np.array([ext["q_json_maxdiff"]]), dip_check=np.array([ext["dip_check"]]),
        atom_version=np.array([ATOM_VERSION]))
    arrs.update(sym_remap(arrs))                             # symmetry-corrected maps (same function as convert_v1)
    return arrs


def convert_v1(rid, root):
    """older-version npz (OLD_VERSIONS) -> ATOM_VERSION in place (sym_remap on the stored values; no xTB). An h_map
    failure moves the old file to <rid>.v1.npz and writes <rid>.fail.json; AutoLimit propagates (STOP)."""
    ok = root / f"{rid}.npz"
    a = dict(np.load(ok))
    try:
        a.update(sym_remap(a))
    except ValueError as e:
        if not str(e).startswith("h_map:"):
            raise
        F.write_json(root / f"{rid}.fail.json", dict(rxn_id=rid, status=f"ValueError:{e}", atom_version=ATOM_VERSION,
                                                     host=os.uname().nodename))   # record first, then move
        os.replace(ok, root / f"{rid}.v1.npz")
        return f"ValueError:{e}"
    save_npz(ok, a)
    ch = int(a["n_changed"].sum())
    return "remapped" + (f" ({ch} heavy atoms changed)" if ch else "")


def save_npz(path, arrs):
    F.assert_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
    os.close(fd)
    try:
        np.savez(tmp, **arrs)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class RetryableError(Exception):
    """infrastructure-type failure (xtb timeout / killed): recorded in <rid>.err.json, never cached, retried on rerun."""


def is_cached(rid, root):
    """True when <rid>.npz or <rid>.fail.json exists AND was written by this ATOM_VERSION (else it is recomputed)."""
    ok, fail = root / f"{rid}.npz", root / f"{rid}.fail.json"
    if ok.is_file():
        with np.load(ok) as z:
            return str(z["atom_version"][0]) == ATOM_VERSION
    if fail.is_file():
        return json.loads(fail.read_text()).get("atom_version") == ATOM_VERSION
    return False


def one(rid, root=None, convert_only=False):
    """compute one reaction. Cached: <rid>.npz (ok) or <rid>.fail.json for the expected per-reaction statuses only
    (ValueError 'ts_fragments:...' / 'h_map:...'). Any other exception -> <rid>.err.json (not cached, retried).
    An npz of an older version (OLD_VERSIONS) is converted (convert_v1, no xTB); convert_only=True never runs xTB."""
    root = Path(root) if root else F.ATOMS
    ok, fail, err = root / f"{rid}.npz", root / f"{rid}.fail.json", root / f"{rid}.err.json"
    if is_cached(rid, root):
        return rid, "cached", 0.0
    t0 = time.time()
    if ok.is_file():
        with np.load(ok) as z:
            ver = str(z["atom_version"][0])
        if ver in OLD_VERSIONS:
            return rid, convert_v1(rid, root), time.time() - t0
    if convert_only:
        return rid, "skipped_no_v1_file", 0.0
    try:
        arrs = compute(rid)
    except (OSError, AutoLimit):                                 # AutoLimit = STOP (cmd_run exits 3)
        raise                                                    # missing binary / disk problem: not a result, not cached
    except Exception as e:                                       # noqa: BLE001 — per-rxn status, recorded
        st = f"{type(e).__name__}:{str(e)[:160]}"
        expected = isinstance(e, ValueError) and str(e).startswith(("ts_fragments:", "h_map:"))
        F.write_json(fail if expected else err, dict(rxn_id=rid, status=st, traceback=traceback.format_exc()[-2000:],
                                                     atom_version=ATOM_VERSION, host=os.uname().nodename))
        return rid, st if expected else "err:" + st, time.time() - t0
    save_npz(ok, arrs)
    for p in (fail, err):
        if p.is_file():
            p.unlink()
    return rid, "ok" + ("" if bool(arrs["ext_ok"][0]) else " (ext: " + str(arrs["ext_reason"][0])[:60] + ")"), time.time() - t0


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if os.environ.get("D1PAIR_PHASE") == "FROOT":
        root_bind()                                           # pool worker of `atoms.py root run`: the parent's roots
    labels()


def cmd_run(i, n, convert_only=False):
    _env()
    ids = rxn_ids()[int(i)::int(n)]
    todo = [r for r in ids if not is_cached(r, F.ATOMS)]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    print(f"[Q {'remap' if convert_only else 'run'} {i}/{n}] {len(ids)} rxns, {len(todo)} to do, {workers} workers",
          flush=True)
    if not todo:
        return 0
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    cnt = Counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        futs = [ex.submit(one, r, None, convert_only) for r in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                rid, st, dt = fu.result()
            except Exception as e:                               # OSError (disk / binary) or a dead worker: stop now
                print(f"STOP: worker error {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                ex.shutdown(wait=True, cancel_futures=True)
                return 3
            cnt[st.split(":")[0].split(" ")[0]] += 1
            if not st.startswith(("ok", "remapped", "cached")) or k % 500 == 0:
                print(f"  {rid}: {st} ({dt:.0f} s)  [{k}/{len(todo)}] {dict(cnt)}", flush=True)
    print(f"[Q {i}/{n}] done {dict(cnt)}", flush=True)
    return 0


def cmd_smoke(k=24):
    """k reactions spread over the list -> $FU2_SCR/atoms_smoke (never read by the gate or tokens.py), "Q-a" / "Q-b"
    on them; exit 3 when a computed reaction fails "Q-a" or "Q-b", or more than 2 of the k fail to compute (the full
    run waits on this job, afterok)."""
    _env()
    ids = rxn_ids()
    pick = [ids[j] for j in np.linspace(0, len(ids) - 1, int(k)).round().astype(int)]
    root = F.FU2_SCR / "atoms_smoke"
    import shutil
    if root.exists():
        shutil.rmtree(root)                                   # always recompute with the current code
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        res = list(ex.map(one, pick, [root] * len(pick)))
    X = pd.read_parquet(F.X182, columns=["rxn_id"] + Q30).set_index("rxn_id")
    n_fail, bad = 0, []
    for rid, st, dt in res:
        p = root / f"{rid}.npz"
        if not p.is_file():
            n_fail += 1
            fe = root / f'{rid}.fail.json' if (root / f'{rid}.fail.json').is_file() else root / f'{rid}.err.json'
            print(f"  {rid}: FAIL {json.loads(fe.read_text())['status']}")
            continue
        a = dict(np.load(p))
        q30, q30t = recompute_q30(a), recompute_q30_ts(a)
        qa = max(max(abs(q30[c] - float(X.at[rid, c])), abs(q30t[c] - float(X.at[rid, c]))) for c in Q30)
        qb = max(abs(float(a[f"q_{s}"].sum()) - q) for s, q in (("gs1", a["q1"]), ("gs2", a["q2"]), ("d1", a["q1"]),
                                                                 ("d2", a["q2"]), ("ts", a["q1"] + a["q2"])))
        hsum = abs(float(a["q_rel"][a["frag"] == 0].sum()) - float(a["q_gs1"].sum()))   # H mean map keeps the A total
        # consistency: the stored npz of this reaction (converted if older) must give the same maps / values
        conv = "n/a"
        v1p = F.ATOMS / f"{rid}.npz"
        if v1p.is_file():
            b = dict(np.load(v1p))
            if str(b["atom_version"][0]) in OLD_VERSIONS:
                b.update(sym_remap(b))
            same = all(np.array_equal(a[k], b[k]) for k in ("rel_idx", "q_rel", "v_rel", "n_changed"))
            conv = "same" if same else "DIFFERENT"
            if not same:
                bad.append(rid)
        print(f"  {rid}: {st} ({dt:.0f} s) n={int(a['n'])} Q-a {qa:.1e} Q-b {qb:.1e} ext {bool(a['ext_ok'][0])} "
              f"|mu| {np.nanmax(a['mu_abs']):.3f} f+ {np.nanmax(a['fk'][:, 0]):.3f} bonds {len(a['bonds'])} "
              f"sum q_rel(A) - sum q_gs1 {hsum:.1e} | F1 auto {a['n_auto'].tolist()} changed {a['n_changed'].tolist()} "
              f"rmsd {np.round(a['rmsd_v1'], 4).tolist()} -> {np.round(a['rmsd_v2'], 4).tolist()} max|dq_rel| "
              f"{np.abs(a['q_rel'] - a['q_rel_v1']).max():.3f} v1-conversion {conv}")
        if qa > F.QA_TOL or qb > F.QB_TOL:
            bad.append(rid)
    print(f"[Q smoke] {len(pick)} rxns, {n_fail} compute failures, Q-a / Q-b failures {bad}")
    return 3 if (bad or n_fail > 2) else 0


# ---------------------------------------------------------------- gate ("Q-a", "Q-b", "Q-c")
def recompute_q30(a):
    """the 30 process_one columns from the stored per-atom values (same indices as xtb_slice.process_one)."""
    A, B = list(a["A_idx"]), list(a["B_idx"])
    posA, posB = {t: k for k, t in enumerate(A)}, {t: k for k, t in enumerate(B)}
    ts_dip, ts_dph = list(a["react"][:3]), list(a["react"][3:])
    row = {}
    for k, i in enumerate(a["r1_dip"]):
        row[f"mulliken_R_dip_{k}"], row[f"wbo_valence_R_dip_{k}"] = a["q_gs1"][i], a["v_gs1"][i]
    for k, i in enumerate(a["r2_dph"]):
        row[f"mulliken_R_dph_{k}"], row[f"wbo_valence_R_dph_{k}"] = a["q_gs2"][i], a["v_gs2"][i]
    for k, i in enumerate(ts_dip):
        row[f"mulliken_TSdip_{k}"], row[f"wbo_valence_TSdip_{k}"] = a["q_d1"][posA[i]], a["v_d1"][posA[i]]
    for k, i in enumerate(ts_dph):
        row[f"mulliken_TSdph_{k}"], row[f"wbo_valence_TSdph_{k}"] = a["q_d2"][posB[i]], a["v_d2"][posB[i]]
    for k, i in enumerate(ts_dip + ts_dph):
        row[f"mulliken_TS_{k}"], row[f"wbo_valence_TS_{k}"] = a["q_ts"][i], a["v_ts"][i]
    return {c: float(row[c]) for c in Q30}


def recompute_q30_ts(a):
    """the same 30 columns from the TS-order arrays the tokens use (q/v_rel, q/v_frag, q/v_TS; reacting atoms are heavy,
    so q/v_rel there is the mapped reactant atom's own value)."""
    ts_dip, ts_dph = list(a["react"][:3]), list(a["react"][3:])
    row = {}
    for pre, idx, src in (("R_dip", ts_dip, "rel"), ("R_dph", ts_dph, "rel"), ("TSdip", ts_dip, "frag"),
                          ("TSdph", ts_dph, "frag"), ("TS", ts_dip + ts_dph, "TS")):
        for k, i in enumerate(idx):
            row[f"mulliken_{pre}_{k}"], row[f"wbo_valence_{pre}_{k}"] = a[f"q_{src}"][i], a[f"v_{src}"][i]
    return {c: float(row[c]) for c in Q30}


def cmd_gate():
    if not ROOT:
        _plain_guard()
    ids = rxn_ids()
    X = pd.read_parquet(F.X182, columns=["rxn_id"] + Q30).set_index("rxn_id")
    rows, n_missing, qc_vals, mirror_vals = [], 0, [], []
    for rid in ids:
        ok, fail, err = F.ATOMS / f"{rid}.npz", F.ATOMS / f"{rid}.fail.json", F.ATOMS / f"{rid}.err.json"
        if (ok.is_file() or fail.is_file()) and not is_cached(rid, F.ATOMS):
            n_missing += 1                                      # written by another ATOM_VERSION: recompute first
            rows.append(dict(rxn_id=rid, status="stale_version"))
            continue
        if ok.is_file():
            a = dict(np.load(ok))
            r = dict(rxn_id=rid, n_atoms=int(a["n"]), status="ok", sha256=F.sha256(ok), ext_ok=bool(a["ext_ok"][0]),
                     ext_reason=str(a["ext_reason"][0]))
            q30, q30t = recompute_q30(a), recompute_q30_ts(a)
            r["qa_maxdiff"] = float(max(abs(q30[c] - float(X.at[rid, c])) for c in Q30))
            r["qa_ts_maxdiff"] = float(max(abs(q30t[c] - float(X.at[rid, c])) for c in Q30))
            r["qa_ok"] = bool(r["qa_maxdiff"] <= F.QA_TOL and r["qa_ts_maxdiff"] <= F.QA_TOL)
            sums = dict(gs1=(a["q_gs1"].sum(), a["q1"]), gs2=(a["q_gs2"].sum(), a["q2"]), d1=(a["q_d1"].sum(), a["q1"]),
                        d2=(a["q_d2"].sum(), a["q2"]), ts=(a["q_ts"].sum(), a["q1"] + a["q2"]))
            r["qb_maxdiff"] = float(max(abs(float(s) - float(q)) for s, q in sums.values()))
            fin = all(np.all(np.isfinite(a[k])) for k in ("q_gs1", "q_gs2", "q_d1", "q_d2", "q_ts", "v_gs1", "v_gs2",
                                                           "v_d1", "v_d2", "v_ts", "q_rel", "v_rel", "q_frag", "v_frag"))
            fin_ext = (not r["ext_ok"]) or (np.all(np.isfinite(a["mu_abs"])) and np.all(np.isfinite(a["fk"])))
            r["qb_ok"] = bool(r["qb_maxdiff"] <= F.QB_TOL and fin and fin_ext)
            r["n_bonds"] = int(len(a["bonds"]))
            # "Q-c": element identity of every TS atom and its mapped reactant atom; map changes vs v1
            frag, ri = a["frag"], a["rel_idx"]
            zr = np.where(frag == 0, a["rel1_Z"][np.where(frag == 0, ri, 0)], a["rel2_Z"][np.where(frag == 1, ri, 0)])
            r["qc_z_mismatch"] = int((zr != a["ts_Z"]).sum())
            dq, dv = np.abs(a["q_rel"] - a["q_rel_v1"]), np.abs(a["v_rel"] - a["v_rel_v1"])
            r["qc_n_heavy_changed"] = int(a["n_changed"].sum())
            r["qc_n_atoms_value_changed"] = int(((dq > 0) | (dv > 0)).sum())
            r["qc_dq_max"], r["qc_dv_max"] = float(dq.max()), float(dv.max())
            r["qc_n_auto_A"], r["qc_n_auto_B"] = int(a["n_auto"][0]), int(a["n_auto"][1])
            for k, nm in enumerate("AB"):
                r[f"qc_rmsd_{nm}_v1"], r[f"qc_rmsd_{nm}_v2"] = float(a["rmsd_v1_o3"][k]), float(a["rmsd_v2"][k])  # both O(3)
                r[f"qc_rmsd_{nm}_v1_proper"] = float(a["rmsd_v1"][k])
                r[f"qc_changed_vs_proper_{nm}"] = int(a["n_changed_vs_proper"][k])
            ch = a["rel_idx"] != a["rel_idx_v1"]                     # atoms whose MAPPING changed (heavy + H)
            r["qc_n_atoms_map_changed"] = int(ch.sum())
            r["qc_react_remapped"] = int((a["rel_idx"][a["react"]] != a["rel_idx_v1"][a["react"]]).sum())
            qc_vals.append((dq[ch], dv[ch]))
            md = mirror_diag(a)                                      # reflection diagnostic (maps unchanged)
            for nm in "AB":
                r[f"qc_mirror_fit_{nm}"] = md[nm]["mirror_fit"]
                r[f"qc_rmsd_{nm}_improper"] = md[nm]["rmsd_improper"]
                r[f"qc_O3_changed_{nm}"] = md[nm]["n_heavy_changed_O3"]
                r[f"qc_O3_dq_max_{nm}"], r[f"qc_O3_dv_max_{nm}"] = md[nm]["dq_max_O3"], md[nm]["dv_max_O3"]
            mirror_vals.extend(md["A"]["dq_O3"] + md["B"]["dq_O3"])
        elif fail.is_file() or err.is_file():                  # err = retryable, still failing after the reruns
            st = json.loads((fail if fail.is_file() else err).read_text())["status"]
            r = dict(rxn_id=rid, n_atoms=np.nan, status=st if fail.is_file() else "err:" + st, sha256="", ext_ok=False,
                     ext_reason="", qa_maxdiff=np.nan, qa_ok=False, qb_maxdiff=np.nan, qb_ok=False, n_bonds=np.nan)
        else:
            n_missing += 1
            r = dict(rxn_id=rid, n_atoms=np.nan, status="missing", sha256="", ext_ok=False, ext_reason="",
                     qa_maxdiff=np.nan, qa_ok=False, qb_maxdiff=np.nan, qb_ok=False, n_bonds=np.nan)
        rows.append(r)
    M = pd.DataFrame(rows)
    if n_missing:
        print(f"GATE: {n_missing} reactions have neither an npz nor a fail record (Q run incomplete)", file=sys.stderr)
        return 2
    okr = M[M.status == "ok"]
    n_qa_fail = int((~M.qa_ok).sum())                         # incl. failed computations (no values -> not reproduced)
    n_qa_repro = int((~okr.qa_ok).sum())                      # computed but not reproduced
    qb_bad = okr[~okr.qb_ok]
    good = okr[okr.qa_ok & okr.qb_ok]
    ext_rate = float(good.ext_ok.mean()) if len(good) else 0.0  # pass rate over the reproduced reactions
    ext_used = bool(ext_rate >= F.EXT_MIN_PASS)
    # extension: when used, only reactions that passed its self-checks are used; below 99 % pass rate it is dropped
    M["use"] = M.qa_ok & M.qb_ok & (M.ext_ok | (not ext_used))
    F.write_atomic(F.FU2_RES / "Q_manifest.csv", lambda t: M.to_csv(t, index=False))
    rep = dict(n_target=len(ids), n_ok=int(len(okr)), n_compute_fail=int((M.status != "ok").sum()),
               n_qa_not_reproduced=n_qa_repro, n_excluded_ext_fail=int((M.qa_ok & M.qb_ok & ~M.ext_ok).sum()) if ext_used else 0,
               qa_ts_maxdiff_max=float(okr.qa_ts_maxdiff.max()) if len(okr) else None,
               fail_reasons=Counter(s.split(":")[0] + ":" + s.split(":")[1] if ":" in s else s
                                    for s in M.status[M.status != "ok"]).most_common(),
               qa_tol=F.QA_TOL, qa_maxdiff_max=float(okr.qa_maxdiff.max()) if len(okr) else None,
               n_qa_fail=n_qa_fail, qa_max_fail=F.QA_MAX_FAIL, qb_tol=F.QB_TOL, n_qb_fail=int(len(qb_bad)),
               qb_maxdiff_max=float(okr.qb_maxdiff.max()) if len(okr) else None,
               ext_pass_rate=ext_rate, ext_min_pass=F.EXT_MIN_PASS, ext_used=ext_used,
               ext_fail_reasons=Counter(okr.ext_reason[~okr.ext_ok].str.slice(0, 60)).most_common(10),
               n_use=int(M.use.sum()), excluded=M.loc[~M.use, "rxn_id"].astype(int).tolist(),
               n_atoms=dict(min=float(okr.n_atoms.min()), median=float(okr.n_atoms.median()), max=float(okr.n_atoms.max())),
               manifest_sha256=F.sha256(F.FU2_RES / "Q_manifest.csv"), atom_version=ATOM_VERSION,
               h_map_rule="heavy maps: P.map0 / map1 corrected for reactant symmetry (Q_c rule); H mapped through its owner heavy atom; q/v_rel of an H = mean over the owned H of the mapped "
                          "reactant heavy atom; bijection for edges = owned H in index order (spec gap: maps are heavy-only)")
    # ---- "Q-c": element identity, remapped reacting atoms, mirror_diag vs sym_remap
    dq_all = np.concatenate([x[0] for x in qc_vals]) if qc_vals else np.zeros(0)
    dv_all = np.concatenate([x[1] for x in qc_vals]) if qc_vals else np.zeros(0)
    qd = lambda v: (dict(n=int(len(v)), median=float(np.median(v)), p90=float(np.quantile(v, 0.9)),   # noqa: E731
                         p99=float(np.quantile(v, 0.99)), max=float(v.max())) if len(v) else dict(n=0))
    rm = {}
    for nm in "AB":
        v1, v2 = okr[f"qc_rmsd_{nm}_v1"].to_numpy(float), okr[f"qc_rmsd_{nm}_v2"].to_numpy(float)
        gain = (v1 - v2)[v2 < v1 - RMSD_TIE]
        mf = okr[f"qc_mirror_fit_{nm}"].astype(bool)
        rm[nm] = dict(v1=dict(median=float(np.median(v1)), p99=float(np.quantile(v1, 0.99)), max=float(v1.max())),
                      v2=dict(median=float(np.median(v2)), p99=float(np.quantile(v2, 0.99)), max=float(v2.max())),
                      n_fragments_changed=int((okr[f"qc_rmsd_{nm}_v1"] - okr[f"qc_rmsd_{nm}_v2"] > RMSD_TIE).sum()),
                      gain_A=dict(n_gt_0p01=int((gain > 0.01).sum()), n_gt_0p1=int((gain > 0.1).sum()),
                                  n_gt_0p5=int((gain > 0.5).sum()), median=float(np.median(gain)) if len(gain) else 0.0),
                      n_v2_gt_1A=int((v2 > 1.0).sum()), n_worse=int((v2 > v1 + 1e-12).sum()),
                      v1_proper_rmsd=dict(median=float(okr[f"qc_rmsd_{nm}_v1_proper"].median()),
                                          n_gt_1A=int((okr[f"qc_rmsd_{nm}_v1_proper"] > 1.0).sum())),
                      vs_proper_rule=dict(n_fragments_differ=int((okr[f"qc_changed_vs_proper_{nm}"] > 0).sum()),
                                          n_heavy_atoms_differ=int(okr[f"qc_changed_vs_proper_{nm}"].sum())),
                      mirror=dict(n_mirror_fit=int(mf.sum()), n_mirror_fit_with_symmetry=int((mf & (okr[f"qc_n_auto_{nm}"] > 1)).sum()),
                                  n_map_would_change_O3=int((okr[f"qc_O3_changed_{nm}"] > 0).sum()),
                                  dq_max_O3=float(okr[f"qc_O3_dq_max_{nm}"].max()),
                                  dv_max_O3=float(okr[f"qc_O3_dv_max_{nm}"].max())))
    mirror_all = np.asarray(mirror_vals, dtype=float)
    rep["Q_c"] = dict(z_mismatch_atoms=int(okr.qc_z_mismatch.sum()), z_mismatch_reactions=int((okr.qc_z_mismatch > 0).sum()),
                      react_atoms_remapped=int(okr.qc_react_remapped.sum()),
                      n_reactions_map_changed=int((okr.qc_n_atoms_map_changed > 0).sum()),
                      n_heavy_atoms_changed=int(okr.qc_n_heavy_changed.sum()),
                      n_atoms_map_changed=int(okr.qc_n_atoms_map_changed.sum()),
                      n_atoms_value_changed=int(okr.qc_n_atoms_value_changed.sum()),
                      abs_dq_dist_change_map_changed_atoms=qd(dq_all), abs_dv_dist_change_map_changed_atoms=qd(dv_all),
                      rmsd_heavy_A=rm["A"], rmsd_heavy_B=rm["B"],
                      n_auto_max=dict(A=int(okr.qc_n_auto_A.max()), B=int(okr.qc_n_auto_B.max())), auto_max=AUTO_MAX,
                      rule="automorphisms of the reactant heavy graph (fragmenter labels) fixing the reacting atoms; "
                           "lowest Kabsch RMSD (heavy atoms) to the TS fragment with reflection allowed, i.e. min over "
                           "proper / improper superposition (user decision 2026-10-21, fu2-atoms-3); ties within 1e-6 A "
                           "keep the stored VF2 map. RMSDs v1 / v2 are both O(3); vs_proper_rule = the fu2-atoms-2 rule",
                      mirror_diag=dict(note="self-check: mirror_diag recomputes the O(3) choice independently; "
                                            "n_map_would_change_O3 must be 0. mirror_fit = the stored map superposes "
                                            f"> {MIRROR_GAIN} A better with reflection (a mirror-image match)",
                                       abs_dq_rel_change_if_O3=qd(mirror_all)))
    n_o3_mismatch = rm["A"]["mirror"]["n_map_would_change_O3"] + rm["B"]["mirror"]["n_map_would_change_O3"]
    rep["stop"] = bool(n_qa_fail > F.QA_MAX_FAIL or len(qb_bad) > 0 or rep["Q_c"]["z_mismatch_atoms"] > 0
                       or rep["Q_c"]["react_atoms_remapped"] > 0 or n_o3_mismatch > 0)
    rep["stop_reason"] = ([f"Q-a: {n_qa_fail} > {F.QA_MAX_FAIL} reactions not reproduced"] if n_qa_fail > F.QA_MAX_FAIL else []) \
        + ([f"Q-b: {len(qb_bad)} reactions with fragment charge sum off or non-finite values"] if len(qb_bad) else []) \
        + ([f"Q-c: {rep['Q_c']['z_mismatch_atoms']} atoms map to a reactant atom of another element"]
           if rep["Q_c"]["z_mismatch_atoms"] else []) \
        + ([f"Q-c: {rep['Q_c']['react_atoms_remapped']} reacting atoms remapped"] if rep["Q_c"]["react_atoms_remapped"] else []) \
        + ([f"Q-c: mirror_diag disagrees with sym_remap in {n_o3_mismatch} fragments"] if n_o3_mismatch else [])
    if ROOT:                                                   # stage 4: `root gate` only (the plain report has no overrides)
        rep["overrides"] = dict(ROOT)
    F.write_json(F.FU2_RES / "Q_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "excluded"}, indent=1, default=str))
    return 3 if rep["stop"] else 0


def cmd_root_tokens():
    """`atoms.py root tokens`: tokens.py build (its code as is) on the rebound roots with TOKEN_VERSION =
    FU2_TOKEN_VERSION. First: $FU2_RES/Q_report.json must come from `root gate` with these roots and this ATOM_VERSION;
    the S_splits.json of the pair analysis is copied byte for byte into FU2_RES (tokens.py reads it there for the pair
    coverage count pairs_missing_atoms; the split files stay at its SPLITS, read only). Exit 3 otherwise."""
    import tokens as T
    q = F.FU2_RES / "Q_report.json"
    qrep = F.read_json(q) if q.is_file() else {}
    keys = ("FU2_SCR", "FU2_RES", "FU2_X182", "FU2_ATOM_VERSION")
    got, want = {k: (qrep.get("overrides") or {}).get(k) for k in keys}, {k: ROOT[k] for k in keys}
    if T.TOKEN_VERSION != TOKEN_VERSION_D1PAIR or qrep.get("atom_version") != ATOM_VERSION or got != want:
        print(f"STOP: root tokens: tokens.TOKEN_VERSION {T.TOKEN_VERSION} (need {TOKEN_VERSION_D1PAIR}); {q}: atom_version "
              f"{qrep.get('atom_version')} (need {ATOM_VERSION}), overrides {got} (need the current roots)", file=sys.stderr)
        return 3
    src, dst = D1PAIR_FU2["FU2_RES"] / "S_splits.json", F.FU2_RES / "S_splits.json"
    if dst.is_file() and dst.read_bytes() != src.read_bytes():
        print(f"STOP: {dst} differs from {src}", file=sys.stderr); return 3
    if not dst.is_file():
        F.write_atomic(dst, src.read_bytes())
    T.TOKEN_VERSION = ROOT["FU2_TOKEN_VERSION"]
    return T.cmd_build()


def cmd_root(a):
    """`atoms.py root run <i> <n> | root gate | root tokens` (ROOT_USAGE)."""
    if not ((a[:1] == ["run"] and len(a) == 3) or a in (["gate"], ["tokens"])):
        print(ROOT_USAGE); return 2
    root_bind()
    if a[0] == "run":
        return cmd_run(a[1], a[2])
    return cmd_gate() if a[0] == "gate" else cmd_root_tokens()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        sys.exit(cmd_run(a[1], a[2]))
    if a[:1] == ["remap"]:                                  # older atom versions -> ATOM_VERSION, no xTB
        sys.exit(cmd_run(a[1], a[2], convert_only=True))
    if a[:1] == ["gate"]:
        sys.exit(cmd_gate())
    if a[:1] == ["smoke"]:
        sys.exit(cmd_smoke(*(a[1:2] or [24])))
    if a[:1] == ["root"]:                                   # stage 4: FU2_* roots (ROOT_USAGE)
        sys.exit(cmd_root(a[1:]))
    print(__doc__); sys.exit(2)
