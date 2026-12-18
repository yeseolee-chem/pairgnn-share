#!/usr/bin/env python3
"""refs_v.py — stage 2 (reference energies), conformer-search refinement: the lower reference structures found by a
conformer search ("V") replace the references chosen by refs_q.py ("Q"). refs_q.py must have passed; its functions are
imported, not copied. The earlier steps (target selection, conformer search with DFT optimisation, trial-batch cost
check) ran in EDA-ASM; their results are read here: results/V_targets.csv, V_targets_report.json, V_decide.json and
$LAD/V/mols/<mid>/summary.json.

  python refs_v.py collect
Exit codes: 0 ok, 2 incomplete, 3 STOP ($LAD/V/STOP is written and every later call exits 3 until it is removed).

Outputs (written only under $LAD and analysis/d1_ladder/results, atomically):
  $LAD/labels_d1_cr2.json, results/labels_d1_cr2.parquet, $LAD/refs_cr2.parquet (final reference of every (reaction,
  fragment): source, label energy, geometry, input), results/V_report.json, V_summary.md (Korean), V_molecules.csv,
  V_conformers.csv, V_cyclooctyne_conformers.csv

Rule: V best = the lowest label SP of a valid V conformer; the key's final reference changes iff
E_min(Q) - E_V > 0.05 kcal/mol; then every row of that key is replaced (its own reference is >= E_min > E_V + 0.05);
other keys keep the Q override. refs_q.reassemble / gate_qa / gates / cr_table / write_outputs with tag `cr2`; added
report checks "V-a" (the Q audit recomputed from labels_d1.json = Q_keys.parquet), "V-c" (fragments of non-V keys
identical to labels_d1_cr.json, whole rows when neither key changed), "V-e" (V references below E_min - 0.05 and
<= cr references).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True        # nothing compiled into the read-only code trees

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lad_common as L  # noqa: E402
import refs_q as Q  # noqa: E402

KCAL = L.KCAL
CODE_VERSION = "d1-ladder-v1"

# ---------------------------------------------------------------- paths
VDIR = L.LAD / "V"
MOLS = VDIR / "mols"
STOP_FILE = VDIR / "STOP"
REFS_CR2 = L.LAD / "refs_cr2.parquet"
RES_TARGETS = L.RES / "V_targets.csv"
RES_TREP = L.RES / "V_targets_report.json"
RES_DECIDE = L.RES / "V_decide.json"
RES_REPORT = L.RES / "V_report.json"
RES_SUMMARY = L.RES / "V_summary.md"
RES_MOLS = L.RES / "V_molecules.csv"
RES_CONFS = L.RES / "V_conformers.csv"
RES_COT = L.RES / "V_cyclooctyne_conformers.csv"

# ---------------------------------------------------------------- rules
THR = Q.THR_REPLACE                 # replace threshold: 0.05 kcal/mol
DFT_FAIL_MAX = 0.10                 # STOP if more than 10 % of the DFT optimisations fail
TRIAL_PARENTS = (("cyclooctyne", "C1#CCCCCCC1"), ("3,3-dimethylcyclooctyne", "CC1(C)C#CCCCCC1"))
DECISIONS = {
    "V13_v4": "replace iff E_min(Q) - E_V > 0.05; Q-4/Q-5 via refs_q with tag cr2; gates V-a, V-c, V-e added",
}


# ---------------------------------------------------------------- small helpers
def _now():
    return time.strftime("%F %T")


def _load_json(p, default=None):
    p = Path(p)
    if not p.is_file():
        return default
    return json.loads(p.read_text())


def _q(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {}
    return dict(n=int(len(x)), min=float(x.min()), p10=float(np.quantile(x, 0.1)), p50=float(np.quantile(x, 0.5)),
                p90=float(np.quantile(x, 0.9)), max=float(x.max()), mean=float(x.mean()))


def code_sha():
    return L.sha256(Path(__file__).resolve())


def write_shared(path, data):
    """atomic write with a per-process temporary name (lad_common.write_atomic always uses '<name>.tmp')."""
    path = L.assert_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)
    return path


def write_stop(msg):
    write_shared(STOP_FILE, f"{_now()} {msg}\n")


def stop_report(path, rep, msg, hard=True):
    """report with stop true, exit 3; hard = also write $LAD/V/STOP (a missing refs_q.py run is not hard)."""
    rep.update(stop=True, all_pass=False, stop_reason=msg, finished=_now())
    L.write_json(path, rep)
    if hard:
        write_stop(msg)
    print(f"STOP: {msg}", file=sys.stderr, flush=True)
    return 3


def mdir(mid):
    return MOLS / mid


def done(mid):
    return (mdir(mid) / ".done").is_file()


def mol_table():
    return pd.read_csv(RES_TARGETS, dtype={"mid": str, "key": str}, keep_default_na=False)


def summaries(mids):
    return {m: _load_json(mdir(m) / "summary.json") for m in mids}


def dft_counts(S):
    n_start = sum(s["n_dft_started"] for s in S.values() if s)
    n_fail = sum(s["n_dft_fail"] for s in S.values() if s)
    by = {}
    for s in S.values():
        for c in (s or {}).get("conformers", []):
            by[c["status"]] = by.get(c["status"], 0) + 1
    strict = sum(s.get("n_strict_imag", 0) for s in S.values() if s)
    tol = sum(s.get("n_imag_fail_within_d1_tol", 0) for s in S.values() if s)
    return dict(n_started=n_start, n_fail=n_fail, rate=n_fail / n_start if n_start else 0.0, statuses=by,
                rule="failure = ORCA error / Opt not converged / any imaginary frequency after the one re-optimisation "
                     "(spec V-3)",
                n_imag_after_reopt=strict, n_imag_fail_within_d1_tol=tol,
                rate_if_d1_tol=(n_fail - tol) / n_start if n_start else 0.0,
                note_d1_tol="sensitivity only: the failure rate if modes above extra_imag_tol_cm (-50 cm-1) were kept")


def q_ready(rep):
    """refs_q.py passed and its outputs / inputs are unchanged -> '' else the reason."""
    if not Q.RES_REPORT.is_file():
        return "results/Q_report.json missing (Phase Q has not run)"
    qr = json.loads(Q.RES_REPORT.read_text())
    rep["q_report_sha256"] = L.sha256(Q.RES_REPORT)
    if not qr.get("all_pass"):
        return "Phase Q did not pass (Q_report.json all_pass false)"
    bad = [p for p, s in (qr.get("outputs") or {}).items() if not Path(p).is_file() or L.sha256(p) != s]
    if bad:
        return f"Phase Q outputs changed since Q_report.json: {bad[:5]}"
    if qr.get("fingerprint") != Q.inputs_fingerprint():
        return "Phase Q inputs or code changed since Q_report.json (fingerprint)"
    return ""


# ---------------------------------------------------------------- collect (re-assembly with the V references)
def cmd_collect():
    t0 = time.time()
    rep = dict(phase="V-4", code_version=CODE_VERSION, code_sha=code_sha(), started=_now(),
               git_head=L.git("rev-parse", "HEAD").strip(), decisions=DECISIONS, stop=False, all_pass=False,
               env=Q.env_info())
    if STOP_FILE.is_file():
        print(f"STOP file present: {STOP_FILE.read_text().strip()}", file=sys.stderr)
        return 3
    T = mol_table()
    missing = [m for m in T.mid if not done(m)]
    if missing:
        print(f"[collect] {len(missing)} molecules not done: {missing[:10]}", file=sys.stderr)
        return 2
    why = q_ready(rep)
    if why:
        return stop_report(RES_REPORT, rep, why)
    rep["targets_report_sha256"] = L.sha256(RES_TREP)
    rep["decide"] = _load_json(RES_DECIDE)
    S = summaries(T.mid.tolist())
    dc = dft_counts(S)
    rep["dft"] = dc
    rep["stereo_check"] = {k: int(v) for k, v in pd.Series([str((S[m] or {}).get("stereo_check") or (S[m] or {}).get(
        "status")) for m in T.mid]).value_counts().items()}
    # per molecule / conformer tables
    mrow, crow = [], []
    for r in T.itertuples(index=False):
        s = S[r.mid]
        vb = s.get("v_best") or {}
        mrow.append(dict(mid=r.mid, key=r.key, kind=r.kind, groups=r.groups, trial=int(r.trial), n_atoms=int(r.n_atoms),
                         n_rxn=int(r.n_rxn), max_dev_q_kcal=float(r.max_dev_kcal), status=s["status"],
                         n_forms=s.get("n_forms"), n_chosen=s["n_chosen"], n_dft_started=s["n_dft_started"],
                         n_dft_fail=s["n_dft_fail"], n_ok=s["n_ok"], e_min_q_eh=s["e_min_eh"],
                         v_best_cid=vb.get("cid"), v_best_e_eh=vb.get("e_label_eh"), v_best_hf_eh=vb.get("e_hf_eh"),
                         lowering_kcal=vb.get("lowering_kcal"), stereo_check=s.get("stereo_check"),
                         replaced=bool(vb and vb["lowering_kcal"] > THR
                                       and str(s.get("stereo_check") or "").startswith("on")),
                         core_h_alloc=s["core_h"]["alloc"], core_h_busy=s["core_h"]["busy"]))
        for c in s.get("conformers", []):
            st = c.get("steps", {})
            crow.append(dict(mid=r.mid, key=r.key, cid=c["cid"], tag=c.get("tag"), src_idx=c.get("idx"),
                             e_xtb_eh=c.get("e_xtb_eh"), status=c["status"], n_neg_first=c.get("n_neg_first"),
                             displaced=c.get("displaced"), imag_after_reopt_cm=json.dumps(c.get("imag_after_reopt_cm")),
                             imag_within_d1_tol=c.get("imag_within_d1_tol"),
                             e_opt_eh=(st.get("opt2") or st.get("opt1") or {}).get("e_opt_eh"),
                             e_label_eh=c.get("e_label_eh"), e_hf_eh=c.get("e_hf_eh"),
                             de_label_vs_emin_kcal=None if c.get("e_label_eh") is None
                             else (c["e_label_eh"] - s["e_min_eh"]) * KCAL,
                             same_as_form=(c.get("same_as_form") or {}).get("idx"),
                             de_vs_same_form_kcal=(c.get("same_as_form") or {}).get("de_label_kcal")))
    M, C = pd.DataFrame(mrow), pd.DataFrame(crow)
    L.write_atomic(RES_MOLS, lambda t: M.to_csv(t, index=False))
    L.write_atomic(RES_CONFS, lambda t: C.to_csv(t, index=False))
    if dc["rate"] > DFT_FAIL_MAX:
        return stop_report(RES_REPORT, rep, f"DFT optimisation failures {dc['n_fail']}/{dc['n_started']} = "
                                            f"{dc['rate']:.1%} > 10 % (spec 16 V)")
    # re-assembly
    rows = L.targets()
    K = Q.load_keys()
    Edft = {(r["job_id"], k): float(r[Q.REF_E[k]]) for r in rows for k in (1, 2)}
    A = Q.audit(K, Edft)
    Kx = K.set_index(["job_id", "frag"])
    Ax = A.set_index(["job_id", "frag"]).loc[Kx.index]
    va = dict(ok=bool((Ax.e_min_eh.to_numpy() == Kx.e_min_eh.to_numpy()).all()
                      and (Ax.src_job.to_numpy() == Kx.src_job.to_numpy()).all()
                      and (Ax.dev_kcal.to_numpy() == Kx.dev_kcal.to_numpy()).all() and len(A) == len(K)),
              note="Q audit recomputed from labels_d1.json == Q_keys.parquet")
    vbest = {}
    for r in M.itertuples(index=False):
        if r.replaced:
            s = S[r.mid]
            vbest[r.key] = dict(s["v_best"], mid=r.mid)
    A2 = A.copy()
    isv = A2.key.isin(list(vbest))
    A2.loc[isv, "e_min_eh"] = [vbest[k]["e_label_eh"] for k in A2.key[isv]]
    A2.loc[isv, "dev_kcal"] = (A2.e_eh[isv] - A2.e_min_eh[isv]) * KCAL
    ov = Q.choose_override(A2[~isv], K)
    for r in A2[isv].itertuples(index=False):
        if r.dev_kcal > THR:
            v = vbest[r.key]
            ov[(r.job_id, int(r.frag))] = dict(
                e_eh=float(v["e_label_eh"]), e_orig_eh=float(r.e_eh), dev_kcal=float(r.dev_kcal), src="V:label_min",
                src_job=None, src_rxn=None, src_frag=int(r.frag), key=r.key, ref_xyz=v["xyz"], ref_inp=v["inp_label"],
                v_mid=v["mid"], v_cid=v["cid"])
    new_rows, recs = Q.reassemble(rows, ov, K, "cr2")
    text, new_rt = Q.json_roundtrip(new_rows)
    qa = Q.gate_qa(rows)
    G = Q.gates(rows, new_rt, ov, recs, qa)
    G["V-a"] = va
    crp = Q.out_paths("cr")["json"]
    cr = {r["job_id"]: r for r in json.loads(crp.read_text())}
    keys = {(j, int(f)): k for j, f, k in zip(K.job_id, K.frag, K.key)}
    vc_bad, ve_bad = [], []
    for n in new_rt:
        j = n["job_id"]
        o = cr.get(j)
        if o is None:
            vc_bad.append(f"{j}: not in labels_d1_cr.json")
            continue
        kv = [k for k in (1, 2) if keys.get((j, k)) in vbest]
        for k in (1, 2):
            if k not in kv and n[Q.REF_E[k]] != o[Q.REF_E[k]]:
                vc_bad.append(f"{j}/frag{k}")
            if not n[Q.REF_E[k]] <= o[Q.REF_E[k]]:
                ve_bad.append(f"{j}/frag{k}: above the cr reference")
        if not kv:
            if any(json.dumps(n[c]) != json.dumps(o[c]) for c in Q.CHANGED_KEYS) or \
                    {a: b for a, b in n["cr"].items() if a != "tag"} != {a: b for a, b in o["cr"].items() if a != "tag"}:
                vc_bad.append(f"{j}: row differs from labels_d1_cr.json")
    for key, v in vbest.items():
        e_min = float(K.e_min_eh[K.key == key].iloc[0])
        if not (e_min - v["e_label_eh"]) * KCAL > THR:
            ve_bad.append(f"{key}: V reference not below E_min - {THR}")
    G["V-c"] = dict(ok=not vc_bad, n_fail=len(vc_bad), fail=vc_bad[:30],
                    note="fragments of non-V keys = labels_d1_cr.json; rows without a V key identical (cr dict but tag)")
    G["V-e"] = dict(ok=not ve_bad, n_fail=len(ve_bad), fail=ve_bad[:30])
    rep["gates"] = G
    if not Q.gates_ok(G):
        L.write_atomic(Q.out_paths("cr2")["rejected"], text)
        return stop_report(RES_REPORT, rep, "V-4 gate failure: " + ", ".join(k for k, v in G.items() if not v.get("ok")))
    T2 = Q.cr_table(rows, new_rt, K, A2, ov)
    for k in (1, 2):
        T2[f"src{k}_v"] = [f"{ov[(j, k)]['v_mid']}/{ov[(j, k)]['v_cid']}" if (j, k) in ov and "v_mid" in ov[(j, k)]
                           else None for j in T2.job_id]
    outputs = Q.write_outputs("cr2", text, T2)
    # final references
    orig_by_job = {r["job_id"]: r for r in rows}
    kxyz = {(j, int(f)): p for j, f, p in zip(K.job_id, K.frag, K.xyz)}
    rr = []
    for n in new_rt:
        j = n["job_id"]
        for k in (1, 2):
            o = ov.get((j, k))
            if o is None:
                src, sj, sf, xyz, il = "own", j, k, kxyz[(j, k)], str(L.D1_JOBS / j / "sp" / f"frag{k}_rel.inp")
            elif "v_mid" in o:
                src, sj, sf, xyz, il = "V", None, k, o["ref_xyz"], o["ref_inp"]
            else:
                src, sj, sf, xyz, il = "Q", o["src_job"], int(o["src_frag"]), o["ref_xyz"], o["ref_inp"]
            rr.append(dict(job_id=j, rxn_id=int(n["rxn_id"]), frag=k, key=keys.get((j, k)), src=src, src_job=sj, src_frag=sf,
                           v_mid=(o or {}).get("v_mid"), v_cid=(o or {}).get("v_cid"), e_label_eh=float(n[Q.REF_E[k]]),
                           e_label_orig_eh=float(orig_by_job[j][Q.REF_E[k]]), xyz=xyz, inp_label=il))
    RR = pd.DataFrame(rr)
    L.write_atomic(REFS_CR2, lambda t: RR.to_parquet(t, index=False))
    outputs[str(REFS_CR2)] = L.sha256(REFS_CR2)
    # report numbers
    groups = {}
    for gname in ("a", "b", "c"):
        sub = M[M["groups"].str.split(";").map(lambda s, g=gname: g in s)]
        low = sub.lowering_kcal.dropna()
        groups[gname] = dict(n=int(len(sub)), n_with_v_conformer=int(sub.v_best_e_eh.notna().sum()),
                             n_lower_gt_0_05=int((low > THR).sum()), frac_lower=float((low > THR).sum() / len(sub))
                             if len(sub) else None,
                             n_lower_gt={f"{x:g}": int((low > x).sum()) for x in (0.05, 0.5, 1.0, 2.0)},
                             lowering_of_lower=_q(low[low > THR]), v_minus_emin_all=_q(-low))
    cot = cyclooctyne_table(T, S)
    rep.update(
        n_targets=int(len(T)), groups=groups, control=groups["c"],
        n_keys_replaced=len(vbest), n_fragments_replaced_by_v=sum("v_mid" in o for o in ov.values()),
        n_rows_changed_vs_cr=len({j for (j, k), o in ov.items() if "v_mid" in o}),
        n_rows_changed_vs_orig=int((T2.changed != "").sum()),
        cyclooctyne_csv=str(RES_COT), n_cyclooctyne_rows=len(cot),
        core_h=dict(alloc=float(M.core_h_alloc.sum()), busy=float(M.core_h_busy.sum()),
                    by_group={g: float(M.core_h_alloc[M["groups"].str.split(";").map(lambda s, g=g: g in s)].sum())
                              for g in ("a", "b", "c")}),
        outputs=dict(outputs, **{str(p): L.sha256(p) for p in (RES_MOLS, RES_CONFS, RES_COT)}),
        all_pass=True, finished=_now(), wall_s=round(time.time() - t0, 1))
    L.write_json(RES_REPORT, rep)
    L.write_atomic(RES_SUMMARY, summary_md(rep, M, cot))
    print(f"[collect] V-4 pass: {len(vbest)} keys lowered, {rep['n_rows_changed_vs_cr']} reactions changed vs cr", flush=True)
    return 0


def cyclooctyne_table(T, S):
    rows = []
    for name, smi in TRIAL_PARENTS:
        key = f"dipolarophile:{Q.mirror_min(smi)}"
        sub = T[T.key == key]
        if not len(sub):
            continue
        s = S[sub.mid.iloc[0]]
        e0 = s["e_min_eh"]
        hf0 = min([f["e_hf_eh"] for f in s.get("forms", []) if f.get("e_hf_eh") is not None], default=None)
        for f in s.get("forms", []):
            rows.append(dict(molecule=name, mid=s["mid"], source="D1 form", id=f"f{f['idx']}", n_d1_refs=f["n_members"],
                             rep=f"{f['rep_job']}/frag{f['rep_frag']}", e_xtb_eh=f.get("e_xtb_eh"),
                             e_label_eh=f["e_label_eh"], de_label_kcal=(f["e_label_eh"] - e0) * KCAL,
                             e_hf_eh=f.get("e_hf_eh"), de_hf_kcal=None if f.get("e_hf_eh") is None or hf0 is None
                             else (f["e_hf_eh"] - hf0) * KCAL, status="kept (D1 value)"))
        for c in s.get("conformers", []):
            rows.append(dict(molecule=name, mid=s["mid"], source=f"V {c.get('tag')}", id=c["cid"], n_d1_refs=None,
                             rep=(c.get("same_as_form") and f"= f{c['same_as_form']['idx']}") or "",
                             e_xtb_eh=c.get("e_xtb_eh"), e_label_eh=c.get("e_label_eh"),
                             de_label_kcal=None if c.get("e_label_eh") is None else (c["e_label_eh"] - e0) * KCAL,
                             e_hf_eh=c.get("e_hf_eh"), de_hf_kcal=None if c.get("e_hf_eh") is None or hf0 is None
                             else (c["e_hf_eh"] - hf0) * KCAL, status=c["status"]))
    D = pd.DataFrame(rows)
    L.write_atomic(RES_COT, lambda t: D.to_csv(t, index=False))
    return D


def summary_md(rep, M, cot):
    tr = _load_json(RES_TREP) or {}
    de = rep.get("decide") or {}
    g = rep["groups"]

    def fmt(x, d=3):
        return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"
    L1 = [
        "# D1LADDER Phase V — 기준 구조 확인 계산 요약", "",
        f"- 코드 {CODE_VERSION}, git {rep.get('git_head', '')[:10]}, 작성 {rep.get('finished')}",
        f"- 판정: **{'통과' if rep.get('all_pass') else 'STOP'}** — 정답 파일 `labels_d1_cr2.json`", "",
        "## V-1 대상",
        f"- 분자 키 {tr.get('n_keys')}개 중 대상 {rep['n_targets']}개: (a) dev > 0.5 kcal/mol {tr.get('n_a')}개, "
        f"(b) cyclooctyne 계열(D, Dp) {tr.get('n_b')}개 (겹침 {tr.get('n_a_and_b')}개), (c) 대조군 {tr.get('n_c')}개",
        f"- 제외: constrained dipole 키 {tr.get('n_constrained_keys')}개 (그중 dev > 0.5인 것 "
        f"{tr.get('n_constrained_excluded_from_a')}개)", "",
        "## V-5 시험 묶음과 비용",
        f"- 시험 10개 분자 코어시간 {fmt(de.get('trial_core_h_total'), 1)} (할당 기준), 전체 예상 "
        f"{fmt((de.get('estimate') or {}).get('used'), 0)} 코어시간 (한도 5,000) → "
        f"{'자동 진행' if de.get('go') else 'STOP'}",
        f"- 시험 DFT 최적화 실패율 {fmt(((de.get('dft') or {}).get('rate') or 0) * 100, 1)} %",
        f"- 시험 기준 구조 재현 (라벨·HF 단일점 그대로 다시 계산): 최대 |ΔE| "
        f"{fmt(max([abs(x['d_label_kcal']) for x in de.get('repro', []) if x.get('d_label_kcal') is not None], default=None), 4)}"
        f" / {fmt(max([abs(x['d_hf_kcal']) for x in de.get('repro', []) if x.get('d_hf_kcal') is not None], default=None), 4)}"
        " kcal/mol", "",
        "## 더 낮은 형태를 찾은 분자 (라벨 수준 단일점, E_min − E_V > 0.05 kcal/mol)",
        "| 대상 | 분자 수 | V 형태 있음 | 더 낮음 | > 0.5 | > 1 | > 2 | 낮아진 양 중앙값 | 최대 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, name in (("a", "(a) dev > 0.5"), ("b", "(b) cyclooctyne 계열"), ("c", "(c) 대조군")):
        x = g[k]
        lo = x["lowering_of_lower"] or {}
        L1.append(f"| {name} | {x['n']} | {x['n_with_v_conformer']} | {x['n_lower_gt_0_05']} | {x['n_lower_gt']['0.5']} | "
                  f"{x['n_lower_gt']['1']} | {x['n_lower_gt']['2']} | {fmt(lo.get('p50'))} | {fmt(lo.get('max'))} |")
    c = g["c"]
    L1 += ["", f"- 대조군에서 더 낮은 형태를 찾은 비율: {c['n_lower_gt_0_05']}/{c['n']}"
               f" = {fmt((c['frac_lower'] or 0) * 100, 1)} %", "",
           "## cyclooctyne 부모 분자의 형태별 에너지 (ΔE = E − Q의 E_min, kcal/mol)",
           "| 분자 | 출처 | id | D1 반응 수 | ΔE 라벨 | ΔE HF | 상태 |", "|---|---|---|---|---|---|---|"]
    for r in cot.itertuples(index=False):
        L1.append(f"| {r.molecule} | {r.source} | {r.id} {r.rep} | {'' if r.n_d1_refs is None or r.n_d1_refs != r.n_d1_refs else int(r.n_d1_refs)} | "
                  f"{fmt(r.de_label_kcal)} | {fmt(r.de_hf_kcal)} | {r.status} |")
    d = rep["dft"]
    L1 += ["", "## DFT (V-3)",
           f"- 최적화 시작 {d['n_started']}개, 실패 {d['n_fail']}개 ({fmt(d['rate'] * 100, 1)} %; 명령서 V-3대로 재최적화 뒤 "
           f"허수 진동수가 하나라도 남으면 실패), 참고: D1 TS 단계 허용치(−50 cm⁻¹)를 썼다면 "
           f"{fmt(d['rate_if_d1_tol'] * 100, 1)} % (그중 허용치 안 {d['n_imag_fail_within_d1_tol']}개)",
           "- 상태별: " + ", ".join(f"{k} {v}" for k, v in sorted(d["statuses"].items())), "",
           "## 재조립 (V-4)",
           f"- 기준이 바뀐 분자 키 {rep['n_keys_replaced']}개, V 기준을 쓰게 된 조각 {rep['n_fragments_replaced_by_v']}개, "
           f"cr 대비 바뀐 반응 {rep['n_rows_changed_vs_cr']}개, 원래 라벨 대비 바뀐 반응 {rep['n_rows_changed_vs_orig']}개",
           "- gate: " + ", ".join(f"{k} {'통과' if v.get('ok') else '실패'}" for k, v in rep["gates"].items())]
    ch = rep["core_h"]
    L1 += ["", "## 코어시간", f"- 할당 기준 {fmt(ch['alloc'], 1)}, 실제 사용 {fmt(ch['busy'], 1)} 코어시간 "
                             f"(그룹별 할당: " + ", ".join(f"{k} {fmt(v, 1)}" for k, v in ch["by_group"].items()) + ")",
           "", "## 결정 (사용자 지시: 모든 갈림길은 추천안)"]
    L1 += [f"- {k}: {v}" for k, v in DECISIONS.items()]
    L1 += ["", "## 출력 파일 (sha256)"] + [f"- `{p}` {s[:16]}" for p, s in rep["outputs"].items()]
    return "\n".join(L1) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="D1LADDER Phase V-4 (refs_v.py)")
    ap.add_argument("cmd", choices=["collect"])
    ap.parse_args(argv)
    return cmd_collect()


if __name__ == "__main__":
    sys.exit(main())
