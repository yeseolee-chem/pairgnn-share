#!/usr/bin/env python3
"""aggregate_run.py: outputs and run checks of stage 1 (DFT labels) (no QM; stdlib + optional repository imports).

  python aggregate_run.py --interim [--threshold N]   # INTERIM_k.md (interim check during the run)
  python aggregate_run.py --final                     # labels_d1.json · d1_status.csv · geometries/ · RUN_REPORT.md
  `python aggregate_run.py --pilot`                   # checks of the trial run ("P1"–"P7") -> PILOT_REPORT.md

Classes: ok · no_ts · gate_ts · stereo_mismatch · ref_fail · gate_label ·
         engine_abnormal · infra_fail · pipeline
  - A row that produced a label is still gate_label when it fails the independent check (verify.json: SMD in the
    3 places of the input strings · dielectric constant · label numbers recomputed …), because the label gates
    g1–g3 do not catch an SMD keyword missing from the FRAG blocks.
  - Harvested reactions take their class from the ledger; --final reads the files from the ledger's summary bundles
    and classifies them again.
The interim-check thresholds (STOP_RULES) were fixed before the run and are not changed after seeing results.
"""
from __future__ import annotations

import argparse, csv, json, os, re, shutil, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import math

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger as LG  # noqa: E402

STAGES = ("ts", "stereo", "ref", "inputs", "sp", "label")
INTERIM_FIRST, INTERIM_EVERY = 300, 2000
STOP_RULES = {                      # STOP rules of the interim check
    "same_reason_pipeline": 3,      # >= 3 pipeline failures with the same reason
    "gate_fail_frac": 0.02,         # > 2% of the produced labels fail a gate
    "ok_frac_min": 0.70,            # ok fraction of the window < 70%
    "infra_fail_frac": 0.05,        # infra_fail > 5% after one retry
    "stereo_mismatch_frac": 0.15,   # mismatch in > 15% of the stereo rows
}
FINAL = ("ok", "no_ts", "gate_ts", "stereo_mismatch", "ref_fail", "gate_label",
         "engine_abnormal", "infra_fail", "pipeline")          # finished classes
OPEN = ("running", "pending")                                 # not finished yet: left out of the statistics
NO_TS = "autodE found no transition state"                    # exact message of run_ts.py in the repository
RESIDUALS = ("identity_residual_kcal", "bond_reference_residual_kcal",
             "eda_sum_minus_bond_kcal", "channel_closure_residual_kcal")   # top of label.json (g1, bond ref, g2, g3)


def load_cfg(p: Path) -> dict:
    import yaml
    return yaml.safe_load(open(p))


def view(jd) -> LG.RowView:
    return jd if isinstance(jd, LG.RowView) else LG.RowView(jd=Path(jd))


def fail_reason(jd, stage: str) -> str:
    v = view(jd); name = f".fail_{stage}"
    if not v.exists(name):
        return ""
    try:
        lines = v.read_text(name).strip().splitlines()
    except OSError:
        return "(읽을 수 없음)"
    return lines[0][:200] if lines else "(빈 실패 기록)"


def _engine_abnormal(jd) -> bool | None:
    """Does the TS tree hold an ORCA output that autodE treats as abnormal? After packing, engine_scan.json is read."""
    v = view(jd)
    if v.exists("engine_scan.json"):
        try:
            return bool(json.loads(v.read_text("engine_scan.json")).get("orca_abnormal"))
        except Exception:
            return None
    if v.jd is not None and (v.jd / "ts").is_dir():
        try:
            import orca_parse as op
            return bool(op.engine_scan(v.jd / "ts")["orca_abnormal"])
        except OSError:                      # packing may be deleting the tree at the same moment
            return None
    return None


def verify_result(jd) -> dict | None:
    v = view(jd)
    if not v.exists("verify.json"):
        return None
    try:
        return json.loads(v.read_text("verify.json"))
    except Exception:
        return {"pass": False, "gates_error": "verify.json 을 읽을 수 없다"}


def verify_problem(d: dict) -> str:
    bad = [k for k, x in (d.get("gates") or {}).items() if isinstance(x, dict) and not x.get("pass")]
    if d.get("label_match_ok") is False:
        bad.append(f"label 대조 {d.get('label_match')}")
    probs = d.get("method_lines_problems") or []
    err = d.get("gates_error") or d.get("method_lines_error")
    return "; ".join([*bad, *map(str, probs[:3]), *([err] if err else [])])[:180] or "pass=false"


def classify(jd, qstate: str | None = None) -> tuple[str, str]:
    """(class, reason), following the rules of validation_report.classify in the repository.

    jd: reaction folder (Path) or LG.RowView (when reading from the ledger summary).
    qstate: work-pool state: "done" (run_task rc=0), "failed" (rc≠0), "claimed" (running),
            "parked" (did not finish within 48 h, left out of the next worker generation), "pack_failed",
            None (unknown / not yet).
    """
    v = view(jd)
    if v.jd is not None and not v.jd.is_dir():
        if qstate == "failed":
            return "pipeline", "job 폴더 없음 (rc≠0)"
        return "pending", ("parked" if qstate == "parked" else "")
    if v.exists(".done_label"):
        vr = verify_result(v)
        if vr is None:
            if v.exists(".packed") or qstate == "pack_failed":
                return "gate_label", "독립 검사(verify.json) 없음"
            return "ok", ""                                   # not packed yet: checked during packing
        if not vr.get("pass"):
            return "gate_label", "verify: " + verify_problem(vr)
        return "ok", ""
    for st in STAGES:
        if v.exists(f".fail_{st}"):
            r = fail_reason(v, st)
            retried = v.exists(f".retry1_{st}")
            if st == "ts":
                if r.startswith(NO_TS):
                    eng = _engine_abnormal(v)
                    if eng:
                        return "engine_abnormal", r
                    return "no_ts", r + ("" if eng is not None else " [engine scan 없음]")
                if r.startswith("TS check failed") or r.startswith("partition:"):
                    return "gate_ts", r                       # fragment partitioning is part of the TS gate
                if retried:
                    return "infra_fail", r
                return "pipeline", r
            if st == "stereo":
                return ("stereo_mismatch", r) if r.startswith("stereo_mismatch") else ("pipeline", r)
            if st == "ref":
                if "dipolarophile configuration" in r or "ring count" in r:
                    return "ref_fail", r
                return ("infra_fail", r) if retried else ("pipeline", r)
            if st == "label":
                return "gate_label", r
            if st == "sp":
                return ("infra_fail", r) if retried else ("pipeline", r)
            return "pipeline", r
    last = [st for st in STAGES if v.exists(f".done_{st}")]
    where = f"마지막 완료: {last[-1] if last else '없음'}"
    if qstate == "failed":
        if any(v.exists(f".retry1_{st}") for st in STAGES):
            return "infra_fail", f"rc≠0, 재실행 뒤에도 표시 없음 ({where})"
        return "pipeline", f"rc≠0, 표시 없이 끝남 ({where})"
    if qstate in ("done", "pack_failed"):
        return "pipeline", f"rc=0 인데 표시 없음 ({where})"
    if qstate == "claimed":
        return "running", where
    if qstate == "parked":
        return "pending", f"parked — 48시간 안에 끝나지 않음 ({where})"
    # Without work-pool information (trial run) an existing folder counts as running; with it, as waiting after a stop.
    return ("running" if qstate is None else "pending"), where


def queue_states(qdir: Path | None) -> dict[str, str]:
    """State of each task from the work-pool directory. Later states override earlier ones:
    claims < parked < pack_failed < failed < done."""
    st: dict[str, str] = {}
    if not qdir or not qdir.is_dir():
        return st
    for name, key in (("claims", "claimed"), ("parked", "parked"), ("failed", "failed"), ("done", "done"),
                      ("pack_failed", "pack_failed")):
        d = qdir / name
        if d.is_dir():
            for e in os.listdir(d):
                if e.startswith("T") and ".takeover." not in e:
                    if key == "pack_failed" and st.get(e) != "done":
                        continue                              # pack_failed only matters for done tasks
                    st[e] = key
    return st


def finish_times(qdir: Path | None) -> dict[str, float]:
    """Finish time per task = mtime of the $Q/done/<T> or $Q/failed/<T> marker (used to cut the interim-check
    windows exactly in order of finishing)."""
    out: dict[str, float] = {}
    if not qdir or not qdir.is_dir():
        return out
    for name in ("failed", "done"):
        d = qdir / name
        if d.is_dir():
            for e in os.listdir(d):
                if e.startswith("T"):
                    try:
                        out[e] = (d / e).stat().st_mtime
                    except OSError:
                        pass
    return out


def load_label(jd) -> dict | None:
    v = view(jd)
    if not v.exists("label.json"):
        return None
    try:
        return json.loads(v.read_text("label.json"))
    except Exception:
        return None


_AT = re.compile(r"@{1,2}")


def n_stereocentres(stereo_result: dict | None, product_smiles: str = "") -> int:
    """Number of stereocentres: the value in stereo_result.json, else the number of @-marked atoms in the
    product SMILES."""
    if stereo_result and isinstance(stereo_result.get("n_stereocentres"), int):
        return stereo_result["n_stereocentres"]
    return len(_AT.findall(product_smiles or ""))


def _json(v: LG.RowView, name: str) -> dict | None:
    if not v.exists(name):
        return None
    try:
        return json.loads(v.read_text(name))
    except Exception:
        return None


def row_record(m: dict, cls: str, reason: str, v: LG.RowView | None, lab: dict | None) -> dict:
    sr = _json(v, "stereo_result.json") if v is not None else None
    return {
        "job_id": m["job_id"], "kind": m.get("kind", ""), "ts_id": m.get("ts_id", ""), "cell_id": m.get("cell_id", ""),
        "dipole": m.get("dipole", ""), "skeleton": m.get("skeleton", ""),
        "series": m.get("series", ""), "attach": m.get("attach", ""), "stage": m.get("stage", ""),
        "regio": m.get("regio", ""), "face": m.get("face", ""),
        "stereo_index": m.get("stereo_index", ""), "n_siblings": m.get("n_siblings", ""),
        "n_heavy": m.get("n_heavy", ""),
        "class": cls, "reason": reason,
        "last_stage": "", "retried": "", "label": lab,
        "stereo_seen": False, "n_stereo": n_stereocentres(sr, m.get("product_smiles", "")),
        "fail_stage": "", "core_h": None, "wall_h": None, "harvested": "", "view": v, "finish_t": None,
    }


def fill_from_view(rec: dict, v: LG.RowView):
    last = [st for st in STAGES if v.exists(f".done_{st}")]
    rec["last_stage"] = last[-1] if last else ""
    rec["retried"] = ";".join(st for st in STAGES if v.exists(f".retry1_{st}"))
    rec["stereo_seen"] = v.exists(".done_stereo") or v.exists(".fail_stereo")
    rec["fail_stage"] = next((st for st in STAGES if v.exists(f".fail_{st}")), "")
    wall = core = 0.0; any_t = False
    if v.exists("timing.tsv"):
        for line in v.read_text("timing.tsv").splitlines():
            p = line.split("\t")
            if len(p) >= 5 and p[1].isdigit() and p[2].isdigit():
                h = (int(p[2]) - int(p[1])) / 3600; any_t = True
                wall += h
                if p[0] != "sp":                              # sp core hours come from label.sp_coreh (5 serial runs)
                    core += h * int(p[4] if p[4].isdigit() else 1)
    lab = rec.get("label")
    spc = ((lab or {}).get("sp_coreh") or {}).get("total") if lab else None
    if spc is None and any_t and v.exists("timing.tsv"):
        # without a label: wall time of the sp line × 5 (5 ORCA runs at the same time, 1 core each)
        for line in v.read_text("timing.tsv").splitlines():
            p = line.split("\t")
            if len(p) >= 5 and p[0] == "sp" and p[1].isdigit() and p[2].isdigit():
                core += (int(p[2]) - int(p[1])) / 3600 * 5
    else:
        core += float(spc or 0)
    rec["wall_h"] = round(wall, 3) if any_t else None
    rec["core_h"] = round(core, 3) if any_t else None


def collect(cfg: dict, manifest: Path, qdir: Path | None = None, deep: bool = False,
            ledger_dir: Path | None = None) -> list[dict]:
    """Class of every row. Harvested rows come from the ledger (deep=True: classified again from the files of the
    summary bundle)."""
    scratch = Path(cfg["scratch"]); jobs = scratch / "jobs"
    with open(manifest, newline="") as f:
        man = list(csv.DictReader(f))
    qs = queue_states(qdir)
    ft = finish_times(qdir)
    use_queue = qdir is not None and qdir.is_dir()
    ld = ledger_dir if ledger_dir is not None else LG.ledger_dir(cfg)
    harvested = LG.load_harvested(ld) if ld.is_dir() else {}
    by_job = {r["job_id"]: r for r in harvested.values()}
    files = LG.summary_files(ld, set(by_job)) if (deep and by_job) else {}
    rows = []
    for m in man:
        jid = m["job_id"]; jd = jobs / jid
        h = by_job.get(jid)
        if h is not None and not jd.is_dir():
            if deep and jid in files:
                v = LG.RowView(files=files[jid])
                cls, reason = classify(v, "done")
            else:
                v = None
                cls, reason = h["class"], h["reason"]
            lab = load_label(v) if (v is not None and cls == "ok") else None
            rec = row_record(m, cls, reason, v, lab)
            rec["harvested"] = h["bundle"]; rec["finish_t"] = ft.get(jid)
            if v is not None:
                fill_from_view(rec, v)
            else:
                rec.update(last_stage=h["last_stage"], retried=h["retried"], stereo_seen=h["stereo_seen"] == "1")
                if str(h.get("n_stereo", "")).isdigit():
                    rec["n_stereo"] = int(h["n_stereo"])
            rows.append(rec); continue
        q = qs.get(jid) if use_queue else None
        v = LG.RowView(jd=jd)
        cls, reason = classify(v, q if use_queue else None)
        if use_queue and q is None and cls == "running":
            cls = "pending"
        lab = load_label(v) if cls == "ok" else None
        rec = row_record(m, cls, reason, v if jd.is_dir() else None, lab)
        rec["finish_t"] = ft.get(jid)
        if jd.is_dir():
            fill_from_view(rec, v)
        rows.append(rec)
    return rows


def summarize(rows: list[dict]) -> dict:
    c = Counter(r["class"] for r in rows)
    n = len(rows); ok = c.get("ok", 0)
    fin = sum(c.get(k, 0) for k in FINAL)
    labs = [r["label"] for r in rows if r["label"] and r["class"] == "ok"]
    g = defaultdict(list)
    for L in labs:
        for k in RESIDUALS:
            if isinstance(L.get(k), (int, float)):
                g[k].append(abs(float(L[k])))
    gate_stats = {k: {"median": statistics.median(v), "max": max(v), "n": len(v)} for k, v in g.items() if v}
    flags = Counter()
    for L in labs:
        for k, val in (L.get("flags") or {}).items():
            if val is True or (isinstance(val, list) and val):
                flags[k] += 1
    return {"n": n, "finished": fin, "classes": dict(c), "ok": ok, "ok_frac": ok / fin if fin else 0,
            "gate_residuals": gate_stats, "flags": dict(flags)}


def window_bounds(threshold: int, first: int = INTERIM_FIRST, every: int = INTERIM_EVERY) -> tuple[int, int]:
    """Interim-check window: first check = rows 1–300 in order of finishing, then every 2,000 rows
    (300 → (0,300], 2300 → (300,2300], …)."""
    if threshold <= first:
        return 0, threshold
    return threshold - every, threshold


# Left out of the same-reason pipeline count of the STOP rules: per-molecule failures with a known cause.
#   (reason prefix, dipole_smiles, explanation). The rows stay recorded as failures (pipeline) and are listed in
#   RUN_REPORT and RETRIES.
STOP_EXEMPT = tuple(("autodE exception: NoConformers", f"[CH2-][N+](C)=C{x}",
                      f"α-{x} 아조메틴 일라이드: xtb 최적화에서 일라이드의 결합 구조가 바뀌어 배좌가 남지 않는다 "
                      f"(Br: T01367 · T01368 · T01505, Cl: T01510 에서 확인 — Br · Cl 일라이드 48행; F 는 사용자 판단으로 넣지 않음)") for x in ("Br", "Cl"))
_EXEMPT_IDS: dict[str, set[str]] | None = None


def stop_exempt(r: dict) -> bool:
    global _EXEMPT_IDS
    if _EXEMPT_IDS is None:
        _EXEMPT_IDS = {}
        with open(HERE / "d1_manifest.csv", newline="") as f:
            for m in csv.DictReader(f):
                for pre, dsm, _ in STOP_EXEMPT:
                    if m.get("dipole_smiles") == dsm:
                        _EXEMPT_IDS.setdefault(pre, set()).add(m["job_id"])
    return any(r["reason"].startswith(pre) and r["job_id"] in _EXEMPT_IDS.get(pre, ()) for pre, _, _ in STOP_EXEMPT)


def stop_check(rows: list[dict], prev: dict | None = None, window: tuple[int, int] | None = None) -> list[str]:
    """STOP rules of the interim check. Only finished rows are counted.

    window=(lo, hi): the ok fraction of the window is measured on rows lo+1 … hi in order of finishing (time of the
    done/failed marker), so the window keeps its intended size even when a check runs late (counting the rows finished
    since the previous check would shrink the window to a few rows after a late check, and sampling noise alone would
    trigger STOP). Without window, prev (cumulative counts of the previous check) is used."""
    hits = []
    fin = [r for r in rows if r["class"] in FINAL]
    c = Counter(r["class"] for r in fin)
    # >= 3 pipeline failures with the same reason (grouped by the first 60 characters of the reason)
    pr = Counter(r["reason"][:60] for r in fin if r["class"] == "pipeline" and not stop_exempt(r))
    for reason, k in pr.items():
        if k >= STOP_RULES["same_reason_pipeline"]:
            hits.append(f"같은 사유 pipeline 실패 {k}건: {reason}")
    # > 2% of the produced labels fail a gate (independent-check failures included)
    made = c.get("ok", 0) + c.get("gate_label", 0)
    if made and c.get("gate_label", 0) / made > STOP_RULES["gate_fail_frac"]:
        hits.append(f"라벨 게이트 탈락 {c.get('gate_label',0)}/{made} > 2%")
    # ok fraction of the window < 70%
    if window is not None:
        lo, hi = window
        ranked = sorted((r for r in fin if r.get("finish_t") is not None), key=lambda r: (r["finish_t"], r["job_id"]))
        win = ranked[lo:hi]
        w_fin, w_ok = len(win), sum(r["class"] == "ok" for r in win)
        label = f"구간({lo + 1}–{lo + w_fin}번째)"
    else:
        prev = prev or {}
        w_fin = len(fin) - sum(prev.get(k, 0) for k in FINAL)
        w_ok = c.get("ok", 0) - prev.get("ok", 0)
        label = "구간"
    if w_fin > 0 and w_ok / w_fin < STOP_RULES["ok_frac_min"]:
        hits.append(f"{label} ok 비율 {w_ok}/{w_fin} < 70%")
    # infra_fail > 5% after one retry (cumulative)
    if fin and c.get("infra_fail", 0) / len(fin) > STOP_RULES["infra_fail_frac"]:
        hits.append(f"infra_fail {c.get('infra_fail',0)}/{len(fin)} > 5%")
    # stereo rows = rows where a mismatch is possible (>= 2 stereocentres: with only one, the mirror image also counts
    # as a match) that have passed the stereo stage. Among them stereo_mismatch > 15%
    st_rows = [r for r in fin if (r.get("n_stereo") or 0) >= 2 and r.get("stereo_seen")]
    if st_rows:
        k = sum(r["class"] == "stereo_mismatch" for r in st_rows)
        if k / len(st_rows) > STOP_RULES["stereo_mismatch_frac"]:
            hits.append(f"입체 행 stereo_mismatch {k}/{len(st_rows)} > 15%")
    return hits


# ---------------------------------------------------------------- duplicate sibling TSs
def read_xyz_text(t: str):
    lines = t.strip().splitlines()
    n = int(lines[0].split()[0])
    syms, xyz = [], []
    for ln in lines[2:2 + n]:
        p = ln.split()
        syms.append(p[0]); xyz.append([float(p[1]), float(p[2]), float(p[3])])
    return syms, xyz


def sibling_duplicates(rows: list[dict], cfg: dict) -> list[dict]:
    """Compare the TSs of ok rows with the same cell_id and regio (validation/analysis/rmsd.same_ts with the
    run.same_ts thresholds)."""
    import itertools
    sys.path.insert(0, str(Path(cfg["repo_root"]) / "D1_build" / "validation" / "analysis"))
    import rmsd  # the repository's module, unchanged
    thr = (cfg.get("run") or {}).get("same_ts") or {"rmsd_A": 0.10, "dform_A": 0.02}
    groups = defaultdict(list)
    for r in rows:
        if r["class"] == "ok" and r.get("view") is not None and r["view"].exists("ts.xyz") and r["label"]:
            groups[(r["cell_id"], r["regio"])].append(r)
    out = []
    for key, g in groups.items():
        for a, b in itertools.combinations(sorted(g, key=lambda x: x["job_id"]), 2):
            ga = read_xyz_text(a["view"].read_text("ts.xyz")); gb = read_xyz_text(b["view"].read_text("ts.xyz"))
            fa = [a["label"].get("formed_d1"), a["label"].get("formed_d2")]
            fb = [b["label"].get("formed_d1"), b["label"].get("formed_d2")]
            same, r_, dd = rmsd.same_ts(ga, gb, fa, fb, rmsd_A=thr["rmsd_A"], dform_A=thr["dform_A"])
            out.append({"cell_id": key[0], "regio": key[1], "a": a["job_id"], "b": b["job_id"],
                        "same": bool(same), "rmsd_A": r_, "dform_A": dd})
    return out


# ---------------------------------------------------------------- outputs
def write_status_csv(rows: list[dict], path: Path):
    cols = ["job_id", "ts_id", "cell_id", "dipole", "skeleton", "series", "attach", "stage",
            "regio", "face", "stereo_index", "n_siblings", "n_heavy", "class", "last_stage",
            "fail_stage", "reason", "retried", "core_h", "wall_h", "harvested", "pilot_v1", "pilot_v1_note"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def write_labels(rows: list[dict], manifest_rows: dict, path: Path, dup: dict[str, list[str]]):
    out = []
    for r in rows:
        if r["class"] != "ok" or not r["label"]:
            continue
        m = manifest_rows.get(r["job_id"], {})
        rec = dict(r["label"])
        rec.update({k: m.get(k) for k in ("job_id", "ts_id", "cell_id", "dipole", "skeleton",
                                          "R1", "R2", "series", "attach", "stage", "regio",
                                          "face", "stereo_index")})
        flags = dict(rec.get("flags") or {})
        tsr = _json(r["view"], "ts_result.json") if r.get("view") is not None else None
        for k, val in ((tsr or {}).get("checks") or {}).items():
            if k.startswith("flag_"):
                flags[k] = val                                  # flags set by the TS stage
        flags["flag_duplicate_sibling"] = r["job_id"] in dup     # same TS as a sibling
        if r["job_id"] in dup:
            flags["duplicate_of"] = dup[r["job_id"]]
        rec["flags"] = flags
        rec["core_h"] = r.get("core_h")
        out.append(rec)
    out.sort(key=lambda x: x.get("job_id", ""))
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp"); json.dump(out, open(tmp, "w"), indent=2, default=float); os.replace(tmp, path)
    return len(out)


def copy_geometries(rows: list[dict], out: Path) -> int:
    n = 0
    for r in rows:
        if r["class"] != "ok" or r.get("view") is None:
            continue
        d = out / "geometries" / r["job_id"]; d.mkdir(parents=True, exist_ok=True)
        for name in ("ts.xyz", "ref_dipole.xyz", "ref_dipolarophile.xyz", "product.xyz"):
            if r["view"].exists(name):
                (d / name).write_text(r["view"].read_text(name))
        n += 1
    return n


def md_report(title: str, rows: list[dict], s: dict, hits: list[str], extra: list[str] | None = None) -> str:
    c = s["classes"]
    L = [f"# {title}", "", f"생성 {time.strftime('%F %T')}", "",
         f"대상 {s['n']}행 · 끝남 {s['finished']} · ok {s['ok']} (끝난 것의 {s['ok_frac']*100:.1f}%) · "
         f"진행 중 {c.get('running', 0)} · 대기 {c.get('pending', 0)}", "",
         "## 분류", "", "| 분류 | 건수 |", "|---|---|"]
    for k in FINAL:
        L.append(f"| {k} | {c.get(k, 0)} |")
    if s["gate_residuals"]:
        L += ["", "## 게이트 잔차 (|값|, kcal/mol)", "", "| 항목 | 중앙값 | 최대 | n |", "|---|---|---|---|"]
        for k, v in s["gate_residuals"].items():
            L.append(f"| {k} | {v['median']:.3e} | {v['max']:.3e} | {v['n']} |")
    gl = [r for r in rows if r["class"] == "gate_label"]
    if gl:
        L += ["", "## 라벨 게이트 탈락 (독립 검사 포함)", ""] + [f"- {r['job_id']}: {r['reason'][:150]}" for r in gl[:50]]
    if s["flags"]:
        L += ["", "## 플래그", ""] + [f"- {k}: {v}" for k, v in s["flags"].items()]
    lab = lambda r, key: r[key] or ("D0 대조" if str(r.get("kind", "")).startswith("D0") else "")   # no empty table cells
    for name, key in (("dipole", "dipole"), ("골격", "skeleton"), ("부착 단계", "stage")):
        cnt = Counter((lab(r, key), r["class"] == "ok") for r in rows)
        keys = sorted({k for k, _ in cnt})
        L += ["", f"## {name}별 ok", "", f"| {name} | ok | 전체 |", "|---|---|---|"]
        for k in keys:
            tot = sum(v for (kk, _), v in cnt.items() if kk == k)
            L.append(f"| {k} | {cnt.get((k, True), 0)} | {tot} |")
    if extra:
        L += [""] + extra
    L += ["", "## STOP 점검 (§9.4)", ""]
    L += ([f"- **{h}**" for h in hits] if hits else ["- 해당 없음"])
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- trial run, initial check, hold rule
PILOT_V1 = ("T00019", "T00879", "T01914", "T01916", "T01165", "T01206", "T02894", "T02935", "T00836", "T10385")
PILOT_V1_NOTE = "반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2)"
# trial-run cost table (recomputed independently, occupied core hours; sp = time between stages), into PILOT_REPORT
FIX1_COST = (("T00879", 14, 18.2, 1.7, 6.8, 26.8), ("T00019", 22, None, None, None, 41.1), ("T01165", 24, 21.6, 8.8, 15.5, 45.9),
             ("T01206", 24, 23.3, 8.6, 15.4, 47.4), ("T10385", 29, 42.7, 2.8, 25.7, 71.3), ("T01916", 36, 70.6, 15.1, 50.3, 136.1),
             ("T01914", 36, 56.0, 14.2, 47.1, 125.0), ("T00836", 37, 85.1, 5.8, 50.9, 141.8), ("T02894", None, 160.3, None, None, 160.3))
PROBES = ("T02373", "T02565", "T02741")     # probe rows of the hold rule (priority 0)
T35 = "T02935"                              # hold rule: carbonyl ylide (`DppT`) that runs in the trial job
# trial-run sp-stage occupied core hours (number of atoms, core hours): the initial check compares against them to see
# whether the sp stage got cheaper
PILOT_SP = ((14, 6.8), (24, 15.5), (24, 15.4), (29, 25.7), (36, 50.3), (36, 47.1), (37, 50.9))


def _pilot_sp_pred(n_atoms: int | None) -> float | None:
    if not n_atoms:
        return None
    xs = [math.log(a) for a, _ in PILOT_SP]; ys = [math.log(c) for _, c in PILOT_SP]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return math.exp(my + b * (math.log(n_atoms) - mx))


def _n_atoms(jd: Path, man_row: dict | None) -> int | None:
    import fix1_checks as fx
    n = fx.n_atoms_of(jd)
    if n or not man_row:
        return n
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(man_row.get("product_smiles") or "")
        return Chem.AddHs(m).GetNumAtoms() if m is not None else None
    except Exception:
        return None


def initial_check(cfg: dict, man: dict, qdir: Path, n: int, out: Path) -> int:
    """Initial check: core count, records and cost of the first n newly finished tasks (adopted trial rows excluded).
    0 = checked (on a mismatch $Q/STOP has been written) · 3 = fewer than n tasks have finished yet."""
    import fix1_checks as fx
    pilot = {x.strip() for x in (qdir / "pilot_v1.list").read_text().split()} if (qdir / "pilot_v1.list").is_file() else set()
    ft = finish_times(qdir)
    order = sorted((t, tid) for tid, t in ft.items() if tid not in pilot)
    if len(order) < n:
        # Not yet: this is not a failure. The worker counts rc≠0 as a failure and writes STOP after 3 of them (a false
        # STOP here). The worker is left unchanged; instead the failure count is set to -1 so that the worker's
        # increment brings it to 0.
        try:
            (qdir / "interim" / f"early{n}.fails").write_text("-1\n")
        except OSError:
            pass
        print(f"초기 점검: 새로 끝난 작업 {len(order)}건 < {n} — 아직"); return 3
    jobs = Path(cfg["scratch"]) / "jobs"
    qs = queue_states(qdir)
    hits, L = [], []
    for t, tid in order[:n]:
        jd = jobs / tid
        cls = classify(LG.RowView(jd=jd), qs.get(tid))[0] if jd.is_dir() else "폴더 없음"
        if not jd.is_dir():
            hits.append(f"{tid}: 반응 폴더가 없다"); continue
        pc, rc = fx.pal_check(jd), fx.records_check(jd)
        co = fx.cost(jd, _n_atoms(jd, man.get(tid)))
        core_ok = pc["pass"] or pc["n_inputs"] == 0          # no ORCA input (ended before the TS): not applicable
        if not core_ok:
            hits.append(f"{tid}: %pal 없는 ORCA 입력이 sp/frag*.inp 말고도 있다 — {', '.join(pc['bad'][:4])}")
        if not rc["pass"]:
            why = []
            if rc["timing_missing"]:
                why.append(f"timing.tsv 에 없는 끝난 단계 {rc['timing_missing']}")
            if rc["first_attempt"] is None:
                why.append("attempts.tsv 없음")
            elif rc["earliest_file"] and rc["first_attempt"] > rc["earliest_file"][1]:
                why.append(f"attempts.tsv 첫 줄({int(rc['first_attempt'])})이 가장 이른 파일 {rc['earliest_file'][0]}({int(rc['earliest_file'][1])})보다 늦다")
            hits.append(f"{tid}: 기록 — " + "; ".join(why))
        sp_pred = _pilot_sp_pred(co["n_atoms"])
        L.append(f"| {tid} | {cls} | {'PASS' if core_ok else 'FAIL'} ({pc['n_inputs']}개, nprocs {pc['nprocs']}) | "
                 f"{'PASS' if rc['pass'] else 'FAIL'} | {co['n_atoms'] or '–'} | {co['core_h']:.1f} | "
                 f"{co['pred_core_h']:.1f} | {co['ratio']:.2f} | " if co["ratio"] else
                 f"| {tid} | {cls} | {'PASS' if core_ok else 'FAIL'} ({pc['n_inputs']}개, nprocs {pc['nprocs']}) | "
                 f"{'PASS' if rc['pass'] else 'FAIL'} | {co['n_atoms'] or '–'} | {co['core_h']:.1f} | – | – | ")
        L[-1] += (f"{co['sp_core_h']:.1f} (파일럿 같은 크기 {sp_pred:.1f}) |" if co["sp_core_h"] and sp_pred
                  else f"{co['sp_core_h']:.1f} |")
    md = ["# INITIAL_10 — §8 초기 점검 (" + time.strftime("%F %T") + ")", "",
          f"새로 끝난 작업 중 먼저 끝난 {n}건 (파일럿 채택분 {len(pilot)}건 제외). 어긋나면 $Q/STOP.", "",
          "| 작업 | 분류 | 코어 수 (%pal 없는 것은 sp/frag*.inp 뿐) | 기록 (timing · attempts) | 원자 | 코어시간 | 0.18×원자^1.8 | 비율 | sp 코어시간 |",
          "|---|---|---|---|---|---|---|---|---|"] + L + ["", "## 어긋난 것", ""] + ([f"- {h}" for h in hits] or ["- 없음"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "INITIAL_10.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if hits:
        write_stop(qdir, cfg, f"초기 점검 (§8, {time.strftime('%F %T')}):\n" + "\n".join(hits) + "\n")
        print("STOP 조건 감지 — $Q/STOP 생성")
    return 0


def hold_rule(cfg: dict, qdir: Path, classes: dict[str, str], tasks_path: Path | None = None,
              held_path: Path | None = None) -> str:
    """Apply the hold rule in two steps (outcomes as in the rule table; each step is applied as soon as possible):
      A. when the 3 probe rows have finished: ok ≤ 1 → hold priorities 2 and 3 · ok ≥ 2 → release priority 2
         ($Q/max_priority=2); priority 3 waits for B.
      B. (if A did not hold 3) when T02935 has finished: no_ts → hold priority 3 · otherwise release 3 as well
         ($Q/max_priority=3).
    Held rows are moved from the task list (run.tasks_file) to tasks_held.csv. The decision is written once to
    $Q/hold_decision.json. The rule can be switched off with run.hold_rule = false in the config."""
    if (cfg.get("run") or {}).get("hold_rule") is False:
        return "보류 규칙 꺼짐 (2026-10-05 사용자 결정: 11,596건을 한 번에) — 아무것도 옮기지 않는다"
    dec = qdir / "hold_decision.json"
    d = json.loads(dec.read_text()) if dec.is_file() else {}
    tf = tasks_path or HERE / ((cfg.get("run") or {}).get("tasks_file") or "tasks.csv")
    hf = held_path or HERE / "tasks_held.csv"

    def move(prios: set[str]) -> int:
        with open(tf, newline="") as f:
            rd = csv.DictReader(f); cols = list(rd.fieldnames or []); rows = list(rd)
        mv = [r for r in rows if r["priority"] in prios]
        keep = [r for r in rows if r["priority"] not in prios]
        old = list(csv.DictReader(open(hf, newline=""))) if hf.is_file() else []
        for path, data in ((hf, old + mv), (tf, keep)):
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(data)
            os.replace(tmp, path)
        return len(mv)

    out = []
    if "probe_ok" not in d:
        waiting = [j for j in PROBES if classes.get(j) not in FINAL]
        if waiting:
            return "보류 판정 A (탐침): 대기 — 아직 안 끝남 " + " ".join(f"{j}({classes.get(j, '?')})" for j in waiting)
        n_ok = sum(classes[p] == "ok" for p in PROBES)
        d.update(time_a=time.strftime("%F %T"), probes={p: classes[p] for p in PROBES}, probe_ok=n_ok, hold_priority2=n_ok <= 1)
        if n_ok <= 1:
            n = move({"2", "3"})
            d.update(hold_priority3=True, time_b=d["time_a"], t02935=classes.get(T35, "?"), n_held=n,
                     why=[f"탐침 ok {n_ok}/3 ≤ 1 → 우선순위 2·3 보류 ({n}행)"])
            (qdir / "max_priority").write_text("3\n")
        else:
            d.update(n_held=0, why=[f"탐침 ok {n_ok}/3 ≥ 2 → 우선순위 2 를 돌린다"])
            (qdir / "max_priority").write_text("2\n")
        out.append(f"보류 판정 A (탐침 {d['probes']}): " + d["why"][0])
    if "hold_priority3" not in d:
        c35 = classes.get(T35)
        if c35 not in FINAL:
            dec.write_text(json.dumps(d, indent=1, ensure_ascii=False))
            out.append(f"보류 판정 B (T02935): 대기 — {c35 or '?'}")
            return " · ".join(out)
        hold3 = c35 == "no_ts"
        n = move({"3"}) if hold3 else 0
        d.update(time_b=time.strftime("%F %T"), t02935=c35, hold_priority3=hold3, n_held=d.get("n_held", 0) + n)
        d["why"].append(f"T02935 no_ts → 우선순위 3 보류 ({n}행)" if hold3 else f"T02935 {c35} → 우선순위 3 도 돌린다")
        (qdir / "max_priority").write_text("3\n")
        out.append("보류 판정 B: " + d["why"][-1])
    dec.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    if not out:
        return (f"보류 판정: 이미 적용됨 (A {d.get('time_a')}: 탐침 ok {d.get('probe_ok')}/3 · B {d.get('time_b')}: "
                f"T02935 {d.get('t02935')} · 보류 {d.get('n_held', 0)}행)")
    return " · ".join(out) + f" (tasks_held.csv 누계 {d.get('n_held', 0)}행 · max_priority={(qdir / 'max_priority').read_text().strip()})"


def classes_of(cfg: dict, qdir: Path, ids) -> dict[str, str]:
    jobs = Path(cfg["scratch"]) / "jobs"; qs = queue_states(qdir)
    return {j: classify(LG.RowView(jd=jobs / j), qs.get(j))[0] for j in ids}


def write_stop(qdir: Path, cfg: dict, text: str):
    qdir.mkdir(parents=True, exist_ok=True)
    (qdir / "STOP").write_text(text)
    if (cfg.get("run") or {}).get("interim_stop_kills", True):
        (qdir / "STOP_NOW").write_text(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config_run.yaml"))
    ap.add_argument("--manifest", default=str(HERE / "d1_manifest.csv"))
    ap.add_argument("--interim", action="store_true")
    ap.add_argument("--threshold", type=int, default=None, help="--interim: 이 점검의 문턱 (300, 2300, …) → k")
    ap.add_argument("--first", type=int, default=INTERIM_FIRST, help="§9.4 첫 점검 문턱 (worker 와 같은 값)")
    ap.add_argument("--every", type=int, default=INTERIM_EVERY, help="§9.4 그 뒤 간격 (worker 와 같은 값)")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--initial", type=int, default=None, help="§8 초기 점검 (새로 끝난 작업 N 건)")
    ap.add_argument("--hold", action="store_true", help="§9 보류 판정만 (cycle 이 부른다)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--queue", default=None, help="작업 풀 디렉터리 (기본: --interim/--final 이면 <scratch>/queue)")
    ap.add_argument("--ledger", default=None, help="장부 디렉터리 (기본: config run.ledger_dir)")
    a = ap.parse_args()

    cfg = load_cfg(Path(a.config))
    man_path = Path(a.manifest)
    if a.initial is not None or a.hold:          # two light modes: no full collect
        qdir = Path(a.queue) if a.queue else Path(cfg["scratch"]) / "queue"
        with open(man_path, newline="") as f:
            man = {r["job_id"]: r for r in csv.DictReader(f)}
        rc = initial_check(cfg, man, qdir, a.initial, Path(a.out)) if a.initial is not None else 0
        print(hold_rule(cfg, qdir, classes_of(cfg, qdir, PROBES + (T35,))))
        return rc
    qdir = Path(a.queue) if a.queue else (Path(cfg["scratch"]) / "queue" if (a.interim or a.final) else None)
    ld = Path(a.ledger) if a.ledger else LG.ledger_dir(cfg)
    rows = collect(cfg, man_path, qdir, deep=a.final, ledger_dir=ld)
    with open(man_path, newline="") as f:
        man = {r["job_id"]: r for r in csv.DictReader(f)}
    s = summarize(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    state_f = out / "INTERIM_state.json"
    state = json.loads(state_f.read_text()) if state_f.is_file() else []

    if a.pilot:
        # trial rows are not packed and have no verify.json, so the independent check runs here (part of "P5")
        import verify_job
        for r in rows:
            v = r.get("view")
            if r["class"] == "ok" and v is not None and v.jd is not None and not v.exists("verify.json") and (v.jd / "sp").is_dir():
                vr = verify_job.verify(v.jd)
                print(f"독립 검사 {r['job_id']}: {verify_job.summary(vr)}")
                if not vr.get("pass"):
                    r["class"], r["reason"] = "gate_label", "verify: " + verify_problem(vr)
        s = summarize(rows)
        hits = stop_check(rows, None)
        running = [r for r in rows if r["class"] in OPEN]
        run_ids = {r["job_id"] for r in running}
        pipe = [r for r in rows if r["class"] == "pipeline"]
        infra = s["classes"].get("infra_fail", 0)
        d1 = [r for r in rows if r.get("kind") == "D1"]
        d1_ok = sum(r["class"] == "ok" for r in d1)
        d1_open = sum(r["job_id"] in run_ids for r in d1)
        print(f"진행 중 (아직 판정 안 함)     : {len(running)}건 — " + " ".join(sorted(run_ids)))
        p3 = (len(pipe) == 0 and infra == 0)
        print(f"P3 pipeline 0 & infra_fail 0 : {'PASS' if p3 else 'FAIL'} (끝난 행 기준: pipeline {len(pipe)}, infra {infra})")
        if d1_ok >= 7:
            p4 = True; p4s = "PASS"
        elif d1_ok + d1_open >= 7:
            p4 = False; p4s = "대기"
        else:
            p4 = False; p4s = "FAIL"
        print(f"P4 D1 ok >= 7/10            : {p4s} (D1 ok {d1_ok}, 진행 중 {d1_open}, 탈락 {len(d1) - d1_ok - d1_open})")
        n_lab = sum(1 for r in rows if r["label"])
        gl = s["classes"].get("gate_label", 0)
        p5 = gl == 0
        print(f"P5 라벨 게이트 전부 통과      : {'PASS' if p5 else 'FAIL'} (라벨 {n_lab}건, gate_label {gl}건 — 독립 검사 포함)")
        # "P6": stereo_mismatch ≤ 1, and when the sibling pair T01914/T01916 is both ok, the two TSs must differ
        p6a = s["classes"].get("stereo_mismatch", 0) <= 1
        pair = {r["job_id"]: r for r in rows if r["job_id"] in ("T01914", "T01916")}
        p6b, p6s = None, "대기 (형제 쌍이 아직 둘 다 ok 가 아님)"
        if len(pair) == 2 and all(r["class"] == "ok" for r in pair.values()):
            try:
                dups = sibling_duplicates(list(pair.values()), cfg)
                d = next((x for x in dups if {x["a"], x["b"]} == {"T01914", "T01916"}), None)
                if d is None:
                    p6b, p6s = False, "형제 쌍을 비교하지 못했다 (cell_id·regio 가 다르거나 ts.xyz 없음)"
                else:
                    p6b = not d["same"]
                    p6s = f"{'서로 다름' if p6b else '같은 TS'} (RMSD {d['rmsd_A']:.3f} Å, 형성 결합 차 {d['dform_A']:.3f} Å)"
            except Exception as e:
                p6b, p6s = False, f"비교 실패: {type(e).__name__}: {e}"
        elif any(r["class"] in FINAL and r["class"] != "ok" for r in pair.values()):
            p6b, p6s = True, "형제 쌍 중 하나가 ok 가 아님 — 쌍 조건 해당 없음"
        p6 = p6a and (p6b is not False)
        print(f"P6 stereo_mismatch <= 1     : {'PASS' if p6a else 'FAIL'} ({s['classes'].get('stereo_mismatch',0)})")
        print(f"P6 형제 쌍 T01914/T01916     : {'PASS' if p6b else ('FAIL' if p6b is False else '대기')} — {p6s}")
        # "P2": comparison with the earlier development dataset (d0_compare.py). The reference values were recomputed
        # with SMD in the FRAG blocks, so only this check shows that the solvation is right (the label gates g1–g3 do
        # not catch it).
        p2 = None
        try:
            import subprocess
            r = subprocess.run([sys.executable, str(HERE / "d0_compare.py"),
                                "--config", a.config, "--manifest", str(man_path),
                                "--json", str(out / "P2.json")],
                               capture_output=True, text=True)
            print()
            print(r.stdout.rstrip())
            if r.stderr.strip():
                print(r.stderr.rstrip())
            p2 = (r.returncode == 0)
        except Exception as e:
            print(f"P2 판정 실패 ({e}) — python d0_compare.py 를 직접 돌릴 것.")
        print()
        print(f"P2 D0 대조 (9타깃 0.1)      : {'PASS' if p2 else 'FAIL' if p2 is not None else '미판정'}")
        # "P1": host check before the run (last line of S0_REPORT.md). It had not run on this server before the trial
        # run: the only PASS on disk was the one from the Slurm cluster.
        s0f = HERE / "S0_REPORT.md"
        s0_last = s0f.read_text().strip().splitlines()[-1] if s0f.is_file() and s0f.read_text().strip() else ""
        p1 = True if s0_last.startswith("## S0 PASS") else (False if s0_last.startswith("## S0 FAIL") else None)
        p1s = {True: "PASS", False: "FAIL", None: "대기"}[p1]
        print(f"P1 S0 (FIX1 §6 재실행)      : {p1s} — 파일럿 전에는 누리온에서 돌지 않았다 (ENV_REPORT.md §3)")
        d0r = out / "D0_RECHECK.json"
        d0x = json.loads(d0r.read_text()) if d0r.is_file() else None
        p2b = None if d0x is None else bool(d0x.get("pass"))
        p2bs = {True: "PASS", False: "FAIL", None: "대기"}[p2b]
        print(f"P2b D0 대조 EDA 8코어 (§4.2) : {p2bs}")
        print("P7 비용                      : 사용자 결정 — 11,596건 전부 한 번에 (2026-10-05, FIX1 §8 의 1단계만을 덮어씀)")
        verdict = all((p3, p4, p5, p6)) and p6b is True and bool(p2) and p1 is True and p2b is True
        if verdict:
            print("\n파일럿 종합: 본실험(1단계)으로 간다")
        elif (running or p6b is None or p1 is None or p2b is None) and p3 and p5 and p6 and bool(p2) \
                and p1 is not False and p2b is not False:
            wait = [x for x, c in ((f"{len(running)}건 진행 중", running), ("S0 재실행", p1 is None), ("§4.2 재계산", p2b is None)) if c]
            print(f"\n파일럿 종합: 아직 판정할 수 없다 — 대기: {', '.join(wait)}. 지금까지 FAIL 은 없다")
        else:
            print("\n파일럿 종합: 보류 — 위 FAIL 항목부터")
        st = lambda ok: "PASS" if ok else "FAIL"
        lab = lambda r, k: r.get(k) or ("D0 대조" if str(r.get("kind", "")).startswith("D0") else "")
        ex = ["## 12건 최종 분류 (§7)", "",
              "| 행 | 종류 | dipole | 골격 | 단계 | 분류 | 사유 | 비고 |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: r["job_id"]):
            note = PILOT_V1_NOTE if r["job_id"] in PILOT_V1 else ("§4.2 에서 EDA 8코어로 다시 계산" if r["job_id"] in ("C0020", "C0105") else "")
            if r["job_id"] == T35 and r["class"] in OPEN:
                note += " · 파일럿 잡에서 끝까지 둔다 — 끝나면 갱신"
            ex.append(f"| {r['job_id']} | {r.get('kind','')} | {lab(r,'dipole')} | {lab(r,'skeleton')} | {lab(r,'stage')} | "
                      f"{r['class']} | {(r['reason'] or '')[:70]} | {note} |")
        ex += ["", "## P1–P7 판정", "", "| 판정 | 결과 | 근거 |", "|---|---|---|",
               f"| P1 S0 | {p1s} | 파일럿 전에는 이 서버에서 돌지 않았다 (UBAI 2026-09-29 PASS 만 있었다, ENV_REPORT.md §3). FIX1 §6 재실행: S0_REPORT.md `{s0_last or '없음'}` |",
               f"| P2 D0 대조 (9타깃 ≤ 0.1) | {st(p2) if p2 is not None else '미판정'} | 1코어 EDA 라벨 vs labels_all (results/P2.json) |",
               f"| P2b D0 대조 EDA 8코어 (FIX1 §4.2) | {p2bs} | results/D0_RECHECK.md (1코어 대비 ≤ 0.01, labels_all 대비 ≤ 0.1, 게이트·%pal 8·출력 7개) |",
               f"| P3 pipeline 0 · infra_fail 0 | {st(p3)} | 끝난 행 기준 pipeline {len(pipe)}, infra {infra} |",
               f"| P4 D1 ok ≥ 7/10 | {p4s} | D1 ok {d1_ok}, 진행 중 {d1_open} |",
               f"| P5 라벨 게이트 | {st(p5)} | 라벨 {n_lab}건, gate_label {gl}건 (독립 검사 포함) |",
               f"| P6 입체 · 형제 쌍 | {st(p6a)} / {'PASS' if p6b else ('FAIL' if p6b is False else '대기')} | {p6s} |",
               "| P7 비용 | 사용자 결정 | **11,596건 전부 한 번에 (2026-10-05)** — FIX1 §8 의 1단계만 · §9 보류를 덮어씀. 비용은 원 spec §11 예상의 약 8–12배 |",
               "", "## 비용 (§1 — 사용자 쪽 재계산, 점유 코어시간, sp 는 단계 사이 시간 간격)", "",
               "| job | 원자 수 | ts | ref | sp | 합 |", "|---|---|---|---|---|---|"]
        f1 = lambda v: "–" if v is None else f"{v:.1f}"
        for j, n, a_ts, a_ref, a_sp, tot in FIX1_COST:
            ex.append(f"| {j} | {n or '–'} | {f1(a_ts)} | {f1(a_ref)} | {f1(a_sp)} | {f1(tot)} |")
        ex += ["", "- 성공 7건 맞춤: 행당 ≈ 0.18 × (원자 수)^1.8 코어시간 (7점 맞춤, ±50%). T01914 의 ts 에는 1코어 실행 약 8 코어시간이 더 있다.",
               "- 같은 크기에서 UBAI 보다 8–12배 느리다 — results/HW_REPORT.md (FIX1 §10) 에서 원인을 본다 (설정은 바꾸지 않는다).",
               "", "## EDA 8코어 재계산 (§4.2)", ""]
        d0md = out / "D0_RECHECK.md"
        ex += (d0md.read_text().splitlines()[2:] if d0md.is_file() else ["- 대기 (main_submit.sh d0check → d0_recheck.py)"])
        ex += ["", "## 지난 일 기록 요약 (§3 — 자세한 것은 RETRIES.md \"지난 일 기록\")", "",
               "- 10/4 08:57 KST 1코어 실행: 잡 24036745 (node5778, 12건 × 1코어). pilot.pbs 의 MPI_OK=0 분기 — mpi_solve → afterany → pilot 체인에서 "
               "mpi_solve 1차판이 먼저 죽었다. 그때 만든 반응물(7행은 생성물까지) 최적화를 8코어 재실행이 이어 썼다. 이제 1코어 분기는 없고 코어 수 검사가 막는다.",
               "- .envfix_ts (matplotlib 없음, node5778) · .envfix2_ts (Fortran 없는 OpenMPI 의 MPI_ERR_ARG, node0934 — 노드 문제 아님): 원 spec 에 없는 표식, assistant 가 손으로 붙였다.",
               "- T00019 Hessian: 수동 실행이 아니라 1코어 재실행 잡 24038078 (node4487) 이 돌린 것. 이 잡이 d1A 와 같은 5행을 약 4시간 동시에 돌렸다 "
               "(T10385 의 Hessian 파일이 덮어써짐, TS 는 영향 없음). 이제 작업 풀 밖에서는 돌리지 않는다.",
               "- timing.tsv: 죽은 시도와 sp 행이 없었다 → attempts.tsv (단계 시작 기록) · sp 도 run_stage 로.",
               "", "## 파일럿 행의 처리 (§2)", "",
               "- 끝난 D1 파일럿 행(ok 8건, no_ts 1건, T02935 는 끝나는 대로)은 그대로 채택하고 다시 계산하지 않는다 (행당 autodE 1회).",
               f"- d1_status.csv 의 pilot_v1 열이 참: \"{PILOT_V1_NOTE}\"",
               "", "## P6 형제 쌍", "", f"- {p6s}"]
        (out / "PILOT_REPORT.md").write_text(md_report("PILOT_REPORT", rows, s, hits, ex))
        print(f"\n{out/'PILOT_REPORT.md'}")
        return 0

    if a.interim:
        if a.threshold is not None and a.threshold >= a.first:
            k = 1 + (a.threshold - a.first) // a.every
        else:
            k = len(state) + 1
        prev_e = next((e for e in state if e["k"] == k - 1), None)
        if a.threshold is not None:
            hits = stop_check(rows, None, window_bounds(a.threshold, a.first, a.every))
        else:
            hits = stop_check(rows, prev_e["classes"] if prev_e else None)
        p = out / f"INTERIM_{k}.md"
        p.write_text(md_report(f"INTERIM_{k}", rows, s, hits))
        entry = {"k": k, "threshold": a.threshold, "time": time.strftime("%F %T"), "finished": s["finished"],
                 "classes": {kk: s["classes"].get(kk, 0) for kk in FINAL}, "hits": hits}
        state = [e for e in state if e["k"] != k] + [entry]
        state.sort(key=lambda e: e["k"])
        tmp = state_f.with_name(f"{state_f.name}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False))
        os.replace(tmp, state_f)
        print(f"{p}  (끝남 {s['finished']} · ok {s['ok']})")
        if qdir is not None:
            print(hold_rule(cfg, qdir, {r["job_id"]: r["class"] for r in rows if r["job_id"] in PROBES + (T35,)}))
        if hits:
            # The interim check does not write STOP; it only records the reasons in STOP_PENDING (a person reads them
            # and stops the run). When the largest rows run first, the first window holds mostly rows that failed
            # early, so the ok-fraction rule triggers falsely, and a STOP would halt the slots by itself.
            qd = qdir or (Path(cfg["scratch"]) / "queue")
            with open(qd / "STOP_PENDING", "a") as f:
                f.write(f"중간 점검 {k} ({time.strftime('%F %T')}):\n" + "\n".join(hits) + "\n")
            print("STOP 조건 감지 — $Q/STOP_PENDING 에 적음 (STOP 은 사람이 판단):")
            for h in hits:
                print("  -", h)
        return 0

    # --final
    hits = stop_check(rows, None)
    try:
        dups = sibling_duplicates(rows, cfg)
    except Exception as e:
        dups = []; print(f"§10.3 형제 비교 실패: {type(e).__name__}: {e}")
    dup_map: dict[str, list[str]] = defaultdict(list)
    for d in dups:
        if d["same"]:
            dup_map[d["a"]].append(d["b"]); dup_map[d["b"]].append(d["a"])
    # mark the 10 trial rows · held rows get class held (not computed, which is not a failure)
    held = {t["job_id"] for t in csv.DictReader(open(HERE / "tasks_held.csv"))} if (HERE / "tasks_held.csv").is_file() else set()
    for r in rows:
        r["pilot_v1"] = r["job_id"] in PILOT_V1
        r["pilot_v1_note"] = PILOT_V1_NOTE if r["pilot_v1"] else ""
        if r["job_id"] in held and r["class"] in OPEN:
            r["class"], r["reason"] = "held", "FIX1 §9 보류 규칙 (" + "; ".join(
                json.loads((qdir / "hold_decision.json").read_text()).get("why", [])) + ")" if qdir and (qdir / "hold_decision.json").is_file() else "FIX1 §9 보류"
    write_status_csv(rows, out / "d1_status.csv")
    n_lab = write_labels(rows, man, out / "labels_d1.json", dup_map)
    n_geo = copy_geometries(rows, out)
    rp = HERE / "RETRIES.md"
    if rp.is_file():
        shutil.copy2(rp, out / "RETRIES.md")
    core = sum(r["core_h"] or 0 for r in rows)
    ok_rows = [r for r in rows if r["class"] == "ok"]
    cells = defaultdict(list)
    for r in rows:
        cells[r["cell_id"]].append(r["class"] == "ok")
    complete = sum(1 for v in cells.values() if v and all(v))
    alt = sum(1 for r in ok_rows if (r["label"] or {}).get("alt_used"))
    neg = sum(1 for r in ok_rows if min((r["label"] or {}).get("d1_kcal", 0), (r["label"] or {}).get("d2_kcal", 0)) < -0.5)
    sm = Counter(r["reason"][:60] for r in rows if r["class"] == "stereo_mismatch")
    extra = ["## 실행 요약", "", f"- 작업 {len(rows)} · 코어시간 합 {core:,.0f} (timing.tsv + label.sp_coreh)",
             f"- 거두어 간 행 {sum(1 for r in rows if r['harvested'])}", "",
             "## 데이터셋 크기", "", f"- ok 행 {len(ok_rows)} · 완결된 반응(형제가 모두 ok) {complete} / {len(cells)}", "",
             "## 입체 (§10.3)", "", f"- stereo_mismatch {sum(sm.values())}: " + "; ".join(f"{k} ({v})" for k, v in sm.most_common(5)),
             f"- 형제 비교 {len(dups)}쌍 · 같은 TS(flag_duplicate_sibling) {sum(d['same'] for d in dups)}쌍"]
    extra += [f"  - {d['a']} = {d['b']} (RMSD {d['rmsd_A']:.3f} Å, Δd {d['dform_A']:.3f} Å)" for d in dups if d["same"]][:30]
    import fix1_checks as fx
    jobs_d = Path(cfg["scratch"]) / "jobs"
    unf = {r["job_id"]: fx.unfinished_attempts(jobs_d / r["job_id"]) for r in rows if (jobs_d / r["job_id"]).is_dir()}
    extra += ["", "## 끝나지 않은 시도 (FIX1 §3: attempts.tsv 에 시작만 있고 timing.tsv 에 끝이 없는 것)", "",
              f"- {sum(unf.values())}건 ({sum(1 for v in unf.values() if v)}행) — 코어시간 합에는 들어가지 않았다 (timing.tsv 만 합산)",
              f"- 보류(held) {sum(1 for r in rows if r['class'] == 'held')}행 (FIX1 §9)"]
    extra += ["", "## 기준 구조", "", f"- alt_used {alt}/{len(ok_rows)} · 음의 변형(d < −0.5) {neg}", "",
              "## 재실행 기록", "", f"- RETRIES.md → results/RETRIES.md ({sum(1 for r in rows if r['retried'])}행 재실행)"]
    (out / "RUN_REPORT.md").write_text(md_report("RUN_REPORT", rows, s, hits, extra))
    print(f"labels_d1.json {n_lab}행 · d1_status.csv {len(rows)}행 · geometries {n_geo} · RUN_REPORT.md")
    print(f"ok {s['ok']}/{s['n']} ({s['ok_frac']*100:.1f}%)  분류 {s['classes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
