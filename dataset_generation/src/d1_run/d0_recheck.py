#!/usr/bin/env python3
"""Judge the recomputation of the two control reactions from the earlier development dataset (C0020, C0105) with
8-core EDA from empty folders.

  python d0_recheck.py                   # writes results/D0_RECHECK.json and results/D0_RECHECK.md, prints the verdict

Criteria (all three must hold to pass)
  1. difference between the new label and the 1-core label ($SCRATCH/jobs_pilot_v1/<job>/label.json): all 9 targets
     and bsse_shift ≤ 0.01 kcal/mol
  2. difference between the new label and labels_all.json (trial-run check "P2" = manifest d0_* columns, d0_compare.py):
     all 9 targets ≤ 0.1 kcal/mol
  3. energy-identity gates and uniformity pass (gates.py, method_lines.py), '%pal nprocs 8' in eda.out, and all 7
     outputs terminated normally
The EDA run time (1-core and 8-core runs, TOTAL RUN TIME in eda.out) and the peak EDA memory (as reported by ORCA)
are recorded as well. On failure, config sp_stage.eda_nprocs is set back to 1 and the full run is not started.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d0_compare  # noqa: E402

JOBS = ("C0020", "C0105")
TARGETS = ("barrier_kcal", "d1_kcal", "d2_kcal", "elst_dft", "pauli_dft", "oi_dft", "disp_dft", "cpcm_dft", "cds_dft")
OUTS = ("eda", "eda_frag1", "eda_frag2", "frag1_dist", "frag2_dist", "frag1_rel", "frag2_rel")
RUNTIME = re.compile(r"TOTAL RUN TIME:\s*(\d+) days (\d+) hours (\d+) minutes (\d+) seconds (\d+) msec")
MAXMEM = re.compile(r"Maximum memory used throughout the entire (\S+)-calculation:\s*([\d.]+) MB")


def eda_hours(spd: Path) -> float | None:
    f = spd / "eda.out"
    if not f.is_file():
        return None
    m = RUNTIME.findall(f.read_text(errors="replace"))
    if not m:
        return None
    d, h, mi, s, ms = (int(x) for x in m[-1])
    return d * 24 + h + mi / 60 + (s + ms / 1000) / 3600


def eda_peak_mb(spd: Path) -> float | None:
    f = spd / "eda.out"
    if not f.is_file():
        return None
    v = [float(x) for _, x in MAXMEM.findall(f.read_text(errors="replace"))]
    return max(v) if v else None


def judge(job: str, jd_new: Path, jd_old: Path, man_row: dict) -> dict:
    r: dict = {"job_id": job, "new": str(jd_new), "old": str(jd_old)}
    ln, lo = jd_new / "label.json", jd_old / "label.json"
    if not ln.is_file():
        r.update(pass_=False, why="새 label.json 없음 (아직 안 끝났거나 탈락)")
        return r
    new = json.loads(ln.read_text())
    old = json.loads(lo.read_text()) if lo.is_file() else None
    # 1) against the 1-core label
    c1 = []
    for k in TARGETS + ("bsse_shift_kcal",):
        a, b = new.get(k), (old or {}).get(k)
        d = (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        c1.append({"target": k, "old": b, "new": a, "diff": d, "ok": d is not None and abs(d) <= 0.01})
    r["c1"] = c1
    r["c1_pass"] = old is not None and all(x["ok"] for x in c1)
    # 2) against labels_all (trial-run check "P2")
    p2 = d0_compare.compare(job, man_row, new, 0.1)
    r["c2"] = p2
    r["c2_pass"] = bool(p2["ok"])
    # 3) gates, uniformity, %pal 8, 7 outputs
    g = subprocess.run([sys.executable, str(HERE / "gates.py"), str(jd_new)], capture_output=True, text=True)
    ml = subprocess.run([sys.executable, str(HERE / "method_lines.py"), str(jd_new)], capture_output=True, text=True)
    spd = jd_new / "sp"
    eda_out = (spd / "eda.out").read_text(errors="replace") if (spd / "eda.out").is_file() else ""
    pal8 = re.search(r"%pal\s+nprocs\s+8\b", eda_out, re.I) is not None
    bad_out = [s for s in OUTS if "ORCA TERMINATED NORMALLY" not in ((spd / f"{s}.out").read_text(errors="replace")
                                                                    if (spd / f"{s}.out").is_file() else "")]
    r["c3"] = {"gates_rc": g.returncode, "gates_tail": g.stdout.strip().splitlines()[-3:],
               "method_lines_rc": ml.returncode, "method_lines_tail": ml.stdout.strip().splitlines()[-3:],
               "eda_pal_nprocs_8": pal8, "outputs_not_normal": bad_out}
    r["c3_pass"] = g.returncode == 0 and ml.returncode == 0 and pal8 and not bad_out
    r["eda_h_old"], r["eda_h_new"] = eda_hours(jd_old / "sp"), eda_hours(spd)
    r["eda_peak_mb_old"], r["eda_peak_mb_new"] = eda_peak_mb(jd_old / "sp"), eda_peak_mb(spd)
    r["pass_"] = r["c1_pass"] and r["c2_pass"] and r["c3_pass"]
    return r


def fmt(v, f="{:.4f}"):
    return "–" if v is None else f.format(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config_run.yaml"))
    ap.add_argument("--manifest", default=str(HERE / "pilot_manifest.csv"))
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    scratch = Path(cfg["scratch"])
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    res = [judge(j, scratch / "jobs" / j, scratch / "jobs_pilot_v1" / j, man[j]) for j in JOBS]
    ok = all(r.get("pass_") for r in res)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "D0_RECHECK.json").write_text(json.dumps({"pass": ok, "eda_nprocs": cfg["sp_stage"]["eda_nprocs"],
                                                      "results": res}, indent=1, ensure_ascii=False, default=str))
    L = ["# D0_RECHECK — §4.2 (EDA 8코어 재계산)", "",
         f"판정: **{'PASS' if ok else 'FAIL'}** · config sp_stage.eda_nprocs = {cfg['sp_stage']['eda_nprocs']}", ""]
    for r in res:
        L += [f"## {r['job_id']}  — {'PASS' if r.get('pass_') else 'FAIL'}", ""]
        if "c1" not in r:
            L += [f"- {r.get('why')}", ""]; continue
        L += ["| 타깃 | 1코어 | 8코어 | 차이 (≤0.01) | labels_all | 차이 (≤0.1) |", "|---|---|---|---|---|---|"]
        p2 = {x["target"]: x for x in r["c2"]["rows"]}
        for x in r["c1"]:
            k = x["target"]
            col = next((c for c, ns in d0_compare.TARGETS if k.replace("_kcal", "").replace("_dft", "") == ns[0].replace("_kcal", "").replace("_dft", "")), None)
            y = p2.get(col) if col else None
            L.append(f"| {k} | {fmt(x['old'])} | {fmt(x['new'])} | {fmt(x['diff'])} {'' if x['ok'] else '←'} | "
                     f"{fmt(y['ref']) if y else '–'} | {fmt(y['diff']) if y and y['diff'] is not None else '–'} {'' if (not y or y['ok']) else '←'} |")
        c3 = r["c3"]
        L += ["", f"- 기준 1 (1코어 대비 ≤ 0.01): {'통과' if r['c1_pass'] else '불합격'}",
              f"- 기준 2 (labels_all 대비 ≤ 0.1): {'통과' if r['c2_pass'] else '불합격'} (최대 |차이| {r['c2']['max_abs_diff']:.4f})",
              f"- 기준 3: gates rc={c3['gates_rc']} · method_lines rc={c3['method_lines_rc']} · eda.out %pal nprocs 8: "
              f"{'있음' if c3['eda_pal_nprocs_8'] else '없음'} · 정상 종료 아닌 출력: {c3['outputs_not_normal'] or '없음'}"
              f" → {'통과' if r['c3_pass'] else '불합격'}",
              f"- EDA 실행 시간: 1코어 {fmt(r['eda_h_old'], '{:.2f}')} h → 8코어 {fmt(r['eda_h_new'], '{:.2f}')} h",
              f"- EDA 최대 메모리 (ORCA 보고, 프로세스당): 1코어 {fmt(r['eda_peak_mb_old'], '{:.0f}')} MB → 8코어 {fmt(r['eda_peak_mb_new'], '{:.0f}')} MB", ""]
    (out / "D0_RECHECK.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
