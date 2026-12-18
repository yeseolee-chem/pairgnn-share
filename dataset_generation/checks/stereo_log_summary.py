#!/usr/bin/env python3
"""stereo_log_summary.py: the stereo-judgement log of make_ts_rows.py (written when STEREO_LOG is set) in numbers.

    python stereo_log_summary.py <log folder> <out.json>     (the environment of the run: imports dataset_generation/design)

Records (make_ts_rows._jlog): opt (one per optimisation: force field, stereo changed), ref_N (seed of the reference
isomer, norbornene), ref_E2 (reference isomer after the 2-butene flip), iso_N / iso_E2 (one per isomer judgement: n = the
seed position used, n0 = the first seed that embedded, raw_first_ok = the judgement on that first structure before
optimisation). A retry is a judgement whose structure is not the first embedded one (n != n0). Cells: mapped product ->
cell_id via chem.enumerate_products over all reactant combinations, as make_ts_rows.run() builds them (AppE / AppZ by
rel).
"""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "design"))
import make_ts_rows as G  # noqa: E402


def cell_of_mapped():
    out = {}
    for no, dname, dt, triad, typ in G.DIPOLES:
        for sk, slide, sname, st, bond, rule, hasR2 in G.SKEL:
            combos = ([(v, G.H) for v in G.VAR] + [(G.H, v) for v in G.VAR if v[0] != "H"]) if hasR2 \
                else [(v, None) for v in G.VAR]
            for v1, v2 in combos:
                dip = G.assemble(dt, v1[3])
                d2 = G.assemble(st, v2[3]) if hasR2 else G.assemble(st, None)
                cell = f"{G.DIP_CODE[no]}{no}-{sk}_{v1[0]}_{v2[0] if v2 else '-'}"
                for k, p in enumerate(G.enumerate_products(dip, d2, typ, bond, triad), start=1):
                    out.setdefault(p["product_mapped"], []).append((cell, k, sk))
    return out


def main(log_dir, out):
    recs = []
    for f in sorted(Path(log_dir).glob("stereo.*.jsonl")):
        recs += [json.loads(ln) for ln in open(f) if ln.strip()]
    opt = [r for r in recs if r["k"] == "opt"]
    rep = dict(records=len(recs), optimisations=dict(n=len(opt), force_field=dict(collections.Counter(r["ff"] for r in opt)),
                                                     stereo_changed=sum(r["changed"] for r in opt),
                                                     changed_examples=[r for r in opt if r["changed"]][:20]))
    cmap = cell_of_mapped()
    judged = [r for r in recs if r["k"] in ("iso_N", "iso_E2", "ref_E2")]
    for kind in ("iso_N", "iso_E2", "ref_E2"):
        rs = [r for r in judged if r["k"] == kind]
        retry = [r for r in rs if r["n"] is not None and r["n"] != r["n0"]]
        rep[kind] = dict(n=len(rs), failed=sum(r["n"] is None for r in rs), retries=len(retry),
                         seed_position_used=dict(sorted(collections.Counter(str(r["n"]) for r in rs).items())),
                         original_judgement_failed_on_first=sum(not r["raw_first_ok"] for r in rs),
                         fixed_by_optimisation_alone=sum((not r["raw_first_ok"]) and r["n"] == r["n0"] for r in rs))
    rn = [r for r in recs if r["k"] == "ref_N"]
    rep["ref_N"] = dict(n=len(rn), seed_position_used=dict(sorted(collections.Counter(str(r["n"]) for r in rn).items())))

    def cells(r):
        """cells of a record: the AppE and AppZ products share their stereo-free mapped string; rel tells them apart."""
        c = cmap.get(r["mp"], [("?", 0, "?")])
        if r.get("rel"):
            c = [x for x in c if x[2] == ("AppE" if r["rel"] == "trans" else "AppZ")]
        return c

    rcells = collections.defaultdict(list)
    ambiguous = 0
    for r in judged:
        if r["n"] is not None and r["n"] != r["n0"]:
            cs = cells(r)
            ambiguous += len(cs) != 1
            for cell, k, _ in cs:
                rcells[cell].append(dict(kind=r["k"], regio=k, seed=r["seed"], n=r["n"], s=r.get("s")))
    rep["retry_records_not_one_cell"] = ambiguous
    rep["retry_cells"] = dict(n=len(rcells), seed_position=dict(sorted(collections.Counter(
        str(x["n"]) for v in rcells.values() for x in v).items())), cells=dict(sorted(rcells.items())))
    rep["unmapped_records"] = sum(r["mp"] not in cmap for r in judged)
    json.dump(rep, open(out, "w"), indent=1)
    print("stereo log", {k: rep[k] for k in ("records", "unmapped_records")}, "retry cells", len(rcells),
          "opt changed", rep["optimisations"]["stereo_changed"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
