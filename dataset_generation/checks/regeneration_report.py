#!/usr/bin/env python3
"""regeneration_report.py: summary of the manifest regeneration,
dataset_generation/design/results/regeneration_report.json, from the run folders of the two environments (two RDKit
versions).

    python regeneration_report.py <out.json> <tag>=<run folder> [<tag>=<run folder> ...]       (stdlib)

A run folder (dataset_generation/design/jobs/regenerate_manifest.slurm) holds gen_rc, d1_manifest.csv (if the generator
finished), check_list.json (check_manifest.py), check_cells.json (check_cells.py), stereo_log.json
(stereo_log_summary.py) and T08823.json. The "regeneration" entry of each environment passes when the generator
finished, the file has 11,596 rows in 6,460 cells, the six checks of check_manifest.py pass on the whole file, no cell
fails in check_cells, and T08823 holds the committed (trans) diastereomer (T08823.json: mirror-folded keys compared in
the run environment).
"""
import csv
import json
import sys
from pathlib import Path


def load(p):
    return json.load(open(p)) if Path(p).is_file() else None


def main(out, *runs):
    rep, ok_all = {}, True
    for spec in runs:
        tag, d = spec.split("=", 1)
        d = Path(d)
        gen_rc = int((d / "gen_rc").read_text().strip()) if (d / "gen_rc").exists() else None
        full, cells, js = load(d / "check_list.json"), load(d / "check_cells.json"), load(d / "stereo_log.json")
        rows = cells_n = None
        t08823 = None
        if (d / "d1_manifest.csv").exists():
            R = list(csv.DictReader(open(d / "d1_manifest.csv", newline="")))
            rows, cells_n = len(R), len({r["cell_id"] for r in R})
            t = next((r for r in R if r["job_id"] == "T08823"), None)
            t08823 = t and dict(ts_id=t["ts_id"], product_smiles=t["product_smiles"])
        t_ok = (load(d / "T08823.json") or {}).get("same_diastereomer_as_committed")
        g = dict(generator_finished=gen_rc == 0, rows_11596=rows == 11596, cells_6460=cells_n == 6460,
                 check_list=bool(full and full.get("ok")), cells_none_failed=bool(cells and cells["cells_failed"] == 0),
                 check_cells=bool(cells and cells.get("ok")), T08823_trans=bool(t_ok))
        ok = all(g.values())
        ok_all &= ok
        rep[tag] = dict(rdkit=(full or cells or {}).get("rdkit"), generator_rc=gen_rc, rows=rows, cells=cells_n,
                        regeneration=dict(ok=ok, parts=g), T08823=t08823,
                        checks_whole_file={k: v["ok"] for k, v in (full or {}).get("gates", {}).items()},
                        string_equal=(full or {}).get("string_equal"), file_sha256_equal=(full or {}).get("file_sha256_equal"),
                        sha256_regenerated=(full or {}).get("sha256_regenerated"),
                        row_same_diastereomer=(full or {}).get("row_product_key", {}).get("equal"),
                        cells_failed=(cells or {}).get("cells_failed"), failed_cells=(cells or {}).get("failed_cells"),
                        checks_per_cell={k: v["ok"] for k, v in (cells or {}).get("gates", {}).items()},
                        stereo_log=js and {k: js[k] for k in ("optimisations", "iso_N", "iso_E2", "ref_E2", "ref_N", "unmapped_records")},
                        retry_cells=js and dict(n=js["retry_cells"]["n"], seed_position=js["retry_cells"]["seed_position"],
                                                records_not_one_cell=js["retry_records_not_one_cell"],
                                                cells=js["retry_cells"]["cells"]))
    rep = dict(spec="reaction list regenerated in two RDKit versions", runs=rep, ok=ok_all)
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print("regeneration", ok_all, {k: v["regeneration"] for k, v in rep["runs"].items()})
    return 0 if ok_all else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
