#!/usr/bin/env python3
"""make_tables.py: the two design tables that design_lists.py reads, taken from the committed d1_manifest.csv.

    python make_tables.py <d1_manifest.csv> <out_dir>     -> cores.csv, substituents.csv, results/tables_report.json

cores.csv         one row per core (60, manifest order): the manifest's dipole / skeleton columns, the dipole with [*] at
                  R1 (dipole_template), the dipole backbone SMARTS in (t_other, c, t_anion) order (triad) and its type.
substituents.csv  one row per R label (81, H included, manifest order): varied_group, attach, stage and the fragment
                  SMILES with [*] at the attachment atom.
A fragment is a substituted reactant minus its parent (the R1 = R2 = H reactant of the same core): the parent is
matched as a substructure and the one bond from a matched atom to the rest is cut. Check (the
"one_fragment_per_label" entry of tables_report.json): one fragment per label over all cores and both series (exit 3
otherwise; examples in the report).
"""
import collections
import csv
import json
import sys
from pathlib import Path

from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")

# dipole backbone (t_other, c, t_anion): the reacting atoms of the DIPOLE_PAT patterns of the interior-reaction
# enumerator (enumerate_interior.py, not included here), azide reordered
TRIAD = {3: ("[#6]#[N+]-[O-]", "propargyl-allenyl"), 5: ("[N]#[N+]-[N-]", "propargyl-allenyl"),
         6: ("[#6]=[N+]-[CH2-]", "allyl"), 8: ("[#6]=[N+]-[O-]", "allyl"), 11: ("[#6]=[O+]-[CH2-]", "allyl")}
H_FRAGMENT = "[H][*]"
CORE_COLS = ["core", "dipole_no", "dipole", "skeleton", "skeleton_slide", "skeleton_name", "dipole_template", "triad",
             "typ"]
SUB_COLS = ["label", "varied_group", "attach", "stage", "fragment"]


def cut(sub, parent):
    """{(template, fragment)} over the matches of parent in sub that leave exactly one bond to the rest."""
    m, q = Chem.MolFromSmiles(sub), Chem.MolFromSmiles(parent)
    out = set()
    for hit in m.GetSubstructMatches(q, uniquify=False, useChirality=False, maxMatches=1000):
        hs = set(hit)
        leave = [b.GetIdx() for b in m.GetBonds() if (b.GetBeginAtomIdx() in hs) != (b.GetEndAtomIdx() in hs)]
        if len(leave) != 1:
            continue
        fr = []
        pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(m, leave, addDummies=True, dummyLabels=[(0, 0)]),
                                  asMols=True, frags=fr, sanitizeFrags=True)
        if len(pieces) != 2:
            continue
        core_piece = fr[hit[0]]
        smi = [Chem.MolToSmiles(p) for p in pieces]
        out.add((smi[core_piece], smi[1 - core_piece]))
    return out


def main(manifest, out_dir):
    out_dir = Path(out_dir)
    rows = list(csv.DictReader(open(manifest, newline="")))
    parent = {}
    for r in rows:
        if r["R1"] == "H" and r["R2"] in ("H", "-"):
            parent[r["core"]] = (r["dipole_smiles"], r["dipolarophile_smiles"])
    cores, labels = {}, {}
    frags = collections.defaultdict(lambda: collections.defaultdict(list))     # label -> fragment -> [where]
    templates = collections.defaultdict(set)                                   # dipole_no -> dipole templates
    seen = set()
    for r in rows:
        core = r["core"]
        cores.setdefault(core, r)
        lab = r["R1"] if r["series"] == "R1" else r["R2"]
        labels.setdefault(lab, (r["varied_group"], r["attach"], r["stage"]))
        if (core, r["series"], lab) in seen or lab == "H":
            continue
        seen.add((core, r["series"], lab))
        side = 0 if r["series"] == "R1" else 1
        got = cut((r["dipole_smiles"], r["dipolarophile_smiles"])[side], parent[core][side])
        where = f"{core}:{r['series']}"
        if not got:
            frags[lab]["<no single cut>"].append(where)
        for tmpl, fr in got:
            frags[lab][fr].append(where)
            if side == 0:
                templates[int(r["dipole_no"])].add(tmpl)
    bad = {lab: {f: w[:6] for f, w in fs.items()} for lab, fs in frags.items() if len(fs) != 1}
    multi_tmpl = {k: sorted(v) for k, v in templates.items() if len(v) != 1}

    with open(out_dir / "cores.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CORE_COLS)
        for core, r in cores.items():
            no = int(r["dipole_no"])
            w.writerow([core, no, r["dipole"], r["skeleton"], r["skeleton_slide"], r["skeleton_name"],
                        sorted(templates[no])[0], *TRIAD[no]])
    with open(out_dir / "substituents.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(SUB_COLS)
        for lab, (vg, att, st) in labels.items():
            fr = H_FRAGMENT if lab == "H" else sorted(frags[lab])[0]
            w.writerow([lab, vg, att, st, fr])
    rep = dict(rdkit=rdBase.rdkitVersion, manifest=str(manifest), rows=len(rows), cores=len(cores),
               labels=len(labels), parents=len(parent), h_fragment=H_FRAGMENT,
               n_cuts={lab: sum(len(w) for w in fs.values()) for lab, fs in frags.items()},
               dipole_templates={k: sorted(v) for k, v in templates.items()},
               one_fragment_per_label=dict(ok=not bad and not multi_tmpl, labels_with_several_fragments=bad,
                                           dipoles_with_several_templates=multi_tmpl))
    (out_dir / "results").mkdir(exist_ok=True)
    json.dump(rep, open(out_dir / "results" / "tables_report.json", "w"), indent=1)
    print("cores", len(cores), "labels", len(labels), "one fragment per label", rep["one_fragment_per_label"]["ok"])
    return 0 if rep["one_fragment_per_label"]["ok"] else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
