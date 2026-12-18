"""design_lists.py: DIPOLES and VAR for make_ts_rows.py, read from cores.csv and substituents.csv in this folder.

The two lists have the tuple shapes that run() in make_ts_rows.py unpacks. Both tables were taken from the committed
d1_manifest.csv (make_tables.py, with its one-fragment-per-label check) and the order (DIPOLES by dipole number, VAR in
substituents.csv order = stage, then label in byte order) is the one under which make_ts_rows.py + finalize_manifest.py
give the committed row order.
  DIPOLES  (dipole_no, dipole, dipole_template with [*] at R1, triad = backbone SMARTS (t_other, c, t_anion), typ)
  VAR      (label, varied_group, attach, fragment with [*], stage); H included, stage 1-4 = direct, p, m, o
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(name):
    with open(os.path.join(HERE, name), newline="") as f:
        return list(csv.DictReader(f))


_dip = {}
for _r in _rows("cores.csv"):
    _dip.setdefault(int(_r["dipole_no"]), (int(_r["dipole_no"]), _r["dipole"], _r["dipole_template"], _r["triad"], _r["typ"]))
DIPOLES = [_dip[k] for k in sorted(_dip)]
VAR = [(r["label"], r["varied_group"], r["attach"], r["fragment"], int(r["stage"])) for r in _rows("substituents.csv")]
