"""sitecustomize.py — xTB-from-DFT geometry / feature jobs only (jobs/g_env.sh puts this folder on PYTHONPATH).

The rev 4-6 element tables have no Si, so every SiMe3 row of the dataset (442 of the 8,659 g1 targets) would stop with a KeyError.
Add the Si entries, nothing else: fragmenter.COV (covalent radius 1.11 A; Cordero et al., Dalton Trans. 2832 (2008),
doi:10.1039/b801115j), fragmenter.Z (14), rev5_common.BONDI (van der Waals radius 2.10 A; Bondi, J. Phys. Chem. 68,
441 (1964), doi:10.1021/j100785a001), rev5_common.GFN2_VALENCE (4 valence electrons). The earlier development dataset contains no Si, so none of its
values can change (the checks `d1_g1.py g0` and `d1_features.py f0check` cover that path). The rev 4-6 files are
not edited; this runs at interpreter start, so the spawned ext_features / multiprocessing workers get it too.
"""
import os
import sys

_esp = os.environ.get("D1PAIR_ESP_DIR")
if _esp:
    if _esp not in sys.path:
        sys.path.append(_esp)
    import fragmenter as _fr
    import rev5_common as _r5
    _fr.COV.setdefault("Si", 1.11)
    _fr.Z.setdefault("Si", 14)
    _r5.BONDI.setdefault("Si", 2.10)
    _r5.GFN2_VALENCE.setdefault("Si", 4)
    os.environ["D1PAIR_SI_PATCH"] = "1"
