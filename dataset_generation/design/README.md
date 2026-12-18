# Reaction-list generator of the dataset (stage 0)

This folder holds the code that generates `dataset_generation/src/d1_run/d1_manifest.csv`, the list of the 11,596
transition states of the dataset (one row per transition state, diastereomers resolved). The DFT stage reads this file
as its input.

## Design

Five 1,3-dipoles (nitrile oxide, azide, azomethine ylide, nitrone, carbonyl ylide) react with twelve dipolarophile
skeletons: A alkene, A′ 2-methylpropene, A″-E (E)-2-butene, A″-Z (Z)-2-butene, B norbornene, B′
2,3-dimethylnorbornene, C alkyne, C′ 2-butyne, D cyclooctyne, D′ 3,3-dimethylcyclooctyne, and cis- and
trans-3,8-dimethylcyclooctyne (`cores.csv`; the code writes A′, A″-E, A″-Z, B′, C′, D′ and the two
3,8-dimethylcyclooctynes as `Ap`, `AppE`, `AppZ`, `Bp`, `Cp`, `Dp`, `DppC` and `DppT`).
The skeletons A, B, C and D carry two substitution sites (R1, R2); the fixed skeletons carry R1 only. One site is
substituted at a time and the other is H:

- R1 series: R1 = one of 81 variants, R2 = H; R2 series: R2 = one of the 80 non-H variants, R1 = H;
- the 81 variants are 21 substituents attached directly (H included) and 20 non-H substituents on a phenyl ring at
  the para, meta or ortho position (aryl + H = Ph, so H appears only as a direct substituent);
- the 21 substituents follow the substituent sets of Hansch et al. (1973) and Topliss (1972): NH2, NMe2, OMe, OH,
  SMe, Me, tBu, Ph, benzyl, H, Ac, F, Cl, Br, CN, CHO, CO2Me, CF3, NO2, SiMe3, tosyl.

The products are resolved into diastereomers (enantiomers merged), with suprafacial addition on the dipolarophile;
each regiochemistry of a reaction gets its own rows. The header of `make_ts_rows.py` lists the stereo elements that
are enumerated.

| file | content |
|---|---|
| `cores.csv` | one row per core (dipole x skeleton, 60 rows): dipole, skeleton, the dipole with `[*]` at R1, the dipole backbone SMARTS |
| `substituents.csv` | one row per R label (81 rows, H included): varied group, attachment (direct, p, m, o), fragment SMILES with `[*]` at the attachment atom |
| `make_tables.py` | builds the two tables from a manifest (`python make_tables.py <d1_manifest.csv> <out_dir>`) |
| `make_ts_rows.py` | the generator: reactants, regio products, transition-state rows -> parquet |
| `chem.py`, `design_lists.py` | reactant assembly and regio products; the tables as the lists `DIPOLES` and `VAR` |
| `finalize_manifest.py` | parquet -> `d1_manifest.csv` (`job_id`, `kind`, `meta_rxn_id`, `n_siblings`, row order, column order) |
| `check_committed_stereo.py` | stereochemistry check of a manifest, independent of the generator |

**Atom numbering and regiochemistry.** Atoms are numbered dipole first, then dipolarophile. Regio `r1` is the
direction in which the anionic terminus of the dipole bonds to the reacting atom that comes first in the
dipolarophile string. When the product sets of the two directions are equal up to mirror images, the reaction has a
single regiochemistry. Rows are ordered by (attachment stage, dipole number, skeleton order, generator order); the
generator order is the R1 series, then the R2 series, with labels in byte order (`Ac, Bn, Br, CF3, CHO, ...`).

## Stereo judgement

`make_ts_rows.py` embeds each product with ETKDG (v3, chirality enforced) and judges two relative configurations
on an MMFF94-optimised copy of the embedded structure (UFF when MMFF94 has no parameters, at most 2,000 steps):

- norbornene ring fusion (`face`, exo or endo): the side of the mean plane of the two bridgehead and the two fused
  atoms on which the one-carbon bridge lies, compared with the side of the new five-membered ring;
- 2-butene (`butene_rel`, cis or trans): the Me-C-C-Me dihedral of the two methyls, cis below 60°.

When the judgement fails on one structure, the next seed of the list 7, 11, 19, 31, 43, 59, 71, 83, 97, 101 is
tried; when all fail, the run stops with an `assert`. Stereo tags are read from the unoptimised embedded structure.
With `STEREO_LOG=<folder>`, every judgement and optimisation is written to `<folder>/stereo.<pid>.jsonl`.

## Running

From the repository root (the `d1_env` environment; the tables are the committed ones):

```bash
python dataset_generation/design/make_ts_rows.py <ts_rows.parquet>
python dataset_generation/design/finalize_manifest.py <ts_rows.parquet> <d1_manifest.csv>
```

The parquet output needs pyarrow; the check jobs below install it once into `$D1PATH_PYARROW` with `pip --target`
and add it to `PYTHONPATH`, so the `d1_env` environment itself is not changed.

## Checks

**Regeneration with two RDKit versions.** `regenerate_manifest.slurm` regenerates the manifest in two environments,
one per array task: 0 = the `d1_env` environment (RDKit 2024.03.2), 1 = a virtual environment with RDKit 2026.03 from PyPI.
Each task runs `make_ts_rows.py` (with the stereo log) -> `finalize_manifest.py` ->
`dataset_generation/checks/check_manifest.py`
(its six checks on the whole file) -> `dataset_generation/checks/check_cells.py` (per reaction cell) ->
`dataset_generation/checks/stereo_log_summary.py`, in `$D1PATH_WORK/regeneration/<environment>`.
`regenerate_manifest_report.slurm` then writes
`results/regeneration_report.json`.

```bash
sbatch --array=0-1 dataset_generation/design/jobs/regenerate_manifest.slurm
sbatch --dependency=afterany:<array job> dataset_generation/design/jobs/regenerate_manifest_report.slurm
```

| item (`regeneration_report.json`) | `d1_env` environment, RDKit 2024.03.2 | RDKit 2026.03.6 |
|---|---|---|
| rows, reaction cells | 11,596, 6,460 | 11,596, 6,460 |
| the six checks of `check_manifest.py` (whole file and per cell) | all pass | all pass |
| `product_smiles`, `mapped_smiles`, `rxn_smiles` equal to the committed strings | 11,355 of 11,596 | 11,596 of 11,596 |
| file sha256 equal to the committed `d1_manifest.csv` | no | yes |
| rows with the same diastereomer as the committed row of the same `ts_id` | 11,538 | 11,596 |
| cells that needed a second seed | 0 | 0 |
| judgements that failed on the unoptimised structure and passed after optimisation | 16 | 49 |
| optimisations (all MMFF94) / optimisations that changed the stereo | 7,818 / 0 | 7,818 / 0 |

With RDKit 2026.03.6 the generator reproduces the committed `d1_manifest.csv` byte for byte. With RDKit 2024.03.2
every check passes as well, but canonical SMILES and the choice of the mirror-image representative depend on the RDKit
version: 241 rows have different strings, and 58 rows differ only in the order of siblings within their group.

**Stereochemistry of the committed manifest.** `check_committed_stereo.slurm` checks every row of the skeletons with
a relative configuration (A″-E, A″-Z, B, B′) on structures embedded with the ten seeds above and optimised with
MMFF94, independently of the generator (`d1_env` environment; output `results/committed_stereo.json`):

```bash
sbatch dataset_generation/design/jobs/check_committed_stereo.slurm
```

| skeleton | rows | agree | disagree | undecided |
|---|---|---|---|---|
| B (exo/endo) | 2,570 | 2,570 | 0 | 0 |
| B′ (exo/endo) | 1,290 | 1,290 | 0 | 0 |
| A″-Z (cis) | 645 | 645 | 0 | 0 |
| A″-E (trans) | 645 | 347 | 0 | 298 |

The 2-butene rows are judged by the median Me-C-C-Me dihedral over the seeds (below 60° cis, above 90° trans,
undecided in between). The 298 undecided A″-E rows lie between 60° and 90°; the smallest median of all A″-E rows is
68.4° (`dihedral_median_range`). A second test that
reads the configuration instead of the conformation (the signed volume of the previous ring atom, the next ring atom
and the methyl at each of the two ring atoms; equal signs = cis) gives trans for all 645 A″-E rows and cis for all
645 A″-Z rows. No optimisation changed the stereo of a structure.

## Why the DFT stage reads the committed manifest

autodE builds the molecules in the atom order of `rxn_smiles` and `product_smiles`, and the transition-state
searches and the ledger follow that order. A regeneration with another RDKit version can change the canonical SMILES
strings and the mirror-image representative (the 241 rows above); the same reaction would then have another atom
order and no longer match the computed transition states and single points. The regenerated file is therefore only
compared with the committed one, never used as input.
