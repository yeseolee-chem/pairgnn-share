# Provenance of upstream_data

For every file in `upstream_data/` the table names the script that wrote it, the source file it was taken from and how
the two relate. Script and source paths are relative to `dataset_generation/src/eda_asm/`: the scripts are kept there, and the source
files, result files of the source tree, are kept there under the same paths. Two sources are folders on the
cluster file system that are not part of this repository; their paths use the variables of `dataset_generation/site.env.example`
(`$G2R_ROOT`, `$D1LADDER_SCRATCH`).

| `upstream_data/` file | written by | source file | relation | sha256 of the `upstream_data/` file |
|---|---|---|---|---|
| `dataset/token_manifest.csv` | `analysis/deploy/tokens_lf.py tokens` (stage-5 script, run in stage 6 with the job `analysis/g2r/jobs/g_g2r.slurm`) | `analysis/g2r/results/lf/fu2_lf/T_manifest.csv` | identical | `f424d12d50f9be0753e9cc43b082b042f47a231809fec498f2ee28c90762018e` |
| `dataset/token_report.json` | the same step | `analysis/g2r/results/lf/fu2_lf/T_report.json` | 4 of the 21 top-level keys kept (`elements`, `bin_cols`, `num_cols`, `glob_cols`), with the same values | `530ca74e3984790078a2850536bf1e34aace656dcb1bbf859b62c366292eff65` |
| `dataset/cores.csv` | `pairgnn/scripts/build_tables.py --write` | `pairgnn/data/cores.csv` | identical | `ee3663a59b622b728abb219be5660edb64c402f1a115baf91dc6539e9a669696` |
| `dataset/families.csv` | the same | `pairgnn/data/families.csv` | identical | `10e1d170bc9a744c9745d8263a0f48be63f2500b5323ad27c18becf49e9356ac` |
| `dataset/reactions.csv` | the same | `pairgnn/data/reactions.csv` | the first four columns (`rxn_id`, `job_id`, `core`, `fold`) of all 8,594 rows | `33f8a0216033129a35d0706b6520602d0eb56be2385f4d147ae1e371d16edc62` |
| `references/X_targets.csv` | `analysis/d1_g2/prep_x.py run` | `analysis/d1_g2/results/X_targets.csv` | identical (9,266 rows) | `52e433439703feac3c2cbfdaa4572c4647bc130259f6f0142912035f51ac15e5` |
| `references/V_targets.csv` | `analysis/d1_ladder/refs_v.py targets` | `analysis/d1_ladder/results/V_targets.csv` | identical | `d8cefffe8739d1b5774394e17d576b6aae8b730a5af972a632160444eb227c3b` |
| `references/V_decide.json` | `analysis/d1_ladder/refs_v.py decide` (also called by `refs_v.py chain`) | `analysis/d1_ladder/results/V_decide.json` | identical | `f6f502e95440bca9256320b9ca18189cbb1588cecbdf482c5973f704707674f3` |
| `references/V_targets_report.json` | `analysis/d1_ladder/refs_v.py targets` | `analysis/d1_ladder/results/V_targets_report.json` | 8 of the 29 top-level keys kept, with the same values | `511ad2d043015ae1865c0557b7fe3eedc9369b34f8c2d4560a9d4c04e0789536` |
| `references/V/mols/<mid>/summary.json` (152 files) | `analysis/d1_ladder/refs_v.py work` (conformer search and DFT, one molecule at a time) | `$D1LADDER_SCRATCH/V/mols/<mid>/summary.json` | all 152 identical | one per file |
| `baseline/inner_folds.csv` | `analysis/espb/prep.py` | `analysis/espb/results/P_inner_folds.csv` | identical | `cf94c9c02b34615312bff7fb4928f994cd4f97e3416b45db8ccac718733255ee` |
| `tokens/tokens_01.tar.gz` | `analysis/deploy/tokens_lf.py tokens` (= `analysis/d1_pair/fu2/atoms.py root tokens`) | `$G2R_ROOT/lf/fu2_lf/tokens/<rxn_id>.npz` | one member per row of `dataset/token_manifest.csv` (8,617), with the sha256 of that row | — |

"Identical" means the same sha256. For the sources inside this repository the relations can be checked with
`sha256sum`, and for the two JSON reports by comparing the kept keys. Some of the sha256 values are also recorded where
the files were written or are read: `manifest_sha256` in `analysis/g2r/results/lf/fu2_lf/T_report.json`
(`token_manifest.csv`), `sha256` in `analysis/d1_g2/results/X_report.json` and `UP_SHA` in
`pipeline/references/make_references.py`
(`X_targets.csv`, `V_targets_report.json`), `outputs` in `analysis/d1_ladder/results/V_targets_report.json`
(`V_targets.csv`) and `outputs` in `analysis/espb/results/P_report.json` (`inner_folds.csv`); `UP_BLOB` in
`pipeline/references/make_references.py` records the git blob ids of `V_targets.csv` and `V_decide.json`. In the source
tree, `token_manifest.csv`, `token_report.json` and `inner_folds.csv` are named `T_manifest.csv`, `T_report.json` and
`P_inner_folds.csv`.

`python pairgnn/scripts/build_tables.py --check`, run from `dataset_generation/src/eda_asm/`, rebuilds the dataset tables
`pairgnn/data/*.csv` in memory from the result files listed in its header and compares them with the copies in the
repository. The stages and the commands that wrote the other files are in `dataset_generation/README.md`.
