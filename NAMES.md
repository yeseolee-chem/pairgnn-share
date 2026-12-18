# Names in the code and data files

The text of this repository uses descriptive names. Some file names, folder names, identifiers, environment variables
and column names inside the vendored code (`dataset_generation/src/`, `pipeline/labels/vendor/`,
`pipeline/references/vendor/`, `pipeline/baseline/vendor/`) and inside the data files are the names under which that
code was run. They are kept unchanged, because changing them would change the code that produced the data or the
recorded data itself. This table explains them.

| name in code or data | meaning |
|---|---|
| `d1`, `D1`, `d1_` and `D1_` (prefixes), `d1_manifest.csv` | the dataset of this work and its reaction list (11,596 transition states) |
| `d1`, `d2` (label columns, `reactions.csv`) | distortion energy of the dipole (fragment A) and of the dipolarophile (fragment B), kcal/mol |
| `d0`, `D0`, `d0_compare.py`, `d0_recheck.py`, `D0_replay`, `D0_control` | an earlier development dataset; the stage-1 driver recomputes two of its reactions (C0020, C0105) as control rows and compares them with it as a run check |
| `A`, `B`, `C`, `D`, `Ap`, `Bp`, `Cp`, `Dp` (column `skeleton`) | dipolarophile skeletons of the design: alkene, norbornene, alkyne, cyclooctyne and their methylated forms (`dataset_generation/design/README.md`) |
| `DppC`, `DppT`, `D''` | the cis- and trans-3,8-dimethylcyclooctyne skeletons (1,290 transition states, not carried to the xTB stages) |
| `AppE`, `AppZ`, `Bp` | the (E)-2-butene, (Z)-2-butene and 2,3-dimethylnorbornene skeletons |
| `g1`, `G1` (structure folders, `G1_ROOT`) | the structure slot that `xtb_slice.py` reads. Originally the GFN2-xTB structures re-optimised from the DFT structures (`g1_geom.py`; the HF single points of stage 2 and an earlier feature run use these). For the released tokens (token version `fu2-tokens-3-lf`), `deploy/feat_lf.py` and `deploy/tokens_lf.py` set `G1_ROOT=$DEP/g2lf_final`, the stage-4 xTB transition states computed without labels, and give `ESPLEY_PROF` an empty folder, so the model inputs contain no DFT structure |
| `g2`, `G2`, `d1_g2/` | xTB transition-state structures (stage 4) |
| `G1`, `G2`, `G3` (label checks; `g1_identity`, `g2_sum6_minus_bond`, `g3_channel_closure` in `gates.py`) | energy-identity checks of the labels: distortion + interaction = barrier; sum of the six interaction channels = bond energy; channel closure to the barrier |
| `ghost` | basis-set superposition shift of the interaction energy (interaction - bond energy) |
| `g2r/` | stage 3 (xTB targets) and stage 6 (xTB rerun, repair and tolerance) |
| `deploy/`, `*_lf.py`, `lf` | stage 5: frequencies, global features and atom tokens |
| `fu2/`, `FU2_*` | stage 5: atom features of the tokens |
| `d1_pair/`, `d1pair_common.py`, `D1PAIR_*` | stage 7: core folds and the dataset tables (the shared module and variables of the pair analysis) |
| `gnn3/`, `gnn3r2/`, `gnn3r` | stage 7: dataset definition, families and pairs (the folder names come from an earlier model package; `gnn3r` is an earlier version of `gnn3r2/` that is not part of this repository) |
| `espb/`, `ESPB_SCRATCH` | stage 7: inner folds of the baseline |
| `ESPF_*`, `ef_common.py` | environment variables and shared module of the baseline training code |
| `ESPLEY46`, `X46` | the 46 xTB descriptors of Espley et al. (2024) used by the baseline |
| `espley_xtb_repro/`, `rev5`, `rev6` | xTB descriptor code after Espley et al. (2024), reused in stage 5 |
| `EB` (baseline unit names), `arm` (key of the baseline unit records), `test_mae_T_fam` | the baseline models of this work (support vector regression, `SVR`; four-layer network, `NN4`); the vendored baseline code reads `arm` = `EB`, and `test_mae_T_fam` is the MAE of a unit over every within-family test pair |
| `cr`, `cr2` | stage 2: unified reference energies of the reactant fragments |
| `Q_*`, `refs_q.py` | stage 2: audit of the reference structures |
| `V_*`, `V/mols/V*`, `refs_v.py` | stage 2: conformer search for the new reference structures (152 targets, 505 conformers) |
| `d1_ladder/`, `lad_common.py` | stage 2 code folder |
| `d1_hf/`, `D1-HF`, `D1HF_*` | HF/6-31G* single points that stage 2 runs before each new reference; no label or model input uses them |
| `X_targets.csv`, `x_targets.py` | stage 3: the reactions carried to the xTB stage |
| `T_*`, `token_manifest.csv` | token files of the dataset (`T_manifest.csv`, `T_report.json` in the source tree) |
| `T1`, `fold` | core 5-fold split (`d1_split.py`, seed 20261019) |
| `T2` | the core 5-fold split with the pairs of 11 families held out of every training set (`d1_split.py`) |
| `P_inner_folds.csv` | inner folds of the baseline (file name read by the vendored baseline code) |
| `UBAI`, `ubai/`, `UBAI_JOBS`, `ubai_jobs`, `Nurion`, `nurion/`, `orig_nurion/` | the two clusters of stage 1: a Slurm cluster and a PBS cluster (9,438 of the 9,496 finished reactions ran on the PBS cluster) |
| `d1_ledger` | the run ledger of stage 1 |
| `pilot`, `d1_autode_pilot/`, `pilot_*.csv` | the stage-1 transition-state search and label code (the folder name dates from its first runs); the comments of stage 1 call those first runs the trial run |
| `canary`, `m1`, `tasks_m1.csv` | the first small runs of the stage-1 driver |
| `S0`, `s0_*.sh` | host check before a run |
| `relay`, `harvest`, `pack`, `interim` | stage-1 driver steps: job relay, result collection, job packing, interim aggregation |
| `site_si/`, `sitecustomize.py` | covalent radius of Si set to 1.11 Å (Cordero et al. 2008) in fragment detection |
| `b3lyp_full/`, `build_strategy/` | single-point input builder of stage 1 |
| `eda_asm`, `EDA-ASM` | the source tree from which `dataset_generation/src/` was taken |
| `label_true/` | label parsing code of stage 1 |
| `D1PATH_*`, `D1_PY`, `D1_REPO`, `D1_ENV_ROOT` | environment variables that point the vendored code at its folders (`dataset_generation/site.env.example`) |
| `D1G2_SCRATCH`, `D1LADDER_SCRATCH`, `G2_ROOT`, `G2R_ROOT`, `GNN3_SCRATCH`, `GNN3R2_SCRATCH` | further environment variables of the stage code; `dataset_generation/site.env.example` lists every variable with the files that read it |
| `reactot`, `venv5`, `espley`, `env_d1fu2`, `d1_env` | names of the software environments (`dataset_generation/envs/`) |
| `labels_d1.json`, `labels_d1_cr2.json` | labels before and after the reference unification |
| `P-*`, `M-*`, `D-*`, `F-*`, `R-*`, `U-*`, `X-*` (keys in run records) | identifiers of checks in the run records |
