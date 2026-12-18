# dataset_generation/src: stages and files

The three trees keep the folder layout of the code base they were run from, because the code finds its root from
its own location. Folder, file and variable names that come from that code base are explained in `NAMES.md` at the
repository root.

| tree | content | stages |
|---|---|---|
| `d1_run/` | the stage-1 run tree: committed reaction list `d1_manifest.csv`, task lists, the per-reaction driver, the drivers for the PBS cluster (`nurion/`) and the Slurm cluster (`ubai/`), ledger and gate code, unit tests (`tests/`) | 0 (reaction list), 1 |
| `eda_asm_d1env/` | the code the DFT and xTB TS stages import: the stage-1 TS search and label scripts and `config.yaml` (`D1_build/d1_autode_pilot/`), the fragmenters, the ORCA output parsers (`label_true/scripts/`) | 1, 4 |
| `eda_asm/` | the code of stages 2-7 (`analysis/<step>/`) with the results it wrote (`analysis/<step>/results/`), and the model-table builder (`pairgnn/`) | 2-7 |

In the table below, `analysis/` stands for `eda_asm/analysis/` and `ts_code/` for
`eda_asm_d1env/D1_build/d1_autode_pilot/`.

| stage | entry files | modules used with them | environment (`dataset_generation/envs/`) |
|---|---|---|---|
| 0 design | `dataset_generation/design/make_ts_rows.py`, `finalize_manifest.py` | `dataset_generation/design/chem.py`, `design_lists.py` | `d1_env` |
| 1 DFT labels | `d1_run/{run_task.sh, worker_pool.sh, pack_job.sh, cycle_tools.py, harvest.py, aggregate_run.py, make_tasks_all.py, preflight.py}`, `d1_run/nurion/main_submit.sh`, `d1_run/ubai/relay.slurm` | `ts_code/{run_ts, stereo_utils, make_reference, build_sp_inputs, assemble, orca_direct, pilot_common}.py`, `d1_run/{stereo_check, gates, ledger, orca_parse, method_lines, verify_job}.py` and the per-reaction run-check module of `d1_run/`, `eda_asm_d1env/label_true/scripts/{_common, stage3_parse, smd_relabel_audit}.py`, the two `fragmenter.py` of `eda_asm_d1env/analysis/` | `d1_env` |
| 2 reference energies | `analysis/d1_ladder/refs_v.py` (`jobs/lad.slurm`) | `refs_q.py`, `lad_common.py`, `analysis/d1_hf/{prep, run, hf_common}.py`, `analysis/d1_pair/d1pair_common.py` | `d1_env` (calculations), `reactot` (lists, collection) |
| 3 xTB targets | `analysis/g2r/x_targets.py` | `g2r_common.py`, `s0_start.py`, `analysis/d1_pair/d1pair_common.py` | `env_d1fu2` |
| 4 xTB TS | `analysis/d1_g2/{prep_x, g2_autode, prep_g}.py` (`jobs/g2.slurm`) | `g2_common.py`, `config_g2.yaml`, `ts_code/{run_ts, stereo_utils, make_reference, pilot_common}.py`, `d1_run/stereo_check.py` | `d1_env` |
| 5 frequencies, globals, tokens | `analysis/deploy/{finalize_lf, meta_lf, feat_lf, tokens_lf}.py` (`analysis/deploy/jobs/cpu_d1.slurm`, `analysis/d1_pair/jobs/g.slurm`) | `dep_common.py`, `analysis/d1_pair/{d1_features, d1_g1, d1pair_common}.py`, `analysis/d1_pair/fu2/{atoms, fu2_common, tokens}.py`, `analysis/espley_xtb_repro/{xtb_slice, ext_features, aggregate, r6_features, rev5_common, rev6_common, fragmenter}.py`, `analysis/d1_pair/site_si/sitecustomize.py` | `d1_env` (frequencies, metadata), `venv5` (features, tokens) |
| 6 rerun and repair | `analysis/g2r/*.py` (`jobs/{s0_g2r, cpu_g2r, g_g2r, py_g2r}.slurm`) | the stage-5 code, `analysis/g2r/site_g2r/sitecustomize.py`, `f_preflight.py` | `d1_env`, `venv5`, `env_d1fu2` |
| 7 dataset and folds | `analysis/gnn3r2/{rowattr_r, pairs_r, splits_r}.py` (`analysis/d1_pair/jobs/py.slurm`), `analysis/d1_pair/d1_split.py`, `analysis/espb/prep.py` (`analysis/espb/jobs/py.slurm`), `eda_asm/pairgnn/scripts/build_tables.py` | `gr_common.py`, `analysis/d1_pair/{d1_pairs, d1_anchor_pairs, d1_phase_p, build_rowattr}.py`, `analysis/espb/eb_common.py`, `eda_asm/gnn3/gnn3/`, `eda_asm/pairgnn/pairgnn/` | `reactot`, `espley`, `env_d1fu2` |

The run commands of every stage are in `dataset_generation/README.md`; each entry file describes its own usage in its
header.
