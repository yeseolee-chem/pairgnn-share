# dataset_generation: upstream code of the dataset

This folder and `pipeline/` together hold every step from the design of the reaction list to the figure. `pipeline/`
starts from the DFT ledger; this folder holds the steps before and around it: the reaction-list design, the DFT runs,
the xTB transition states, features and atom tokens, the dataset definition and the fixed inputs in `upstream_data/`.
File, folder and variable names inside `src/` are those under which the code was run; `NAMES.md` at the repository
root explains them.

## Reaction counts

| stage | reactions | code | file the count is taken from |
|---|---|---|---|
| 0 design | 11,596 transition states (1,290 of the cis- and trans-3,8-dimethylcyclooctyne skeletons, 10,306 others) | `design/` | `src/d1_run/d1_manifest.csv` |
| 1 DFT labels | 9,496 successful (9,438 on the first cluster, 58 rerun on the second) | `src/d1_run/`, `src/eda_asm_d1env/` -> `pipeline/labels/` | `labels_d1.json` of the run, `pipeline/labels/second_cluster_rows.txt` |
| 1 without the dimethylcyclooctynes | 9,266 | `analysis/d1_pair/d1pair_common.py` (`load_d1_labels`) | `analysis/d1_g2/results/X_targets.csv` |
| 2 reference energies | 9,266 | `analysis/d1_ladder/refs_v.py`, `pipeline/references/` | `analysis/d1_ladder/results/labels_d1_cr2.parquet` |
| 3 xTB targets | 9,252 | `analysis/g2r/x_targets.py` | `analysis/g2r/results/X_targets.csv` |
| 4-6 usable xTB data | 8,617 | `analysis/d1_g2/`, `analysis/deploy/`, `analysis/g2r/` | `analysis/g2r/results/U_usable.csv`, `U_funnel.csv` |
| 7 dataset | 8,594 | `analysis/gnn3r2/`, `analysis/d1_pair/d1_split.py`, `analysis/espb/prep.py`, `src/eda_asm/pairgnn/scripts/build_tables.py` | `analysis/gnn3r2/results/B_row_status.csv` |
| 8 after the forming-bond QC | 8,591 reactions, 277,182 pairs | `pipeline/tables/` | `pipeline/model/data/reactions.csv`, `pipeline/results/model_final/final.json` |

`analysis/` stands for `src/eda_asm/analysis/`. The first cluster is a PBS cluster, the second a Slurm cluster. The
reactions that drop out:

- stage 3 (14): flagged in the DFT record as having a short forming bond (9) or an ambiguous regiochemistry (5);
- stages 4-6 (635): no transition state, an autodE error, a stereochemistry mismatch or no imaginary frequency (599);
  a failed transition-state check or fragment partition (19); a code error in the reference structures (17);
- stage 7 (23): every candidate pair of the reaction failed the comparison of the stereochemistry of the new
  five-membered ring (11); the only usable member of its family (6); in no family (6).

`checks/count_flow.py` recounts every number of this table from the files of the repository
(`checks/jobs/count_flow.slurm` -> `checks/results/count_flow.json`; keys `first_cluster` and `second_cluster` for the
two clusters of stage 1).

## Layout

```
design/              reaction-list generator, stage 0 (design/README.md)
src/d1_run/          stage 1 run tree: task lists, per-reaction driver, PBS and Slurm drivers, ledger, unit tests
src/eda_asm_d1env/   code tree the DFT and xTB TS stages import (stage-1 TS search and label code, fragmenters,
                     label parsers)
src/eda_asm/         code of stages 2-7 and the results they wrote (analysis/<step>/results/)
checks/              check scripts and their Slurm jobs
envs/                package lists of the five Python environments
site.env.example     path variables the code reads, with placeholder values
```

The trees under `src/` keep their original folder layout, because the code finds its own root from its location
(`HERE.parents[1]` and the like). Where a file name exists in both trees, stages 1 and 4 use the `eda_asm_d1env`
copy and stages 2, 3 and 5-7 use the `eda_asm` copy. `src/README.md` maps every stage to its files.

**Fragment partition and the Si radius.** A transition state is split into its two fragments by bonds detected from
covalent radii (Cordero et al. 2008), with Si = 1.11 Å. The fragmenters of `src/eda_asm_d1env/` carry the Si entry;
in stages 5-7, `analysis/d1_pair/site_si/sitecustomize.py` adds the same entries at interpreter start (covalent radius
1.11 Å, atomic number 14, van der Waals radius 2.10 Å after Bondi 1964, four GFN2 valence electrons).

## Running the stages

Every computation runs as a Slurm job (`sbatch --time=48:00:00`) or, for stage 1 on the first cluster, as a PBS
job. Paths come from environment variables; set them from `site.env.example`. The environments are listed in `envs/`
(`d1_env.txt` = the environment of stages 0, 1 and 4, `reactot.txt`, `venv5.txt`, `espley.txt`, `env_d1fu2.txt`).

**0 Design.** `design/README.md`. The DFT stage reads the committed `src/d1_run/d1_manifest.csv`.

**1 DFT labels (B3LYP-D3(BJ)/def2-TZVP, SMD(water), EDA and activation strain).** `python make_tasks_all.py` (in the
`d1_env` environment) writes the task list `tasks_all.csv`. On a PBS cluster, `nurion/main_submit.sh
{canary,cycle,submit}` drives the runs from the login node; on a Slurm cluster the relay job `ubai/relay.slurm` runs
the same `cycle` commands on a compute node and resubmits itself (`sbatch ubai/relay.slurm` from the run tree; usage
in its header). One reaction is `run_task.sh` -> `run_ts.py` (autodE 1.4.5 transition state, B3LYP-D3(BJ)/def2-SVP
optimisation, following the protocol of Stuyver, Jorner & Coley 2023) -> `stereo_check.py` -> `make_reference.py` ->
`build_sp_inputs.py` -> five ORCA 6.1.1 single points -> `assemble.py` (the stage-1 TS search and label scripts and
their `config.yaml` are in `src/eda_asm_d1env/D1_build/d1_autode_pilot/`). The environment is set by
`src/d1_run/nurion/env.sh` (Python 3.9.5, autodE 1.4.5, RDKit 2024.03.2, xtb 6.7.1, ORCA 6.1.1, OpenMPI 4.1.8f) and
installed by `src/d1_run/install_env_host.sh`. `pipeline/labels/` extracts the labels from the ledger.

On the Slurm cluster, `ubai/relay.slurm` runs the PBS-cluster code of `nurion/main_submit.sh` unchanged
(`main_submit.sh cycle --no-submit`, `main_submit.sh submit`, `cycle_tools.py plan`). `nurion/env.sh` puts the shims
of `ubai/bin/` first in `PATH` and sets `QSUB`, `QSTAT` and `LFS` to them: `qsub` submits the PBS-style requests with
`sbatch`, `qstat` lists the jobs from `squeue` in the PBS column order, and `lfs` gives the quota values, which compute
nodes cannot read, as one login-node reading (`ubai/quota_login.txt`) plus the growth of the run tree since then; the
reference point is `ubai/quota_base.txt`, written by `ubai/quota_base.sh`. Only the paths, the Python used in place of
modules, the MPI install location and these job-control commands differ from the PBS cluster; the calculation code is
the same.

**2 Reference energies.** From `analysis/d1_ladder/`:
`sbatch --export=ALL,LADENV=reactot jobs/lad.slurm refs_v.py targets`, then with `LADENV=d1` `refs_v.py check` and
`refs_v.py chain trial` (the chain submits the trial, selection and main arrays itself), and at the end with
`LADENV=reactot` `refs_v.py collect` (`$D1LADDER_SCRATCH/labels_d1_cr2.json`, `results/labels_d1_cr2.parquet`).
`refs_v.py` loads the helpers of `analysis/d1_hf/` at run time.

**3 xTB targets.** From `src/eda_asm/`: `sbatch analysis/g2r/jobs/py_g2r.slurm analysis/g2r/x_targets.py`
(`env_d1fu2`).

**4 xTB TS (autodE 1.4.5; ORCA with XTB2, ALPB(water)).** From `analysis/d1_g2/`:
`sbatch --export=ALL,G2ENV=d1 jobs/g2.slurm prep_x.py run`, then `g2_autode.py pool <list.csv> <n_parallel> <cores>
[i n]` as an array. `prep_g.py inputs` (same job script) writes the inputs of an earlier feature run on these
transition states (label rows, metadata and links to the DFT job folders); its feature table serves stage 5 only as the
reference for the column order, and the released tokens are computed without these inputs (below).

**5-6 Frequencies, 182 global features, atom tokens; rerun and repair.** The code of `analysis/deploy/` runs on the
transition-state folders `$G2R_ROOT/jobs`. Frequencies and metadata: `analysis/deploy/finalize_lf.py run` and
`report`, then `analysis/g2r/m_meta.py`, in `analysis/g2r/jobs/cpu_g2r.slurm` (`d1_env` environment). Features and
tokens (`venv5`), from `analysis/d1_pair/`:
`sbatch --export=ALL,PYENV=venv5,D1PAIR_PHASE=F,DEP_SCRATCH=$G2R_ROOT/lf,DEP_RESULTS=<repo>/analysis/g2r/results/lf,DEP_G2_JOBS=$G2R_ROOT/jobs ../g2r/jobs/g_g2r.slurm ../deploy/feat_lf.py slice @I 2`,
then `feat_lf.py merge`, `tokens_lf.py atoms @I n`, `gate` and `tokens`. The tolerances are set by
`analysis/g2r/site_g2r/sitecustomize.py`, and `analysis/g2r/f_preflight.py` checks them before the start. Finally
`u_usable.py` and `g2r_manifest.py` (`py_g2r.slurm`).

The xTB feature code (`analysis/espley_xtb_repro/xtb_slice.py` and the token code) reads its structures from the slot
`G1_ROOT`. That slot originally held the GFN2-xTB structures re-optimised from the DFT structures (`g1_geom.py`). For the
released tokens (token version `fu2-tokens-3-lf`), `deploy/feat_lf.py` and `deploy/tokens_lf.py` set `G1_ROOT` to the
stage-4 xTB transition states finalised without labels (`$DEP/g2lf_final`, written by `finalize_lf.py`) and
`ESPLEY_PROF` to an empty folder, so no DFT structure can be read; the fragment partition is detected again on the xTB
transition state (`ESPLEY_PARTITION=redetect`).

The job scripts of the first stage-5 run are `analysis/deploy/jobs/cpu_d1.slurm` (frequencies and metadata,
`finalize_lf.py` and `meta_lf.py`, `d1_env` environment; submitted from `analysis/deploy/`) and
`analysis/d1_pair/jobs/g.slurm` (features and tokens, `feat_lf.py` and `tokens_lf.py`, `PYENV=venv5`,
`D1PAIR_PHASE=F`; submitted from `analysis/d1_pair/`). Stage 6 runs in the same environments through
`analysis/g2r/jobs/cpu_g2r.slurm` and `g_g2r.slurm` (a copy of `g.slurm`); its start checks
(`analysis/g2r/s0_start.py`) run in `analysis/g2r/jobs/s0_g2r.slurm`.

Re-running the xTB feature step reproduces the committed token values to within about 1e-9, not bit for bit. In six
reruns of a five-reaction sample, the largest difference was 1.6e-9 (6.3e-10 in the check run of this release), in
the scan interaction energies and the Hessian-derived features. A regenerated token file can therefore have a
different sha256; our token check compares the values with a tolerance of 1e-5.

**7 Dataset, families, folds.** Each script names its environment and working folder in its header. From
`analysis/d1_pair/`, with `jobs/py.slurm` (`' ::: '` joins commands): `PYENV=reactot` for `rowattr_r.py`, then
`pairs_r.py build ::: pairs_r.py rerun` (all in `analysis/gnn3r2/`), and `PYENV=espley` for `splits_r.py`. From
`analysis/espb/`: `sbatch --export=ALL,PYENV=espley jobs/py.slurm prep.py`. The core-to-fold table is
`analysis/d1_pair/d1_split.py build`, and last `python pairgnn/scripts/build_tables.py --write` from `src/eda_asm/`
(`env_d1fu2`; `--check` compares with the committed tables).

## Checks

| check | job | output |
|---|---|---|
| reaction counts of the table above | `checks/jobs/count_flow.slurm` | `checks/results/count_flow.json` |
| unit tests of `src/d1_run/tests/` (`d1_env` environment, on a copy of the two trees under `$D1PATH_WORK`) | `checks/jobs/unit_tests.slurm` | `checks/results/unit_tests.json` |
| regeneration of the reaction list | `design/jobs/regenerate_manifest.slurm`, `design/jobs/regenerate_manifest_report.slurm` | `design/results/regeneration_report.json` |
| stereochemistry of the committed reaction list | `design/jobs/check_committed_stereo.slurm` | `design/results/committed_stereo.json` |

Submit them from the repository root. The last two are described in `design/README.md`.
