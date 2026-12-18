# pairgnn

A pair graph neural network (pair GNN) predicts the difference in activation barrier between two [3+2] dipolar
cycloadditions of the same family, split into three components: strain, interaction and solvation. This repository
holds the model and the code that builds its dataset. The code starts from the design of the reaction list and runs
through DFT labels, xTB transition states, features and the dataset definition to the trained model, the baseline and
the comparison figure. `pipeline/` rebuilds the model inputs from two raw files and trains the models;
`dataset_generation/` holds the upstream code that produced the raw files and the fixed inputs in `upstream_data/`.

## Repository layout

```
pipeline/            raw DFT ledger -> labels -> model input tables -> pair GNN, baseline, figure (pipeline/README.md)
  labels/              label extraction from the raw ledger files
  references/          reference unification: every reaction gets the lowest reference energy of its reactant
  tables/              fixed dataset definition + labels -> pipeline/model/data/*.csv
  model/               the pair GNN: package pairgnn/, training and evaluation scripts/, input tables data/, jobs/
  baseline/            Espley-type baseline (SVR, NN4)
  figures/             comparison figure of the pair GNN and the baseline
  results/             results of this code: figure, scores, predictions, final networks
  envs/                package lists of the four Python environments
  run_all.sh           raw files -> pipeline/model/data/*.csv (any cluster)
  submit_slurm.sh      the whole chain, from the tables to the figure, as Slurm jobs
ablation/            pair GNN ablation: the full model and six variants with one component removed (ablation/README.md)
upstream_data/       fixed inputs the raw files cannot rebuild: dataset definition, atom tokens, inner folds of the
                     baseline, stage-2 reference energies (upstream_data/README.md)
dataset_generation/  upstream code of the dataset, from the reaction-list design to the dataset definition
                     (dataset_generation/README.md)
  design/              reaction-list generator (stage 0)
  src/                 code of stages 1-7, in its original folder layout (dataset_generation/src/README.md)
  checks/              check scripts and their Slurm jobs
  envs/                package lists of the five Python environments of stages 0-7
  site.env.example     path variables the dataset_generation/ code reads
NAMES.md             names kept in the code and data files, and what they mean
LICENSE              MIT
```

## Stages

Folders below `dataset_generation/src/` are written relative to it; `analysis/` stands for
`dataset_generation/src/eda_asm/analysis/`.

| stage | folder | entry scripts | input -> output |
|---|---|---|---|
| 0 design | `dataset_generation/design/` | `make_tables.py`, `make_ts_rows.py`, `finalize_manifest.py` | `cores.csv`, `substituents.csv` -> `dataset_generation/src/d1_run/d1_manifest.csv` (the reaction list, one row per transition state) |
| 1 DFT labels | `d1_run/`, `eda_asm_d1env/`, `pipeline/labels/` | `make_tasks_all.py`, `run_task.sh` (one reaction), `nurion/main_submit.sh` (PBS), `ubai/relay.slurm` (Slurm), `harvest.py`, `aggregate_run.py`; `pipeline/labels/make_labels.py` | reaction list -> autodE TS search and five ORCA 6.1.1 single points per reaction (B3LYP-D3(BJ)/def2-TZVP, SMD(water), EDA and activation strain) -> run ledger -> labels |
| 2 reference energies | `analysis/d1_ladder/`, `analysis/d1_hf/`, `pipeline/references/` | `refs_v.py` (`jobs/lad.slurm`); `pipeline/references/make_references.py` | labels -> labels with the lowest reference energy of each reactant molecule (`analysis/d1_ladder/results/labels_d1_cr2.parquet`) |
| 3 xTB targets | `analysis/g2r/` | `x_targets.py` | reference-unified labels -> `analysis/g2r/results/X_targets.csv` |
| 4 xTB TS | `analysis/d1_g2/` | `prep_x.py`, `g2_autode.py` (`jobs/g2.slurm`), `prep_g.py` | targets -> one GFN2-xTB transition state per reaction (autodE 1.4.5, ORCA XTB2, ALPB(water)); inputs of the stage-5 feature code |
| 5 frequencies, globals, tokens | `analysis/deploy/` | `finalize_lf.py`, `meta_lf.py`, `feat_lf.py`, `tokens_lf.py` | xTB TS -> frequencies, 182 global features, atom tokens |
| 6 rerun and repair | `analysis/g2r/` | `u_usable.py`, `g2r_manifest.py` and the checks in `analysis/g2r/` (`jobs/{cpu,g,py}_g2r.slurm`) | -> `analysis/g2r/results/U_usable.csv` (usable reactions) |
| 7 dataset and folds | `analysis/gnn3r2/`, `analysis/d1_pair/`, `analysis/espb/`, `eda_asm/pairgnn/scripts/` | `rowattr_r.py`, `pairs_r.py`, `splits_r.py`, `d1_split.py`, `prep.py`, `build_tables.py` | -> families, pairs and folds (`analysis/gnn3r2/results/B_row_status.csv`), `upstream_data/` |
| 8 model | `pipeline/` | `run_all.sh`, `model/scripts/train_cv.py`, `train_final.py`, `baseline/train_baseline.py`, `figures/make_figure.py` | raw ledger files + `upstream_data/` -> `pipeline/model/data/*.csv` -> pair GNN, baseline, figure |

The number of reactions left after each stage is in `dataset_generation/README.md`. Stage 2 runs an HF/6-31G* single
point before each new reference conformer as an input check; no label or model input uses HF energies. Of the 505
reference conformers, none was discarded at this step (column `status` of
`dataset_generation/src/eda_asm/analysis/d1_ladder/results/V_conformers.csv`).

## Model

For two reactions i and j of one family the pair GNN predicts y_ij = e_i − e_j ∈ R³ (strain, interaction, solvation;
kcal/mol) and the barrier difference as the sum of the three channels. Each reaction i is read from its xTB transition
state (stage 4, found by autodE from the reaction SMILES) as an atom graph and a vector of global features. Every model
input is computed on these xTB transition states and their xTB reactants; no DFT structure is read (the feature code
takes them from its structure slot `G1`, see `NAMES.md`). DFT enters only through the labels. The inputs are:

- atom input a_u ∈ R²⁵ = [onehot_9(Z_u) ‖ β_u (6 flags) ‖ ζ_u (10 numeric features)];
- bond indicator t_uv ∈ {0, 1}: t_uv = 1 if {u, v} ∈ F_i (the two forming bonds), or if u and v belong to the same
  fragment (X_u = X_v) and ‖R_u − R_v‖ < 1.25 (r^cov_{Z_u} + r^cov_{Z_v}) in the relaxed reactant structure of that
  fragment (covalent radii of Cordero et al.); else 0.
  The message m_u sums only over the v with t_uv = 1;
- bond feature ξ_uv = MLP_e(φ(d_uv)), where φ is a set of 32 Gaussians on 0–4 Å (Schütt et al.);
- global features x^g_i ∈ R¹³⁸.

Inputs that would enter the network twice are removed: global features that equal an atom feature of a reaction-centre
atom or the length of a bond between two reaction-centre atoms (35), global features that are constant or an exact
linear combination of other global features (9), and atom features that are the difference of two other atom features
(4). The token files keep all values. The ablation variant without the atom graph reads x^g ∈ R¹⁷³ (only the 9 linear
combinations removed). The pair score is antisymmetric, z_ij = ½ [Ψ(r_i ‖ r_j) − Ψ(r_j ‖ r_i)]; the equations and the
code that implements each of them are in `pipeline/model/README.md`.

## Quick start

1. Put the two raw files with their sidecar files in one folder (`PAIRGNN_RAW`): `dft_ledger.tar.gz` (+ `.sha256`)
   and `dft_second_cluster_20261209.tar` (+ `.sha256`, `.manifest.tsv`). Check them with
   `cd $PAIRGNN_RAW && sha256sum -c --ignore-missing dft_ledger.sha256 dft_second_cluster_20261209.sha256`.
2. Create the four Python environments (labels, RDKit, scikit-learn, pairgnn) from the lists in `pipeline/envs/`.
3. Rebuild the tables on a compute node (2 CPU cores, 32 GB):
   ```bash
   export PAIRGNN_RAW=/path/to/raw PAIRGNN_WORK=/path/to/work
   export PY_LABELS=... PY_RDKIT=... PY_PAIRGNN=... PY_SKLEARN=...     # the python of each environment
   mkdir -p $PAIRGNN_WORK/tokens && tar -xzf upstream_data/tokens/tokens_01.tar.gz -C $PAIRGNN_WORK/tokens
   export PAIRGNN_TOKENS=$PAIRGNN_WORK/tokens
   bash pipeline/run_all.sh          # last line OVERALL: PASS -> pipeline/model/data/*.csv
   ```
4. Train the pair GNN (GPU):
   ```bash
   export PAIRGNN_SCRATCH=$PAIRGNN_WORK/pairgnn
   for k in 0 1 2 3 4; do $PY_PAIRGNN pipeline/model/scripts/train_cv.py --fold $k; done
   $PY_PAIRGNN pipeline/model/scripts/evaluate.py && $PY_PAIRGNN pipeline/model/scripts/train_final.py
   ```
5. Train the baseline and draw the figure (`train_baseline.py prep` -> `run` -> `evaluate_baseline.py` ->
   `make_figure.py`; commands and thread settings are in `pipeline/README.md`). The figure is written to
   `$PAIRGNN_WORK/figures/figure.png`.

On a Slurm cluster, `bash pipeline/submit_slurm.sh` submits steps 3-5 as one chain of jobs; set its partition names
(`-p ...`) to those of your cluster first.

## Checking the results

Four Slurm jobs recompute the published numbers of `dataset_generation/` from the files in this repository. Submit
them from the repository root after setting the variables of `dataset_generation/site.env.example`:

| check | job | output |
|---|---|---|
| reaction counts of every stage | `dataset_generation/checks/jobs/count_flow.slurm` | `dataset_generation/checks/results/count_flow.json` |
| unit tests of the stage-1 scripts | `dataset_generation/checks/jobs/unit_tests.slurm` | `dataset_generation/checks/results/unit_tests.json` |
| regeneration of the reaction list with two RDKit versions | `dataset_generation/design/jobs/regenerate_manifest.slurm` (`--array=0-1`), then `dataset_generation/design/jobs/regenerate_manifest_report.slurm` (`--dependency=afterany:<array job>`) | `dataset_generation/design/results/regeneration_report.json` |
| stereochemistry of the committed reaction list | `dataset_generation/design/jobs/check_committed_stereo.slurm` | `dataset_generation/design/results/committed_stereo.json` |

## Environments

- `pipeline/envs/`: the four environments of `pipeline/` (`labels.txt`, `rdkit.txt`, `sklearn.txt`, `pairgnn.txt`);
  the first line of each file names the variable (`PY_LABELS`, ...) and the Python version. The RDKit version of
  `rdkit.txt` must be matched exactly, because the molecule keys of `pipeline/references/` are RDKit canonical SMILES.
- `dataset_generation/envs/`: the five environments of stages 0-7 (`d1_env.txt`, `reactot.txt`, `venv5.txt`,
  `espley.txt`, `env_d1fu2.txt`). The stage-1 environment (Python 3.9.5, autodE 1.4.5, RDKit 2024.03.2, xtb 6.7.1) is
  installed by `dataset_generation/src/d1_run/install_env_host.sh`; ORCA 6.1.1 is not part of this repository.

## Known limitations

- The conformer generation of autodE does not fix its random seed, so a rerun of a transition-state search does not
  reproduce the structures bit for bit.
- Re-running the xTB feature step (stage 5) reproduces the committed token values to within about 1e-9, not bit for
  bit. In six reruns of a five-reaction sample, the largest difference was 1.6e-9 (6.3e-10 in the check run of this
  release), in the scan interaction energies and the Hessian-derived features. A regenerated token file can therefore
  have a different sha256. Our token check compares the values with a tolerance of 1e-5; `pipeline/tables` checks the
  token files by their sha256 in `upstream_data/dataset/token_manifest.csv`, so it needs the shipped files of
  `upstream_data/tokens/`.
- Stages 1-6 read the original calculation folders on the cluster (ORCA and xTB outputs), so they cannot be rerun
  from this repository alone. The tables made from those outputs are in `upstream_data/` and in the `results/`
  folders under `dataset_generation/src/`.
- The run-record files (JSON) keep the absolute paths of the cluster on which they were computed.
- Some log messages of the stage-1 scripts are in Korean.
- File, folder and variable names inside the code and data files are those under which the code was run; `NAMES.md`
  explains them.

## License

MIT; see `LICENSE`.

## Citation

A paper describing this work is in preparation; the reference will be added here once it is published.

## References

- autodE: T. A. Young, J. J. Silcock, A. J. Sterling, F. Duarte, *Angew. Chem. Int. Ed.* **60**, 4266 (2021).
  doi:10.1002/anie.202011941
- Transition-state search protocol: T. Stuyver, K. Jorner, C. W. Coley, *Sci. Data* **10**, 66 (2023).
  doi:10.1038/s41597-023-01977-8
- B3LYP: Becke, *J. Chem. Phys.* **98**, 5648 (1993). doi:10.1063/1.464913
- D3(BJ): Grimme, Ehrlich, Goerigk, *J. Comput. Chem.* **32**, 1456 (2011). doi:10.1002/jcc.21759
- def2-TZVP: Weigend, Ahlrichs, *Phys. Chem. Chem. Phys.* **7**, 3297 (2005). doi:10.1039/b508541a
- SMD: Marenich, Cramer, Truhlar, *J. Phys. Chem. B* **113**, 6378 (2009). doi:10.1021/jp810292n
- GFN2-xTB: C. Bannwarth, S. Ehlert, S. Grimme, *J. Chem. Theory Comput.* **15**, 1652 (2019).
  doi:10.1021/acs.jctc.8b01176
- ALPB: S. Ehlert, M. Stahn, S. Spicher, S. Grimme, *J. Chem. Theory Comput.* **17**, 4250 (2021).
  doi:10.1021/acs.jctc.1c00471
- ETKDG: S. Riniker, G. A. Landrum, *J. Chem. Inf. Model.* **55**, 2562 (2015). doi:10.1021/acs.jcim.5b00654
- MMFF94: T. A. Halgren, *J. Comput. Chem.* **17**, 490 (1996).
  doi:10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P
- Covalent radii: B. Cordero et al., *Dalton Trans.* 2832 (2008). doi:10.1039/b801115j
- Gaussian radial basis (SchNet): Schütt et al., *J. Chem. Phys.* **148**, 241722 (2018). doi:10.1063/1.5019779
- Baseline descriptors: Espley, Allsop, Buttar, Tomasi, Grayson, *Digital Discovery* **3**, 2479 (2024).
  doi:10.1039/d4dd00224e
- Substituent selection: C. Hansch, S. H. Unger, A. B. Forsythe, *J. Med. Chem.* **16**, 1217 (1973).
  doi:10.1021/jm00269a004; J. G. Topliss, *J. Med. Chem.* **15**, 1006 (1972). doi:10.1021/jm00280a002
