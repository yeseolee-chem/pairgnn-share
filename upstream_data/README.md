# upstream_data: fixed inputs

Fixed inputs of the pipeline that cannot be rebuilt from the raw data of the dataset (`UPSTREAM` in
`pipeline/paths.py`). They were written by the code of stages 2-7 (`dataset_generation/README.md`); `PROVENANCE.md`
names the script and the source file of every file. The README of each pipeline stage says why that stage needs each
file.

| folder | content | read by |
|---|---|---|
| `dataset/` | the dataset definition: `reactions.csv` (8,594 reactions: `rxn_id`, `job_id`, `core`, `fold`), `families.csv` (members of the 182 families: `family`, `rxn_id`), `cores.csv` (the 50 cores: `fold`, `n_reactions` and the inner-validation flags `val_f0` … `val_f4`); `token_manifest.csv` (one row per token file: `rxn_id`, `n_atoms`, the check columns `n_ok` … `n_bonds_rel` and `sha256`) and `token_report.json` (token layout: `elements`, `bin_cols`, `num_cols` and `glob_cols`, the names of the 182 global xTB features) | `pipeline/tables`; `token_report.json` also `pipeline/baseline` |
| `tokens/` | `tokens_NN.tar.gz` (here one part, `tokens_01.tar.gz`): one `<rxn_id>.npz` per row of `dataset/token_manifest.csv` (8,617 files), holding the GFN2-xTB transition state found with autodE and its GFN2-xTB atom and global features | `pipeline/tables` (forming-bond QC), the model, the baseline and `ablation/`, through `PAIRGNN_TOKENS` |
| `baseline/` | `inner_folds.csv`: the inner split of the cores used by the baseline (`outer_fold`, `core`, `inner_fold`; four inner folds per outer fold) | `pipeline/baseline` |
| `references/` | `X_targets.csv` (one row per target, 9,266 rows: `job_id`, `rxn_id`, reaction SMILES, atom-mapped reaction SMILES and further columns) and the results of the conformer search for the reference energies: `V_targets.csv` (the 152 molecules searched), `V_targets_report.json` (counts of the target selection), `V_decide.json` (cost and failure check of the trial run that preceded the main run) and `V/mols/<mid>/summary.json` (one per molecule, `V0001` … `V0152`) | `pipeline/references` |

`pipeline/references/make_references.py` checks `references/X_targets.csv` and `references/V_targets_report.json`
against the sha256 values in `UP_SHA` and `references/V_targets.csv` and `references/V_decide.json` against the git
blob ids in `UP_BLOB`;
`pipeline/tables/make_tables.py` checks the token file of every reaction of `dataset/reactions.csv` against its sha256
in `dataset/token_manifest.csv`.

## Token files

The members of `tokens/tokens_NN.tar.gz` are plain `<rxn_id>.npz` files (no folder), each listed with its sha256 in
`dataset/token_manifest.csv`. A file holds `Z`, `bin` (6 atom flags), `num` (14 numeric atom features), `pos` (transition
state coordinates, Å), `edges` and `etype` (1 covalent bond, 2 forming bond) and `glob` (182 global features); the
column names are in `dataset/token_report.json`. The model reads 10 of the 14 numeric atom columns and 138 of the 182
global features (`pipeline/model/README.md`). `pipeline/tables`, the model, the baseline and `ablation/` read the npz
files from the folder in `PAIRGNN_TOKENS`. Unpack the parts once, from the repository root:

    export PAIRGNN_WORK=${PAIRGNN_WORK:-$PWD/work}    # the default of pipeline/paths.py: <repo>/work
    mkdir -p $PAIRGNN_WORK/tokens && for f in upstream_data/tokens/tokens_*.tar.gz; do tar -xzf "$f" -C $PAIRGNN_WORK/tokens; done
    export PAIRGNN_TOKENS=$PAIRGNN_WORK/tokens
