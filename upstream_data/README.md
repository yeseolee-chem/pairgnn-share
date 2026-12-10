# upstream_data

Fixed inputs of the pipeline that cannot be rebuilt from the raw D1 data (`UPSTREAM` in `pipeline/paths.py`).
The stage READMEs say why a stage needs each file.

| folder | content | read by |
|---|---|---|
| `dataset/` | the dataset definition: `reactions.csv` (8,594 reactions: `rxn_id`, `job_id`, `core`, `fold`), `families.csv` (182 families), `cores.csv` (50 cores, inner-validation cores per fold); `T_manifest.csv` (`n_atoms`, sha256 of the token files) and `T_report.json` (token layout, names of the 182 global xTB features) | `pipeline/tables`; `T_report.json` also `pipeline/baseline` |
| `tokens/` | `tokens_NN.tar.gz`: one `<rxn_id>.npz` per row of `dataset/T_manifest.csv` (autodE TS + GFN2-xTB atom and global features) | `pipeline/tables` (forming-bond QC), the model and the baseline, via `PAIRGNN_TOKENS` |
| `baseline/` | `P_inner_folds.csv` (inner split of the cores) | `pipeline/baseline` |
| `cr2/` | `X_targets.csv` (reaction SMILES of the 9,266 targets) and the Phase V reference energies (`V_targets.csv`, `V_targets_report.json`, `V_decide.json`, `V/mols/<mid>/summary.json`) | `pipeline/cr2` |

## Token files

The members of `tokens/tokens_NN.tar.gz` are plain `<rxn_id>.npz` (no folder), each listed with its sha256 in
`dataset/T_manifest.csv`. `pipeline/tables`, pairgnn and the baseline read the npz files from the folder in
`PAIRGNN_TOKENS`. Unpack the parts once, from the repository root:

    export PAIRGNN_WORK=${PAIRGNN_WORK:-$PWD/work}    # the default of pipeline/paths.py: <repo>/work
    mkdir -p $PAIRGNN_WORK/tokens && for f in upstream_data/tokens/tokens_*.tar.gz; do tar -xzf "$f" -C $PAIRGNN_WORK/tokens; done
    export PAIRGNN_TOKENS=$PAIRGNN_WORK/tokens
