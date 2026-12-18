# pipeline/tables — model tables (labels_d1_cr2.json → pipeline/model/data/*.csv)

Writes the five tables that the model (`pipeline/model`), the baseline and the figure read. The reaction set, the
families, the cores with their folds and the token manifest are fixed inputs in `upstream_data/dataset/`, the token
files are in `upstream_data/tokens/`; this stage adds the DFT labels of stage references and leaves out the reactions that fail
the forming-bond QC below. No quantum-chemical calculation runs here.

## Inputs

- Stage references: `labels_d1_cr2.json` (`--labels`, default `$PAIRGNN_WORK/references/labels_d1_cr2.json`).
  `MAKE_REFERENCES.json` next to it must have `rc` 0, `running` false and the sha256 of the file in `outputs`.
- Stage labels: `geometries/<job_id>/ts.xyz`, the TS each label was computed on (`--geometries`, default
  `$PAIRGNN_WORK/labels/geometries`).
- The token files `<rxn_id>.npz` (`--tokens`, default `$PAIRGNN_TOKENS`, else `<repo>/work/tokens`), unpacked from
  `upstream_data/tokens/tokens_01.tar.gz`; each file's sha256 must equal `token_manifest.csv`.
- `upstream_data/dataset/`, the fixed dataset definition:

| file | content |
|---|---|
| `reactions.csv` | the 8,594 reactions: `rxn_id`, `job_id`, `core` (dipole/skeleton), `fold` (0–4, −1 = never a test core) |
| `families.csv` | members of the 182 families (`family`, `rxn_id`) |
| `cores.csv` | the 50 cores: `core`, `fold`, `n_reactions`, `val_f0 … val_f4` (inner-validation core while fold k is the test fold) |
| `token_manifest.csv` | `n_atoms`, check columns and sha256 of the 8,617 token files `<rxn_id>.npz` |
| `token_report.json` | token layout and the names of the 182 global features |

## Forming-bond QC

For every reaction of the definition, the two forming bonds are the token edges with `etype` 2 (atom index pairs; the
token atoms are in the order of the label `ts.xyz`). `d_label` is the shorter of the two bond lengths in the label TS
(`ts.xyz`), `d_input` the shorter in the model's input TS (token `pos`). A reaction is **excluded** when

    d_label > QC_LABEL_MIN = 3.0 Å   and   d_input < QC_INPUT_MAX = 2.5 Å

A label TS whose forming bonds are both long while the input TS is a normal TS is a dissociated complex, not the TS
the input shows, so its DFT label does not describe that reaction. The rule uses geometry only. Before it is applied,
the elements of every `ts.xyz` must equal the token `Z` in the same order and every token file must have exactly two
edges with `etype` 2 (exit 3 otherwise).

The excluded reactions are left out of all tables: their rows in `reactions.csv` and `tokens.csv`, their rows in
`families.csv` (a family left with fewer than 2 members would be dropped and reported; a reaction left in no family
stops the stage), and `n_reactions` in `cores.csv` is counted from the kept reactions (a core left with none would be
dropped and reported). The stage prints the excluded reactions and the counts after the QC.

## Outputs (`--out`, default `pipeline/model/data`)

| file | content |
|---|---|
| `reactions.csv` | the rows of `upstream_data/dataset/reactions.csv` for the kept reactions + `d1 d2 elst pauli oi disp ghost cpcm cds barrier` = `d1_kcal d2_kcal elst_dft pauli_dft oi_dft disp_dft bsse_shift_kcal cpcm_dft cds_dft barrier_kcal` of the row's `job_id` in `labels_d1_cr2.json` |
| `families.csv`, `cores.csv` | the definition files without the excluded reactions, same row order and format (with no exclusion they equal the definition files byte for byte) |
| `tokens.csv` | `rxn_id`, `n_atoms`, `sha256` of the kept reactions (`token_manifest.csv`) |
| `global_features.csv` | `k`, `name`, `block` of the 182 global features (`token_report.json`, `GLOBAL_BLOCKS`); the model reads 138 of them (`pipeline/model/README.md`) |

And in `$PAIRGNN_WORK/tables/` (not with `--check`):

| file | content |
|---|---|
| `qc.csv` | one row per reaction of the definition: `rxn_id`, `job_id`, `core`, `d_label_short`, `d_label_long`, `d_input_short`, `d_input_long` (Å), `excluded` |
| `MAKE_TABLES.json` | the rule and thresholds, the excluded reactions, dropped families / cores, counts of the definition and after the QC, the number of reactions listed in more than one family, the largest closure error, the record of stage references, sha256 of the written tables and `qc.csv`; written last, only when the stage passes |

The label values pass once through CSV text and pandas' default float parser, as in the build that produced the
committed tables. That parser reads at most 17 digits (leading zeros included) and can change the last one, so many
values differ from the json floats in the last digits; the json floats taken directly would not reproduce the
committed `reactions.csv`.

## Checks (exit 1 unless noted)

- The record of stage references: `rc` 0, not running, sha256 of `labels_d1_cr2.json` as recorded.
- Every `job_id` of the definition has one row in the labels with the ten fields as numbers; the labels and channels of
  the kept reactions are finite and |barrier − (strain + inter + solv)| ≤ `CLOSURE_TOL` (0.1 kcal/mol,
  `pipeline/model/pairgnn/constants.py`).
- Family members = the reactions; per core one fold, and `fold`, `n_reactions` as in `reactions.csv`; no
  inner-validation core of fold k is a test core of fold k; pandas writes `families.csv` and `cores.csv` back byte for
  byte.
- The token manifest lists every reaction; the token layout of `token_report.json` (elements, flag and numeric columns)
  = `pipeline/model/pairgnn/constants.py`, `token_report.json` names 182 global features, and the names at the
  positions of the removed global features (`GLOBAL_LINEAR`, `GLOBAL_ON_GRAPH` of `constants.py`) are the expected ones
  (exit 3 otherwise).
- Counts of the definition, before the QC (`EXPECTED` in `make_tables.py`): 8,594 reactions, 182 families, 277,374
  within-family pairs, 50 cores. The counts after the QC are printed and recorded, not checked; for the current data
  (T02735, T06458, T06611 excluded) they are 8,591 reactions, 182 families, 277,182 pairs, 50 cores.
- QC inputs: every token file and every `ts.xyz` present (exit 2); token sha256 = `token_manifest.csv`; the elements of
  `ts.xyz` = token `Z` in the same order, and exactly two forming bonds per token file (exit 3).

## Run

Last stage of `pipeline/run_all.sh` (with `TABLES_CHECK=1` it runs the `--check` form). Alone, on a compute node:

```bash
$PY_PAIRGNN pipeline/tables/make_tables.py [--labels $PAIRGNN_WORK/references/labels_d1_cr2.json] \
    [--geometries $PAIRGNN_WORK/labels/geometries] [--tokens $PAIRGNN_TOKENS] [--out DIR]
$PY_PAIRGNN pipeline/tables/make_tables.py --check [same options]     # compare, write nothing
```

`pipeline/model/jobs/check.slurm` also runs the `--check` form as part of the code check of the model.

Needs numpy, pandas and `pipeline/model/pairgnn` (`constants`, `channels`; no torch). The committed tables were
written with pandas 2.1.1 (`pipeline/envs/pairgnn.txt`). A single CPU process (no GPU); most of the time goes into
reading the 8,594 token and `ts.xyz` files. Each table is written atomically; an identical file is left untouched.
Exit codes: 0 passed; 1 failed check, or with `--check` a table that differs from the file in `--out`; 2 missing input;
3 a label TS that does not match its token file (elements or atom order, or not exactly two forming bonds).
