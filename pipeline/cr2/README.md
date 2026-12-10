# pipeline/cr2 — reference unification (labels_d1.json → labels_d1_cr2.json)

Each D1 job relaxed its own reference (fragment) structures, so one molecule can have different reference energies in
different reactions. This stage gives every reaction the lowest label-level reference energy E_min of its molecule key
(canonical SMILES of the reactant, `refs_q.py` D4) and re-assembles d1, d2 and the barrier with the D1 label function
(`stage3_parse.parse_one_rxn`). No quantum chemistry runs here.

- **Phase Q** (`refs_q.py`): keys and E_min over the 9,266 targets; references more than 0.05 kcal/mol above E_min are
  replaced. Gates Q-a..Q-e.
- **Phase V-4** (`refs_v.py`): for 152 keys a conformer search in EDA-ASM (Phase V) found lower references; they
  replace the Q reference where they lie more than 0.05 kcal/mol below E_min. Gates Q-a..Q-e, V-a, V-c, V-e.

The code is EDA-ASM `825c8017` in `vendor/`: `refs_q.py`, `refs_v.py` and `lad_common.py` are trimmed to
the code paths this stage runs, the other files are unchanged. `make_cr2.py` sets their
locations (`BYPASSES`) and prepares and checks the inputs.

## Inputs

- Stage labels: `labels_d1.json`, `d1_status.csv`, `geometries/<T>/` (`--labels`, default
  `$PAIRGNN_WORK/labels/labels_d1.json`). Both files must have the sha256 recorded in `make_labels.json`.
- D1 ledger: `$PAIRGNN_RAW/d1_extra_04_ledger.tar.gz` (+ `.sha256`) or `--ledger DIR`.
- Restore bundle of the 58 rows finished on UBAI: `$PAIRGNN_RAW/d1_restore58_<date>.tar` (+ `.sha256`),
  `--restore-tar` or `--ubai-jobs DIR`.
- `upstream_data/cr2/`: `X_targets.csv` (reaction SMILES of the 9,266 targets, D1-G2 autodE TS
  search) and the Phase V results `V_targets.csv`, `V_targets_report.json`, `V_decide.json`,
  `V/mols/<mid>/summary.json`.

## Steps

0. Shipped files present and unchanged (`UP_SHA`, `UP_BLOB`); input labels as recorded in `make_labels.json`; restore
   bundle matches its `.sha256`.
1. Extract the reference xyz of every row (and `ts_result.json` / `ref_result.json` of the UBAI rows) into `_inputs/`;
   they must equal the labels stage's `geometries/<T>/`.
2. Phase Q, recomputed when its fingerprint or `_inputs/Q_INPUTS.json` changed.
3. Phase V-4, then the V decision gate: the keys V-4 replaced must equal the keys the replacement rule gives with E_min
   of the input labels.
4. The Phase V tables `results/V_*.csv` (built from the shipped Phase V files only) must have the sha256 `V_TABLE_SHA`
   (pandas 2.3.3, otherwise `--allow-other-v-data`).

## Outputs (`--out`, default `$PAIRGNN_WORK/cr2`)

| file | content |
|---|---|
| `labels_d1_cr2.json` | the result: 9,266 rows (labels_d1.json without the 230 D'' rows); replaced rows have new `e_frag{1,2}_rel_eh`, `d1_kcal`, `d2_kcal`, `barrier_kcal`; every row has a `cr` dict |
| `MAKE_CR2.json` | record: inputs, checks, step reports, `outputs` (sha256), `rc`, `running`, `error` |
| `refs_cr2.parquet`, `labels_d1_cr.json`, `Q_keys.parquet`, `results/`, `_inputs/` | final references, Phase Q results, reports, extraction |

`MAKE_CR2.json` is written first with `running: true`, and the cr2 results stay renamed to `<name>.stale` until every
step passed. Readers require `rc == 0`, `running` false and the file sha256 in `outputs`. After a Phase V-4 STOP the
vendored code writes `<out>/V/STOP`: resolve the cause, delete it, rerun.

## Run

Stage cr2 of `pipeline/run_all.sh`. Alone, on a compute node:

```bash
$PY_RDKIT pipeline/cr2/make_cr2.py --labels $PAIRGNN_WORK/labels/labels_d1.json \
    --status $PAIRGNN_WORK/labels/d1_status.csv --out $PAIRGNN_WORK/cr2 \
    [--ledger DIR] [--restore-tar TAR | --ubai-jobs DIR] [--force-q]     # defaults: the raw files in $PAIRGNN_RAW
```

Python with RDKit 2026.03.2 (the keys are RDKit canonical SMILES), pandas 2.3.3 (step 4), numpy, networkx, pyarrow.
About 2 CPUs and 24 GB; a few minutes plus the extraction. Exit codes: 0 passed; 2 usage error or missing input; 3 STOP
or a failed check; 4 unexpected error.
