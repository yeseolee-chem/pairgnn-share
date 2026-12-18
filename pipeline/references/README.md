# Stage `references`: reference unification (`labels_d1.json` → `labels_d1_cr2.json`)

Each job of the DFT run optimised its own reference (fragment) structures, so one molecule can have different reference
energies in different reactions. This stage gives every reaction the lowest label-level reference energy E_min of its
molecule key and re-assembles d1, d2 and the barrier with the label function of the DFT run
(`stage3_parse.parse_one_rxn`). No quantum chemistry runs here.

- **Molecule key:** `<kind>:` (dipole or dipolarophile) plus the RDKit canonical isomeric SMILES of that reactant in the
  reaction SMILES of `X_targets.csv`, with enantiomers merged (the lexicographically smaller of the SMILES and its
  mirror image). Constrained dipole references get a suffix `|fixed:<bond>:<c|t|s>` per frozen dihedral, computed
  from the reference geometry. All references of one key must have the same elements and bond graph.
- **Assembly:** d1 = (E(frag1_dist) − E(frag1_rel)) × 627.5094740631, d2 likewise, barrier = (E(eda) − E(frag1_rel) −
  E(frag2_rel)) × 627.5094740631 kcal/mol. Only the reference energies `e_frag{1,2}_rel_eh` change.
- **Reference audit** (`refs_q.py run`): keys and E_min (lowest `e_frag{k}_rel_eh` of the key, ties go to the smallest
  job id) over the 9,266 targets; a reference more than 0.05 kcal/mol above E_min is replaced by the E_min reference.
- **Conformer-search references** (`refs_v.py collect`): for 152 keys a separate conformer search with DFT optimisation
  and label-level single points was run (results in `upstream_data/references/`). When the best conformer of a key lies
  more than 0.05 kcal/mol below E_min and the search ran with the stereo check on (`stereo_check` in its summary), it
  becomes the reference of every row of that key.

Both steps check their result before writing it (reported under `gates` in `results/Q_report.json` and
`results/V_report.json`): the original energies reproduce d1, d2 and the barrier of every row within 1e-9 kcal/mol; the
six EDA channels, the BSSE shift (`bsse_shift_kcal`) and every field that does not depend on the references are
identical; the changes of d1, d2 and the barrier equal the reference-energy differences; the identity residual (barrier
minus the sum of d1, d2, the six channels and the BSSE shift) is unchanged; no new reference lies above the original
one. The conformer-search step also checks that the audit recomputed from the input labels equals `Q_keys.parquet`,
that keys without a conformer-search reference keep the audit result, and that every conformer-search reference lies
more than 0.05 kcal/mol below E_min and not above the audit reference.

The code in `vendor/` is copied from the source tree with its folder layout. `refs_q.py`, `refs_v.py` and
`lad_common.py` (`vendor/analysis/d1_ladder/`) are trimmed to the code paths this stage runs, the other files are
copied whole; the full versions, including the commands that ran the conformer search, are in
`dataset_generation/src/eda_asm/analysis/d1_ladder/`. `make_references.py` sets the file locations of the vendored code
at run time (`BYPASSES`, also written to `MAKE_REFERENCES.json`) and prepares and checks the inputs.

## Inputs

- Stage `labels`: `labels_d1.json`, `d1_status.csv`, `geometries/<T>/` (`--labels`, default
  `$PAIRGNN_WORK/labels/labels_d1.json`; `--status`, default next to it). Both files must have the sha256 recorded in
  `make_labels.json` next to them (`--allow-unrecorded-inputs` accepts them without that record).
- Run ledger: `$PAIRGNN_RAW/dft_ledger.tar.gz` (+ `.sha256`) or `--ledger DIR` (a folder with `bundles.tsv` and
  `summary/`).
- The 58 rows that finished on the Slurm cluster: the second-cluster bundle `$PAIRGNN_RAW/dft_second_cluster_*.tar`
  (+ `.sha256`), `--restore-tar TAR`, or the job folders `--second-cluster-jobs DIR`.
- `upstream_data/references/`: `X_targets.csv` (job id, reaction SMILES and atom-mapped reaction SMILES of the 9,266
  targets) and the conformer-search results `V_targets.csv`, `V_targets_report.json`, `V_decide.json`,
  `V/mols/<mid>/summary.json`.

## Steps

0. The shipped files in `upstream_data/references/` are present and unchanged (`UP_SHA`, `UP_BLOB`); the input labels
   are the ones recorded in `make_labels.json`; the second-cluster bundle matches its `.sha256`.
1. The reference xyz of every row are extracted into `_inputs/d1_jobs/<T>/` (from the ledger summary tars, whose
   sha256 must match `bundles.tsv`, or from the second-cluster bundle), and `ts_result.json` / `ref_result.json` of the
   second-cluster rows into `_inputs/ubai_jobs/<T>/`. The extracted xyz must equal the labels stage's `geometries/<T>/`
   files.
2. Reference audit, recomputed when its own input fingerprint or `_inputs/Q_INPUTS.json` (extraction manifest,
   sources, input sha256, sha256 of `make_references.py`) changed, or with `--force-q`.
3. Conformer-search references, then the replacement check: the keys that were replaced must equal the keys whose
   search ran with the stereo check on and whose best conformer lies more than 0.05 kcal/mol below E_min of the input
   labels.
4. The tables `results/V_molecules.csv`, `V_conformers.csv` and `V_cyclooctyne_conformers.csv`, built from the shipped
   conformer-search files only, must have the sha256 in `V_TABLE_SHA` (pandas 2.3.3; `--allow-other-v-data` turns a
   mismatch into a warning).

`--stage extract` stops after step 1, `--stage q` after step 2.

## Outputs (`--out`, default `$PAIRGNN_WORK/references`)

| file | content |
|---|---|
| `labels_d1_cr2.json` | the result: 9,266 rows (`labels_d1.json` without the 230 rows of the cis- and trans-3,8-dimethylcyclooctyne skeletons `DppC` and `DppT`); replaced rows have new `e_frag{1,2}_rel_eh`, `d1_kcal`, `d2_kcal`, `barrier_kcal`, `identity_residual_kcal`, `channel_closure_residual_kcal`; every row has a `cr` dict with its keys and reference sources |
| `MAKE_REFERENCES.json` | record: inputs, checks, step reports, `outputs` (sha256), `rc`, `running`, `error` |
| `refs_cr2.parquet` | final reference of every (reaction, fragment): source, label energy, geometry, input |
| `labels_d1_cr.json`, `Q_keys.parquet` | result of the reference audit alone; key, energies and deviation per (reaction, fragment) |
| `results/` | `Q_report.json`, `Q_audit.csv`, `V_report.json`, `labels_d1_cr.parquet`, `labels_d1_cr2.parquet` and the conformer tables |
| `_inputs/` | the extraction (`EXTRACT_MANIFEST.tsv`, `EXTRACT.json`, `SOURCE.json`) and the ledger unpacked from the archive |

`MAKE_REFERENCES.json` is written first with `running: true`, and the results of the stage stay renamed to
`<name>.stale` until every step has passed. Readers (stage `tables`) require `rc` 0, `running` false and the file sha256
in `outputs`. When the checks on the re-assembled rows fail, the vendored code writes these rows to
`labels_d1_cr.REJECTED.json` (audit) or `labels_d1_cr2.REJECTED.json` (conformer-search step). A STOP of the
conformer-search step also writes `<out>/V/STOP`: resolve the cause, delete the file, rerun.

## Run

Stage `references` of `pipeline/run_all.sh`. Alone, on a compute node:

```bash
$PY_RDKIT pipeline/references/make_references.py --labels $PAIRGNN_WORK/labels/labels_d1.json \
    --status $PAIRGNN_WORK/labels/d1_status.csv --out $PAIRGNN_WORK/references \
    [--ledger DIR] [--restore-tar TAR | --second-cluster-jobs DIR] [--stage all|extract|q] [--force-q]
    # defaults: the raw files in $PAIRGNN_RAW
```

Python with RDKit 2026.03.2 (the keys are RDKit canonical SMILES), pandas 2.3.3 (step 4), numpy, networkx and pyarrow;
`pipeline/envs/rdkit.txt` lists the exact versions. `pipeline/jobs/build.slurm` runs this stage together with stages
`labels` and `tables` on 2 CPUs and 32 GB. Exit codes: 0 passed or up to date; 2 usage error or missing input; 3 STOP or
a failed check; 4 unexpected error.
