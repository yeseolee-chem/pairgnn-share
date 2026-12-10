# Stage `labels`: raw D1 data → `labels_d1.json`

Builds the D1 label file `labels_d1.json` (9,496 reactions) by running the original D1 export,
`aggregate_run.py --final`, once over two sources:

- the Nurion ledger: 10,728 harvested rows, 9,438 of them ok;
- the 58 rows that finished on UBAI after the Nurion run and were never harvested (`restored58.txt`). Their job
  folders were lost, so in 2026-12 their ORCA single points and labels were recomputed from the stored geometries.

The export code is vendored unchanged in `d1_export/`. `make_labels.py` only prepares the inputs, writes the config,
runs the export and enforces the gates below.

## Inputs (`$PAIRGNN_RAW`)

| file | content |
|---|---|
| `d1_extra_04_ledger.tar.gz` + `.sha256` | `home01/d1_ledger/{bundles.tsv, harvested.tsv, summary/<bundle>.small.tar}` |
| `d1_restore58_20261209.tar` + `.sha256` + `.manifest.tsv` | `jobs/<T>/…` of the 58 rows; the manifest lists them, all `ok` |

The ledger summaries hold every file `--final` needs. `--ledger ARCHIVE|DIR` and `--restore TAR` override the
defaults; `--ubai-jobs DIR` copies the 58 job folders directly instead of a bundle (WARN).
Only top-level job files are copied, to `WORK/labels/scratch/jobs/<T>/`, where `--final` reads unharvested rows.

For the 58 rows, energies, labels and label gates come from the 2026-12 recomputation. Geometries, TS data
(`ts_imag_cm`, dipole configurations, autodE barriers, `alt_used`, `ref_*`) and TS-check flags are the stored values
of the original TS search. `core_h`, `wall_h` and `retried` count only the recomputation.

## Outputs (`WORK/labels/`, `WORK = $PAIRGNN_WORK`)

- from `aggregate_run.py`: `labels_d1.json`, `d1_status.csv`, `geometries/<T>/*.xyz`, `RUN_REPORT.md`, `RETRIES.md`
- from `make_labels.py`: `config_labels.yaml`, `aggregate_run.log`, `restore58_jobs.txt`, the extracted `ledger/` and
  `scratch/jobs/`, and last `make_labels.json`, the stage record (input sha256, counts, warnings, `outputs_sha256`).
  Stage `cr2` checks that the `labels_d1.json` / `d1_status.csv` it reads are the files it records.

## Gates

- Before the export: vendored files = originals (git blob ids); ledger archive = its `.sha256` and the pinned sha256,
  summary tars = `bundles.tsv`, 23 bundles / 10,728 rows / 9,438 ok; restore bundle = its `.sha256`; manifest rows and
  copied ids = `restored58.txt`, none in the ledger, each with `.done_label` and `label.json`.
- After the export: rc 0; no `§10.3 형제 비교 실패` (the sibling TS comparison ran); 9,496 rows with unique job ids,
  including the 58. On failure `labels_d1.json` and `d1_status.csv` are renamed to `*.rejected`.

A rerun does not extract unchanged inputs again and skips the export when `make_labels.json` matches the inputs and
outputs (`--force` runs it anyway). Exit codes: 0 done, 1 a gate failed, 2 bad arguments.

## Run

```bash
export PAIRGNN_RAW=/path/to/raw PAIRGNN_WORK=/path/to/work
python pipeline/labels/make_labels.py [--ledger ARCHIVE|DIR] [--restore TAR | --ubai-jobs DIR] [--force]
```

`pipeline/run_all.sh` runs this as its first stage. Environment: Python ≥ 3.9 with PyYAML, numpy and networkx, no RDKit
(the D1 run used Python 3.9.5, PyYAML 6.0.3, numpy 2.0.2, networkx 3.2.1). `--final` keeps all summaries in memory
(about 0.7 GB); 16–32 GB is enough.

## Vendored code (`d1_export/`)

| file | source |
|---|---|
| `aggregate_run.py`, `ledger.py`, `fix1_checks.py`, `orca_parse.py`, `verify_job.py`, `gates.py`, `method_lines.py` | D1 run tree @ `5371a1b` |
| `d1_manifest.csv`, `RETRIES.md` | EDA-ASM `21b9cf45`, `D1_build/dataset/` |
| `repo_root/D1_build/validation/analysis/rmsd.py` | EDA-ASM `3d5284f6` |
| `repo_root/analysis/espley_xtb_repro/fragmenter.py` | the D1 run's EDA-ASM working tree: `3d5284f6` plus `Si` in the covalent radii (also in raw `d1_extra_05_env_sources.tar.gz`) |

`--final` imports `ledger`, `fix1_checks` and, for the sibling TS comparison, `rmsd` → `fragmenter` via `repo_root`.
The other modules are imported only by other modes and are vendored so that every import resolves. The committed
`fragmenter.py` lacks `Si` and would make the sibling comparison fail on TMS-substituted TSs; the output gate catches
that.
