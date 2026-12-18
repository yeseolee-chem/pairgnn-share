# Stage `labels`: raw data of the DFT run → `labels_d1.json`

Builds the label file of the dataset, `labels_d1.json` (9,496 reactions), by running the original export code of the
DFT run (stage 1), `aggregate_run.py --final`, once over two sources:

- the run ledger of the PBS cluster: 10,728 collected rows, 9,438 of them ok;
- the 58 rows that finished on the Slurm cluster after the PBS run and were never collected
  (`second_cluster_rows.txt`). Their original job folders were lost, so their ORCA single points and labels were
  computed again from the stored geometries; the second-cluster bundle holds the resulting job folders.

The export code is vendored in `vendor/`. `make_labels.py` only prepares the inputs, writes the config, runs the
export and enforces the gates below.

## Inputs (`$PAIRGNN_RAW`)

| file | content |
|---|---|
| `dft_ledger.tar.gz` + `.sha256` | the ledger tables `bundles.tsv` and `harvested.tsv` and the per-bundle summaries `summary/<bundle>.small.tar` (members under `LEDGER_PREFIX` of `make_labels.py`) |
| `dft_second_cluster_*.tar` + `.sha256` + `.manifest.tsv` | `jobs/<T>/…` of the 58 rows; the manifest lists them, all `ok` |

The ledger summaries hold every file `--final` needs. `--ledger ARCHIVE|DIR` and `--restore TAR` override the
defaults; `--second-cluster-jobs DIR` copies the 58 job folders directly instead of a bundle (WARN). Only top-level job
files are copied, to `scratch/jobs/<T>/` under `WORK/labels/`, where `--final` reads rows that are not in the ledger;
`ts.tar`, `sp.tar`, `archive*.tgz` and nested folders are left out, as in the ledger summaries.

For the 58 rows, energies, labels and label gates come from the recomputation. Geometries, TS data (`ts_imag_cm`,
dipole configurations, autodE barriers, `alt_used`, `ref_*`) and TS-check flags are the stored values of the original
TS search. `core_h`, `wall_h` and `retried` count only the recomputation.

## Outputs (`WORK/labels/`, `WORK = $PAIRGNN_WORK`)

- from `aggregate_run.py`: `labels_d1.json`, `d1_status.csv`, `geometries/<T>/*.xyz`, `RUN_REPORT.md`, `RETRIES.md`
- from `make_labels.py`: `config_labels.yaml`, `aggregate_run.log`, `second_cluster_jobs.txt`, the extracted `ledger/`
  and `scratch/jobs/`, and last `make_labels.json`, the stage record (input sha256, counts, warnings, `outputs_sha256`).
  Stage `references` checks that the `labels_d1.json` / `d1_status.csv` it reads are the files recorded there.

`config_labels.yaml` sets the keys `--final` reads: `repo_root` (= `vendor/repo_root`), `scratch`, the ledger folder,
the thresholds of the sibling TS comparison and `hold_rule: false` (as in the DFT run). That comparison takes the ok
rows of the same cell and regiochemistry and sets `flag_duplicate_sibling` on the rows of pairs with the same TS
(`same_ts` of the DFT run: mapped heavy-atom RMSD ≤ 0.10 Å and forming distances that differ by ≤ 0.02 Å).

## Gates

- Before the export: every vendored file has the git blob id recorded in `VENDORED`; the ledger archive matches its
  `.sha256` and the pinned sha256 (`LEDGER_TAR_SHA256`); the summary tars match `bundles.tsv`; 23 bundles / 10,728
  rows / 9,438 ok; the second-cluster bundle matches its `.sha256`; the manifest rows and the copied ids equal
  `second_cluster_rows.txt`, none of them is in the ledger, and each has `.done_label` and `label.json`.
- Warnings only: `bundles.tsv` and `harvested.tsv` differ from their pinned sha256 (`LEDGER_TSV_SHA256`), or the summary
  tars differ from `$PAIRGNN_RAW/dft_ledger.filelist.tsv` when that file exists.
- After the export: rc 0; the sibling TS comparison ran (the export's failure message for it, `SIBLING_FAIL`, is not in
  the log); 9,496 rows with unique job ids, including the 58. On failure `labels_d1.json` and `d1_status.csv` are
  renamed to `*.rejected`.

A rerun does not extract unchanged inputs again and skips the export when `make_labels.json` matches the inputs and
outputs (`--force` runs it anyway). Exit codes: 0 done or up to date, 1 a gate failed, 2 bad arguments.

## Run

```bash
export PAIRGNN_RAW=/path/to/raw PAIRGNN_WORK=/path/to/work
python pipeline/labels/make_labels.py [--ledger ARCHIVE|DIR] [--restore TAR | --second-cluster-jobs DIR] [--force]
```

`pipeline/run_all.sh` runs this as its first stage. Environment: Python ≥ 3.9 with PyYAML, numpy and networkx, no
RDKit; `pipeline/envs/labels.txt` lists the versions of the DFT run (Python 3.9.5, PyYAML 6.0.3, numpy 2.0.2, networkx
3.2.1). `--python` sets another interpreter for `aggregate_run.py`. `--final` holds the contents of all ledger summaries
in memory; `pipeline/jobs/build.slurm` runs this stage together with stages `references` and `tables` on 2 CPUs and
32 GB.

## Vendored code (`vendor/`)

| file | source |
|---|---|
| `aggregate_run.py` and the other Python modules at the top level of `vendor/`, `d1_manifest.csv` | the code of the DFT run (`dataset_generation/src/d1_run/`) |
| `RETRIES.md` | the retry log of the DFT run; the export copies it into its output |
| `repo_root/D1_build/validation/analysis/rmsd.py` | the source tree (`dataset_generation/src/eda_asm_d1env/D1_build/validation/analysis/rmsd.py`) |
| `repo_root/analysis/espley_xtb_repro/fragmenter.py` | the copy used by the DFT run, with a covalent radius for Si (1.11 Å) (`dataset_generation/src/eda_asm_d1env/analysis/espley_xtb_repro/fragmenter.py`) |

`--final` imports `ledger.py`, the job-record check module (atom counts, unfinished attempts) and, for the sibling TS
comparison, `rmsd.py`, which imports `fragmenter.py` via `repo_root`. The other modules are imported only in other
modes of `aggregate_run.py` and are vendored so that every import resolves. Without the Si radius the sibling
comparison fails on TMS-substituted TSs; the output gate catches that.
