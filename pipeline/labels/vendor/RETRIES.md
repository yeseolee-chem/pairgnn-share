# DFT run (stage 1): retry log

This is the retry log of the DFT run (stage 1, labels). `aggregate_run.py --final` copies it unchanged into its
output folder (`WORK/labels/RETRIES.md` when `pipeline/labels/make_labels.py` runs the export); no code parses it.
The timestamps of the original entries are left out; within each table the entries are listed in the order in which
they were written.

Contents:

1. how a retry is decided and recorded;
2. the reruns of five trial rows after environment defects (`.envfix_ts`, `.envfix2_ts`);
3. notes on the trial run;
4. the entries that `run_task.sh` wrote for each infrastructure retry.

## 1. How a retry is decided and recorded

`dataset_generation/src/d1_run/run_task.sh` runs the stages `ts`, `stereo`, `ref`, `inputs`, `sp` and `label` of one row. A stage
that fails leaves the marker `.fail_<stage>` in the job folder; its text is the failure reason.

- `ts` and `ref` are retried when `.fail_<stage>` starts with `autodE exception` and `orca_parse.py --infra` finds
  evidence of an infrastructure failure in the stage folder: an ORCA output (`*_orca*.out`) that did not end normally
  by autodE's rule, with `error termination` in that output or in the stage's `autode.log`.
- `sp` is retried after any failure. `run_sp` (in `run_env.sh`) repeats only the calculations whose output did not end
  normally.
- `stereo`, `inputs` and `label` are not retried.
- Each stage of a row is retried at most once (retries are on unless `RETRY_INFRA_ONCE` is set to another value than
  1). `retry_once` renames `.fail_<stage>` to `.retry1_<stage>`, appends an entry to the run's retry log (`RETRIES.md`
  in the run folder, or the file named by `RETRIES_LOG`; this file is that log) and runs the stage again; when
  `.retry1_<stage>` already exists, there is no further retry. A `ts` or `ref` retry continues from the autodE
  checkpoint: calculations whose output already ended normally are not repeated.
- After the retry the stage either succeeds, ends with a scientific failure (`ts` and `ref` only: a failure reason
  that is not an autodE exception), or fails again.

Each entry has a header line (time, job id, stage) and three fields: reason (the first 300 bytes of the failure
record), node (`uname -n`) and action. The export lists the retried stages of each row (its `.retry1_<stage>`
markers) in the `retried` column of `d1_status.csv`. A row whose retried `ts`, `ref` or `sp` stage still fails, with
a reason that does not fall into one of the scientific failure classes (for example `no_ts`, `gate_ts`, `ref_fail`),
is classified `infra_fail`.

## 2. Reruns after environment defects (T00019, T00879, T01165, T01206, T10385)

These two reruns were not made by `run_task.sh`. Before each rerun the failure records `.fail_ts` were renamed by
hand, to `.envfix_ts` and `.envfix2_ts`, so that the rerun was not blocked by them. Because they are not
`.retry1_<stage>` markers, these reruns do not appear in the `retried` column.

| jobs | stage | reason | action |
|---|---|---|---|
| T00019, T00879, T01165, T01206, T10385 | ts | `autodE exception: ModuleNotFoundError: No module named 'matplotlib'` | environment defect: the autodE dependencies matplotlib, pillow and loky were missing from the virtual environment of the run; they were installed and the stage was run again; the failure record is kept as `.envfix_ts` |
| T00019, T00879, T01165, T01206, T10385 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | environment defect: OpenMPI had been built with `--disable-mpi-fortran`, so `MPI_Type_match_size` returned `MPI_ERR_ARG`; OpenMPI was rebuilt with Fortran support and the stage was run again; the failure record is kept as `.envfix2_ts` |

- `.envfix_ts` is the `.fail_ts` of the one-core trial run (section 3.1). Correction to the entry above: only
  matplotlib and loky were missing; pillow was already installed as an RDKit dependency. The packages were installed
  into the run's virtual environment with `venv/bin/python -m pip install` from binary wheels only
  (`--only-binary=:all:`). The package versions of the environment are listed in `dataset_generation/envs/d1_env.txt`.
- A rerun job that started before the `.fail_ts` files were renamed ran nothing: `run_stage` does not run a stage
  whose `.fail_<stage>` exists. That job also missed T01165, because its list of rows had been passed to the
  scheduler (`-v`) separated by spaces.
- `.envfix2_ts`: the first 8-core rerun of the five rows failed in the SMD Hessian calculation, which runs with
  `%pal nprocs 8`; ORCA stopped with `MPI_Type_match_size … MPI_ERR_ARG`. The cause was the OpenMPI build without
  Fortran support, not the node. Until OpenMPI was rebuilt, the five rows were started again with one core per
  reaction (`MPI_OK=0`). After the rebuild (OpenMPI 4.1.8f with Fortran support, `MPI_OK=1` in
  `dataset_generation/src/d1_run/nurion/mpi_status.txt`), an 8-core job ran the five rows to `label`. The one-core job was still
  running at that time (section 3.2).

## 3. Trial run

The 12 trial rows of `dataset_generation/src/d1_run/pilot_tasks.csv` are the 10 rows of the dataset listed in `PILOT_V1` of `aggregate_run.py`
and the two `D0_replay` rows C0020 and C0105 (control rows from the earlier development dataset) of `dataset_generation/src/d1_run/pilot_manifest.csv`. The notes below were
reconstructed from the scheduler logs, the ORCA output headers (host name, working directory), the modification
times of the marker files and `timing.tsv`. Statements marked "probably" could not be read directly from a file.

### 3.1 One-core start of the trial run

- The trial run was first started with one core per reaction, 12 reactions at once. `SLURM_CPUS_PER_TASK` was not
  missing: the trial job script set it to 1 because the MPI check reported that parallel ORCA did not work (`MPI_OK=0`
  in `nurion/mpi_status.txt` at that time). The trial run was chained with `afterany` after an MPI repair job; that job
  stopped early because of a `set -e` error, and the trial run started anyway.
- The run code has no one-core path. `worker_pool.sh` and `run_task.sh` exit with code 1 before claiming or running
  anything, and `s0_host.sh` reports a failure, when the cores per reaction (`SLURM_CPUS_PER_TASK`) differ from
  `cpus_per_task` (8) in `config_run.yaml`. `preflight.py` submits nothing unless `nurion/mpi_status.txt` says
  `MPI_OK=1`.
- How each row of the one-core run ended:
  - T00879, T01165, T10385, T01206, T00019: `ts` failed with `ModuleNotFoundError: No module named 'matplotlib'`
    (`.fail_ts`, later `.envfix_ts`, section 2).
  - T01914, T01916, T00836, T02894, T02935: stopped during `ts` when the job was cancelled.
  - C0020, C0105: `stereo` failed because `stereo_check.py` could not import `pilot_common`; this was fixed with a
    link to `d1_autode_pilot` in the scratch folder. Both rows then ran to `label` in separate one-core jobs (EDA on
    one core).
- The 8-core rerun reused results of the one-core run: the reactant optimizations r0 and r1 of all 10 trial rows,
  and the product optimization p0 of T00019, T00879, T01165, T01206, T10385, T01914 and T02935. For T01916, T00836
  and T02894 the one-core p0 was interrupted, and the 8-core rerun repeated it. autodE rewrites the inputs
  (`%pal nprocs 8`) but skips a calculation whose output ended normally, so an `.out` next to an `.inp` with `%pal`
  can come from the one-core run (for example r0 and r1 of T01916, T00836 and T02894).
- The finished trial rows were kept as they are and not computed again. `d1_status.csv` flags them in the columns
  `pilot_v1` and `pilot_v1_note` (`PILOT_V1` and `PILOT_V1_NOTE` in `aggregate_run.py`).

### 3.2 The Hessian of T00019: two jobs in the same folders

- The Hessian output of T00019 (`transition_states/*_hess_orca.out` in its `ts` folder) was not a manual
  calculation. Its header (host name, working directory in the job's temporary folder) shows that it ran serially in
  the one-core rerun of the five rows of section 2: trial job script → `run_task.sh` → `run_ts.py` → autodE with one
  core.
- That one-core job ran the same five rows in the same folders at the same time as the 8-core job, until it was
  cancelled. The one-core Hessian of T10385 overwrote the Hessian file of the 8-core job. The 8-core TS optimization
  (OptTS) had already started with `Calc_Hess true`, so the TS is not affected; but the Hessian `.inp` on disk has no
  `%pal`, and `autode.log` contains lines from the one-core job. For T01165 and T01206 the 8-core Hessian probably
  overwrote the one-core one.
- No calculation is run outside the worker pool: the main run and the 8-core recheck of the two `D0_replay` rows
  (`nurion/main_submit.sh d0check`, judged by `d0_recheck.py`) run only through `worker_pool.sh`, which claims each
  row before running it.

### 3.3 Attempts and `sp` lines missing from the trial run's `timing.tsv`

- In the trial run, `run_stage` wrote its line to `timing.tsv` only when a stage ended, so attempts killed during a stage
  left no line: the one-core attempts of T01914, T01916, T02894 and T00836 in the first trial job, and the one-core
  attempts of the five rows of section 2 in the concurrent job. For T02935 there was no `timing.tsv` at all.
- `run_stage` in `dataset_generation/src/d1_run/run_env.sh` writes a line to `attempts.tsv` when a stage starts (stage, start time,
  host, cores, scheduler job id) and a line to `timing.tsv` when it ends (stage, start, end, exit code, cores, host).
  An attempt with a line in `attempts.tsv` but none in `timing.tsv` did not finish; the export counts these
  unfinished attempts in `RUN_REPORT.md` and leaves them out of the core-hour sum.
- In the trial run, `run_task.sh` called `run_sp` outside `run_stage`
  (`if [ "$cmd" = "RUN_SP" ]; then run_sp "$JOB"`), so the trial run's `timing.tsv` has no `sp` line.
  `run_task.sh` calls `sp` through `run_stage` (`timed_sp`), so each finished row has six lines: `ts`, `stereo`,
  `ref`, `inputs`, `sp`, `label`.

## 4. Infrastructure retries (`run_task.sh`)

Every entry below was written by `retry_once` (section 1). The action of a `ts` entry is "retried once, continuing
from the autodE checkpoint"; the action of an `sp` entry is "retried once, rerunning only the abnormal outputs".

- An `sp` reason lists the outputs, among the seven that `run_sp` checks (`eda`, `eda_frag1`, `eda_frag2`,
  `frag1_dist`, `frag2_dist`, `frag1_rel`, `frag2_rel`), that do not contain `ORCA TERMINATED NORMALLY`. `eda_frag1`
  and `eda_frag2` are the fragment calculations that ORCA runs inside the EDA job `eda`.
- `CouldNotGetProperty:` without a message is as recorded.
- The entries up to T10241 are from the PBS cluster (first cluster). The last four are from the Slurm cluster (second cluster); there,
  `S0` is the test reaction of the host check `s0_host.sh`.

| job | stage | reason | node |
|---|---|---|---|
| T05174 | ts | `autodE exception: CouldNotGetProperty:` | cpu0088 |
| T08256 | ts | `autodE exception: CouldNotGetProperty:` | node5242 |
| T01354 | ts | `autodE exception: CouldNotGetProperty:` | node5242 |
| T11156 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node6244 |
| T01644 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node1214 |
| T10602 | ts | `autodE exception: CouldNotGetProperty:` | node4942 |
| T11184 | ts | `autodE exception: CouldNotGetProperty:` | node1172 |
| T11176 | ts | `autodE exception: CouldNotGetProperty:` | node5244 |
| T10950 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node1317 |
| T08463 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node7301 |
| T07453 | ts | `autodE exception: CouldNotGetProperty:` | cpu0078 |
| T05223 | ts | `autodE exception: CouldNotGetProperty:` | node7301 |
| T10267 | ts | `autodE exception: CouldNotGetProperty:` | node0645 |
| T05758 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node8025 |
| T02680 | ts | `autodE exception: CouldNotGetProperty:` | node3816 |
| T02672 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node3806 |
| T07975 | ts | `autodE exception: CouldNotGetProperty:` | node0669 |
| T09235 | ts | `autodE exception: CouldNotGetProperty:` | node0669 |
| T00064 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node5227 |
| T00835 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node7197 |
| T01370 | sp | `ORCA did not terminate normally: eda eda_frag2` | node1221 |
| T01985 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node0093 |
| T02441 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node5924 |
| T09919 | ts | `autodE exception: CouldNotGetProperty:` | node3916 |
| T09913 | ts | `autodE exception: CouldNotGetProperty:` | node1303 |
| T04350 | ts | `autodE exception: CouldNotGetProperty:` | cpu0113 |
| T00283 | sp | `ORCA did not terminate normally: eda eda_frag2` | node5363 |
| T06535 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node5928 |
| T04379 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node5497 |
| T10515 | sp | `ORCA did not terminate normally: eda eda_frag1` | node6401 |
| T04843 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node1302 |
| T00716 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node4875 |
| T03723 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node6336 |
| T04584 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node3914 |
| T07623 | ts | `autodE exception: CouldNotGetProperty:` | node0175 |
| T09804 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node4771 |
| T00239 | sp | `ORCA did not terminate normally: eda eda_frag1` | node6242 |
| T00196 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node3803 |
| T05792 | ts | `autodE exception: CouldNotGetProperty:` | node8039 |
| T11377 | sp | `ORCA did not terminate normally: eda eda_frag1` | node0606 |
| T09445 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node0613 |
| T01829 | sp | `ORCA did not terminate normally: eda eda_frag1` | node7272 |
| T02491 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node7196 |
| T08342 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node0423 |
| T00895 | ts | `autodE exception: CouldNotGetProperty:` | node1223 |
| T02577 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node1223 |
| T03785 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node5998 |
| T07231 | sp | `ORCA did not terminate normally: eda` | cpu0107 |
| T09260 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node5006 |
| T07544 | sp | `ORCA did not terminate normally: eda` | node4998 |
| T10219 | sp | `ORCA did not terminate normally: eda` | cpu0088 |
| T08019 | ts | `autodE exception: CouldNotGetProperty:` | cpu0113 |
| T08373 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node5402 |
| T08906 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node3587 |
| T07389 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node7295 |
| T02662 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node0424 |
| T02758 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node7197 |
| T08321 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node7236 |
| T08019 | sp | `ORCA did not terminate normally: eda` | cpu0113 |
| T10088 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node0733 |
| T05585 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node2427 |
| T09652 | ts | `autodE exception: CouldNotGetProperty: Could not find Hessian file` | node0320 |
| T05430 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node1311 |
| T11033 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node0318 |
| T05721 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node1012 |
| T11496 | ts | `autodE exception: CouldNotGetProperty:` | node8041 |
| T02794 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node8027 |
| T10241 | ts | `autodE exception: CouldNotGetProperty: Could not get energy` | node0595 |
| `S0` | ts | `autodE exception: CouldNotGetProperty:` | n040.hpc |
| C0105 | sp | `ORCA did not terminate normally: eda eda_frag1 eda_frag2` | n116.hpc |
| C0020 | sp | `ORCA did not terminate normally: eda_frag2` | n116.hpc |
| T08621 | sp | `ORCA did not terminate normally: eda` | n116.hpc |
