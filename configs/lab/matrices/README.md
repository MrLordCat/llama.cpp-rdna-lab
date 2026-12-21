# Quality matrices

Each `<id>.json` here is a list of perplexity/KLD runs (`llama-perplexity` on wikitext-2) that
`lab matrix <id>` runs in order, one record per cell. The README quality table (D171) is
[d171-quality.json](d171-quality.json), the ROCm gate of R173 P5 is
[r173-rocm-quality.json](r173-rocm-quality.json). They replace `build_logs/d171-quality/matrix.ps1`,
`rocm_matrix.ps1` and `ppl.ps1`, which reproduced the same numbers and were deleted on 2026-12-21.

## Schema

| Key | Meaning |
| --- | --- |
| `matrix` | Matrix id (defaults to the file name) |
| `description` | One line, written into `summary.md` |
| `data` | wikitext-2 file passed as `-f` (default `build_logs/d155-ple-kld/dl/wikitext-2-raw/wiki.test.raw`) |
| `base_dir` | Folder of the KLD base files (default `build_logs/kld-base`, stage 3.4) |
| `out_dir` | Folder of the cell records and `summary.md` (default `build_logs/lab/matrix/<id>`) |
| `upstream_commit` | Required prefix of the upstream checkout's `HEAD` when any selected cell uses `impl: upstream` |
| `binaries` | Optional overrides per impl, e.g. `{"fork": "build-vulkan-gcc16/bin/llama-perplexity.exe"}` |
| `defaults` | PerplexityRun fields applied to every cell (`ctx`, `chunks`, `dev`, `ts`, `kv`, `b`, `ub`, `threads`, `env`, `extra`, ...) |
| `models` | Ordered object: model key -> GGUF path |
| `base_name` | Base file name template, `{model}` is the model key (default `{model}.kld`) |
| `cells` | Ordered list of cells: `name` (template, `{model}` substituted), `impl`, `mode`, plus PerplexityRun overrides |
| `keep_base` | Keep the base file after the last cell of a model (default `false`) |

Expansion is `expand_matrix(cfg, only=None)`: for each model in config order, every cell in
config order, with `{model}` replaced by the model key in `name` and in `base` (and in
`base_name`). Cell fields win over `defaults`; `bin`/`binaries` select the binary; `model` and
`data` come from the config.

## Running

    python -I scripts/lab/lab.py matrix d171-quality --list
    python -I scripts/lab/lab.py matrix d171-quality --dry-run
    python -I scripts/lab/lab.py matrix d171-quality --only q4
    python -I scripts/lab/lab.py matrix d171-quality --only q4 --cells q4_fork_f16
    python -I scripts/lab/lab.py matrix d171-quality --force
    python -I scripts/lab/lab.py matrix d171-quality --keep-base
    python -I scripts/lab/lab.py matrix d171-quality --ignore-events

`--list` prints each expanded cell and its state from `out_dir/<name>.json` (`done` when the
record is `ok`, `pending` without a record, else the recorded status: `failed`, `interrupted`,
`refused`, `skipped`). `--dry-run` prints for each cell the binary, the
argv and the environment diff, starts nothing and writes no run record. `--force` re-runs cells
whose record is `ok`. `--keep-base` keeps the base files (the config's `keep_base` sets the
default). `--ignore-events` turns off the system-event checks described below.

Exit codes: `0` all cells ok/skipped, `1` a cell failed, `2` refused or interrupted.

## Resume and base files

A cell whose record has status `ok` is skipped, unless `--force` (the D171 matrix has one run per
cell; KLD of 24,573 tokens is not a timing). A `failed` cell is recorded and the next model's
cells continue; the remaining cells of the same model are skipped (recorded as `skipped`) when its
`base` cell failed. The matrix stops at the first `interrupted` (fatal log line such as
`ErrorDeviceLost` or `hipError`, or a new system event) or `refused` (preflight, missing file, low
disk space) cell and does not start further cells. The cell JSON files stay the source of truth
for resuming; the run records are the history.

A base file is about 12 GiB per model at 3 x 16K. After the last cell of a model the base file is
deleted unless `keep_base` is set; a stopped matrix keeps it. If the upstream checkout's `HEAD`
does not start with `upstream_commit`, the matrix refuses to start any cell, so all bases stay
comparable.

`out_dir/summary.md` is generated from the cell JSON files: one row per cell with model, cell,
status, PPL (base) or mean KLD, 99.9% KLD, same top p and wall time.

## Run records and system events

Every cell run writes a record to `build_logs/lab/runs.sqlite` (override with `LAB_RUNS_DB`):
kind `kld`, `name` = cell name, `lane` = matrix id (`null` for `lab kld`), `binary`, `model`,
`argv` (the exact `llama-perplexity` command), child `env`, `path` = `out_dir/<name>.json`,
opened before `llama-perplexity` starts and finished with the status, the process exit code and
`result_json` = `{"metrics": {...}}` plus `problems`, `fatal_lines`, `reason` when present. The
uid is stored as `record_uid` in the cell JSON. A refused cell gets a `refused` record; skipped
cells and cells stopped before starting get `skipped`/`interrupted` records without a process.
`--dry-run` writes no record.

Before each cell that is about to start, the matrix checks the system events since the matrix
started. A new WHEA-Logger, Kernel-Power 41, BugCheck 1001, Display 4101 or amdkmdag event stops
the matrix: the next cell is not started, its cell JSON and `kld` record get status `interrupted`
with `reason` = `new system event: <provider> <event id> <time>`, the base file is kept and the
matrix exits with code 2. A cell that already ran is marked `interrupted` as well when a new such
event appeared during its run (checked after `llama-perplexity` exits; the process is never
killed), unless `--ignore-events` is given. `--ignore-events` on `lab matrix` and `lab kld` turns
these checks off; fatal log lines still interrupt.

## Rules per impl

These are data in `scripts/lab/labkit/kld.py` (`IMPL_BINARIES`, `IMPL_RULES`), from `ppl.ps1`:

- `fork`: `build-vulkan-gcc16/bin/llama-perplexity.exe`.
- `upstream`: `..\llama.cpp-upstream\build-vulkan\bin\llama-perplexity.exe`; a model path matching
  `Qwen4` adds `-ot per_layer_token_embd=CPU` (upstream has no automatic PLE placement, D162/R173).
- `rocm`: `build-rocm102/bin/llama-perplexity.exe`; a `-dev` starting with `Vulkan` is rewritten to
  `ROCm1,ROCm0` (R173 P5).

The argument order is fixed: `-m -f -c --chunks -b -ub -fa on -ctk -ctv -ngl 999 -dev -sm layer
-ts -t -fit off`, then the impl rule, then `--kl-divergence-base <base_dir>/<base>` (mode `base`)
or `--kl-divergence-base ... --kl-divergence` (mode `kld`), then `extra`. The child env comes from
`labkit.runenv.runtime_env` (winlibs for Vulkan/CPU, the ROCm SDK bin from the build cache for
ROCm) plus `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, as `ppl.ps1` set for every impl.
