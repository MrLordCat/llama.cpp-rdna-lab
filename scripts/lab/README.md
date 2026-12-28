# Lab toolkit

Two halves:

- PowerShell 7 scripts that set up the toolchains and build (`env.ps1`, `build.ps1`,
  `selftest.ps1`); they do not run the built executables;
- `lab.py` with the Python package `labkit` (stdlib only): lanes, KLD runs and matrices,
  A/B runs, one run record for every run, comparisons and reports.

## lab.py

Run it from the repository root with `python -I scripts/lab/lab.py <command>` (`-I`
keeps the interpreter isolated; the script puts `scripts/lab` and `scripts` on the
module path itself).

| Command | What it does |
| --- | --- |
| `lanes` | lists the lanes in `configs/lab/lanes/` |
| `lane <id> [--levels 1,3] [--devices X] [--tag T] [--dry-run]` | one lane: preflight, plan (`serve.ps1 -Json`), server, bench2 levels, answer checks, graceful stop, record |
| `agent <lane> [--size quick\|medium\|max[,...]] [--ctx N\|max] [--config K=V] [--tag T] [--dry-run]` | a coding agent's session, streamed and timed at the client. The model calls the tools itself (`read_file`, `search`, `write_file` on repository files of a pinned commit). One large first read with 8 sealed records, then reads of 400 to 8000 tokens, a chain of calls, a file written back, side requests (a title, a subagent), a cancelled answer, cleared old results, a pause, a long answer and recall questions. `quick` (default, about a minute: a 16K first read on the plan of the largest context) is the check after a change; `medium` is 128K, `max` 475K or the model's own maximum. Fails when an answer or a call is wrong, the prompt is read again although it was cached, a turn starts late, the server writes too slowly, a compute buffer outgrows its reserve or a full card spills to shared memory. Refuses a plan whose KV cache is not f8 (`--config kv=any`). Lanes `agent-q4-rocm`, `agent-q4-vulkan`, `agent-qwen38-rocm`, `agent-nemochonk-rocm`; `--dump-tokens` saves the conversation's token ids for drafter simulation (R176 section 12). It replaced `longctx` (last in `409ae7d6e`) |
| `ext <tool> <lane> [--devices X] [--ctx N] [--set=FLAG=VALUE] [--env K=V] [--timeout MIN] [--tag T] [--args="..."]` | a benchmark of another project (`betterbench`, `llama-benchy`, `speedbench`, `strata-prompts`) against the lane's server; `--args` goes to the tool. The tools live in the git-ignored `build_logs/r193-external/`, sources and versions are in [R193](../../docs/research/experiments/R193_external_tests.md) |
| `ext repeat <lane> [--args="--repeats 6 --rounds 2 --tokens 120"]` | our own check, 1.5 to 3 minutes: does an answer depend on what the server did before? The first prompt after the start is asked five times; short prompts, prompts from the prompt cache and eight kinds of requests twice or more with other work in between. Every token and every digit of the probabilities has to be equal. Turns the prompt cache on, exit code 1 on a difference ([R202](../../docs/research/experiments/R202_halves_and_three_bugs.md), [R203](../../docs/research/experiments/R203_halves_without_a_copy.md)). One-card lanes need `ext --devices ROCm1 repeat ...` |
| `ab <lane> --arm a:bin=X --arm b:bin=Y [--r2]` | two arms in the order A B (or A B B A), the same plan for both; refuses a delta when anything but the arm differs |
| `kld --name N --impl fork\|upstream\|rocm --model M --mode base\|kld\|ppl ...` | one `llama-perplexity` run (replaced the deleted `build_logs/d171-quality/ppl.ps1`) |
| `matrix <id> [--only q4] [--list] [--dry-run]` | a resumable KLD matrix from `configs/lab/matrices/` (the D171 README table: `d171-quality`) |
| `gate <vulkan\|rocm> [--models q38,q4] [--only ...] [--ops OP,...] [--update-golden --note T [--force]] [--report-only] [--ignore-events] [--dry-run]` | quality gate from `configs/lab/gate/`: bitwise arms, golden hashes, ngram-v2 ub32 no-error, short KLD against cached upstream bases, optional `test-backend-ops` ops |
| `kld-bases [--list\|--delete NAME]` | cached gate KLD bases in `build_logs/kld-base/gate/` with sizes |
| `upstream [--no-fetch] [--offline] [--areas a,b] [--upstream-only\|--outside-only] [--json] [--mark-reviewed]` | upstream commits since the last reviewed SHA by area (git, `fetch --no-tags`), plus the watched pull requests, new forks and outside issues/PRs that mention this repository (GitHub REST, no token); state in `docs/local/UPSTREAM_WATCH.md`, areas in `configs/lab/upstream/watch.json`; also `scripts/lab/upstream_watch.py` |
| `runs`, `run-show <uid>`, `report --lane L` | the run record (`build_logs/lab/runs.sqlite`) and tables made from it |
| `events [--days N]`, `tuning [show\|set STATE]` | WHEA / Kernel-Power / BugCheck / Display events; the GPU tuning state of this machine |
| `env <binary>`, `preflight`, `compare a.json b.json` | the child environment of a build, the idle check, two saved answers side by side |

Every lane, KLD cell, A/B pair and bench2 run (its own server; not with `--attach`)
writes a record: time, commit + dirty flag + diff hash, binary and DLL hashes, driver,
model files and sizes, server arguments, the GGML/LLAMA/HIP/ROCm/VK variables, the
tuning state (`build_logs/lab/tuning.json`, set with `lab tuning set`), sensors if
`LAB_SENSOR_CMD` names a reader (read once before the run, never during it) and the
system events before and during the run. A new WHEA / BugCheck / Display 4101 /
amdkmdag event stops a lane or a matrix at the next safe point (after the current
request; the server is stopped gracefully), as does a device-lost / HIP error line
in the server log. `--ignore-events` turns the event stop off.

Prompt sets are data files in `configs/lab/prompts/`, lanes in `configs/lab/lanes/`,
matrices in `configs/lab/matrices/`; each folder has a README with the schema.

Unit tests (no GPU, no server; part of `run_checks` as `lab-unit`):

    python -I -m unittest discover -s scripts/lab/tests -t scripts/lab

## Environment

`env.ps1` resolves the selected profile and prepends its tool directories to PATH.
Dot-source it to change the current session. Previously managed entries are
removed when switching profiles. Use `-Print` to inspect the resolution without
changing the environment.

    . .\scripts\lab\env.ps1 -Profile vulkan
    pwsh -NoProfile -File scripts/lab/env.ps1 -Profile rocm -Print

Set `LAB_MINGW_BIN`, `VULKAN_SDK`, `LAB_ROCM_VENV` or `LAB_ROCM_SDK` to override the
default tool locations. ROCm uses the newest installed Windows SDK resource
compiler and puts its SDK bin directory first on PATH.

## Build

`build.ps1` builds the cpu, vulkan or rocm profile from the repository root.
It configures a missing cache, logs full output to `build_logs/build-<profile>.log`,
reports the target timestamps and stages the ROCm runtime DLLs when needed.
The default job count is the logical processor count.

    pwsh -NoProfile -File scripts/lab/build.ps1 -Profile cpu
    pwsh -NoProfile -File scripts/lab/build.ps1 -Profile cpu -Targets llama-server llama-bench
    .\scripts\lab\build.ps1 -Profile vulkan -Targets llama-server,rpc-server -Jobs 8
    .\scripts\lab\build.ps1 -Profile rocm -BuildDir build-rocm-new -DryRun
    .\scripts\lab\build.ps1 -Profile rocm -Reconfigure

The vulkan and rocm defaults include `llama-perplexity`, which `lab kld` and
`lab gate` run: the Vulkan executables link llama statically, so a target that is
not built keeps the old code (ROCm uses `llama.dll`). With `-Targets`, list it
yourself when it matters.

`-DryRun` prints both commands without executing them. `-Reconfigure` explicitly
configures an existing cache. A build stops if a listed server or benchmark
process is running. The script returns a nonzero exit code on failure.

## Self-test

`selftest.ps1` checks the resolved paths, profile switching and build plans in
fresh child PowerShell processes. It does not configure, build or use the GPUs.

    pwsh -NoProfile -File scripts/lab/selftest.ps1
