# Tooling plan

Agreed with the user on 2026-12-21, after the D169 section 17 fix and the repository cleanup. The aim is
to make research, testing and benchmarking cheaper: fewer one-off scripts, one way to build and run,
quality checks that catch a bug before a commit instead of weeks later.

**Status (2026-12-21):** stages 0 and 1 done (PowerShell 7.7.1 in the chat terminals, toolchains on the
user PATH, `scripts/lab/env.ps1` + `build.ps1`, `run_checks` with 7 checks). Next: stage 2, starting with
the harness inventory (2.1). Noted for 2.1: `docs/local/BENCH2.md` says bench2 prepends a ROCm 7.1 /
Strawberry runtime PATH by itself; check bench2 against the current toolchains.

How to use this file:

- take the stages in order and one at a time; a stage ends with a commit on the user's command;
- tick an item (`[x]`) when it lands, with the commit; update the Status line above;
- an item that is dropped moves to [DEFERRED.md](DEFERRED.md) with its reason, as the repository rules ask;
- an old harness stays until its replacement reproduces its numbers on the same lane (adjacent runs, r2);
- every new tool gets a dry-run or a test that needs no GPU; GPU use still follows the driver-safety
  rules of [AGENTS.md](AGENTS.md) (one owner, graceful stop, no discovery while a run is active).

Why, in numbers (2026-12-21): 499 of our harness scripts live in 72 folders of the git-ignored
`build_logs/`; a lane is started by one of six different entry points; the Vulkan `SILU_MUL` mismatch
(D169 section 17) was found through another fork's PR, not by our checks; the stock/undervolt state of
a run was written down by hand and the undervolt dropped silently several times.

## Stage 0. PowerShell 7

Windows PowerShell 5.1 is frozen and ships with Windows; PowerShell 7 (`pwsh.exe`) installs next to it.
The VS Code profile "PowerShell" in the user settings has `"source": "PowerShell"`, which picks the
newest PowerShell found, so the terminals switch to 7 once it is installed.

- [x] 0.1 Install: `winget install --id Microsoft.PowerShell --exact --source winget`. Done on 2026-12-21:
      7.7.1, installed as MSIX (since 7.7 there is no MSI; the PowerShell package is exempt from MSIX
      file/registry virtualization). It takes a **full** VS Code restart (File > Exit): a window reload
      keeps the terminal host process of the previous start and new terminals stay on 5.1. After the
      restart the chat terminals run 7.7.1. VS Code finds the MSIX through the `WindowsApps` alias (it
      handles the alias's EACCES with readlink), so the profile keeps `"source": "PowerShell"`.
- [x] 0.2 Parse the tracked `.ps1` (`build.ps1`, `serve.ps1`) under 7: no errors. `serve.ps1 q4 -DryRun` and
      `serve.ps1 qwen38 -DryRun` print the same plan, line for line, under 5.1 and 7; `Get-Help .\build.ps1`
      works. Found on the way: `serve.ps1` started from a plain shell finds `build-vulkan-gcc16` but its
      `llama-server --list-devices` cannot load without the MinGW runtime DLLs on PATH and reports "no
      discrete GPU found" (stage 1.2 fixes this). Probe: `build_logs/pwsh7/probe.ps1`.
- [x] 0.3 What changes for our scripts (measured with the probe):
      - native stderr: 5.1 sets `$?` to false when a native command writes stderr under `2>&1` even with
        exit code 0; 7 keeps `$?` true. stderr lines are still `ErrorRecord` objects in both, so keep
        `ForEach-Object { "$_" }` where text is matched;
      - file writes: 5.1 writes UTF-16 LE with BOM for `>`, `Out-File` and `Tee-Object`, ANSI for
        `Set-Content` (Cyrillic becomes `?`) and UTF-8 with BOM for `-Encoding utf8`; 7 writes UTF-8 without
        BOM everywhere. Our Python readers use `utf-8-sig` or detect the BOM
        (`scripts/research/rocm_graph_trace_summary.py`), so both work;
      - `$OutputEncoding` (text piped into a native command) is `us-ascii` in 5.1, `utf-8` in 7;
      - 7 adds `Join-String`, `??`, `&&`/`||`, `ForEach-Object -Parallel`.
      The 5.1 terminal quirks are gone in a 7 chat terminal: a command with Cyrillic text no longer hangs
      (in the command, in arguments of `rg`/`python`, in `Get-Content` of a UTF-8 file without BOM, which
      5.1 printed as mojibake), and the stray "c" before the first command does not appear.
      After the full restart the VS Code environment no longer had `cmake`/`ninja` on PATH (the old
      instance had been started from a shell that had them); on 2026-12-21 the user PATH got
      `..\toolchains\winlibs-ucrt\mingw64\bin` and the ROCm SDK `bin` at its front (before
      `PostgreSQL\18\bin`, which carries its own `libwinpthread-1.dll`/`zlib1.dll`); backup of the old
      value in `build_logs/env-path/`. `HIP_PATH`/`ROCM_PATH` stay per session (`scripts/lab/env.ps1`).
- [x] 0.4 Scripts started as `powershell -File` keep working on 5.1; new tooling (stage 1 on) targets 7 and
      says so with `#Requires -Version 7`. `build.ps1` and `serve.ps1` stay compatible with 5.1, since
      users run them from a stock Windows.

## Stage 1. Environment, build and checks in one command

Size: one or two sessions. Removes the manual PATH steps and the stale instructions agents trip on.

- [x] 1.1 Fix the stale agent instructions: [AGENTS.md](AGENTS.md) names `D:\GitHub\llama.cpp-with-GUI`
      as the root (the checkout is `C:\Users\ChirsWork\Documents\GitHub\llama.cpp-with-GUI`; better say
      "the folder that holds this file"); [.github/copilot-instructions.md](.github/copilot-instructions.md)
      still sends agents to the `D:\GitHub\llama.cpp-gui2` worktree on branch `gui-2.0`.
- [x] 1.2 `scripts/lab/env.ps1 -Profile cpu|vulkan|rocm` (dot-source; `-Print` only shows what it
      resolves): winlibs (cmake 4.4, Ninja, GCC) for every profile, the newest Vulkan SDK, or the ROCm
      10.2 SDK (`HIP_PATH`, `ROCM_PATH`, SDK `bin` first, rc.exe). Switching profiles in one shell removes
      the previous profile's folders. The venv `Scripts` folder stays off PATH: its `python.exe` would
      shadow the system Python.
- [x] 1.3 `scripts/lab/build.ps1 -Profile ... [-Targets a,b] [-Jobs n] [-Reconfigure] [-DryRun]`:
      configures only a folder without a cache (same flags as the existing caches), logs to
      `build_logs/build-<profile>.log`, prints errors, the built files and `rebuilt`/`up to date`, stages
      the three ROCm runtime DLLs, refuses to build while a GPU program runs. `scripts/lab/selftest.ps1`
      (41 checks, no build, no GPU). Replaces `build_logs/r172-rocm/build.ps1` and the hand-written PATH
      lines; the root [build.ps1](build.ps1) stays the simple one for users. Verified: the first run
      rebuilt all three profiles after the cleanup commit (ROCm 226 s), the next ones are no-ops.
- [x] 1.4 `.subharness/checks.json` (format: `{"checks":[{"name","command","timeoutMs"}]}`, at most 10,
      commands run through `cmd`): `python-compile`, `gui2-tests` (through `uv`), `diff-check`,
      `lab-selftest`, `build-cpu`, `build-vulkan`, `build-rocm`. All 7 pass through `run_checks`.
      AGENTS.md "Minimum validation", [docs/build.md](docs/build.md) and `.vscode/tasks.json` point to them.

Done when a new agent session builds all three profiles and runs the checks without any manual step.

## Stage 2. A versioned lab toolkit and one run history

Size: several sessions. The foundation for stage 3.

- [ ] 2.1 Inventory of the harnesses still in use, each marked keep / merge / drop. Known ones:
      `scripts/bench2.py`, `build_logs/d165-decode/readme_run.ps1`, `build_logs/r172-rocm/run1.ps1`,
      `build_logs/d171-quality/ppl.ps1` + `matrix.ps1`, `build_logs/d169-ngram/run.py` + `np2.py`,
      `build_logs/d147-iq4xs/answers_generic.py`, `build_logs/deferred-1220/lang_tok.py`,
      `build_logs/rdna-boosts-pr/zero_draft.py`, `build_logs/silu-mul-bitwise/umb.cpp`,
      `build_logs/r172-rocm/ub1_matrix.ps1`, `build_logs/d165-decode/m6_agree.py`.
- [ ] 2.2 `scripts/lab/` in git, built from the shared parts of those harnesses:
      - server start, readiness and graceful stop (from bench2), with a leftover-process check;
      - prompt sets as data files (`configs/lab/prompts/`), not code cut out of another script;
      - an A/B runner that interleaves the arms and keeps to two runs per configuration;
      - output comparison: text hash, logprob hash, first diverging token, max |dlogprob|;
      - the KLD wrapper of D171.
- [ ] 2.3 Lanes as config files (`configs/lab/lanes/`): model, backend, devices, split, ctx, batch/ubatch,
      KV type, speculative mode, extra env. One command runs a lane and gives speed, answers and hashes.
- [ ] 2.4 One run record (`build_logs/lab/runs.sqlite` or CSV) written by every run, bench2 included:
      time, commit + dirty flag + diff hash, binary hash, driver version, model file + size, lane, env,
      the GPU tuning state (stock or not), clocks and temperatures read before the start, and WHEA /
      Kernel-Power / BugCheck events since the previous run. Sensors are read only before a run, never
      during one.
- [ ] 2.5 Compare and report: the compare command refuses an A/B whose conditions differ; tables for the
      research notes are generated from the record, not copied by hand.
- [ ] 2.6 Robust long runs: a matrix resumes and skips finished cells; a preflight refuses to start with
      another `llama-server` / `llama-bench` alive, a busy port or low free RAM; a run stops at the first
      device-lost / HIP error line or a new WHEA event, and marks the cell as interrupted.

Done when the README L1/L3 lanes and the D171 quality matrix run from `scripts/lab/` with one command
each and match the old harnesses.

## Stage 3. A quality gate before every kernel commit

Size: two or three sessions. Target: 5-10 minutes.

- [ ] 3.1 Fused vs unfused, bitwise: generalize `umb.cpp` into a `test-backend-ops` mode or a test target
      that runs every fusion a backend has against the same ops unfused on the same device (Vulkan has
      `GGML_VK_FUSION_SKIP`; ROCm needs the same switch).
- [ ] 3.2 Server invariants. Bitwise: speculative decoding with zero drafts equals `--spec-type none`
      (`zero_draft.py`). Bounded by KLD, not bitwise: another ubatch size, one card vs two, Vulkan vs ROCm.
      Write down which invariant is which.
- [ ] 3.3 Golden greedy hashes in git (`configs/lab/golden/<model>_<backend>.json`); updated on purpose,
      with the note that explains the change.
- [ ] 3.4 Cached KLD bases: upstream writes the base once per model at a recorded upstream commit
      (D171 used `59b716523`), kept in `build_logs/kld-base/` with the model hash; a one-chunk short
      check for the gate, the three-chunk D171 run for final numbers.
- [ ] 3.5 `lab gate`: narrow `test-backend-ops` on the touched ops, 3.1, 3.2 bitwise part, 3.3, short KLD.

Done when the gate catches the bugs we already fixed, each brought back on purpose:
the `SILU_MUL` shader before `c851dd694`, the MMQ partial sums (`GGML_CUDA_MMQ_SUM_UNQUANTIZED=1`),
the D149 mask NaN at `-ub 1..4`, ngram-v2 at `-ub 32` before the replay-depth clamp.

## Stage 4. Notes and outside changes

- [ ] 4.1 A research note template (`docs/research/TEMPLATE.md`): a Status block at the top (state,
      best result, open question, next step), then hypothesis, conditions, baseline, results (generated
      tables), decision, next. New notes use it; the long ones (R172 131 KB, R173 103 KB) get only the
      Status block.
- [ ] 4.2 `scripts/lab/upstream_watch.py`: upstream commits since the last reviewed SHA (kept in
      `docs/local/UPSTREAM_WATCH.md`) that touch `ggml/src/ggml-vulkan`, `ggml/src/ggml-cuda`, the Qwen
      models, speculative decoding and the server; plus forks and PRs that carry our code (the GitHub REST
      API, no token needed). Output: a short list to review, nothing imported automatically.

## Not tooling

The second machine (R1, R2, the 32 GB plan) and a Linux box for ROCm and `serve.sh` are hardware;
they stay in [DEFERRED.md](DEFERRED.md) sections 1, 2 and 5.
