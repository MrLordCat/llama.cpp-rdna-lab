# Tooling plan

Agreed with the user on 2026-12-21, after the D169 section 17 fix and the repository cleanup. The aim is
to make research, testing and benchmarking cheaper: fewer one-off scripts, one way to build and run,
quality checks that catch a bug before a commit instead of weeks later.

**Status (2026-12-22):** all stages done.

- Stages 0-2: PowerShell 7.7.1 in the chat terminals, toolchains on the user PATH, `scripts/lab/env.ps1` +
  `build.ps1`, `run_checks` with 8 checks. `scripts/lab/lab.py` runs the README lanes, A/B pairs and the
  D171 KLD matrix, and every run lands in `build_logs/lab/runs.sqlite`.
- Stage 3: `lab gate vulkan|rocm` (8 min per backend) catches the four fixed bugs brought back, and its first
  run found V175.
- Stage 4: the note template with a Status block, and `lab upstream` for upstream and outside changes.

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

- [x] 2.1 Inventory of the harnesses still in use, each marked keep / merge / drop. Known ones:
      `scripts/bench2.py`, `build_logs/d165-decode/readme_run.ps1`, `build_logs/r172-rocm/run1.ps1`,
      `build_logs/d171-quality/ppl.ps1` + `matrix.ps1`, `build_logs/d169-ngram/run.py` + `np2.py`,
      `build_logs/d147-iq4xs/answers_generic.py`, `build_logs/deferred-1220/lang_tok.py`,
      `build_logs/rdna-boosts-pr/zero_draft.py`, `build_logs/silu-mul-bitwise/umb.cpp`,
      `build_logs/r172-rocm/ub1_matrix.ps1`, `build_logs/d165-decode/m6_agree.py`.
      Done: [docs/local/HARNESS_INVENTORY.md](docs/local/HARNESS_INVENTORY.md), 35 files with their
      fate, the shared blocks and the best existing code for each, the prompt sets, 25 traps to keep.
      bench2 against today's toolchains: for a ROCm build it puts the compiler's `lib/llvm/bin` on PATH,
      not the SDK `bin` (it works only because `build.ps1` stages the three runtime DLLs next to the
      binary); its fallbacks `ROCm\7.1\bin` and `C:\Strawberry\c\bin` do not exist; `resolve_server_bin`
      does not know `build-rocm102`; the default model `Qwen3.8-27B-Q4_K_M.gguf` is gone (the first sorted
      `models/*.gguf` is then `mmproj-F16.gguf`); its 15 s stop grace ends in a kill. The S1 tasks reach
      three harnesses through an `exec` of a text slice of `s1_ngram.py`; four scripts parse the text
      output of `serve.ps1 -DryRun` with their own regexes.
- [x] 2.2 `scripts/lab/` in git, built from the shared parts of those harnesses:
      - server start, readiness and graceful stop (from bench2), with a leftover-process check;
      - prompt sets as data files (`configs/lab/prompts/`), not code cut out of another script;
      - an A/B runner that interleaves the arms and keeps to two runs per configuration;
      - output comparison: text hash, logprob hash, first diverging token, max |dlogprob|;
      - the KLD wrapper of D171.
      Done: `scripts/lab/lab.py` + package `labkit` (stdlib only), commands in
      [scripts/lab/README.md](scripts/lab/README.md); `lab ab <lane> --arm a:bin=X --arm b:bin=Y --r2`
      runs A B B A on one plan; `lab kld` / `lab matrix` replace `ppl.ps1` / `matrix.ps1`. Unit tests
      (158, no GPU, ~30 s) are the `lab-unit` check. Found on the way: `ppl.ps1 -Bin` never worked
      (PowerShell names are case-insensitive, the `switch` sets `$bin` and overwrites `-Bin`).
- [x] 2.3 Lanes as config files (`configs/lab/lanes/`): model, backend, devices, split, ctx, batch/ubatch,
      KV type, speculative mode, extra env. One command runs a lane and gives speed, answers and hashes.
      Done: 12 lanes (the README tables; one-card lanes require `--devices`), `lab lane <id>`. The plan
      comes from `serve.ps1 -Json` (new: the plan as one JSON object) instead of regexes over `-DryRun`
      text; the server argv has no duplicate flag (`labkit/argv.py`). Against the old commands: the same
      effective arguments, except that the MTP lanes no longer pass `draft-mtp` twice in `--spec-type`.
      bench2: `--save-exchanges`, `--attach` with `--backend` from the binary, its PATH from
      `labkit.runenv` (the ROCm SDK `bin`, no ROCm 7.1 / Strawberry), `build-rocm102`, the current
      default model without `mmproj`, a 120 s graceful stop.
- [x] 2.4 One run record (`build_logs/lab/runs.sqlite` or CSV) written by every run, bench2 included:
      time, commit + dirty flag + diff hash, binary hash, driver version, model file + size, lane, env,
      the GPU tuning state (stock or not), clocks and temperatures read before the start, and WHEA /
      Kernel-Power / BugCheck events since the previous run. Sensors are read only before a run, never
      during one.
      Done: `labkit/record.py` + `sysinfo.py` (sqlite; binary hash = exe + DLLs, cached; driver from the
      registry; events through `wevtutil`; only GGML/LLAMA/HIP/ROCm/HSA/AMD/VK variables are stored).
      The tuning state is `build_logs/lab/tuning.json` (`lab tuning set stock`; set to stock since
      2026-12-20). Clocks and temperatures: no reader without GPU access yet, so `LAB_SENSOR_CMD` names an
      external one (read once before the run); until then the record says "not available".
- [x] 2.5 Compare and report: the compare command refuses an A/B whose conditions differ; tables for the
      research notes are generated from the record, not copied by hand.
      Done: `lab ab` refuses a delta when anything but the arm differs (argv, env, model, binary, driver,
      tuning, commit); `lab runs`, `lab report --lane L` write the tables.
- [x] 2.6 Robust long runs: a matrix resumes and skips finished cells; a preflight refuses to start with
      another `llama-server` / `llama-bench` alive, a busy port or low free RAM; a run stops at the first
      device-lost / HIP error line or a new WHEA event, and marks the cell as interrupted.
      Done: a new WHEA / Kernel-Power 41 / BugCheck / Display 4101 / amdkmdag event stops a lane after the
      current request (graceful stop) and a matrix before the next cell; `--ignore-events` turns it off.
      Found in the GPU check: a console that cannot print `Δ` (Windows code page in a pipe) stopped
      `lab matrix` and left `llama-perplexity` running without its parent; now `lab.py` prints UTF-8 and
      the KLD runner keeps reading the child's output and waits for it whatever fails.

Done when the README L1/L3 lanes and the D171 quality matrix run from `scripts/lab/` with one command
each and match the old harnesses.

Checked on 2026-12-21 (stock, two cards, Vulkan, Qwen4 Q4, the `readme-q4` lane, L1 + L3 with answers),
old chain (`readme_run.ps1` -> `answers_generic.py` -> bench2) against `lab lane readme-q4`, A B B A:

| Run | L1 pp / tg | L3 pp / tg | answers | bench text vs A1 |
| --- | --- | --- | --- | --- |
| A1 old | 4869 / 98.7 | 5079 / 100.1 | 4/4 | - |
| B1 new | 4830 / 99.0 | 5014 / 100.2 | 4/4 | equal (L1, L3) |
| B2 new | 4803 / 98.8 | 5000 / 100.2 | 4/4 | equal (L1, L3) |
| A2 old | 4822 / 104.8 | 5005 / 100.1 | 4/4 | differs (L1, L3) |

The means differ by 0.6% (L1) and 0.7% (L3) prompt speed, less than the spread inside the old arm (1.0%
and 1.5%); decode is the same. The A2 texts differ from the second token on (sampling at temperature
0.2, seed 42): the old harness itself, not the new one, so a rare near-tie of the sampler, not a
harness difference; the four answer texts are equal in all four runs. KLD: `lab matrix d171-quality
--only q4` gives the upstream base PPL 5.8425 and ub512 KLD 0.015889 exactly as D171 did, and the old
`ppl.ps1` on the same base reproduces `lab`'s fork f16 cell to the last digit (mean KLD 0.018053,
99.9% 0.656800, same top p 94.649%). The fork cells are a little lower than D171's (f16 0.018286 ->
0.018053, f8 0.018835 -> 0.018530); the README rounds both to 0.018 / 0.019. The replaced scripts were
deleted on the user's word (list in [HARNESS_INVENTORY.md](docs/local/HARNESS_INVENTORY.md)); the ROCm
quality matrix of R173 is now `configs/lab/matrices/r173-rocm-quality.json`.

## Stage 3. A quality gate before every kernel commit

Size: two or three sessions. Target: 5-10 minutes.

- [x] 3.1 Fused vs unfused, bitwise: generalize `umb.cpp` into a `test-backend-ops` mode or a test target
      that runs every fusion a backend has against the same ops unfused on the same device (Vulkan has
      `GGML_VK_FUSION_SKIP`; ROCm needs the same switch).
      Done differently: the gate runs the real model graph twice on the server, fused with the model's
      `fusion_not_bitwise` list skipped against fusion off, so every fusion the model applies is checked
      on its real shapes. ROCm got `GGML_CUDA_FUSION_SKIP=NAME,...` and `GGML_CUDA_FUSION_TRACE=1`
      (`runtime_graph.inc`, every fusion site named; output bitwise unchanged). Lists, each confirmed
      by "skip the list == fusion off": Vulkan q38 `ADD_RMS`, q4 `TOPK_MOE`; ROCm q38 `SILU_MUL`,
      `MMVQ_GLU`, q4 `MMVQ_GLU`, `TOPK_MOE`. They round differently, they do not lose quality (ROCm q38
      prompt KLD 0.000470 fused, 0.000544 unfused). Narrow ops still run through the `tbo` check.
- [x] 3.2 Server invariants. Bitwise: speculative decoding with zero drafts equals `--spec-type none`
      (`zero_draft.py`). Bounded by KLD, not bitwise: another ubatch size, one card vs two, Vulkan vs ROCm.
      Write down which invariant is which.
      Done: the table "Invariants" in [configs/lab/gate/README.md](configs/lab/gate/README.md); the gate
      checks zero-draft, fusion and golden bitwise, ubatch and backend by KLD, and ngram-v2 at `-ub 32`
      for errors. One card vs two stays outside the gate.
- [x] 3.3 Golden greedy hashes in git (`configs/lab/golden/<model>_<backend>.json`); updated on purpose,
      with the note that explains the change.
      Done: four files (q38/q4 x vulkan/rocm), written by `--update-golden --note` after V175; an update
      refuses unless the other checks pass and keeps the previous date/commit/note in `history`.
- [x] 3.4 Cached KLD bases: upstream writes the base once per model at a recorded upstream commit
      (D171 used `59b716523`), kept in `build_logs/kld-base/` with the model hash; a one-chunk short
      check for the gate, the three-chunk D171 run for final numbers.
      Done: `build_logs/kld-base/gate/<model>-c<ctx>-n<chunks>-u<ub>.kld` with a sidecar (model sha256,
      shard sizes, data sha256, upstream HEAD); prompt c1024 x 4 chunks at ub64, decode c512 x 2 at ub1.
      The base runs at the check's own ubatch: upstream moves ~0.02 on Qwen4 between ub1 and ub64.
      `lab kld-bases` lists and deletes them.
- [x] 3.5 `lab gate`: narrow `test-backend-ops` on the touched ops, 3.1, 3.2 bitwise part, 3.3, short KLD.
      Done: `lab gate vulkan|rocm` in 467 s / 502 s for both models. Thresholds: q38 KLD <= 0.001, q4 <= 0.025.
      A NaN logprob fails the bitwise, golden and no_error checks; the gate refuses a KLD check when the
      fork `llama-perplexity` is older than `llama-server` (the Vulkan build links llama statically, and
      the vulkan/rocm build profiles now build `llama-perplexity` too).

Done when the gate catches the bugs we already fixed, each brought back on purpose:
the `SILU_MUL` shader before `c851dd694`, the MMQ partial sums (`GGML_CUDA_MMQ_SUM_UNQUANTIZED=1`),
the D149 mask NaN at `-ub 1..4`, ngram-v2 at `-ub 32` before the replay-depth clamp.

Checked on 2026-12-21, each bug brought back, the gate run, the fix restored:

| Bug | Caught by |
| --- | --- |
| Vulkan `SILU_MUL` shader | Vulkan q38 `fusion`: 0/4 prompts equal |
| MMQ partial sums | ROCm q38 `prompt KLD`: 0.001806 > 0.001 (0.000470 without) |
| D149 mask NaN | ROCm q38 `zero-draft`: NaN logprobs in 71/128 tokens of one prompt |
| ngram-v2 `-ub 32` | `ngram-v2 ub32` on both models: HTTP 500 "Invalid input batch" |

The first calibration run found a live bug as well:
[V175](docs/research/experiments/V175_qwen4_ple_multi_sequence.md), the Qwen4 PLE n-gram hash read
the wrong history for every sequence but the first of a ubatch (a server with `-np > 1`; perplexity
with two chunks per batch). Fixed: decode KLD 0.394 -> 0.019 (Vulkan), 0.395 -> 0.014 (ROCm).

## Stage 4. Notes and outside changes

- [x] 4.1 A research note template (`docs/research/TEMPLATE.md`): a Status block at the top (state,
      best result, open question, next step), then hypothesis, conditions, baseline, results (generated
      tables), decision, next. New notes use it; the long ones (R172 131 KB, R173 103 KB) get only the
      Status block.
      Done:
      - `docs/research/TEMPLATE.md` replaces `EXPERIMENT_TEMPLATE.md`; AGENTS.md, the research README and
        PERF_WORKSPACE point to it.
      - R172, R173 and V175 got a Status block. R176 (opened the same day) uses the template's block.
- [ ] 4.2 `scripts/lab/upstream_watch.py`: upstream commits since the last reviewed SHA (kept in
      `docs/local/UPSTREAM_WATCH.md`) that touch `ggml/src/ggml-vulkan`, `ggml/src/ggml-cuda`, the Qwen
      models, speculative decoding and the server; plus forks and PRs that carry our code (the GitHub REST
      API, no token needed). Output: a short list to review, nothing imported automatically.
      Done as `lab upstream` (`labkit/upstream.py`, `cli_upstream.py`, the entry point
      `scripts/lab/upstream_watch.py`, 11 tests with no network and no git):
      - Upstream: `git fetch --no-tags upstream master`, then the commits since the reviewed SHA, sorted into
        the areas of `configs/lab/upstream/watch.json` (paths and title words).
      - Outside: the watched rdna-boosts PRs 576/589, new forks, issues and PRs elsewhere that mention the
        repository, and our own issues and PRs.
      - `--mark-reviewed` records the head that was read. Discussions need GraphQL and a token, so they are
        checked by hand.
      - First run 2026-12-22: 625 upstream commits since `59b716523`, 252 in the areas (Vulkan 63, CUDA/HIP 86,
        Qwen 26, speculative 8, server 60, ggml core 9). PR 576 was revised that day.

## Not tooling

The second machine (R1, R2, the 32 GB plan) and a Linux box for ROCm and `serve.sh` are hardware;
they stay in [DEFERRED.md](DEFERRED.md) sections 1, 2 and 5.
