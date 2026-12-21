# Harness inventory (TOOLING_PLAN stage 2.1)

Date: 2026-12-21. Read-only survey for [TOOLING_PLAN.md](../../TOOLING_PLAN.md) stage 2.1: which benchmark and
quality harness scripts are still in use, what they share, and what a versioned `scripts/lab/` (stage 2.2) should
take from each.

Nothing in this survey was executed: no harness, server, benchmark, build or GPU program was started. All facts
come from reading the source and checking filesystem state with read-only commands (`git status` clean, `master`
ahead of `origin/master` by one commit, `9d5c5e249`). Line counts are physical lines (`ReadAllLines`); modified
dates are file `LastWriteTime`; line references are to the files as of this date.

35 files were analysed: the 16 named in the plan, 11 scripts they call/import/exec, and 8 further harnesses
referenced by the `R17*`, `V17*` and `D160`-`D171` research notes. Of the 35, five are small support helpers
(`gtl.py`, `vtl.py`, `timeline.py`, `memwatch.ps1`, `memwatch_epoch.ps1`); the other 30 are runners, launchers
or gates. Other scripts found in the notes and folders are listed by path only in "Not analysed" at the end.

**Superseded (end of stage 2, 2026-12-21):** the README lane chain (`readme_run.ps1` -> `d162-easy/run.ps1` ->
`answers_generic.py`) is replaced by `lab lane <id>`, and `d171-quality/ppl.ps1` + `matrix.ps1` by `lab kld` /
`lab matrix d171-quality`; both reproduced the old numbers on adjacent runs (TOOLING_PLAN stage 2, the check at
its end). Deleted on 2026-12-21 at the user's word: `readme_run.ps1`, `d162-easy/run.ps1`,
`answers_generic.py`, `d171-quality/ppl.ps1`, `matrix.ps1`, `rocm_matrix.ps1` (now
`configs/lab/matrices/r173-rocm-quality.json`), `r172-rocm/run1.ps1`, `d164-fp8/ab.ps1`, `d160-single-gpu/run.ps1`.
About 60 one-off scripts in `build_logs/` still call them; they are historical and no longer run. The
remaining "merge" rows below are still open
and move into `scripts/lab/` when a task needs them (stage 3 takes `zero_draft.py` and `umb.cpp`).

## Index

| File | Lang | Lines | Modified | Role | Proposed fate |
| --- | --- | ---: | --- | --- | --- |
| `scripts/bench2.py` | Python | 1439 | 2026-12-20 | benchmark runner: levels, sessions, server lifecycle, metrics/index | keep; base of `scripts/lab` |
| `serve.ps1` | PowerShell | 452 | 2026-12-20 | memory planner, prints env + llama-server command | keep (user-facing); add machine-readable plan |
| `build_logs/d165-decode/readme_run.ps1` | PowerShell | 55 | 2026-12-20 | serve plan -> D162 answers harness lane | merge: lane from plan |
| `build_logs/d165-decode/m6_agree.py` | Python | 212 | 2026-12-13 | MTP/spec text agreement vs plain, 12/52 prompts, 27 variants | merge: text compare; variants -> lanes |
| `build_logs/r172-rocm/run1.ps1` | PowerShell | 30 | 2026-12-18 | one lane run with env extra + summary + timeline | merge: run lane + report |
| `build_logs/r172-rocm/ub1_matrix.ps1` | PowerShell | 17 | 2026-12-18 | `-ub 1` PPL matrix over backends/KV | merge: KLD matrix cells |
| `build_logs/d171-quality/ppl.ps1` | PowerShell | 63 | 2026-12-20 | one wikitext-2 PPL/KLD run (fork/upstream/rocm) | merge: KLD block |
| `build_logs/d171-quality/matrix.ps1` | PowerShell | 22 | 2026-12-15 | README quality matrix (upstream base, fork f16/f8) | merge: KLD matrix config |
| `build_logs/d169-ngram/run.py` | Python | 124 | 2026-12-20 | S1 tasks x drafter variants, step log, token IDs | merge: chat-batch runner |
| `build_logs/d169-ngram/np2.py` | Python | 151 | 2026-12-20 | S1 edit tasks with `-np 2`, concurrent vs sequential | merge: concurrency mode |
| `build_logs/d147-iq4xs/answers_generic.py` | Python | 104 | 2026-12-14 | bench2 L1-L3 + record checks + hashes, any binary | merge: answers block |
| `build_logs/deferred-1220/lang_tok.py` | Python | 596 | 2026-12-20 | CJK/Latin logprob mass in Russian answers, bootstrap | merge: language/analysis block |
| `build_logs/deferred-1220/onecard_s1.ps1` | PowerShell | 31 | 2026-12-20 | one-card serve plan -> S1 tasks via `run.py` | merge: lane from plan (then drop) |
| `build_logs/deferred-1220/queue_q38.ps1` | PowerShell | 26 | 2026-12-20 | Qwen3.8 KV KLD rows + `np2` rows | drop after lanes exist |
| `build_logs/rdna-boosts-pr/zero_draft.py` | Python | 114 | 2026-12-21 | zero-draft replay invariant: text/logprob hashes | merge: compare/gate block |
| `build_logs/silu-mul-bitwise/umb.cpp` | C++ | 124 | 2026-12-21 | standalone Vulkan UNARY+MUL fused vs unfused bitwise | merge: general test (stage 3.1); drop file |
| `build_logs/d162-easy/run.ps1` | PowerShell | 51 | 2026-12-14 | answers harness + memwatch, plain defaults | merge: answers lane runner |
| `build_logs/d144-answer-check/check.py` | Python | 249 | 2026-12-12 | answer checks, hashes, long-context Atlas records, control build | split: answers -> lab; `build_control` drop |
| `build_logs/d144-answer-check/close_split_k.py` | Python | 191 | 2026-11-29 | ABBA benches + record questions + summary/verify | merge: A/B runner; arms drop |
| `build_logs/d160-single-gpu/memwatch.ps1` | PowerShell | 24 | 2026-12-10 | GPU/RAM counter CSV sampler (relative time) | merge: sampler (replaced by epoch form) |
| `build_logs/d165-decode/s1_ngram.py` | Python | 122 | 2026-12-16 | S1 tasks (8 edit + 6 plain) x variants; prompt source | prompts -> data; drop script |
| `build_logs/d165-decode/m3_lang.py` | Python | 88 | 2026-12-12 | 4 language prompts x draft vocab K | prompts -> data; drop |
| `build_logs/d166-quality/texts.py` | Python | 175 | 2026-12-14 | 36 text runs (plans C/D), resume, stop file | merge: chat-batch runner |
| `build_logs/d166-quality/prompts.py` | Python | 128 | 2026-12-14 | P52/E8/L2 prompt sets frozen in `prompts.json` | merge: prompt data files |
| `build_logs/r172-rocm/gtl.py` | Python | 90 | 2026-12-17 | ROCm graph timeline summary | merge: report helper |
| `build_logs/r172-rocm/vtl.py` | Python | 62 | 2026-12-17 | Vulkan graph timeline summary | merge: report helper |
| `build_logs/r172-rocm/timeline.py` | Python | 37 | 2026-12-17 | decode timeline summary | merge: report helper |
| `build_logs/d166-quality/matrix.ps1` | PowerShell | 174 | 2026-12-14 | D166 PPL/KLD matrix (99 rows), resumable | merge: KLD matrix config |
| `build_logs/d166-quality/run_ppl.ps1` | PowerShell | 79 | 2026-12-14 | one PPL/KLD run with plan JSON, skip done | merge: KLD block |
| `build_logs/d166-quality/run_cd.ps1` | PowerShell | 26 | 2026-12-14 | loop over text runs | drop after lanes |
| `build_logs/d164-fp8/ab.ps1` | PowerShell | 27 | 2026-12-11 | alternating binaries on answers harness | drop (stale paths); keep ABBA pattern |
| `build_logs/d160-single-gpu/run.ps1` | PowerShell | 53 | 2026-12-10 | D160 one-GPU answers + memwatch | drop (superseded, stale paths) |
| `build_logs/nail-report/repro.ps1` | PowerShell | 66 | 2026-12-20 | V174 repro: serve plan + memory sampler + `repro.py` | merge: lane from plan |
| `build_logs/nail-report/repro.py` | Python | 172 | 2026-12-20 | request sequence (agent turns, failure injection, health) | merge: server runner mode |
| `build_logs/nail-report/memwatch_epoch.ps1` | PowerShell | 24 | 2026-12-20 | GPU/RAM sampler with Unix-epoch time | merge: sampler (preferred) |

## Per-harness records

### `scripts/bench2.py`

Python 3; 1439 lines; modified 2026-12-20.

- **Purpose**: universal llama-server benchmark (single levels L0-L6 and agent sessions SL1-SL3), starting a server
  or attaching to one, writing a run record plus global index. Every Python harness that imports `bench2` uses its
  server lifecycle; the README lanes reach it through `readme_run.ps1` -> `d162-easy/run.ps1` ->
  `answers_generic.py`. The notes mention bench2 in prose (for example D165 `diag.ps1` "runs bench2 directly")
  and through the wrappers; the path `scripts/bench2.py` itself is not cited there.
- **Interface**: `run | find | list`. `run` flags: `--run-name`, `--series-id`, `--level` (default empty -> 1),
  `--session-level`, `--runs` (1), `--server-bin`, `--attach`, `--model`, `--host 127.0.0.1`, `--port 0` (auto free
  port), `--backend auto|rocm|vk|cpu`, `--profile`, `--context-source synthetic|repo-snapshot|file`,
  `--context-file`, `--batch-size`, `--ubatch-size`, `--kv-k`, `--kv-v`,
  `--spec none|mtp|ngram-v2|ngram-v2-mtp`, `--spec-n`, `--flash-attn/--no-flash-attn`, `--gpu-layers`, `--parallel`,
  `--dev`, `--rpc`, `--sm`, `--ts`, `--fit`, `--seed`, `--temperature`, `--top-p`, `--no-warmup`,
  `--warmup-shot/--no-warmup-shot`, `--warmup-tokens`, `--warmup-decode`, `--server-extra`, `--results-dir`,
  `--health-timeout 300`, `--fail-fast`. Environment read: `BENCH2_CONFIG_DIR` (default `configs/bench`),
  `BENCH2_RESULTS_DIR` (default `build_logs/bench`). Config files: `configs/bench/hardware.profiles.json`,
  `levels.json`, `sessions.json`, `server.defaults.json`. Defaults: profile `rdna-lab`, batch 8192 / ubatch 1024,
  KV `q8_0`, flash-attn on, `-fit off`, `--cache-ram 0`, `--ctx-checkpoints 0`, seed 42, temperature 0.2, top-p 0.9,
  spec none, server `--no-warmup`, bench2 warmup shot 512/16.
- **Server lifecycle**:
  - `preflight()` (line 811): rejects a live `llama-server` (`tasklist` substring on Windows, `pgrep -x` else) and
    an unresolved binary; `--attach` returns before both checks. `resolve_server_bin()` (791) searches
    `build-rocm`, `build-rocm72`, `build-rocm-linux`, `build-vulkan`, `build-vulkan-gcc16`, `build-cpu` under
    `_build_roots()` (51); the "sibling" root is dead code (`ROOT.parent / "llama.cpp-with-GUI"` equals `ROOT`, so
    it is skipped), so on this checkout only `ROOT` is searched. `build-rocm102` is not in the list.
  - Port: `find_free_port()` (1301) binds port 0 unless `--port`/`--attach` is given.
  - `build_server_cmd()` (323): `-m --host --port --flash-attn on|off -np -c -b -ub --cache-type-k --cache-type-v
    -ngl --seed`, optional `--no-warmup`, `--spec-type ... --spec-draft-n-max`, `--rpc` before `-dev` (comment
    at 360-362: `-dev` validates names while parsing), `-dev`, `-sm`, `-ts`, `-fit`, `--cache-ram`,
    `--ctx-checkpoints`, then raw `--server-extra`. `--cache-ram` and `--ctx-checkpoints` are emitted whenever
    non-None, with the comment "zero is a real setting (prompt cache off); a falsy check would drop it"
    (372-376).
  - `start_server()` (408): opens the log file UTF-8/replace, copies `os.environ`, prepends
    `runtime_path_prepend(cmd[0])` dirs to the child `PATH` (deduplicated), `CREATE_NEW_PROCESS_GROUP` on Windows,
    stdout+stderr to the log, and puts the child in a Job Object with kill-on-close
    (`_windows_job_kill_on_close()`, 501) so a dead bench does not leave the server holding the cards.
  - `wait_health()` (434): polls `GET /health` every 1 s, returns early when `proc.poll()` is not None; timeout
    180 s by default, 300 s from `--health-timeout`; on failure `cmd_run` reads the log tail, writes an event and
    stops the server with exit 3.
  - Warmup: `run_warmup()` (932) sends a ~512-token prompt / 16 decode tokens via chat completions, timeout 600 s,
    recorded as an event (not a metric). `watch_progress()` (875) tails `server.log` for
    `prompt processing progress` lines in a background thread.
  - Request timeouts: single levels 3600 s if ctx >= 98304 else 900 s (`run_single_level`, 974); sessions 1800 s
    if ctx >= 98304 else 600 s (`run_session`, 1045).
  - `stop_server()` (452): sends `CTRL_BREAK_EVENT` (or terminate), waits 15 s, then `proc.kill()`, waits 10 s,
    then `taskkill /F /T /PID` as a last resort; ignores Ctrl+C during the wait. It is force-kill by contract
    (docstring mentions RPC teardown hangs); `lang_tok.py` deliberately wraps it with a non-forcing wait first.
  - No `GGML_*`/`LLAMA_*` env is set by bench2 itself; callers set e.g. `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`
    in their own `os.environ` before calling.
- **Prompts and checks**: `build_prompt_text()` (288) wraps the context in `## TASK ... ## CONTEXT ... ## RESPONSE`;
  sources: `syn_token_estimate()` (221, deterministic `random.Random(20260828)`, `chars_per_token` 3.9),
  `repo_snapshot_context()` (248, repository text files, capped around 53K tokens),
  `--context-source file` (any file). Sessions use `session_turn_text()` (311, per-turn deterministic text,
  growing prompt, `cache_prompt=True`). Requests go to `/v1/chat/completions` (`post_completion()`, 572) with a
  fixed system message, `temperature`, `top_p`, `seed`, `cache_prompt` (False for single levels, True for session
  turns), `ignore_eos` (True for single levels, False for sessions). bench2 checks no answers.
- **Outputs and metrics**: `build_logs/bench/<run_name>--<run_id>/` with `run.json`, `<run_id>.jsonl`,
  `metrics.csv`, `summary.md`, `server.log`, and `session_turns.csv` for sessions; `RunWriter` (696),
  `reserve_run_dir()` (681) creates a unique dir; `update_index()` (741) maintains `index.csv` + `index.md`.
  Columns (`METRICS_COLUMNS`): `run_name, run_id, series_id, type, level, run_idx, timestamp, backend, profile,
  model, commit, devices, tensor_split, ctx, prompt_tokens, decoded_tokens, prefill_tps, decode_tps, ttft_ms,
  total_ms, aggregate_tps, mtp_draft_n, mtp_accepted, eff_decode_tps, session_turns, decode_slope, status, path`.
  `extract_timings()` (609) computes prefill from **new** tokens (`(prompt_n - cache_n) / prompt_ms`), decode from
  `predicted_n / predicted_ms`, aggregate from `predicted_n / total_ms`, ttft = prompt_ms; `mtp_accepted` is
  `draft_n_accepted/draft_n` from response timings. `run.json` records backend, profile, model, short git commit
  (`git rev-parse --short HEAD`), server options, warmup, levels, results dir and `bench2_version` "0.1.0": it has
  **no** dirty flag, diff hash, binary hash, driver version, env dump or tuning state.
- **Run comparison**: none inside bench2 (one run per invocation); `find`/`list` only query the index. A/B and
  text comparison are done by wrappers/other scripts.
- **Hidden couplings and traps**: fixed `configs/bench/` layout and JSON keys; `resolve_model()` (845) falls back
  to `models/Qwen3.8-27B-Q4_K_M.gguf` (which does **not** exist on this machine; current file is
  `models/Qwen3.8-27B-UD-Q4_K_M.gguf`), then to the first sorted `models/*.gguf` (currently `mmproj-F16.gguf`);
  `hardware.profiles.json` still names the profile "ROCm 7.1"; `runtime_path_prepend()` (381) adds
  `C:\Strawberry\c\bin` for Vulkan on Windows and `C:\Program Files\AMD\ROCm\7.1\bin` as ROCm fallback, neither
  path exists here (see "bench2 environment" below). The `run.json` metadata is assigned after warmup, so an
  early health-timeout return writes `server.log` but no `run.json`/`metrics.csv`.
- **Fate**: **keep, and use as the base of `scripts/lab`** (server lifecycle, timings, metrics, run writer);
  fix/remove the stale path/default logic and move `configs/bench/` under `configs/lab/`.

### `serve.ps1`

PowerShell (compatible with 5.1 and 7); 452 lines; modified 2026-12-20.

- **Purpose**: memory planner and launcher for the three model presets; reads GPUs/RAM, picks the tier (full,
  KV in RAM, experts in RAM/disk, for two cards or one) and MTP/ngram settings, prints the `$env:` lines and the
  `llama-server` command line; with `-DryRun` only prints. Used by users and parsed by
  `readme_run.ps1`, `onecard_s1.ps1`, `nail-report/repro.ps1`, and `plan.ps1` (D166); referenced in D162, D164,
  D165, D166, D168, D169, R172, R173, V174.
- **Interface**: `-Model q6|q4|qwen38` (positional, default `q6`), `-Ctx 0` (defaults 98304 two cards / 49152
  single for Qwen4; 98304/49152 for Qwen3.8), `-Mtp`, `-NoNgram`, `-Devices` (default two cards with most room),
  `-Bin ''` (default: `build-vulkan/bin/llama-server.exe`, `build/bin/...`, else first `build*/bin/llama-server.exe`
  with Vulkan builds first), `-ModelPath ''`, `-Listen 127.0.0.1`, `-Port 8080`, `-Threads 0` (all logical cores
  via CIM), `-DryRun`, `-Extra`. Hard-coded presets `$presets` (lines 45-58) carry model paths, layer/weight sizes,
  overhead constants, cache sizes and HF download hints. Sets `GGML_VK_FREE_OS=1` only around its second
  `--list-devices` probe (97-98) and always starts the plan env with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (154).
  Other plan env keys: `LLAMA_VK_KV_HOST_LAYERS`, `LLAMA_VK_KV_HOST_DIRECT=1`, optionally
  `LLAMA_VK_KV_HOST_POSITION=first`, `LLAMA_VK_EXPERTS_HOST`, `LLAMA_VK_EXPERTS_DISK`, `GGML_VK_EXPERT_CACHE_SLOTS`
  (64, or 60 on ROCm one card), `LLAMA_TG_DROP_PP_SCHED=0` (Vulkan one card), `LLAMA_PLE_STREAM=1` when experts
  are host/disk. Server args (lines 392-414): `-m -c -fa on -ctk -ctv -ngl 999 -dev ... -sm layer -ts ... -b -ub
  -t -np 1 -fit off --jinja --host --port`, plus `--cache-ram 2048` for host/disk experts, `--spec-type`
  (`ngram-v2`, `draft-mtp`, or `ngram-v2,draft-mtp` when MTP) and `--spec-draft-n-max` (2 MoE, 3 dense; with
  experts in RAM also `--spec-ngram-v2-n-max`), then `-Extra`.
- **Server lifecycle**: aborts if `Get-Process llama-server` exists (line 77); invokes `$Bin --list-devices`
  twice (`Read-Devices`, 80-93) to get device names/total/free, using `2>&1 | ForEach-Object { "$_" }` with
  `$ErrorActionPreference` temporarily `Continue` because a ROCm build writes discovery to stderr (comment at
  82-83, R172 2026-12-16); filters iGPUs; corrects ROCm WDDM budget with the `GGML_VK_FREE_OS=1` listing; computes
  limits (`total - 350` when no other process, else `free - 150 - others/4`, minus 120 for ROCm, last card
  `min(limit, free + 60)`). On non-DryRun it sets the plan env vars in the current PowerShell session and runs
  `& $Bin @args_` in the foreground; there is no readiness poll, timeout or stop handling (Ctrl+C stops the
  server; the server itself handles it).
- **Prompts and answers**: none (launcher).
- **Outputs**: stdout report: `model :`, `GPU   :`, `split :`, `RAM   :`, `plan  :`, `note  :` lines, then
  `$env:NAME = 'value'` lines and `& 'bin' arg ...` (lines 434-447). `-DryRun` exits 0 after printing. No files.
- **Run comparison**: none.
- **Hidden couplings**: model paths and the entire memory model are hard-coded in `$presets`/`Card-Need`;
  depends on Windows CIM (`Win32_ComputerSystem`, `Win32_Processor`); calls `llama-server --list-devices`
  (device discovery); default port 8080 is used by another program on this machine (V174 repro overrides it to
  8090); the printed plan format is regex-parsed in four different scripts with three different tokenizers (see
  "Shared building blocks").
- **Traps**: native stderr under `$ErrorActionPreference='Stop'` aborts `Read-Devices` unless locally relaxed;
  `GGML_VK_FREE_OS` must be removed after the probe; `-Devices` with one device changes MTP/ngram decisions;
  ngram costs 140 MiB/card and is dropped automatically if it would move layers/KV; MTP is dropped on one card
  if it would push experts to disk; preset model sizes are estimates tied to specific quant files.
- **Fate**: **keep** as the user-facing planner and launcher; the toolkit needs one shared parser of its plan
  (or a `-Json` / `-PlanJson` option on `serve.ps1`) instead of the four regex copies.

### `build_logs/d165-decode/readme_run.ps1`

PowerShell; 55 lines; modified 2026-12-20.

- **Purpose**: run the D162 answers harness (`build_logs/d162-easy/run.ps1`) with exactly the `serve.ps1` plan
  (env and server args from `-DryRun`) for README lanes. Used by D165 (README refresh), D168, D170, R172, R173,
  V174; indirectly by `run1.ps1`.
- **Interface**: `-Preset q6|q4|qwen38` (no `[Parameter(Mandatory)]`, but required in practice), `-Mtp`, `-Devices ''`, `-Levels '1,3'`, `-Tag 'readme'`,
  `-PlanOnly`, `-NoNgram`, `-Serve '.\serve.ps1'`, `-Ub 0`, `-EnvExtra ''`, `-Ts ''`,
  `-RunBin 'build-vulkan-gcc16/bin/llama-server.exe'`, `-Answers all|none` (default `all`), `-AddExtra ''`,
  `-Ngram ''`, `-PlanBin ''` (default `build-vulkan-gcc16/bin/llama-server.exe`), `-Ctx 0`. No env vars read; the
  plan's env lines become the `-Env` list passed down.
- **Server lifecycle**: starts none itself. Calls `serve.ps1 @sa -DryRun` with `-Model`, `-Bin $bin`, optional
  `-Mtp`, `-Devices`, `-NoNgram`, `-Ctx`; collects stream 6 and turns every line into a string
  (`6>&1 | ForEach-Object { "$_" }`); parses `^\$env:(\w+) = '(.*)'$` and `^& '` lines; throws if no command.
  Tokenizes the command with `'([^']*)'|(\S+)`, drops `&` and the binary (`Select-Object -Skip 2`), extracts
  `-m -dev -ts -ctk -ctv --spec-type --spec-draft-n-max --host --port` into `$get`, leaves the rest in `$rest`.
  Overrides: `-Ub > 0` replaces the value after `-ub` in `$rest`; `-Ts` overwrites `$get['-ts']`; `-Ngram` replaces
  `ngram-mod` in `$get['--spec-type']`; `-EnvExtra` `K=V;...` replaces env entries with the same key. Computes
  `spec = mtp` if `--spec-type` contains `draft-mtp` and takes `specN` from `--spec-draft-n-max`; appends the
  plan's `--spec-type` to `--server-extra`; appends `-AddExtra`. Then calls `d162-easy/run.ps1` with `-Name
  "${Tag}_${Preset}[_mtp][_nong]_<Devices|2gpu>"`, `-Dev`, `-Ts`, `-Model`, `-Levels`, `-Kv`, `-Spec`, `-SpecN`,
  `-Env`, `-Extra`, `-Bin`, `-Answers`. Readiness/stop happen in `answers_generic.py`/bench2.
- **Prompts and checks**: via `d162-easy/run.ps1` -> `answers_generic.py` -> bench2 L1/L3 synthetic prompts and
  the `early-record`/`middle-record` questions.
- **Outputs**: console `serve`, `run`, `env`, `extra` lines; actual results in
  `build_logs/d147-iq4xs/d162_<name>/<run_name>--<run_id>/`.
- **Run comparison**: none.
- **Hidden couplings**: relative paths assume the repo root (`Set-Location` from `$PSScriptRoot\..\..`); calls
  `build_logs/d162-easy/run.ps1` directly; default `RunBin`/`PlanBin` are the Vulkan gcc16 build; passes the
  plan's remaining args as `--server-extra` after bench2's own flags, relying on llama-server last-flag-wins
  (bench2 adds `-c -b -ub -fa -np -ngl -fit`; the plan's copies override them); `-Ngram` only replaces the literal
  `ngram-mod`, not `ngram-v2`; answers_generic sets `ANSWERS_CTX=98304` in `run1.ps1`, which works only because
  the plan's `-c` overrides bench2's context.
- **Traps**: PowerShell native stderr handled by `2>&1 | ForEach-Object { "$_" }`; `-EnvExtra` key replacement
  uses an unanchored regex without escaping; `-Ub` changes `$rest` but `-b` is not matched; plan `--host`/`--port`
  are dropped so bench2 can pick a free port.
- **Fate**: **merge into `scripts/lab`** as the "run a lane from the serve plan" command; the plan parser and
  the flag-merging logic move to shared code.

### `build_logs/d165-decode/m6_agree.py`

Python 3; 212 lines; modified 2026-12-13.

- **Purpose**: D165 M6/M7: how close speculative/MTP text is to plain text per server variant (shared character
  prefix, identical answers, acceptance, mean tok/s), plus language stats. Used by D165 (M6/M7, KV-only, ngram+MTP,
  draft length); its `--big` request list later became the P52 prompt set of D166.
- **Interface**: `python m6_agree.py [--sample] [--big] VARIANT [VARIANT ...]`. 27 named variants in `VARIANTS`
  (`plain`, `mtp_old`, `mtp_new`, `mtp3_old/new`, `q38o/q38n_plain/mtp`, `q4o/q4n_mtp/mtp3`, `q4n_mtp1`,
  `q4n_mtp3_p50/p75`, `q4n_mtp2_p50`, `q6o/q6n_mtp`, `q4_kvfull/kvonly`, `q38_kvfull/kvonly`, `q4_ngram`,
  `q4_ngram_mtp`, `q38_ngram`, `q38_ngram_mtp`). Internal env keys per variant: `_N` (draft n, default 2), `_MODEL`,
  `_SPEC`; real env used: `GGML_VK_MMVQ_BATCH_AS_VEC` (cleared then variant value), `LLAMA_ARG_SPEC_DRAFT_P_MIN`,
  `LLAMA_MTP_KV_ONLY_PROCESS`; sets `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` for all variants; reads `USERPROFILE`
  for the `q38n_*` variants (`Downloads/Qwen3.8-27B-UD-Q4_K_M.gguf`).
- **Server lifecycle**: fixed port 8093; hard-coded binary `build-vulkan-gcc16/bin/llama-server.exe`; fixed args
  `-c 16384 -fa on -ctk f8_e4m3 -ctv f8_e4m3 -ngl 999 -dev Vulkan1,Vulkan0 -sm layer -ts 5,5 -b 8192 -ub 1024
  -t 8 -np 1 -fit off --jinja --host 127.0.0.1 --port 8093`, plus `--spec-type`/`--spec-draft-n-max` when the
  variant is MTP-ish. `bench2.start_server` -> `wait_health(..., timeout=300)` -> warm-up chat "Hi" -> prompt
  requests (timeout 600 s) -> `bench2.stop_server(proc)` in `finally`, save/restore environment, then
  `time.sleep(3)` before the next variant.
- **Prompts and checks**: PROMPTS = 4 from `m3_lang.py` (read with `ast.literal_eval` of its source) + 8 inline =
  12 base; `--big` adds 40 generated prompts (10 Russian topics, 5 Russian letters, 8 English explain, 8 code, 5
  math, 4 translations) = 52 (= P52). Chat request: max_tokens 400, temperature 0 (or 0.7 with `--sample`, top_p
  0.8, top_k 20), seed 42, `chat_template_kwargs.enable_thinking=false`. Checks: shared prefix chars vs `plain`,
  identical answers, acceptance sums, mean tok/s, paired acceptance difference (first two non-plain variants,
  mean/SE/higher/lower), CJK chars and Latin words in Russian answers (code fences stripped).
- **Outputs**: `m6_agree_<variant>[_s].json` (prompt -> `{text, acc, draft, tps}`), `m6_agree_<variant>.server.log`
  in `build_logs/d165-decode/`; stdout table and totals.
- **Run comparison**: text prefix/equality and acceptance; no logprob hashes.
- **Hidden couplings**: reads `m3_lang.py` source; hard-coded model paths including
  `models/Qwen4-35B-A3B/_old-2026-12-04/...` and `%USERPROFILE%\Downloads\...`; hard-coded Vulkan binary; imports
  `scripts/bench2`; writes next to the script.
- **Traps**: `plain` must be selected for comparison; sequential variants with 3 s settle; no per-run timestamp;
  model files in `_old-*`/Downloads may not exist; docstring says prompts as in `lang_ab.py` but the code reads
  `m3_lang.py` plus inline prompts.
- **Fate**: **merge into `scripts/lab`** — prompt set to data files, variant table to lane configs, comparison
  logic into the shared compare block.

### `build_logs/r172-rocm/run1.ps1`

PowerShell; 30 lines; modified 2026-12-18.

- **Purpose**: one R172 lane run (ROCm or Vulkan) with extra env, then print speeds, answers, response hashes and,
  when enabled, timeline summaries and `R172 VKCOUNT` groups. Used by R172.
- **Interface**: `-Tag` (mandatory), `-EnvExtra 'K=V;...'`, `-Vk`, `-Answers none|all` (default `none`), `-Ngram`,
  `-Levels '1'`, `-Ub 0`, `-Preset q4|q6|qwen38` (default `q4`). Always sets `$env:ANSWERS_CTX = '98304'`. Binary:
  `build-vulkan-gcc16/bin/llama-server.exe` if `-Vk` else `build-rocm102/bin/llama-server.exe`; same path for
  `-PlanBin` so `serve.ps1` lists the matching device names.
- **Server lifecycle**: delegates to `readme_run.ps1` (`RunBin`/`PlanBin` set to the same binary) -> `d162-easy/`
  `run.ps1` -> `answers_generic.py`; the preflight inside `answers_generic.py` checks
  `llama-server,llama-bench,test-backend-ops`; readiness/stop in bench2. Native stderr is collected as strings
  (`2>&1 | ForEach-Object { "$_" }`); errors are filtered with `Select-String` and printed, not thrown.
- **Prompts and checks**: bench2 L1 (and L3 if `-Levels`) synthetic prompts + record checks via
  `answers_generic.py`; `-Answers none` skips record checks for speed A/B.
- **Outputs**: prints summary rows from `summary.md` (`^\| \d \|`), answer/hash line for the newest
  `build_logs/d147-iq4xs/$series/<run>` (`series = d162_${Tag}_${Preset}_2gpu` or `_nong_2gpu`), draft acceptance
  lines when `-Ngram`, and conditionally runs `gtl.py` (`GGML_TRACE_CUDA_TIMELINE=1`), `vtl.py`
  (`GGML_VK_TIMELINE=1`), `timeline.py` (`LLAMA_DECODE_TIMELINE=1`) on `server.log`, or groups `R172 VKCOUNT` log
  lines. All underlying result files are bench2/answers_generic files.
- **Run comparison**: prints response hashes (first 8 chars) and answer counts; no automated A/B.
- **Hidden couplings**: the series name must match the naming built by `readme_run.ps1`; reads
  `build_logs/d147-iq4xs` directly; calls the three timeline scripts by relative path; `R172 VKCOUNT` is
  experiment-specific.
- **Traps**: `ANSWERS_CTX=98304` relies on the plan's `-c` being sent as `--server-extra` (overrides bench2's
  `-c`); `-EnvExtra` is matched with `-match` (regex) to decide which timeline parser runs; errors are printed,
  not raised.
- **Fate**: **merge into `scripts/lab`** as a "run one lane + report" entry point; the VKCOUNT branch can be
  dropped or kept as a note-specific log helper.

### `build_logs/r172-rocm/ub1_matrix.ps1`

PowerShell; 17 lines; modified 2026-12-18.

- **Purpose**: R172 matrix for the `-ub 1` chunk-2 NaN by backend/ubatch/KV type; runs `d171-quality/ppl.ps1` per
  case and prints the chunk-1 PPL line. Used by R172.
- **Interface**: `-Cases` string array of `impl|ub|kv|ctx[|env]` (impl `fork|upstream|rocm`); no default.
- **Server lifecycle**: none directly; `ppl.ps1` preflight (all four GPU programs), PATH setup, binary selection.
- **Prompts and checks**: wikitext-2 test raw via `ppl.ps1` with `-Mode ppl`, `-Chunks 2`, `-B ctx`, `-Ub`, `-Kv`,
  hard-coded model `models/Qwen3.8-27B-UD-Q4_K_M.gguf`.
- **Outputs**: logs `build_logs/d171-quality/r172ubm_<i>.log` (name fixed by index, overwritten); stdout case +
  chunk line. No structured result file.
- **Run comparison**: none; prints lines per case.
- **Hidden couplings**: calls `build_logs/d171-quality/ppl.ps1`; hard-coded model path and log directory; case
  order defines the log names.
- **Traps**: `$ErrorActionPreference='Continue'`; `Select-String` on a missing log yields nothing; `-Mode ppl`
  writes no KLD base; fixed `r172ubm_$i` names collide between invocations.
- **Fate**: **merge into `scripts/lab`** as KLD/quality matrix cells (name, resume), then drop.

### `build_logs/d171-quality/ppl.ps1`

PowerShell; 63 lines; modified 2026-12-20.

- **Purpose**: one wikitext-2 PPL/KLD run for fork/upstream/ROCm builds; upstream writes the base file, fork/ROCm
  run with `--kl-divergence` against it. Used by D171 (`matrix.ps1`, `queue_q38.ps1`), R172 (`ub1_matrix.ps1`),
  R173 (`-Impl rocm`, `rocm_matrix.ps1`), and D163-quality method lineage.
- **Interface**: `-Name` (mandatory), `-Impl fork|upstream|rocm` (default `fork`), `-Model` (mandatory),
  `-Mode base|kld|ppl` (default `kld`), `-Base ''` (filename under `build_logs/d171-quality`), `-Ctx 16384`,
  `-Chunks 3`, `-Dev 'Vulkan1,Vulkan0'`, `-Ts '1,1'`, `-Kv 'f16'`, `-B 2048`, `-Ub 1024`, `-Env ''` (`K=V;...`),
  `-Extra ''` (space-split server flags), `-Bin ''` (override binary). Env always set for the child:
  `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` plus `-Env` pairs; saved and restored afterwards.
- **Server lifecycle**: runs `llama-perplexity.exe` (no server). Preflight rejects if any of `llama-server,
  llama-bench, llama-perplexity, test-backend-ops` runs (exit 2). Prepends
  `..\toolchains\winlibs-ucrt\mingw64\bin` to `PATH`. Binaries: fork `build-vulkan-gcc16/bin/llama-perplexity.exe`,
  upstream `..\llama.cpp-upstream\build-vulkan\bin\llama-perplexity.exe`, ROCm `build-rocm102/bin/llama-perplexity.exe`
  (and prepends `..\rocm102-venv\Lib\site-packages\_rocm_sdk_devel\bin` to `PATH`; if `-Dev` starts with `Vulkan`,
  rewrites it to `ROCm1,ROCm0`), or `-Bin`. Upstream Qwen4 adds `-ot per_layer_token_embd=CPU`. No timeout; runs
  in the foreground, captures exit code and wall time, restores env.
- **Prompts and checks**: fixed file `build_logs/d155-ple-kld/dl/wikitext-2-raw/wiki.test.raw`; `-c 16384`,
  `--chunks 3` by default (`-c/-chunks` configurable), `-fa on -ctk/-ctv $Kv -ngl 999 -dev -sm layer -ts -t 8
  -fit off`. `-Mode base` passes `--kl-divergence-base $dir/$Base`; `kld` adds `--kl-divergence`; `ppl` passes
  neither.
- **Outputs**: full output teed to `build_logs/d171-quality/$Name.log` (Tee-Object encoding depends on PS
  version); console prints lines matching `Final estimate|Mean PPL|Mean ln|Mean KLD|Maximum KLD|99.9%|99.0%|
  Median KLD|Same top|RMS|perplexity:` (excluding "estimate for"); summary line `[Name] exit=.. wall=..s`.
  KLD base file `$Base` (about 12 GiB per model, per D171 note) is written by the upstream `base` run and must be
  deleted by the caller; no skip/resume.
- **Run comparison**: KLD of a run against the upstream base file (`--kl-divergence-base` + `--kl-divergence`);
  `ppl` gives PPL only.
- **Hidden couplings**: log directory fixed to `build_logs/d171-quality`; `-Base` is relative to that dir;
  wikitext path fixed; upstream path `..\llama.cpp-upstream\build-vulkan`; winlibs/ROCm 10.2 paths repeated from
  `scripts/lab/env.ps1`; upstream Q6 needs extra expert `-ot` (present only in `d166/run_ppl.ps1`, not here).
- **Traps**: `Get-Process` list includes llama-perplexity; `-ErrorActionPreference='Continue'`; native stderr
  stringified; filter excludes "estimate for" so chunk lines do not print; `-Impl rocm` silently rewrites
  Vulkan devices; no resume; base file handling manual.
- **Fate**: **merge into `scripts/lab`** (KLD block; Python port or thin PowerShell wrapper over one runner);
  keep the output filter/metrics and add cached bases + resume.

### `build_logs/d171-quality/matrix.ps1`

PowerShell; 22 lines; modified 2026-12-15.

- **Purpose**: D171 README quality matrix: for q4/qwen38/q6, upstream writes base, upstream `-ub 512` noise
  floor, fork f16, fork f8. Used by D171; `queue_q38.ps1` follows the same method for Qwen3.8 with its own
  cell names.
- **Interface**: `-Only 'q4,qwen38,q6'`; model paths hard-coded; calls `ppl.ps1`.
- **Server lifecycle**: via `ppl.ps1` (preflight per cell, binaries, PATH).
- **Prompts and checks**: wikitext-2 via `ppl.ps1` (`-Mode base/kld`, 3x16K).
- **Outputs**: `build_logs/d171-quality/<k>_{up_base,up_ub512,fork_f16,fork_f8}.log` and base `<k>.kld`
  (kept; comment in note says caller deletes); console progress.
- **Run comparison**: KLD/PPL printed per cell; comparison is by reading logs; no automatic summary file.
- **Hidden couplings**: hard-coded model paths (`models/Qwen4-35B-A3B/UD-Q4_K_M/...`,
  `models/Qwen3.8-27B-UD-Q4_K_M.gguf`, `models/Qwen4-35B-A3B/UD-Q6_K_XL/...`), base names `${k}.kld`, calls
  `ppl.ps1` by path; re-running reruns finished cells.
- **Traps**: no skip/resume; base files are large; model names encode quant; `-Only` split on comma.
- **Fate**: **merge into `scripts/lab`** as KLD matrix config (one cell per model/KV/impl) with resume.

### `build_logs/d166-quality/run_ppl.ps1`

PowerShell; 79 lines; modified 2026-12-14.

- **Purpose**: one PPL/KLD run on wikitext-2 (fork, upstream 59b716523, or pre-D165 build) with optional plan
  JSON supplying env/devices/split/KV/batch; skips runs whose log already has a result; used by D166/D167
  `matrix.ps1`.
- **Interface**: `-Name` mandatory, `-Impl fork|upstream|pre165`, `-Model` mandatory, `-Mode base|kld|ppl`,
  `-Base ''`, `-Ctx 16384`, `-Chunks 3`, `-Dev 'Vulkan1,Vulkan0'`, `-Ts '1,1'`, `-Kv f16`, `-B 2048`, `-Ub 1024`,
  `-Env ''`, `-Extra ''`, `-Plan ''` (path to `plans/*.json` from `plan.ps1`). Skip marker: log contains
  `Final estimate` (base) or `Mean +KLD` (kld/ppl); `plans` are read with `utf-8-sig` (PS 5.1 BOM); `skip.txt`
  next to the logs withdraws a row.
- **Server lifecycle**: same style as `ppl.ps1`: preflight all four GPU programs, winlibs PATH, `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`
  + plan env + `-Env`, saves/restores env; binaries upstream `../llama.cpp-upstream/build-vulkan/bin/llama-perplexity.exe`,
  pre165 `../llama-pre-d165/build/bin/llama-perplexity.exe`, fork `build-vulkan-gcc16/bin/llama-perplexity.exe`;
  upstream adds `-ot per_layer_token_embd=CPU,blk\.(3[4-9])\.ffn_.*_exps=CPU` for Q6_K and
  `-ot per_layer_token_embd=CPU` for Qwen4. Plan args (`-dev`, `-ts`, `-ctk`, `-b`, `-ub`) fill parameters only
  if not explicitly bound (`$PSBoundParameters.ContainsKey`). No timeout; restores env; prints exit/wall and
  filtered lines.
- **Prompts and checks**: wikitext-2 test raw fixed path, same flags as `ppl.ps1`.
- **Outputs**: `build_logs/d166-quality/ppl/<Name>.log` (full output via `Out-File -Encoding utf8`; PS 5.1 writes
  a BOM); base `.kld` files; console.
- **Run comparison**: KLD against base; PPL otherwise.
- **Hidden couplings**: fixed log dir, wikitext path, upstream/pre165 paths, `plans/*.json` schema (env/model/
  args/n_draft/preset from `plan.ps1`), skip.txt name; `$done` marker text.
- **Traps**: `$PSBoundParameters` check so explicit parameters win over plan; PS 5.1 UTF-8 BOM and `utf-8-sig`
  reading; skip only works if the marker is in the log; `$ErrorActionPreference='Continue'`.
- **Fate**: **merge into `scripts/lab`** (the resume/skip + plan-input ideas from this file; the D171 `ppl.ps1`
  is the newer flag surface).

### `build_logs/d166-quality/matrix.ps1`

PowerShell; 174 lines; modified 2026-12-14.

- **Purpose**: D166 blocks A/B PPL/KLD matrix (99 rows: KV types, serve.ps1 placements via plan JSON, ub 1/3/4/64
  decode/verify configs, upstream noise floors, probes for D167/D170); skips finished rows through
  `run_ppl.ps1`; used by D166 (and D167 notes).
- **Interface**: `-Only <regex>`, `-List`; row table `$runs` with fields `n`, `i` (impl), `m` (model), `mode`,
  `base`, `kv`, `ctx`, `chunks`, `b`, `ub`, `env`, `plan`; model map `q6/q4/q38/q38iq`; `$PlanDir =
  'build_logs/d166-quality/plans'` (line 18 comment warns not to use `$P` because PowerShell names are
  case-insensitive and `$p` holds the run parameters).
- **Server lifecycle**: delegates to `run_ppl.ps1` (preflight per row; if a GPU process is alive it aborts that
  row); one process per row; `$ErrorActionPreference='Continue'`.
- **Prompts and checks**: wikitext-2 via `run_ppl.ps1`: block A 3x16K (`-B 2048/1024`), block B 4x4K (`-B 4096`),
  block L one 32K chunk; upstream `-ot` special cases in `run_ppl.ps1`.
- **Outputs**: `build_logs/d166-quality/ppl/<n>.log`, `.kld` bases (`A_q6.kld`, etc.); console.
- **Run comparison**: none automatic; KLD/PPL values in logs; rows grouped by model with comments recording
  expected results/probes.
- **Hidden couplings**: hard-coded model paths, upstream/pre165 binaries, plan JSON files, base names, log
  directory; `$PlanDir` case-insensitivity pitfall; rows appended over time (test labels `X_`, `Y_`, `V_`, `W_`,
  `Z_`).
- **Traps**: PowerShell case-insensitive `$P`/`$p`; hashtable `+` merge of row fields; plan args override vs
  explicit `-B` only if `-not $r.plan -or $r.ub`; BOM in plan JSON/logs; row skip depends on log markers; large
  base files.
- **Fate**: **merge into `scripts/lab`** as a KLD matrix config with resumable cells; keep the
  case-insensitive-variable lesson in `scripts/lab/selftest.ps1`.

### `build_logs/d166-quality/run_cd.ps1`

PowerShell; 26 lines; modified 2026-12-14.

- **Purpose**: run D166 blocks C/D text runs in order per model, one `texts.py` process per run, skipping finished
  runs; used by D166.
- **Interface**: `-Only <regex>`; fixed `$order` list of 34 names (starts q4/q6/q38 C and D runs; contains D2 but
  not `D3_q4_plain`/`D3_q4_both`, which exist in `texts.RUNS`); prepends winlibs to PATH.
- **Server lifecycle**: none itself; checks `Get-Process llama-server, llama-bench, llama-perplexity,
  test-backend-ops` before each run and breaks if busy; starts each `texts.py` process which uses
  `bench2.start_server/wait_health/stop_server`.
- **Prompts and checks**: via `texts.py` (P52/E8/L2/RU/LOOP).
- **Outputs**: `texts.py` outputs (`texts/<run>.json`, server logs); console filtered to lines starting `[` or
  errors.
- **Run comparison**: none.
- **Hidden couplings**: `$order` duplicates `texts.RUNS` and has drifted (D3 missing); invokes `python -I
  build_logs/d166-quality/texts.py`; PATH prepend.
- **Traps**: order list is stale relative to `RUNS`; `-notmatch` uses regex; process check only before each run.
- **Fate**: **drop** once `scripts/lab` iterates lane configs; no logic worth keeping beyond the loop.

### `build_logs/d169-ngram/run.py`

Python 3; 124 lines; modified 2026-12-20.

- **Purpose**: D169 ngram drafter runs on the D165 S1 task set with `LLAMA_SPEC_STEP_LOG`; writes texts, timings,
  step CSV and token IDs for the offline simulator. Used by D169 and R173 (`D169_BIN=build-rocm102/...`).
- **Interface**: `python -I run.py VARIANT [...]`. Env: `D169_MODEL` (default Qwen4 Q4 MM shard 1), `D169_TAG`,
  `D169_EDIT_ONLY=1`, `D169_DEV` (default `Vulkan1,Vulkan0`), `D169_TS` (default `5,5`), `D169_EXTRA` (shlex
  split server args), `D169_ONLY` (comma task keys), `D169_BIN` (default
  `build-vulkan-gcc16/bin/llama-server.exe`). Variants: `plain`, `ngram`, `mtp`, `both`, `mtp3`, `both3`, `v2`,
  `v2both`, `v2both3`, `v2both2`, `mod63`, `simple`, `mapk`, `mapk4v`, `cache` (each a list of server args).
- **Server lifecycle**: fixed port 18093; sets `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` only if `"rocm"` is not in
  the binary path; sets `LLAMA_SPEC_STEP_LOG` to `steps_<TAG><variant>.csv` (deletes old); command: binary, `-m`,
  `-c 32768 -fa on -ctk f8_e4m3 -ctv f8_e4m3 -ngl 999 -dev DEV -sm layer -ts TS -b 8192 -ub 1024 -t 8 -np 1
  -fit off --jinja --cache-ram 0 --host 127.0.0.1 --port 18093`, variant args, `D169_EXTRA`.
  `bench2.start_server` with log `<TAG><variant>.server.log`, `wait_health(..., timeout=300)`; warm-up chat "Hi"
  16 tokens; requests timeout 900 s; `bench2.stop_server(proc)` in `finally`; `time.sleep(3)`.
- **Prompts and checks**: execs the slice of `build_logs/d165-decode/s1_ngram.py` from `def text(` up to
  `# S1_MODEL` (line 30) to obtain `EDIT` (8 tasks) and `PLAIN` (6 prompts); jobs: edit max_tokens 1500, plain
  400; `D169_EDIT_ONLY=1` drops plain; `D169_ONLY` filters keys. Request body: messages, max_tokens, temperature
  0, seed 42, enable_thinking False. For `plain` also calls `/apply-template` and `/tokenize` (prompt with
  special tokens, output without) to save token IDs. No answer check.
- **Outputs**: `steps_<TAG><variant>.csv`, `<TAG><variant>.server.log`, `<TAG><variant>.json`
  (`key -> {text, n, ms, acc, draft, tps, prompt_n}`), `tokens_<TAG>.json` (from plain); all in
  `build_logs/d169-ngram/`.
- **Run comparison**: none inside; texts compared by `agree.py`/`divshow.py` and `np2.py`.
- **Hidden couplings**: reads `s1_ngram.py` source by path and marker strings; imports `scripts/bench2`;
  hard-coded model/binary defaults; port 18093 shared with `s1_ngram.py`, `np2.py`, `texts.py`; step-log file
  naming; `python -I` requires the explicit `sys.path` insert.
- **Traps**: source-slice exec breaks if `def text(` or `# S1_MODEL` changes; `D169_EXTRA` is split with shlex
  but command args are a list; duplicate `-c` from `onecard_s1.ps1` relies on last-flag-wins; ROCm runs skip the
  Vulkan-only env; fixed port; 3 s settle.
- **Fate**: **merge into `scripts/lab`** as the chat-batch runner (step log and token IDs as options); task set
  becomes a prompt data file.

### `build_logs/d169-ngram/np2.py`

Python 3; 151 lines; modified 2026-12-20.

- **Purpose**: D169 multi-slot check: runs the eight S1 edit tasks on a server with `-np 2` twice (concurrent
  pairs, then sequential), compares texts with the one-slot reference and between schedules, prints acceptance and
  tok/s. Used by D169 (sections 13/16) and `queue_q38.ps1`.
- **Interface**: `python -I np2.py VARIANT [...]`; env `NP` (default 2), `D169_MODEL`, `D169_DEV`, `D169_TS`,
  `D169_CTX` (default 65536), `D169_REF_PREFIX` (default `re2_`, one-slot reference `<prefix><variant>.json`).
  Variants: `v2`, `v2both`, `v2both3`, `v2both2`, `v2both16`, `mtp`, `mtp3`, `both`, `ngram`, `plain`.
- **Server lifecycle**: fixed port 18093; hard-coded binary `build-vulkan-gcc16/bin/llama-server.exe` (no ROCm
  override); sets `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`; command: `-m -c CTX -fa on -ctk f8_e4m3 -ctv f8_e4m3
  -ngl 999 -dev DEV -sm layer -ts TS -b 8192 -ub 1024 -t 8 -np NP -fit off --jinja --cache-ram 0 --host 127.0.0.1
  --port 18093` + variant; `bench2.start_server`, `wait_health(..., 300)`, warm-up "Hi", then threads for
  concurrent batches and a sequential loop; request timeout 900 s; `bench2.stop_server` in `finally`;
  `time.sleep(3)`.
- **Prompts and checks**: execs the same slice of `s1_ngram.py` -> `EDIT` only (8 tasks, max_tokens 1500).
  `ask()` catches exceptions per request and stores `{"error": repr(e)}`. `compare()` checks each mode's texts
  against the one-slot reference JSON and concurrent against sequential on the same server; prints equal counts,
  differing keys, failures and per-task tps (conc/seq).
- **Outputs**: `np2_<variant>_conc.json`, `np2_<variant>_seq.json`, `np2_<variant>.server.log`; stdout.
- **Run comparison**: exact text equality against reference and between conc/seq; no hashes/logprobs.
- **Hidden couplings**: source-slice exec of `s1_ngram.py`; Vulkan binary only; imports `bench2`; port 18093;
  reference prefix convention (`q38np1_` from `queue_q38.ps1`); model default.
- **Traps**: concurrent requests share slots and each catches failure as result; reference file missing yields a
  message and no comparison; `python -I` path inserts; 3 s settle.
- **Fate**: **merge into `scripts/lab`** as the multi-slot/concurrency mode of the chat runner + text compare.

### Shared prompt source: cut-out of `s1_ngram.py`

`run.py` (line 30), `np2.py` (line 31) and `build_logs/rdna-boosts-pr/zero_draft.py` (line 25) all run:

```python
_src = S1.read_text(encoding="utf-8")
_ns = {"ROOT": ROOT, "Path": Path}
exec(_src[_src.index("def text("):_src.index("# S1_MODEL")], _ns)
```

with `S1 = ROOT / "build_logs" / "d165-decode" / "s1_ngram.py"`. The cut-out section defines `text()` and the
`EDIT`/`PLAIN` dicts (lines 21-59 of `s1_ngram.py`). `d166-quality/prompts.py` copies the same prompts (and
repo-file slices) and freezes them in `prompts.json`. So `zero_draft.py`'s prompts come from
`build_logs/d165-decode/s1_ngram.py` (the `def text(`..`# S1_MODEL` slice), not from `m3_lang.py` or `prompts.json`.

### `build_logs/d162-easy/run.ps1`

PowerShell; 51 lines; modified 2026-12-14.

- **Purpose**: D162 answers harness with plain-user defaults (only `-Env` tuning), sampling GPU/RAM memory while
  the answers run; turns `serve.ps1` plan output (via `readme_run.ps1`) into a run of `answers_generic.py`.
  Referenced by D162, D164, D165, D168, and used by `readme_run.ps1`.
- **Interface**: `-Name`, `-Dev 'Vulkan2,Vulkan0'`, `-Ts '1,1'`, `-Model` (default Qwen4 Q6 shard 1), `-Levels '1'`,
  `-Kv f8_e4m3`, `-Spec none`, `-SpecN '2'`, `-Env ''`, `-Extra '--jinja -fit off'`, `-Bin
  'build-vulkan-gcc16/bin/llama-server.exe'`, `-Answers all|none` (default all). Prepends
  `..\toolchains\winlibs-ucrt\mingw64\bin` to PATH, sets `PYTHONIOENCODING=utf-8`, `LLAMA_ARG_THREADS=8`.
- **Server lifecycle**: preflight `Get-Process llama-server,llama-bench,llama-perplexity,test-backend-ops` -> abort
  with exit 2; starts `memwatch.ps1` via `Start-Process powershell -NoProfile -ExecutionPolicy Bypass -File ...
  -WindowStyle Hidden` writing `build_logs/d162-easy/mem/<Name>.csv`, stop file `<Name>.stop`; sleeps 3 s; runs
  `python build_logs/d147-iq4xs/answers_generic.py --series d162_<Name> --levels ... --spec ... --spec-n ...
  --kv ... --dev ... --ts=<Ts or ''> --model ... --server-extra=<Extra> --answers ... vk=<Bin>`; native stderr
  stringified and tee'd to `mem/<Name>.out.log`; parses `level_done` lines to print `Name L<level> prompt=... pp=...
  tg=... [acc=accepted/draft]`; restores `-Env`; stops memwatch via stop file; summarizes sampled memory per
  adapter (dedicated/shared min/max; RAM min/max); `rg -N` on the newest `server.log` for memory lines. Readiness,
  port, stop are in bench2 (`answers_generic.py` -> `bench2.main`).
- **Prompts and checks**: bench2 synthetic L1/L2/L3 prompts and `early-record`/`middle-record` checks via
  `answers_generic.py`; `-Answers none` for speed-only.
- **Outputs**: `build_logs/d162-easy/mem/<Name>.{csv,out.log,stop}`; bench2/answers_generic run dir under
  `build_logs/d147-iq4xs/d162_<Name>/<run_name>--<run_id>/`; stdout.
- **Run comparison**: none (caller compares runs/hashes).
- **Hidden couplings**: `build_logs/d162-easy/mem` and `d147-iq4xs` paths; calls `answers_generic.py` and
  `memwatch.ps1` by path; default model Qwen4 Q6; parses Python dict repr of bench2 `level_done` (regex expects
  field order `'level', 'prompt_n', 'prefill_tps', 'decode_tps'` and optional `'draft_n', 'draft_n_accepted'`);
  uses `powershell` (not `pwsh`) for memwatch.
- **Traps**: brittle line parsing of bench2 events instead of reading `metrics.csv`/run.json; `memwatch.ps1`
  stop-file race (3 s start sleep, stop after python); PS 5.1 `Tee-Object` writes UTF-16LE, PS 7 writes UTF-8;
  `-Ts none` is converted to `--ts=` to omit the bench2 flag; `LLAMA_ARG_THREADS=8` overrides thread count for
  the child server; answers re-read long prompts (2 x 40 s at 64K) unless `--answers none`.
- **Fate**: **merge into `scripts/lab`** as answers-lane runner + memory sampler in the run record; replace
  regex parsing with the metrics JSON/CSV.

### `build_logs/d147-iq4xs/answers_generic.py`

Python 3; 104 lines; modified 2026-12-14.

- **Purpose**: backend/model-generic answers harness: runs bench2 levels (L1-L3 default) with one or more
  binaries, captures the synthetic prompt and response, runs fixed record questions, saves JSON with hashes;
  checks device order and allocated context from the server log. Used by D147, D162/D164/D165 chains, R172, R173,
  V174 (`answers_generic.py` referenced in notes).
- **Interface**: argparse `--series` (required), `--levels '1,2,3'`, `--spec none|mtp` (required), `--seed 42`,
  `--dev 'Vulkan2,Vulkan1'`, `--backend vk`, `--model 'models/Qwen3.8-27B-UD-Q4_K_M.gguf'`, `--server-extra ''`,
  `--kv f8_e4m3`, `--spec-n '3'`, `--ts '1,1'`, `--answers all|none`, positional `NAME=EXE ...` binaries.
  Environment read: `ANSWERS_CTX` (expected n_ctx, default max ctx of levels), `ANSWERS_NO_CARD_CHECK=1`
  (skip device/ctx assertions); pops `BENCH2_CONFIG_DIR`, `LLAMA_SPEC_SERVER_PHASE_TIMING`,
  `LLAMA_SPEC_TOKEN_TRACE`; prepends `..\toolchains\winlibs-ucrt\mingw64\bin` to PATH; other env inherited by
  the server.
- **Server lifecycle**: per binary: runs
  `powershell -NoProfile -Command "if (Get-Process llama-server,llama-bench,test-backend-ops ...) { exit 1 }"`
  with `subprocess.run(check=True)` (does not check `llama-perplexity`); then calls `bench2.main([...])` with
  `--backend`, `--profile rdna-lab`, `--server-bin`, `--model`, `--level`, `--dev`, `--sm layer`, `--ts`,
  `--batch-size 8192 --ubatch-size 1024`, `--kv-k/v`, `--spec`, `--spec-n`, `--seed`, `--temperature 0.2`,
  `--top-p 0.9`, `--no-warmup --warmup-shot`, `--context-source synthetic`, `--results-dir WORK/<series>`,
  `--run-name d147-<series>-<name>-<repeat>`, `--fail-fast`, optional `--server-extra=...`. Bench2 starts/stops
  the server per binary.
- **Prompts and checks**: bench2 synthetic contexts for the selected levels (bench2 picks `-c` = max level ctx);
  monkeypatches `bench2.post_completion` to capture the prompt/response and `bench2.run_single_level` to:
  assert device order from the server log (`using device (Vulkan|ROCm)\d (AMD Radeon RX 9070(?: XT)?)`) equals
  `expected_cards = args.dev.split(",")`, and `llama_context: n_ctx = N` set equals `ANSWERS_CTX` or max level
  ctx unless `ANSWERS_NO_CARD_CHECK=1`; save `bench-l<level>.json`; after the last level, if `--answers all`,
  inject `early-record` and `middle-record` questions (from `close_split_k.task()`) into the captured long prompt
  and request answers via `check.ask()`; save record JSONs with `correct` and hashes; print `ANSWER L<level> ...`.
- **Outputs**: `<results_dir>/<run_name>--<run_id>/` = bench2 files (`run.json`, jsonl, `metrics.csv`,
  `summary.md`, `server.log`) plus `bench-l<level>.json` and `l<level>-{early-record,middle-record}.json`
  (`prompt_sha256`, `response_sha256`, `correct`, `message`, `finish_reason`, `timings`, expected/prompt excerpts);
  console lines. Exit code = bench2 result if nonzero.
- **Run comparison**: none inside; saved hashes and answers are compared by callers (`run1.ps1`, `close_split_k.py`,
  experiments).
- **Hidden couplings**: imports `build_logs/d144-answer-check/{check,close_split_k}.py` via `sys.path` (so it
  picks up `check.ROOT/WORK/ask/save` and `close_split_k.task`); depends on bench2 internals (`run_single_level`,
  `post_completion`, `main`, `parse_levels`); hard-coded device regex (RX 9070 / RX 9070 XT); hard-coded bench
  flags (`rdna-lab`, 8192/1024, temperature 0.2, top-p 0.9); default model Qwen3.8; `--spec-n 3`; results dir
  under `build_logs/d147-iq4xs`; uses `powershell` not `pwsh`.
- **Traps**: record questions need `--answers all` and are slow at long context (each re-reads the whole prompt,
  ~2 x 40 s at 64K); the device regex sees no lines from some upstream servers at default verbosity (D165) ->
  `ANSWERS_NO_CARD_CHECK=1`; `--ts=` empty omits `-ts`; card order is order-sensitive (`expected_cards` from
  `--dev`); `ANSWERS_CTX` must match the plan's `-c` when the plan is passed in `--server-extra`; monkeypatch must
  restore `bench2.post_completion`.
- **Fate**: **merge into `scripts/lab`** as the answers/record-check block on top of the new runner, keeping its
  JSON hash format and assertions.

### `build_logs/d144-answer-check/check.py`

Python 3; 249 lines; modified 2026-12-12.

- **Purpose**: D144 answer capture harness on top of bench2: short arithmetic/code questions, long-context "Atlas
  record" question with budget/thinking options; hashes and correct flags; `build` mode builds a control binary
  from git HEAD's execution include. Imported by `answers_generic.py` and `close_split_k.py`.
- **Interface**: CLI `mode` (`build`, `old-off`, `old-on`, `fixed-off`, `fixed-on`), `--thinking`, `--spec
  none|mtp`, `--budget N`. Environment mutations: `GGML_VK_MM_LARGE_TILE_SPLIT_K=1` when arm ends `-on` (else
  removed), pops `GGML_VK_DISABLE_GRAPH_OPTIMIZE`, `GGML_VK_MM_DISABLE_SPLIT_K`,
  `GGML_VK_MM_DISABLE_SMALL_N_SPLIT_K`, sets `GGML_VK_VISIBLE_DEVICES=0,2`. Constants: `BUILD =
  ROOT/build-vulkan-gcc16`, `MINGW = ROOT.parent/toolchains/winlibs-ucrt/mingw64/bin`, `CURRENT =
  BUILD/bin/llama-server.exe`, `PREVIOUS = WORK/llama-server.exe`.
- **Server lifecycle**: `build_control()` (23-95) copies `ggml-vulkan.cpp`, retrieves the old dependency block
  from `git show HEAD:ggml/src/ggml-vulkan/runtime/vk_backend_execution.inc`, compiles one object with `c++.exe`
  using flags parsed from `ninja -t commands`, replaces the object in the static archive with `ar.exe` and
  relinks with `-Wl,--out-implib` removed to `WORK/llama-server.exe`; not a run. `run()` (177) monkeypatches
  bench2 like `answers_generic` and calls `bench2.main([...])` with `--level 2 --runs 1 --profile rdna-lab`,
  model Qwen3.8, KV f8_e4m3, seed 42, temp 0.2, top_p 0.9, `--backend vk`, `--dev Vulkan1,Vulkan0`,
  `--spec/--spec-n 3`, `--series-id d144-answer-check`, run name `d144-answer-<arm><suffix>`, results dir
  `build_logs/d144-answer-check/runs`, `--fail-fast`. Server start/health/stop from bench2.
- **Prompts and checks**: `SHORT` 2 questions (Russian arithmetic, expected `"18"`; Python code output, expected
  `"10 2"`), `long_question()` wraps the bench2 L2 context between `## CONTEXT\n` and `\n## RESPONSE` with
  APPROVED ATLAS RECORD / LEDGER / UNAPPROVED DRAFT, expected `{"ticket": "AL-719", "approved_limit": 275,
  "remaining": 84}`; `ask()` posts chat completions directly (temperature 0, seed 43, max 100 or 768 thinking or
  `budget + 256`, timeout 180 s); `save()` (141) computes `response_sha256 = sha256(json([content,
  reasoning_content]))`, `prompt_sha256`, and `correct` (exact trimmed string or JSON after stripping an optional
  ```json fence) and prints.
- **Outputs**: `build_logs/d144-answer-check/runs/<run_name>--<run_id>/` (bench2 files + `original.json`,
  `long-atlas.json`, `arithmetic.json`, `code.json`, etc.); build mode writes `vk_backend_execution_previous.inc`,
  `ggml-vulkan.cpp`, `ggml-vulkan.cpp.obj`, `ggml-vulkan-previous.a`, `llama-server.exe` in the work dir.
- **Run comparison**: hashes and `correct` flags; `close_split_k.py` summarizes/asserts; `answers_generic.py`
  borrows `ask`/`save`.
- **Hidden couplings**: hard-coded `build-vulkan-gcc16`, `toolchains/winlibs-ucrt`, model path, `vk` backend;
  patches `vk_backend_execution.inc` content from `git HEAD`; assumes Ninja command layout (`-MD`, `ar`, link
  line ` /C "cd . && ... && cd ."`); writes into the work dir; imports `scripts/bench2`.
- **Traps**: `ask()` uses temperature 0 / seed 43 while bench2 uses 0.2 / 0.9; `long_question()` depends on
  bench2's prompt markers; JSON answers may be fenced; `--budget` changes max_tokens; `build_control()` is
  experiment-specific and will break on build layout changes; monkeypatch restoration.
- **Fate**: **split** — answer checks/hashes (`ask`, `save`, `long_question`, `SHORT`) -> `scripts/lab` answer
  block; `build_control()` -> drop (one-off D144 experiment).

### `build_logs/d144-answer-check/close_split_k.py`

Python 3; 191 lines; modified 2026-11-29.

- **Purpose**: paired ABBA benchmark and long-answer checks of split-k arms via bench2, plus summary and
  restore-verification commands; also the source of `task()` used by `answers_generic.py`. Referenced
  indirectly through `answers_generic.py` (D165/R172/R173/V174 note runs).
- **Interface**: CLI `sequence` (`1`-`4`, `summary`, `removed`, `verify`), `--binary`, `--retile-tail`, `--ts`,
  `--levels '0,2'`. Constants `ARMS = ("off", "on", "on", "off")` (ABBA), `QUESTIONS` = `early-record`
  (fact `vega-472`, decoy `rigel-829`, expected `"vega-472"`, injected at the start) and `middle-record`
  (fact bay 41, decoy bay 17, expected `"41"`, injected at the middle).
- **Server lifecycle**: `run()` unsets a list of GGML_VK_*/LLAMA_* flags, sets `GGML_VK_VISIBLE_DEVICES=0,2` and
  one arm flag (`GGML_VK_MM_LARGE_TILE_SPLIT_K` or `GGML_VK_D144_RETILE_TAIL`), monkeypatches bench2 capture,
  calls `bench2.main([...])` with `--level`, `--runs 1`, `--profile rdna-lab`, `--backend vk`, `--server-bin`,
  model Qwen3.8, dev `Vulkan1,Vulkan0`, KV f8_e4m3, `--spec mtp --spec-n 3`, seed 42, temperature 0.2, top-p
  0.9, `--no-warmup --warmup-shot`, optional `--ts`, run name `d144-split-k-close-<seq>-<arm>` (variants with
  `-retile-tail`, `-ts`, `-l` suffixes), results dir `build_logs/d144-answer-check/closure-runs`, `--fail-fast`.
  Capture asserts the server log lists both `Vulkan1, Vulkan0` RX 9070 XT devices and exactly one expected n_ctx;
  saves `bench-l<level>.json` and, for the highest level >= 2, asks the two questions via `check.ask()` after
  checking `timings.prompt_n >= 29000`.
- **Prompts and checks**: bench2 L0/L2 synthetic context with injected fact/decoy via `task()` (splits prompt on
  `## CONTEXT\n` / `\n## RESPONSE`); expected short answers; `save()` records.
- **Outputs**: `build_logs/d144-answer-check/closure-runs/<run_name>--<run_id>/`; console summary:
  `L<level> <run> prefill decode aggregate accepted hash`, mean off vs on deltas, question answers/correctness.
- **Run comparison**: `summarize()` asserts the same `prompt_sha256`, `prompt_n`, `predicted_n` and `cache_n==0`
  across all arms, compares response hash prefix and correctness, and prints mean metric changes off -> on;
  `verify_restored()` asserts `prompt_sha256`, `response_sha256`, `correct`, `finish_reason` and token counts are
  bit-identical between the control and legacy-env runs.
- **Hidden couplings**: imports `check` (so `CURRENT` binary = `build-vulkan-gcc16/bin/llama-server.exe`),
  hard-coded model path via `ROOT`, bench2 internals, `Vulkan1,Vulkan0` device order assertion, `globs` over run
  directories, exact names in `verify_restored()`.
- **Traps**: asserts equality of hash/correct; glob `folder, = RUNS.glob(...)` requires exactly one match;
  device string fixed to `RX 9070 XT`; ABBA order hard-coded; experiment-specific env flags.
- **Fate**: **merge** `task()`, ABBA ordering, equality assertions and summary into `scripts/lab`'s A/B runner and
  answers block; drop the split-k/retile arms.

### `build_logs/d160-single-gpu/memwatch.ps1` and `build_logs/nail-report/memwatch_epoch.ps1`

PowerShell; 24 lines each (CRLF for `memwatch.ps1`); modified 2026-12-10 and 2026-12-20.

- **Purpose**: sample GPU adapter memory (dedicated/shared) and system RAM every second into CSV until a stop
  file exists, using only memory performance counters (D159: GPU Engine counters slow decode by ~2x).
  `memwatch.ps1` is started by `d162-easy/run.ps1` and `d160-single-gpu/run.ps1` (lanes of D160/D162/D165);
  `memwatch_epoch.ps1` is the V174 copy with Unix-epoch timestamps, started by `nail-report/repro.ps1`.
- **Interface**: `-Out <csv>` `-Stop <file>`; no env. Counters: `\GPU Adapter Memory(*)\Dedicated Usage`,
  `\GPU Adapter Memory(*)\Shared Usage`, `\Memory\Available MBytes`, `\Memory\Committed Bytes`. CSV header
  `t,adapter,dedicated_mb,shared_mb`; RAM rows are pseudo-adapters `RAM_available` / `RAM_committed` (value in
  the `dedicated_mb` column, shared 0). `t` is seconds since start in `memwatch.ps1`; Unix epoch seconds with one
  decimal (`DateTimeOffset::UtcNow.ToUnixTimeMilliseconds()/1000`, format `F1`) in `memwatch_epoch.ps1`.
  `Set-Content` default encoding (PS 5.1 ANSI, PS 7 UTF-8 no BOM).
- **Server lifecycle**: none; the parent starts it hidden via `Start-Process powershell ... -WindowStyle Hidden`,
  sleeps 3 s, and creates the stop file when the run ends.
- **Outputs**: CSV as above; no summary (parents aggregate min/max dedicated/shared per adapter).
- **Run comparison**: not a comparison tool; supplies memory peaks for a run record.
- **Hidden couplings**: counter names English-only; parent paths and stop-file protocol; `memwatch.ps1` uses
  relative seconds so mapping to requests needs alignment by start time; `memwatch_epoch.ps1` was written for
  `repro.py`'s per-request epoch ranges.
- **Traps**: sampling only before/around runs, never use GPU Engine counters (decode halves); no final sample on
  abrupt stop; 1 s resolution; PS 5.1 vs 7 encoding differences (`Import-Csv` handles both).
- **Fate**: **merge into `scripts/lab`** as the environment/memory sampler in the run record; use the epoch time
  form (`memwatch_epoch.ps1`) and keep the stop-file or replace with a job object/process exit.

### `build_logs/nail-report/repro.ps1`

PowerShell; 66 lines; modified 2026-12-20.

- **Purpose**: V174 one-card OOM reproduction: runs `serve.ps1 q4` one-card plan for the Nail model with
  `GGML_VK_MEM_REPORT=1`, samples memory and sends a request sequence through `repro.py`. Used by V174 (Discussion
  #2, rounds 2-3).
- **Interface**: `-Name`, `-Ctx 131072`, `-Devices Vulkan0`, `-Seq '74000,short'`, `-EnvExtra ''`, `-AddArgs ''`,
  `-Bin 'build-vulkan-gcc16/bin/llama-server.exe'`, `-ModelPath
  'models\Nail-Qwen4-35B-A3B\UD-Q4_K_M\Nail-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'`,
  `-ExpertsHostOverride ''`, `-Port 8090`, `-NPredict 16`, `-TurnPredict 200`, `-PlanOnly`. Prepends winlibs to
  PATH and sets `PYTHONIOENCODING=utf-8`.
- **Server lifecycle**: preflight all four GPU programs -> exit 2; calls `serve.ps1 q4 -ModelPath ... -Ctx ...
  -Devices ... -Bin ... -DryRun 6>&1 | ForEach-Object { "$_" }`; parses `$env:` lines and `& '` command;
  tokenizes with the same regex, drops only `&` (`Select-Object -Skip 1`), keeps the binary in the token list;
  `-AddArgs` replaces existing flags or appends; forces `--port $Port` (comment: 8080 is taken by another program
  on this machine); adds `GGML_VK_MEM_REPORT=1` to plan env and optional `LLAMA_VK_EXPERTS_HOST`/`-EnvExtra`;
  saves/restores env. Starts `memwatch_epoch.ps1` via hidden PowerShell; runs `python
  build_logs/nail-report/repro.py --out build_logs/nail-report/runs/<Name> --seq ... --port ... --n-predict ...
  --turn-predict ... [--fail-file <GGML_VK_ALLOC_FAIL_FILE>] -- @tok`; stops memwatch in `finally`, aggregates
  memory CSV, `rg` filters `server.log` for allocation/failure lines.
- **Prompts and checks**: via `repro.py` sequence (synthetic prompts/agent turns); no correctness checks.
- **Outputs**: `build_logs/nail-report/runs/<Name>/{server.log, result.json, mem.csv, mem.stop}`; console peaks
  and filtered log lines.
- **Run comparison**: none.
- **Hidden couplings**: `serve.ps1`, `repro.py`, `memwatch_epoch.ps1` by path; Nail model default path; fixed
  port 8090; plan tokenizer keeps binary in `$tok` and passes `-- @tok` (repro.py strips the leading `--`);
  `GGML_VK_ALLOC_FAIL_FILE` debug hook.
- **Traps**: `--` / token index differences vs `readme_run.ps1`; fail-file cleanup must happen even on error
  (done in `repro.py`); long graceful stop; env restore; `powershell` vs `pwsh`.
- **Fate**: **merge into `scripts/lab`** using the shared serve-plan parser and run-record env/memory capture;
  `repro.py` provides a useful failure-injection request mode.

### `build_logs/nail-report/repro.py`

Python 3; 172 lines; modified 2026-12-20.

- **Purpose**: V174 request-sequence engine for the server command given after `--`: synthetic token counts,
  `short`, `gen`, growing `agentN`/`turnM`/`retry` conversations with `cache_prompt`, `failon`/`failoff` file
  switches, `sleepS`, `health`; records status/timings/errors, per-request epoch times, server log byte ranges,
  server liveness and exit code. Used by V174 and `repro.ps1`.
- **Interface**: `--out <dir>` (required), `--seq '74000,short'`, `--n-predict 16`, `--port 8090`,
  `--load-timeout 900.0`, `--fail-file ''`, `--turn-predict 200`, `cmd ...` (REMAINDER; strips leading `--`).
  Inherits env; records `GGML_*`/`LLAMA_*` env in `result.json`.
- **Server lifecycle**: checks port free with `socket.connect_ex` (exits if taken); `bench2.start_server(cmd,
  out/server.log, None)`; `bench2.wait_health(..., timeout=load_timeout, poll=2.0)`; requests with timeout
  3600 s via `/v1/chat/completions` (temperature 0, seed 42, `cache_prompt`, `ignore_eos`,
  `chat_template_kwargs {terse: False, enable_thinking: False}`); `bench2.extract_timings()` for metrics;
  breaks when the process dies (`r.alive`); `finally`: removes fail-file, `bench2.stop_server(proc, timeout=180.0)`,
  writes `result.json` with `exit_code`.
- **Prompts and checks**: `agentN` builds a conversation with `bench2.syn_token_estimate(N, 3.9)` under a
  `## TASK ... ## CONTEXT ... ## QUESTION` header; `turnM` appends a tool-result user turn; number items send
  the bench2 prompt template; `short` = "Reply with the single word OK."; `gen` = long story 256 tokens with
  `ignore_eos`; `retry` resends the same conversation; `failon`/`failoff` create/remove `--fail-file`; `sleepS`;
  `health`. No answer checks.
- **Outputs**: `<out>/server.log`, `<out>/result.json` (`cmd`, `env` filtered to GGML_/LLAMA_, `load_s`,
  `requests[]` each with item, status, wall_s, timings, error body, t0/t1 epoch, log byte range, alive,
  content, exit_code); stdout `REQ {...}` lines.
- **Run comparison**: none.
- **Hidden couplings**: imports `scripts/bench2`; server command from `repro.ps1` tokenization; port 8090;
  fail-file protocol for `GGML_VK_ALLOC_FAIL_FILE`; log byte-range mapping assumes the server log is the only
  writer.
- **Traps**: port check uses connect (not bind); `bench2.stop_server(timeout=180)` is a long graceful window for
  a failing server; fail-file removal in `finally`; HTTPError bodies are recorded, not raised; `command` after
  `--` parsing; no `time.sleep` between requests unless `sleepS` in the sequence; memory sampler must be stopped
  after python exits.
- **Fate**: **merge into `scripts/lab`** as a server-runner mode (failure injection / agent turns / health steps)
  used by V174 and the long-run robustness work (stage 2.6).

### `build_logs/deferred-1220/queue_q38.ps1`

PowerShell; 26 lines; modified 2026-12-20.

- **Purpose**: DEFERRED 2026-12-20 Qwen3.8 rows: (1) q4_0/q8_0 KV against upstream with the D171 method via
  `ppl.ps1`; (2) `-np 2` with ngram-v2 alone and next to MTP via `run.py` + `np2.py`. Used by D171.
- **Interface**: `-Only 'kld,np2'`.
- **Server lifecycle**: none directly; `ppl.ps1` and `run.py`/`np2.py` do preflight/start/stop; env vars
  `D169_MODEL`, `D169_TAG='q38np1_'`, `D169_EDIT_ONLY=1`, `D169_REF_PREFIX='q38np1_'` set and removed around the
  calls.
- **Prompts and checks**: wikitext-2 KLD via `ppl.ps1`; S1 edit tasks via `run.py`/`np2.py` (one-slot reference
  `q38np1_v2/v2both3.json` then two-slot compare).
- **Outputs**: `build_logs/d171-quality/q38kv_*.log`, `q38kv.kld` (deleted after the KLD block); `build_logs/d169-ngram/q38np1_*`,
  `np2_*`; console filtered lines.
- **Run comparison**: KLD values printed; `np2.py` compares texts; no summary file.
- **Hidden couplings**: model path Qwen3.8 Q4_K_M, calls `ppl.ps1`, `run.py`, `np2.py`; fixed names `q38kv*`,
  `q38np1_`; deletes the 12 GiB base right after use (cannot re-compare later without rerunning upstream base).
- **Traps**: no `$ErrorActionPreference` set (default Continue); base file deleted; env removal; KLD block runs
  before np2 block, both optional via `-Only`.
- **Fate**: **drop** after `scripts/lab` has the KLD matrix and `np2` concurrency lane; its cells are one-off
  DEFERRED rows.

### `build_logs/deferred-1220/onecard_s1.ps1`

PowerShell; 31 lines; modified 2026-12-20.

- **Purpose**: D169 section 12 row: run the S1 edit+prose tasks on the one-card `serve.ps1` plan (experts in RAM)
  with each drafter, taking plan env and ubatch/context from `serve.ps1 -DryRun`; used by D169.
- **Interface**: `-Preset q6` (`q4|q6`), `-Variants 'plain,v2,mtp,v2both2,v2both'`, `-Tag 'oc1_'`,
  `-Devices 'Vulkan0'`.
- **Server lifecycle**: per variant: checks `Get-Process llama-server` -> exit 1; calls `serve.ps1 -Model ...
  -Devices ... -DryRun` (plus `-Mtp` if variant matches `mtp|both`); parses `$env:` lines and plan note/plan
  lines; extracts `-ub` and `-c` from the command with `'-ub' '(\d+)'|-ub (\d+)` (defaults 4096 / 98304); sets
  `D169_MODEL`, `D169_DEV`, `D169_TS='1'`, `D169_TAG`, `D169_EXTRA="-c $ctx -b $ub -ub $ub"`; runs `python -I
  build_logs/d169-ngram/run.py $v` (run.py starts/stops the server); restores serve plan env and removes D169_*
  vars. Run.py's own `-c 32768` is overridden by `D169_EXTRA` (later argument wins).
- **Prompts and checks**: S1 edit+prose (14 tasks) via `run.py`; no answer checks in the wrapper.
- **Outputs**: `build_logs/d169-ngram/<tag><variants>.json`, `steps_*`, server logs; console tps/error lines.
- **Run comparison**: none (JSONs compared offline).
- **Hidden couplings**: `serve.ps1`, `run.py`, hard-coded model map q4/q6, `D169_*` env protocol, plan regex;
  `python` from PATH.
- **Traps**: variant-to-MTP heuristic `$v -match 'mtp|both'`; env save/restore; native stderr stringified;
  fixed tag/prefix; process check only llama-server.
- **Fate**: **merge** the "lane from serve plan" part into `scripts/lab`; drop once lane configs cover the
  one-card plans.

### `build_logs/d165-decode/s1_ngram.py`

Python 3; 122 lines; modified 2026-12-16.

- **Purpose**: D165 S1: ngram-mod alone and with MTP on agent-style edit tasks (rewrite a repo file with a small
  change) and plain prompts, greedy; writes texts/timings; also the prompt source for `d169-ngram/run.py`,
  `np2.py`, `zero_draft.py` and (copied) `d166-quality/prompts.py`. Used by D165 and R173 (`S1_BIN`/`S1_DEV`).
- **Interface**: `python -I s1_ngram.py VARIANT [...]`; variants: `plain`, `mtp`, `ngram`, `both`, `ngram3`,
  `mtp3`, `both3`, `v2`. Env: `S1_MODEL` (default Qwen4 Q4 shard 1), `S1_TAG`, `S1_EDIT_ONLY=1`, `S1_BIN`
  (default `build-vulkan-gcc16/bin/llama-server.exe`), `S1_DEV` (default `Vulkan1,Vulkan0`).
- **Server lifecycle**: fixed port 18093; sets `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`; command: binary, `-m`,
  `-c 32768 -fa on -ctk f8_e4m3 -ctv f8_e4m3 -ngl 999 -dev ... -sm layer -ts 5,5 -b 8192 -ub 1024 -t 8 -np 1
  -fit off --jinja --cache-ram 0 --host 127.0.0.1 --port 18093`, variant args; `bench2.start_server` with log
  `s1_<TAG><variant>.server.log`; `wait_health(..., 300)`; warm-up chat "Hi"; requests timeout 900 s;
  `bench2.stop_server` in `finally`; `time.sleep(3)`.
- **Prompts and checks**: `EDIT` (8): `py_hints` (h1_compare.py), `py_rename` (agree_pair.py), `c_comment`
  (ggml-alloc.c lines 1043-1097), `json_add` (configs/bench/sessions.json), `ps_param` (envab.ps1), `md_fix`
  (D165 note lines 1144-1175), `turn2_code` (two-turn chat embedding m5_sizes.py), `ru_edit` (Russian typo
  text); max_tokens 1500. `PLAIN` (6): `ru_story`, `ru_explain`, `ru_list`, `en_math`, `en_essay`, `code_cpp`;
  max_tokens 400. Greedy chat without thinking (temperature 0, seed 42). No answer check; output texts written
  to JSON.
- **Outputs**: `s1_<TAG><variant>.json` (`key -> {text, n, ms, acc, draft, tps}`), `s1_<TAG><variant>.server.log`,
  console line per task.
- **Run comparison**: none inside (`s1_textdiff.py`, `s1_sum.py`, `agree_pair.py` offline).
- **Hidden couplings**: reads repository files at import for prompts:
  `build_logs/d165-decode/h1_compare.py`, `agree_pair.py`, `envab.ps1`, `m5_sizes.py`,
  `ggml/src/ggml-alloc.c` (lines 1043-1097), `configs/bench/sessions.json`,
  `docs/research/experiments/D165_decode_research_plan.md` (lines 1144-1175); those line ranges and contents
  drift unless prompts are frozen; imports `bench2`; port 18093; model/binary defaults.
- **Traps**: embedded mutable repo files/lines; `python -I` + explicit `sys.path`; UTF-8 Russian prompts; fixed
  port; 3 s settle; ROCm needs `S1_BIN`/`S1_DEV` (it does not clear the Vulkan env for ROCm, harmless).
- **Fate**: **prompts move to `configs/lab/prompts/`** (frozen copies); script itself **dropped** in favour of
  the generic chat-batch runner with a variant config.

### `build_logs/d165-decode/m3_lang.py`

Python 3; 88 lines; modified 2026-12-12.

- **Purpose**: D165 M3: draft acceptance with reduced MTP draft vocabulary K (0 = full head) on 4 prompts; checks
  texts identical for every K. Used by D165; its `PROMPTS` are the base of `m6_agree.py` and
  `d166-quality/prompts.py`.
- **Interface**: `python m3_lang.py K [...]` (ints). Env: `LLAMA_MTP_DRAFT_VOCAB` set to K when K > 0, removed
  when K = 0, restored afterwards; sets `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`.
- **Server lifecycle**: fixed port 8093; hard-coded `build-vulkan-gcc16/bin/llama-server.exe`; `-c 16384 -fa on
  -ctk f8_e4m3 -ctv f8_e4m3 -ngl 999 -dev Vulkan1,Vulkan0 -sm layer -ts 5,5 -b 8192 -ub 1024 -t 8 -np 1 -fit off
  --jinja --host 127.0.0.1 --port 8093 --spec-type draft-mtp --spec-draft-n-max 2`; `bench2.start_server` ->
  `wait_health(..., 300)` -> warm-up "Hi" -> four prompts (timeout 600 s) -> `bench2.stop_server`; `time.sleep(3)`.
- **Prompts and checks**: four inline prompts: `ru_essay` (Russian, ~30 words), `ru_tech` (Russian, ~30 words),
  `code` (English LRU/TTL module), `en` (English CPU branch predictor); max_tokens 400, temperature 0, seed 42,
  no thinking. Each K records acceptance/draft, %, tps, token count and sha256[:12] of text; prints table and
  `TEXT SAME FOR ALL K` or `TEXT DIFFERS`.
- **Outputs**: `m3_lang_k<K>.server.log`; stdout only (no JSON results).
- **Run comparison**: text hash equality across K; acceptance/tps printed.
- **Hidden couplings**: hard-coded model/binary/port/server args; imports `bench2`; duplicate result keys for
  repeated K use `#i` suffix; no JSON.
- **Traps**: K=0 must pop the env var, not set "0"; no results file for later analysis; fixed model.
- **Fate**: **prompts into P52 data**; script **dropped** (generic runner covers it).

### `build_logs/d166-quality/texts.py`

Python 3; 175 lines; modified 2026-12-14.

- **Purpose**: D166 blocks C/D: generated texts per server mode (plain, ngram, MTP, both) and placement on
  serve.ps1 plans (block C greedy, block D sampled Russian), storing texts, tokens, decode time, acceptance;
  resumable (skip finished JSON, stop-file regex). Used by D166; imported as `texts` by `lang_tok.py`.
- **Interface**: `python -I texts.py RUN [...]`, `--list`. `RUNS` dict has 36 entries (q4/q6/q38 2-card/1-card and
  `m` MTP plans, plain/ngram/mtp/both; `D_*` sampled RU vs upstream; `D2_*` extra seeds; `D3_*` LOOP 40 seeds).
  Plan definitions are `build_logs/d166-quality/plans/<plan>.json` (produced by `plan.ps1` from `serve.ps1
  -DryRun`/`serve_force_mtp.ps1`); special `up:<model>` plans use the upstream binary with `-ot` for Q4/Q6.
  Env: `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` plus plan env; saves/restores env keys; reads
  `texts_stop.txt` (regex of runs to hold back).
- **Server lifecycle**: port 18093; binary `build-vulkan-gcc16/bin/llama-server.exe` or
  `../llama.cpp-upstream/build-vulkan/bin/llama-server.exe`; command from plan JSON model/args + `--host
  127.0.0.1 --port 18093` + spec flags (`ngram-mod`, `draft-mtp`, `ngram-mod,draft-mtp`); `bench2.start_server`
  -> `wait_health(..., 600)` -> warm-up "Hi" -> requests timeout 1200 s -> `bench2.stop_server`; `time.sleep(3)`.
  No in-file process preflight (done by `run_cd.ps1`/callers).
- **Prompts and checks**: `prompts.load()` sets:
  - `P52` (52 prompts, 400 tokens), `L2` (2 prompts, 200 tokens), `E8` (8 tasks, 1500 tokens) for greedy runs;
  - `RU` = `RU_KEYS(P52)` (24 keys), seeds 1..3 or 1..2 for sampled `D_*` (temperature 0.7, top_p 0.8, top_k 20,
    min_p 0, enable_thinking False);
  - `LOOP` = `ru_x2`, `ru_x9`, seeds 100..139 for `D3_*`.
  No answer check; texts stored.
- **Outputs**: `build_logs/d166-quality/texts/<run>.json` (`cmd`, `env`, `items` with `text,n,ms,acc,draft`,
  `wall_s`), `<run>.server.log`; console summary.
- **Run comparison**: none here (`texts_sum.py`, `lang_tok.py` offline).
- **Hidden couplings**: imports `scripts/bench2` and `prompts`; plan JSON schema and `plans/` dir; hard-coded
  upstream binary; port 18093; `texts_stop.txt`; JSON existence is the resume marker; plan filenames baked into
  `RUNS` (`q4_2_mtp`, `q38_2`, etc.).
- **Traps**: `utf-8-sig` for PS 5.1 plan JSON; `env.update(p["env"])`; upstream `-ot` exceptions; seeds differ per
  run (D_q38 has 2 seeds); sampling body adds `min_p: 0.0`; plan's `n_draft` chooses MTP depth; 3 s settle.
- **Fate**: **merge into `scripts/lab`** as the chat-batch runner + plan input + resume; `RUNS` becomes lane
  configs.

### `build_logs/d166-quality/prompts.py`

Python 3; 128 lines; modified 2026-12-14.

- **Purpose**: defines D166 prompt sets P52/E8/L2 and freezes them in `prompts.json` on first use; exports
  `RU_KEYS`. Used by `texts.py` and (through `texts.py`) `lang_tok.py`; referenced by D166.
- **Interface**: imported as a module; `load()` returns `{"P52", "E8", "L2"}` in format `key -> [[role, content],
  ...]`; writes `build_logs/d166-quality/prompts.json` if missing or if `L2` is missing (the file has 145,999 bytes,
  keys P52=52, E8=8, L2=2). `_p52()` reads `m3_lang.py` with `ast.literal_eval`, adds 8 inline prompts and 40
  generated ones; `_e8()` copies the 8 S1 edit tasks and embeds repo files by line slices; `_l2()` reads
  wikitext-2 test raw and embeds 5 code-word needles (`maple-417`, `harbor-962`, `lantern-305`, `quartz-748`,
  `falcon-129`) at depths 5/30/55/80/95% into `long_6k` (~26 KB) and `long_24k` (~96 KB); `RU_KEYS` selects
  `k.startswith("ru_")` or `math_x0/x2/x4` (24 keys).
- **Server lifecycle**: none.
- **Prompts and checks**: definition only; no checks.
- **Outputs**: side effect: creates/updates `prompts.json`.
- **Run comparison**: none.
- **Hidden couplings**: reads `m3_lang.py`; embeds `h1_compare.py`, `agree_pair.py`, `envab.ps1`, `m5_sizes.py`,
  `configs/bench/sessions.json`, `ggml/src/ggml-alloc.c` (line range), `D165_decode_research_plan.md` (line range),
  wikitext-2 raw file; writes next to itself.
- **Traps**: if `prompts.json` is deleted, regeneration uses current repo files/lines and changes E8/L2; `load()`
  has a write side effect; the frozen file makes runs reproducible only while kept.
- **Fate**: **merge into `scripts/lab`** — P52/E8/L2 become JSON data files under `configs/lab/prompts/`; keep the
  freeze/generation logic as a data-building script.

### `build_logs/r172-rocm/gtl.py`, `vtl.py`, `timeline.py`

Python 3; 90, 62 and 37 lines; modified 2026-12-17.

- **Purpose**: pure log parsers called by `run1.ps1` (R172) when the matching timing env was set:
  - `gtl.py`: `GGML_TRACE_CUDA_TIMELINE=1` (D149) lines `GGML_TIMELINE graph dev=... nodes=... h_begin=...
    h_end=... g_start=... g_end=... [k_start=... k_end=...]`; medians per device for graphs with >= `min_nodes`
    (default 1000): host launch, start delay, run, token period, second-device handoff, tail gap, plus optional
    stamp-kernel timings.
  - `vtl.py`: `GGML_VK_TIMELINE=1` (D165) lines `vk_timeline: dev=... nodes=... host_begin=... host_end=...
    gpu_begin=... gpu_end=...`; per-device medians of host call, GPU start after call, run; small graphs summary;
    handoff/tail/period.
  - `timeline.py`: `LLAMA_DECODE_TIMELINE=1` (D145) lines `decode timeline period=... call=... sync_wait=...
    other=... ms` for one or more logs; drops periods >= 2x median (prompt/request boundaries), prints
    mean/median/p10/p90 of each field.
- **Interface**: `python <script> <server.log> [min_nodes]` (`timeline.py` takes one or more logs); no env, no
  file output.
- **Server lifecycle**: none (log analysis only).
- **Prompts and checks**: none.
- **Outputs**: stdout text only.
- **Run comparison**: none.
- **Hidden couplings**: regexes tied to specific debug log line formats emitted by instrumented builds;
  `min_nodes` heuristic; called from `run1.ps1` by relative path; steady-state filter `period < 2 * median`.
- **Traps**: silent zero matches when the log format changes; only useful with the matching timing env enabled;
  no structured output; microsecond-to-ms conversions fixed in code.
- **Fate**: **merge into `scripts/lab`** as log-report helpers (or keep as small scripts called by the report
  command); not runners.

### `build_logs/deferred-1220/lang_tok.py`

Python 3; 596 lines; modified 2026-12-20.

- **Purpose**: compares foreign-script probability mass in sampled Russian answers (fork vs upstream, Qwen4 and
  Qwen3.8), with token classification, UTF-8 fragment handling, code-fence exclusion, paired bootstrap, and a
  `--selftest`. Used by D166 (block D analysis) and DEFERRED; `lang_tok.py` is named in D166.
- **Interface**: `python -I lang_tok.py RUN [...]` where `RUN` is one of `fork_q4`, `up_q4`, `fork_q38`, `up_q38`
  (mapped to D166 plan keys `q4_2`, `up:q4`, `q38_2`, `up:q38`); `--seeds 4` (seeds 1..N), `--top 10`,
  `--force` (rerun existing), `--selftest`. Imports `build_logs/d166-quality/texts.py` as `texts` after
  `sys.path.insert`, uses `texts.P.FROZEN`, `texts.P.RU_KEYS`, `texts.R`, `texts.server_cmd`, `texts.chat`,
  `texts.bench2`, `texts.PORT`; `sys.dont_write_bytecode = True`; `os.chdir(ROOT)`. Sampling fixed in `SAMPLING`:
  temperature 0.7, top_p 0.8, top_k 20, min_p 0, max_tokens 400, enable_thinking False, logprobs True,
  post_sampling_probs False; per-request `top_logprobs = args.top`.
- **Server lifecycle**: `ensure_server_idle(texts.PORT)` (365): on Windows `tasklist /FI IMAGENAME eq
  llama-server.exe` and, if free, binds `127.0.0.1:port` with `SO_EXCLUSIVEADDRUSE` (fails closed if a process or
  port is taken; no GPU discovery); reads plan via `texts.server_cmd`; saves/restores only the plan env keys;
  `bench2.start_server(cmd, log, sys.stdout)`; `wait_health(..., timeout=600)`; warm-up `texts.chat([("user",
  "Hi")], 16)`; requests timeout 1200 s; `stop_gracefully()` (390): waits for health before one CTRL_BREAK
  (server installs its handler just after ready, sleeps 1 s), then polls exit without force-kill, calling
  `bench2.stop_server` only after the process has exited (because that function may force-kill); restores env;
  `time.sleep(3)`. `run_one()` skips an existing result JSON unless `--force`, warning if top/seeds differ.
- **Prompts and checks**: frozen P52 in `d166-quality/prompts.json`; RU_KEYS = 24 prompts; seeds 1..N (default 4),
  so 96 answers per run. No correctness check; analysis per response (`analyze_response`): maps token bytes to
  scripts `cyrillic/latin/cjk/other/neutral`, tracks unresolved UTF-8 candidate mass, drops tokens inside
  fenced code blocks (`code_ranges`), sums unrenormalized pre-sampling probability mass of the top-k candidates
  per position, counts chosen classes and thresholds (>=0.01, >=0.05), checks reconstructed text equals message
  content, keeps up to 50 high-CJK positions. `compare()` matches prompt/seed pairs between fork and upstream
  (same top/sampling) and prints token-weighted mean CJK mass ratio, difference, and paired answer bootstrap
  95% CI (2000 resamples, `random.Random(20261220)`). `--selftest` runs 20+ assertions on classification,
  UTF-8 bytes, code fences, malformed logprobs and bootstrap.
- **Outputs**: atomic per-run JSON `build_logs/deferred-1220/lang_tok/<run>.json` via temp file + `os.replace`
  (`save_result`, 431; includes prompts, items, sampling, command, env) and `<run>.server.log`; console summary
  and comparison.
- **Run comparison**: paired bootstrap of CJK mass difference, ratio, thresholds, content/logprob consistency;
  no answer hash.
- **Hidden couplings**: imports `build_logs/d166-quality/texts.py` (plans/prompts/port), so it needs D166's
  `plans/*.json` and `prompts.json`; `RUNS` map hard-coded; `os.chdir(ROOT)`; Windows tasklist branch; port 18093.
- **Traps**: avoids `__pycache__` in build_logs; `stop_gracefully` protects loading server from force-kill;
  port bind check uses exclusive address; malformed logprobs raise ValueError (treated as error); saves skip
  reruns; code fences count as skipped; partial UTF-8 handling; response `predicted_n` vs logprob entry count
  may differ (stop/special tokens).
- **Fate**: **merge into `scripts/lab`** as the language/logprob analysis block with its selftest; retain the
  strict server-idle/graceful-stop helpers as the toolkit's preferred lifecycle for long GPU jobs.

### `build_logs/rdna-boosts-pr/zero_draft.py`

Python 3; 114 lines; modified 2026-12-21.

- **Purpose**: checks whether arming the deep replay (ngram-v2, `n_rs_seq` 63) changes arithmetic with **zero
  drafts**: compares arm `--spec-type none` with `--spec-type ngram-v2 --spec-ngram-v2-n-match 256` (no match
  possible) on greedy texts and chosen-token logprob hashes. Used by D169 section 17 (and the rdna-boosts PR
  review).
- **Interface**: `python -I zero_draft.py BACKEND MODEL [UB]`: `BACKEND` `vk|rocm`, `MODEL` `q38|q4`, `UB`
  default 64. Env: `ZD_ENV` (`K=V;K=V` applied to both arms), `ZD_TAG` (output suffix), `ZD_KEYS` (comma subset
  of `ru_list,en_math,py_hints,ru_edit`), `ZD_ARMS=v2` (second arm becomes real `ngram-v2` defaults instead of
  `--spec-ngram-v2-n-match 256`). Models: q38 = Qwen3.8-27B-UD-Q4_K_M, q4 = Qwen4 Q4 shard 1; binaries:
  `build-vulkan-gcc16/bin/llama-server.exe` or `build-rocm102/bin/llama-server.exe`; devices `Vulkan1,Vulkan0`
  or `ROCm1,ROCm0`.
- **Server lifecycle**: port 18095; sets `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` for `vk` only; command: binary,
  `-m`, `-c 16384 -fa on -ngl 999 -dev DEV -sm layer -ts 5,5 -b 8192 -ub UB -t 8 -np 1 -fit off --jinja
  --cache-ram 0 --host 127.0.0.1 --port 18095`, arm spec args; `bench2.start_server` -> `wait_health(...,
  timeout=600)` -> warm-up chat "Hi" (8 tokens) -> 4 requests (max_tokens 128, temperature 0, seed 42,
  `logprobs: True`, `top_logprobs: 1`, enable_thinking False, timeout 900 s); HTTPError caught per request and
  stored as `text`/`lp` = `http<code>`; `bench2.stop_server(proc)` in `finally`; `time.sleep(3)` between arms.
- **Prompts and checks**: execs `s1_ngram.py` slice for `EDIT`/`PLAIN`; `KEYS = [("plain","ru_list"),
  ("plain","en_math"), ("edit","py_hints"), ("edit","ru_edit")]`; prints per arm and prompt: `prompt_n`,
  `draft_n`, `text` hash (sha256 of content, first 12 hex), `lp` hash (sha256 of JSON list of
  `(token, logprob)` pairs, first 12 hex). After both arms: counts equal texts/logprobs; for each prompt with
  differing logprob hash prints differing positions count, first differing index, max `|dlogprob|` over
  positions where token names match; prints summary line `== <backend> <model> ub <UB><TAG> <ZD_ENV>: text equal
  X/4, logprobs equal Y/4`.
- **Outputs**: `zd_<backend>_<model>_ub<UB><TAG>_<arm>.server.log` and
  `zd_<backend>_<model>_ub<UB><TAG>.json` (hashes/timings without `lps`) in `build_logs/rdna-boosts-pr/`.
- **Run comparison**: text hash equality; logprob hash equality; first differing position and max absolute
  logprob delta for same-token positions; no numeric tolerance.
- **Hidden couplings**: execs `s1_ngram.py` source slice; imports `bench2`; hard-coded model/binary/device maps;
  port 18095; outputs next to the script; env `ZD_ENV` applied in-process without save/restore.
- **Traps**: `top_logprobs: 1` (one candidate per token) vs `zero_draft` invariant; `n-match 256` forces zero
  drafts; catches HTTP errors as data; `lps` not saved to JSON; ROCm arm does not set the Vulkan env; 3 s settle.
- **Fate**: **merge into `scripts/lab`** as the zero-draft gate/comparison block (stage 3.2); prompts come from
  the lab prompt data files; keep its hash/first-divergence/max-delta code as the compare API.

### `build_logs/silu-mul-bitwise/umb.cpp`

C++ (C++17), standalone; 124 lines (CRLF); modified 2026-12-21.

- **Purpose**: bitwise check of the Vulkan `UNARY+MUL` fusion: runs the same `unary(a) * b` graph fused (only
  MUL is an output) and unfused (UNARY is also an output, so `ggml_can_fuse_subgraph` refuses) on a Vulkan
  backend device; prints mismatches per case. Used by D169 section 17.
- **Interface**: `umb.exe [device]` (device index, default 0). No environment. Includes `ggml.h`,
  `ggml-alloc.h`, `ggml-backend.h`, `ggml-vulkan.h`; D169 records that it was linked against static
  `build-vulkan-gcc16` libraries with `-flto` (not part of CMake).
- **Server lifecycle**: none; `ggml_backend_vk_init(dev)` (Vulkan only, single device), allocates tensors in a
  backend buffer, computes graph, frees buffer/context/backend. No process preflight (short direct kernel test).
- **Prompts and checks**: deterministic random inputs (shape 128x48x64, seed 1234; A normal(0,3) with every 7th
  value uniform(-40,40); B normal(0,1)); ops SILU/SIGMOID/SOFTPLUS/GELU x types F32/F16 x operand swap 0/1 = 16
  cases. For each case compares raw float bits of fused vs unfused output: `mismatches / n`, `max_bits_delta`
  (raw uint32 difference), first mismatch index and values.
- **Outputs**: stdout only (`<op> <type> swap=<0|1> mismatches X / Y max_bits_delta D ...`, final `cases with
  mismatches: N`); exit code 0 even when mismatches exist.
- **Run comparison**: exact bitwise comparison; ULP reported as raw bit difference.
- **Hidden couplings**: hard-coded shape/seed/ops; includes `ggml-vulkan.h` (Vulkan-specific); manual compile/link
  against the build tree; CRLF file; relies on ggml's fusion heuristic (keeping UNARY as output blocks fusion);
  `fflush`/stdout parsing needed for failures.
- **Traps**: must parse `cases with mismatches: 0`, exit code is always 0; single device per process; f16 inputs
  rounded on host and outputs read as f16; only 4 unary ops/SILU etc.; not in any CMake target.
- **Fate**: **generalize into a test target / `test-backend-ops` mode** (stage 3.1) that runs every backend
  fusion against the same ops unfused on the same devices; drop the standalone file afterwards.

### `build_logs/d164-fp8/ab.ps1`

PowerShell; 27 lines; modified 2026-12-11.

- **Purpose**: D164 A/B of llama-server binaries on the D162 answers harness (no memwatch), alternating runs
  (used by D165 method: "alternate binaries or env with ab.ps1"). Used by D165 notes.
- **Interface**: `-Name`, `-Dev 'Vulkan2,Vulkan0'`, `-Ts '5,5'`, `-Model` (default Qwen4 Q4 shard 1), `-Levels
  '1,3'`, `-Kv f8_e4m3`, `-Spec none`, `-SpecN '2'`, `-Env 'GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1'`, `-Extra
  '--jinja -fit off -t 8'`, `-Bins 'before=...,after=...,before=...,after=...'` (default paths point to
  `build_logs/d164-fp8/bin_before/llama-server.exe` and `build-vulkan-gcc16/bin/llama-server.exe`, two pairs).
  Prepends `D:\GitHub\toolchains\winlibs-ucrt\mingw64\bin` to PATH (stale absolute path), sets
  `PYTHONIOENCODING=utf-8`, `LLAMA_ARG_THREADS=8`, applies `-Env` pairs (no save/restore).
- **Server lifecycle**: preflight all four GPU programs -> exit 2; calls `python build_logs/d147-iq4xs/
  answers_generic.py --series d164_<Name> ... <Bins>`; answers_generic checks processes per binary and bench2
  runs the server; tee log `build_logs/d164-fp8/ab/<Name>.out.log`; prints parsed `level_done` lines and lists
  run directories.
- **Prompts and checks**: via `answers_generic.py`: bench2 L1/L3 synthetic prompts + record questions.
- **Outputs**: run dirs `build_logs/d147-iq4xs/d164_<Name>/...`; log `build_logs/d164-fp8/ab/<Name>.out.log`;
  console.
- **Run comparison**: none scripted; repeated `before`/`after` entries in `-Bins` are the ABBA schedule; hashes
  printed by `answers_generic`.
- **Hidden couplings**: absolute `D:\GitHub\...` PATH and default `bin_before` path are stale for the current
  checkout; calls `answers_generic.py` by relative path; env not restored; fixed bench flags.
- **Traps**: stale absolute D: paths; environment leaks into the terminal; regex event parsing; `-Extra` default
  sets `-t 8` while server defaults may differ; no memwatch.
- **Fate**: **drop** (its ABBA binary-list idea is subsumed by the new A/B runner; use `scripts/lab/env.ps1` for
  PATH).

### `build_logs/d160-single-gpu/run.ps1`

PowerShell; 53 lines (CRLF); modified 2026-12-10.

- **Purpose**: D160 single-GPU answers harness (bench2 levels + record checks) with memory sampling; forces KV
  attention in RAM (D158), experts in RAM (D159) and the VRAM expert cache. Used by D160.
- **Interface**: `-Name`, `-Dev 'Vulkan2'`, `-Model q4` (`q6` else), `-Levels '1,3'`, `-Env ''`, `-Extra
  '-b 4096 -ub 4096'`, `-HostRe ''`, `-DiskRe ''`, `-Slots '64'` (defaults).
- **Server lifecycle**: `Set-Location 'D:\GitHub\llama.cpp-with-GUI'` and PATH
  `'D:\GitHub\toolchains\winlibs-ucrt\mingw64\bin'` (stale absolute paths); preflight all four GPU programs ->
  exit 2; sets `PYTHONIOENCODING=utf-8`, `LLAMA_ARG_THREADS=8`, `LLAMA_PLE_STREAM=1`,
  `LLAMA_NO_INPUT_OFFLOAD=1`, `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, `LLAMA_VK_KV_HOST_LAYERS=10`,
  `LLAMA_VK_KV_HOST_DIRECT=1`, `GGML_VK_EXPERT_CACHE_SLOTS`, optional `LLAMA_VK_EXPERTS_HOST`/`_DISK`; starts
  `memwatch.ps1` via hidden `powershell`; sleeps 3 s; runs `python build_logs/d147-iq4xs/answers_generic.py
  --series d160sg_<Name> --levels ... --spec none --kv f8_e4m3 --dev ... --ts 1 --model ... --server-extra
  "-ot per_layer_token_embd=CPU --jinja -fit off <Extra>" vk=build-vulkan-gcc16/bin/llama-server.exe`;
  memwatch stop, memory summary, `rg` of log.
- **Prompts and checks**: via `answers_generic.py` (bench2 synthetic L1/L3 + record checks).
- **Outputs**: `build_logs/d160-single-gpu/mem/<Name>.csv`; run dirs `build_logs/d147-iq4xs/d160sg_<Name>/...`;
  console.
- **Run comparison**: none.
- **Hidden couplings**: stale `D:\GitHub` absolute paths for Set-Location/PATH (broken on the current checkout);
  `answers_generic.py` and `memwatch.ps1` by path; models q4/q6 default; env never restored; `-ot` hard-coded in
  server extra.
- **Traps**: absolute D: path; env leak; memwatch; fixed `--ts 1`; judge by current checkout: do not reuse as is.
- **Fate**: **drop** (superseded by `d162-easy/run.ps1` and `serve.ps1` one-card plans).

## Shared building blocks

| Block | Harnesses that implement it | Best existing implementation to start from | Gaps to close in `scripts/lab` |
| --- | --- | --- | --- |
| Server start, health, stop | `bench2.py` (`start_server`, `wait_health`, `stop_server`, `_windows_job_kill_on_close`); `lang_tok.py` (`ensure_server_idle`, `stop_gracefully`); `repro.py` (`bench2` + port check); all PowerShell preflights | `bench2.start_server` + `wait_health` + `stop_server`; `lang_tok.ensure_server_idle` and `stop_gracefully` for long loads; `scripts/lab/build.ps1:Test-LabBuildIdle` for the process list | one idle check covering all GPU programs (`llama-server`, `llama-bench`, `llama-perplexity`, `test-backend-ops`, `rpc-server`), port bind check, wait-for-health before graceful stop, no force-kill during load, stop at first device-lost/HIP error, leftover-process check |
| Preflight / GPU busy | `bench2.preflight`; `answers_generic.py` (`powershell ... Get-Process`); `d162-easy/run.ps1`, `d171/ppl.ps1`, `d166/run_ppl.ps1`, `d166/run_cd.ps1`, `d160/run.ps1`, `repro.ps1`; `serve.ps1`, `onecard_s1.ps1`; `lang_tok.ensure_server_idle`; `scripts/lab/build.ps1:Test-LabBuildIdle` | `Test-LabBuildIdle` (includes `rpc-server`) + `lang_tok.ensure_server_idle` (port bind) | unify lists (answers_generic misses `llama-perplexity`; serve/onecard miss bench/perplexity); free RAM/port checks; WHEA/Kernel-Power/bugcheck events before run (stage 2.4/2.6) |
| Serve plan -> lane args | `readme_run.ps1`, `onecard_s1.ps1`, `nail-report/repro.ps1`, `d166/plan.ps1` (reads `serve.ps1 -DryRun`); `texts.py:server_cmd` / `run_ppl.ps1` read `plans/*.json` | `readme_run.ps1` flag extraction + `plan.ps1` JSON shape; `serve.ps1` output itself | one parser (or `serve.ps1 -Json`) producing structured env + args; no duplicate-flag last-wins; explicit spec/KV/ctx/ubatch model; hidden `-c` override removed |
| Chat client / HTTP | `bench2.post_completion`; copies in `run.py:post/chat_body`, `np2.py`, `s1_ngram.py:chat`, `m3_lang.py:chat`, `m6_agree.py:chat`, `zero_draft.py:post`, `check.py:ask`, `lang_tok.py:request_chat`, `texts.py:chat`, `repro.py:request` | `bench2.post_completion` + `extract_timings` (chat template, timings); `check.ask` (thinking/budget); `zero_draft.post` (logprobs) | one request function with options for logprobs/top_logprobs/cache_prompt/ignore_eos/thinking/budget; consistent timeouts (900/1200/3600); capture prompt/response |
| Prompt sets / context generation | `bench2.syn_token_estimate`, `repo_snapshot_context`, `build_prompt_text`, `session_turn_text` + `configs/bench/{levels,sessions}.json`; `d166/prompts.py` + `prompts.json`; inline in `s1_ngram.py`, `m3_lang.py`, `m6_agree.py`; record questions in `check.py`/`close_split_k.py`; `repro.py` sequence | `d166/prompts.py` freeze pattern + `bench2` synthetic/session generators | prompt sets as data files under `configs/lab/prompts/` (P52, E8, S1 plain, L2, M3, record questions, bench2 levels/sessions); no source slicing/exec or repo-line embedding; stable prompt IDs |
| A/B interleaving / repeats | `d164-fp8/ab.ps1` (alternating `-Bins`); `close_split_k.py` (`ARMS=("off","on","on","off")`, summary asserts); `zero_draft.py` (two arms sequential, 3 s); `m6_agree.py` (variants sequential); `run1.ps1` (one tag per run) | `close_split_k.py` ABBA + equality assertions; `d164-fp8/ab.ps1` alternating list | one A/B runner: interleave arms per run, max two runs per config (r2), identical conditions check (prompt hash, ctx, KV, env, binary, tuning), refuse mismatched conditions, report deltas |
| Output comparison / hashes | `check.py:save` (prompt/response sha256, correct, JSON); `zero_draft.py` (text/logprob hashes, first divergence, max abs logprob delta); `m6_agree.py:prefix`; `np2.py:compare`; `close_split_k.py:summarize/verify_restored`; `run1.ps1` inline python; `lang_tok.py:compare` | `zero_draft.py` (logprob hash/first-diff/max-delta) + `check.py:save` (response hash and correct) + `close_split_k.py` assertions | one compare API: text hash, logprob hash, first diverging token, max `|dlogprob|`, answer correctness; exact vs tolerance declared (bitwise vs bounded by KLD); store in run record |
| KLD / PPL wrapper | `d171-quality/ppl.ps1`; `d166-quality/run_ppl.ps1`; older `d163-quality/run_ppl.ps1`, `d155-ple-kld/run_ppl.ps1`; matrices `d171-quality/matrix.ps1`, `d166-quality/matrix.ps1`, `d171-quality/rocm_matrix.ps1` (not analysed), `r172-rocm/ub1_matrix.ps1`, `deferred-1220/queue_q38.ps1` | `d171/ppl.ps1` (current flags, ROCm/upstream/fork) + `d166/run_ppl.ps1` (plan input, skip done, skip.txt) | Python KLD block: cached base per model/upstream commit (stage 3.4), resume/skip, no 12 GiB base left behind unless requested, upstream `-ot` rules, ROCm PATH via `env.ps1`, parse KLD lines to structured record |
| Result writing / run record | `bench2.RunWriter`/`update_index` (run.json, jsonl, metrics.csv, summary.md, index.csv/md); JSON dumps in all harnesses; `lang_tok.save_result` (atomic); `repro.py:result.json`; PowerShell Tee/Out-File logs | `bench2.RunWriter` + `lang_tok.save_result` atomic pattern | one record for every run (stage 2.4): timestamp, commit + dirty flag + diff hash, binary hash, driver, model file + size, lane, env, tuning state, clocks/temps before start, WHEA/Kernel-Power/BugCheck since previous; both `bench2` and new runners write it |
| Environment capture / PATH | `scripts/lab/env.ps1` (canonical, profiles cpu/vulkan/rocm); duplicated PATH prepends in `answers_generic.py`, `d162/run.ps1`, `d171/ppl.ps1`, `d166/run_ppl.ps1`, `d166/run_cd.ps1`, `repro.ps1`; stale `D:\GitHub\...` in `d160/run.ps1`, `d164/ab.ps1`; `bench2.runtime_path_prepend`; `serve.ps1` plan env; `repro.py` records `GGML_*`/`LLAMA_*` | `scripts/lab/env.ps1` (dot-source; winlibs, Vulkan SDK, ROCm 10.2 SDK; keeps venv Scripts off PATH) | use `env.ps1` or equivalent resolution everywhere; record full relevant env per run (redacted); stop copying PATH strings; save tokens in run record |
| Memory / GPU sampling | `d160-single-gpu/memwatch.ps1` (relative time), `nail-report/memwatch_epoch.ps1` (epoch time), consumed by `d162/run.ps1`, `d160/run.ps1`, `repro.ps1` | `memwatch_epoch.ps1` (epoch timestamps align with requests) | sampler in lab run record; read only before/around a run, never GPU Engine counters; background job/stop file; map to requests |
| Log analysis | `bench2.watch_progress`, `bench2.parse_mtp_counts`; `r172-rocm/{gtl,vtl,timeline}.py`; `ppl.ps1`/`run_ppl.ps1` filtered grep; `run1.ps1` VKCOUNT grouping; `server.log` greps in `d162/run.ps1` | `r172-rocm/{gtl,vtl,timeline}.py` patterns and `bench2.watch_progress` | keep timeline summaries as lab report helpers; structured parse of server log for errors/device-lost/acceptance; no ad-hoc inline python parsing of JSON |
| Matrix orchestration / resume | `d171-quality/matrix.ps1`, `d166-quality/matrix.ps1`, `d166-quality/run_cd.ps1`, `d171-quality/rocm_matrix.ps1`, `r172-rocm/ub1_matrix.ps1`, `deferred-1220/queue_q38.ps1`, `onecard_s1.ps1` | `d166-quality/run_ppl.ps1` skip marker + skip.txt; `texts.py` skip existing JSON (cell = result file) | resumable matrix config (cell -> result file/record); preflight before start; stop on device-lost/HIP error or new WHEA, mark cell interrupted; refuse to start with another server/bench alive or low RAM (stage 2.6) |

Short list for the coordinator: the toolkit needs (1) one lifecycle module
(`bench2.start_server/wait_health/stop_server` + `lang_tok.ensure_server_idle/stop_gracefully`), (2) one serve-plan
parser/lane model (`readme_run.ps1` + `plan.ps1` JSON shape), (3) prompt data files (`d166/prompts.py` freeze
pattern, bench2 synthetic/session generators), (4) one HTTP chat client with logprobs/thinking/cache options
(`bench2.post_completion` + `zero_draft.py` + `check.ask`), (5) one A/B runner (`close_split_k.py` ABBA/asserts +
`d164-fp8/ab.ps1` alternation), (6) one compare/hash module (`zero_draft.py` + `check.py:save`), (7) one KLD
wrapper (`d171/ppl.ps1` + `d166/run_ppl.ps1`), (8) one run record + environment capture (`bench2.RunWriter` +
`scripts/lab/env.ps1` + `memwatch_epoch.ps1`), and (9) resumable matrix configs.

## Prompt sets

| Name | Defined in | Count | Language | Rough length / notes |
| --- | --- | ---: | --- | --- |
| bench2 synthetic levels L0-L6 | `scripts/bench2.py:syn_token_estimate` + `configs/bench/levels.json` | 7 levels | English (code-like vocabulary) | L0 8K ctx / ~4K prompt / 64 decode; L1 16K / ~8K / 128; L2 49K / ~31.7K / 256; L3 98K / ~66.5K / 256; L4 131K / ~97K / 256; L5 200K / ~194.5K / 256; L6 256K / ~254K / 256; template `## TASK ... ## CONTEXT ... ## RESPONSE` |
| bench2 sessions SL1-SL3 | `scripts/bench2.py:session_turn_text` + `configs/bench/sessions.json` | 3 sessions (10 turns each) | English | SL1 32K ctx, ~1K input + 128 decode/turn; SL2 98K, ~2K + 256; SL3 131K, ~4K + 512; growing prompt, `cache_prompt=True` |
| bench2 repo snapshot | `scripts/bench2.py:repo_snapshot_context` | 1 source | English | repo text files (.md/.py/.c/.cpp/etc.), capped ~53K tokens (`--context-source repo-snapshot`) |
| bench2 file | `scripts/bench2.py:build_prompt_text` (`--context-file`) | user file | any | entire file inserted as context |
| D144 short questions | `build_logs/d144-answer-check/check.py:SHORT` | 2 | Russian + English | ~25 words arithmetic ("У Лены было 17 яблок...", expected `18`); ~20 words Python output, expected `10 2` |
| D144 long Atlas record | `build_logs/d144-answer-check/check.py:long_question`, `EXPECTED_LONG` | 1 | English | bench2 L2 synthetic context with embedded APPROVED ATLAS RECORD / LEDGER / UNAPPROVED DRAFT; expected JSON `{ticket: AL-719, approved_limit: 275, remaining: 84}` |
| D144 record questions | `build_logs/d144-answer-check/close_split_k.py:QUESTIONS` + `task()` | 2 | English | injected into the captured long prompt at start (`early-record`, expected `vega-472`) or middle (`middle-record`, expected `41`); used by `answers_generic.py` and `close_split_k.py` |
| S1 edit tasks (E8) | `build_logs/d165-decode/s1_ngram.py:EDIT`; frozen copy in `d166-quality/prompts.py:_e8` / `prompts.json` | 8 | Python/C/JSON/PowerShell/Markdown/Russian | `py_hints` (h1_compare.py, 1.7 KB prompt), `py_rename` (agree_pair.py, 1.8 KB), `c_comment` (ggml-alloc.c 1043-1097, 1.9 KB), `json_add` (sessions.json, 0.8 KB), `ps_param` (envab.ps1, 1.5 KB), `md_fix` (D165 note 1144-1175, 2.1 KB), `turn2_code` (2-turn chat embedding m5_sizes.py, 1.1 KB), `ru_edit` (Russian typo text, 0.7 KB); max_tokens 1500 |
| S1 plain prompts | `build_logs/d165-decode/s1_ngram.py:PLAIN` | 6 | Russian + English | `ru_story`, `ru_explain`, `ru_list`, `en_math`, `en_essay`, `code_cpp`; 85-173 chars each; max_tokens 400 |
| M3 language prompts | `build_logs/d165-decode/m3_lang.py:PROMPTS` | 4 | Russian + English | `ru_essay` (143 chars), `ru_tech` (147), `code` (144), `en` (112); max_tokens 400; base of P52 |
| M6 agreement prompts | `build_logs/d165-decode/m6_agree.py` (4 from `m3_lang.py` + 8 inline; `--big` adds 40) | 12 base / 52 with `--big` | Russian + English | 400 tokens; the 52 set equals P52 |
| P52 chat set | `build_logs/d166-quality/prompts.py:_p52`, frozen `prompts.json`; same content in `m6_agree.py --big` | 52 | Russian (24 incl. math) + English + code | categories: ru_essay, ru_tech, code, en, ru_story/explain/list/mix, en_math/essay, code_cpp/sql, 10 `ru_x`, 5 `ru_l`, 8 `en_x`, 8 `code_x`, 5 `math_x`, 4 `tr_x`; answers 400 tokens; `prompts.json` 146 KB total |
| E8 frozen | `build_logs/d166-quality/prompts.json["E8"]` | 8 | see S1 edit | frozen copies of the S1 edit tasks (protect against repo file/line drift); 1500 tokens |
| L2 long prompts | `build_logs/d166-quality/prompts.py:_l2`, frozen `prompts.json["L2"]` | 2 | English | `long_6k` ~26 KB (~6K tokens) and `long_24k` ~96 KB (~24K tokens) of wikitext-2 test with 5 needle boxes/codes at 5/30/55/80/95% depths; answers 200 tokens |
| RU subset | `prompts.py:RU_KEYS(P52)` | 24 | Russian (+ math) | all keys starting `ru_` plus `math_x0`, `math_x2`, `math_x4`; used by D166 sampled runs and `lang_tok.py`; seeds 1..4 there |
| LOOP subset | `d166-quality/texts.py` (`D3_*`) | 2 | Russian | `ru_x2`, `ru_x9`; 40 seeds (100..139) |
| wikitext-2 test raw | `build_logs/d155-ple-kld/dl/wikitext-2-raw/wiki.test.raw` | 1 file (4358 lines, 1.29 MB) | English | PPL/KLD contexts: 3 x 16K chunks (24,573 scored tokens per D171), or 4 x 4K, or 1 x 32K; consumed by `d171/ppl.ps1`, `d166/run_ppl.ps1`, `d171/matrix.ps1`, `d166/matrix.ps1`, `ub1_matrix.ps1`, `queue_q38.ps1` |
| zero-draft subset | `build_logs/rdna-boosts-pr/zero_draft.py:KEYS` | 4 | Russian + English + edit | S1 `plain/ru_list`, `plain/en_math`, `edit/py_hints`, `edit/ru_edit`; 128 tokens with logprobs |
| np2 edit subset | `build_logs/d169-ngram/np2.py` | 8 | see S1 edit | S1 `EDIT` only; concurrent pairs and sequential |
| V174 repro sequences | `build_logs/nail-report/repro.py` (`--seq`) + `repro.ps1` default `74000,short` | per sequence | English | number = synthetic prompt of ~N tokens (e.g. 74000), `short` = "Reply with the single word OK.", `gen` = 256-token story, `agentN`/`turnM`/`retry`, `failon`/`failoff`, `sleepS`, `health`; agent built with bench2 synthetic estimate |

Note: the same 52 prompts exist in three places (`m3_lang.py` 4 + inline in `m6_agree.py`, `prompts.py`,
`prompts.json`); `E8` is copied from `s1_ngram.py` by embedding repo files; the S1 tasks are loaded by three
harnesses through an `exec` of a text slice of `s1_ngram.py`. These should become one data directory
(`configs/lab/prompts/`) plus one generator.

## Traps and workarounds to keep in the toolkit

1. **Falsy values are real settings**: bench2 passes `--cache-ram 0` / `--ctx-checkpoints 0` explicitly because
   "a falsy check would drop it" (`scripts/bench2.py:372-376`); `d162-easy/run.ps1` turns `-Ts none` into `--ts=`
   so bench2 omits `-ts`; `m3_lang.py` pops `LLAMA_MTP_DRAFT_VOCAB` for K=0; `readme_run.ps1 -Ub 0` means "keep
   plan's ubatch"; `serve.ps1 -Ctx 0` means default; `D169_EDIT_ONLY` needs `"1"`. Never test option values with
   bare truthiness.
2. **PowerShell native stderr**: with `$ErrorActionPreference='Stop'`, native stderr becomes an error on 5.1
   (and lines are `ErrorRecord`s in both 5.1 and 7). Everywhere the scripts use `2>&1 | ForEach-Object { "$_" }`;
   `serve.ps1:80-93` temporarily sets `Continue` around `--list-devices` (ROCm prints discovery on stderr). Keep
   both patterns in PowerShell wrappers.
3. **PowerShell encodings (5.1 vs 7)**: 5.1 `>`/`Tee-Object`/`Out-File` write UTF-16LE BOM (or UTF-8 BOM with
   `-Encoding utf8`), `Set-Content` ANSI; 7 writes UTF-8 without BOM. Python readers use `utf-8-sig` for plan JSON
   (`texts.py:84`), prompts and stop files; PowerShell `Select-String`/`Get-Content` handle BOM logs; `d166` logs
   written by PS 5.1 carry BOM. New `scripts/lab` tools target PowerShell 7 (UTF-8 everywhere) but must read old
   BOM/UTF-16 files.
4. **Long prompt timeouts and re-reads**: bench2 single levels 3600 s for ctx >= 98304 else 900 s; sessions
   1800/600; warmup 600; harnesses use 900/1200/600 s and `repro.py` 3600 s. `answers_generic.py --answers none`
   skips record questions because each answer re-reads the whole prompt (2 x 40 s at 64K). Stopping must not
   force-kill during load/prompt/decode: `lang_tok.stop_gracefully` waits for health/exit and only then calls
   `bench2.stop_server`; `repro.py` uses `stop_server(timeout=180)`. `bench2.stop_server` itself uses a 15 s
   grace then kill/taskkill as a contract; the toolkit should keep the stricter long-load path for server runs.
5. **Prompt template coupling**: `check.long_question` and `close_split_k.task` split on `## CONTEXT\n` and
   `\n## RESPONSE` and re-inject facts into bench2's synthetic prompt; any change to bench2's prompt template
   breaks answer checks silently or raises. Prompts should be structured data with explicit slots.
6. **Mutable prompt sources embedded in repo files**: `s1_ngram.py` and `prompts.py` read `h1_compare.py`,
   `agree_pair.py`, `envab.ps1`, `m5_sizes.py`, `ggml-alloc.c` (lines 1043-1097), `sessions.json`, and
   `D165_decode_research_plan.md` (lines 1144-1175); `run.py`/`np2.py`/`zero_draft.py` exec a slice of
   `s1_ngram.py` between `def text(` and `# S1_MODEL`. These drift on any edit; frozen `prompts.json` protects
   only E8/P52/L2 after first generation.
7. **Fixed ports and shared ports**: 18093 is used by `s1_ngram.py`, `d169-ngram/run.py`, `np2.py`,
   `d166-quality/texts.py`; 8093 by `m6_agree.py` and `m3_lang.py`; 18095 by `zero_draft.py`; 8090 by
   `repro.py`; 8080 by `serve.ps1` (occupied by another program on this machine; V174 repro overrides to 8090);
   8094-8099 are user servers. Only bench2 picks a free port. Do not run these harnesses in parallel.
8. **Process preflight is inconsistent**: `llama-server` only (`serve.ps1`, `onecard_s1.ps1`); `llama-server,
   llama-bench, test-backend-ops` (`answers_generic.py:89`, misses `llama-perplexity`); all four plus
   `rpc-server` only in `scripts/lab/build.ps1:Test-LabBuildIdle`; `lang_tok.ensure_server_idle` also binds the
   port. Use one check for all GPU programs and the port.
9. **Stale absolute paths**: `d160-single-gpu/run.ps1:6,13` and `d164-fp8/ab.ps1:8,12` still hard-code
   `D:\GitHub\...`; `bench2.runtime_path_prepend` falls back to `C:\Program Files\AMD\ROCm\7.1\bin` and
   `C:\Strawberry\c\bin` (both absent); `serve.ps1` and the harnesses must use relative/repo-root paths and
   `scripts/lab/env.ps1`.
10. **Path/toolchain copying**: winlibs is prepended in `answers_generic.py`, `d162/run.ps1`, `d171/ppl.ps1`,
    `d166/run_ppl.ps1`, `d166/run_cd.ps1`, `repro.ps1`; ROCm SDK bin in `ppl.ps1 -Impl rocm`; `bench2` derives a
    compiler bin from `CMakeCache.txt`. New tools must not repeat these; dot-source `scripts/lab/env.ps1` or call
    the shared resolver.
11. **Environment leakage**: scripts that save/restore env: `answers_generic.py` (pops three vars), `m6_agree.py`,
    `m3_lang.py`, `texts.py`, `lang_tok.py`, `onecard_s1.ps1`, `repro.ps1`, `d162-easy/run.ps1`, `d171/ppl.ps1`,
    `d166/run_ppl.ps1`. Scripts that do not: `d160-single-gpu/run.ps1`, `d164-fp8/ab.ps1` (they mutate PATH and
    env for the shell), `serve.ps1` sets env before starting the server, `run.py`/`np2.py` set
    `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM`/`LLAMA_SPEC_STEP_LOG`, `zero_draft.py` applies `ZD_ENV` at import.
    Prefer child-process env dicts (`bench2.start_server` copies `os.environ`) or explicit save/restore.
12. **Device and context assertions**: `answers_generic.py`/`close_split_k.py` parse `server.log` for
    `using device ((?:Vulkan|ROCm)\d) \(AMD Radeon RX 9070(?: XT)?\)` and `^llama_context: n_ctx\s*=\s*(\d+)`;
    upstream builds do not print the device lines at default verbosity (D165) so `ANSWERS_NO_CARD_CHECK=1`
    exists; `ANSWERS_CTX` must match the plan's `-c` when `--server-extra` overrides bench2's `-c`;
    `close_split_k.py` hard-codes RX 9070 XT. Make such checks optional/structured.
13. **Duplicate flags and last-wins**: `readme_run.ps1` passes the serve plan's remaining args as
    `--server-extra` after bench2's own `-c -b -ub -fa -np -ngl -fit`, so llama-server's last-flag-wins resolves
    them; `-dev/-ts/-ctk/-ctv/-m` are extracted instead because bench2 has explicit options; `onecard_s1.ps1`
    appends `-c/-b/-ub` to override `run.py`'s `-c 32768`. This is fragile; the lane model should emit one set of
    flags.
14. **Serve plan parsing replicas**: four parsers (`readme_run.ps1`, `onecard_s1.ps1`, `plan.ps1`,
    `repro.ps1`) with different token skips (`Skip 2` vs `Skip 1`) and regexes for env/plan lines. Breakage risk
    if `serve.ps1` output formatting changes; need one parser / JSON output.
15. **PowerShell case-insensitivity**: `d166-quality/matrix.ps1:18` comment: `$PlanDir` not `$P` because
    PowerShell variable names are case-insensitive and `$p` holds the run parameters. Keep a selftest for this.
16. **KLD base files**: ~12 GiB per model (D171); `matrix.ps1` keeps one per model, `queue_q38.ps1` deletes after
    use; `ppl.ps1` has no skip/resume; `run_ppl.ps1` skip relies on log markers (`Final estimate` / `Mean +KLD`)
    and `skip.txt`. Use cached bases in `build_logs/kld-base/` with model hash at a recorded upstream commit
    (stage 3.4) and a resumable cell table.
17. **Answer/hash strictness**: `close_split_k.py` asserts equal prompt/response hashes, `correct`, finish reason
    and cache_n==0 across arms; `zero_draft.py` compares text and logprob hashes with first-divergence/max-delta;
    `answers_generic.py` saves `response_sha256 = sha256([content, reasoning_content])`. Distinguish bitwise
    invariants from bounded KLD (stage 3.2) and never claim bitwise across different ubatch/card counts.
18. **Server flags order**: `bench2.build_server_cmd` emits `--rpc` before `-dev` because `-dev` validates names
    while parsing (comment 360-362); `--cache-ram`/`--ctx-checkpoints` only when not None.
19. **GPU monitoring**: only memory counters (`\GPU Adapter Memory(*)`, `\Memory\...`) are safe during a run;
    GPU Engine counters halve decode (D159); `GGML_VK_PERF_LOGGER` disables H2 in some measurements (D168);
    `memwatch.ps1` uses relative time so align with request timestamps; `memwatch_epoch.ps1` fixes this.
20. **Test/instrumentation overhead**: `GGML_TRACE_CUDA_TIMELINE`, `GGML_VK_TIMELINE`, `LLAMA_DECODE_TIMELINE`,
    `LLAMA_SPEC_STEP_LOG`, `GGML_VK_MEM_REPORT`, `GGML_VK_ALLOC_FAIL_*` are debug hooks; traced runs can be
    slower (D165/D169); keep them out of measured baselines; `zero_draft.py` uses `--spec-ngram-v2-n-match 256`
    to guarantee no drafts.
21. **Python `-I` and path inserts**: all `build_logs` Python harnesses run with `python -I` in their docs and
    insert `ROOT/scripts`, `ROOT/build_logs/d165-decode`, `ROOT/build_logs/d166-quality` manually. A package in
    `scripts/lab` must not rely on script-dir imports under `-I`.
22. **Settle sleep after stop**: Python harnesses sleep 3 s after stopping a server before the next variant; PowerShell
    wrappers sleep 3 s after starting memwatch; long-run matrix scripts rely on this GPU settle time. Keep an
    explicit settle delay / wait-for-process-exit in lab runners.
23. **Answer harness defaults**: `d162-easy/run.ps1` leaves `LLAMA_ARG_THREADS=8` set in the process; `d171/ppl.ps1`
    `-Impl rocm` rewrites `-Dev Vulkan*` to `ROCm1,ROCm0`; `d166/run_ppl.ps1` upstream Q6 adds `-ot` experts; the
    D171 `ppl.ps1` only adds `-ot per_layer_token_embd=CPU` for Qwen4. Preserve these per-impl rules in the lane
    config, not in command builders.
24. **Ports and preflight in `repro.py`**: port free check uses connect, not bind; `repro.ps1` forces `--port`
    because 8080 is taken; `failon/failoff` must remove the fail file in `finally`; `stop_server` timeout 180 s
    for a failing server.
25. **JSON/log encoding**: write JSON UTF-8 (Python default `ensure_ascii=False` for texts; atomic replace in
    `lang_tok`); old PowerShell logs may be UTF-16LE/UTF-8 BOM; `rg -N`/`Get-Content`/`Select-String` read them
    differently. New tooling should write UTF-8 without BOM and use `utf-8-sig` when reading old files.

## bench2 environment (task question)

`docs/local/BENCH2.md` says (section 2): "runtime PATH is prepended automatically (ROCm 7.1 bin / Strawberry
MinGW)." The code that does this is `scripts/bench2.py:381-405`:

```python
def runtime_path_prepend(server_bin: str | Path) -> list[str]:
    """Extra bin dirs needed by the chosen build (ROCm runtime / MinGW DLLs)."""
    low = str(server_bin).lower()
    out: list[str] = []
    if "rocm" in low or "hip" in low:
        # Keep the runtime paired with the compiler that produced the build.
        # This matters for adjacent SDK A/B runs (for example build-rocm vs
        # build-rocm72); a hard-coded 7.1 path silently invalidates the test.
        build_dir = Path(server_bin).resolve().parent.parent
        cache = build_dir / "CMakeCache.txt"
        compiler_bin: str | None = None
        try:
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("CMAKE_CXX_COMPILER:") and "=" in line:
                    compiler_bin = str(Path(line.split("=", 1)[1].strip()).parent)
                    break
        except OSError:
            pass
        if compiler_bin:
            out.append(compiler_bin)
        elif os.name == "nt":
            out.append(r"C:\Program Files\AMD\ROCm\7.1\bin")
    if "vulkan" in low and os.name == "nt":
        out.append(r"C:\Strawberry\c\bin")
    return out
```

and `start_server()` (408-431) prepends those dirs (plus removes duplicates) to the child `PATH`.

Findings on this machine (2026-12-21):

- **ROCm 10.2**: `build-rocm102/CMakeCache.txt:64` has
  `CMAKE_CXX_COMPILER:STRING=C:/Users/ChirsWork/Documents/GitHub/rocm102-venv/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang++.exe`.
  So for `build-rocm102/bin/llama-server.exe`, `runtime_path_prepend` extracts the **compiler's**
  `...\_rocm_sdk_devel\lib\llvm\bin` directory, not the SDK runtime directory
  `...\_rocm_sdk_devel\bin` where the DLLs live. `scripts/lab/env.ps1:95,112` puts the SDK runtime `bin` first
  on PATH; the venv `Scripts` folder stays off PATH. The fallback `C:\Program Files\AMD\ROCm\7.1\bin` does not
  exist on this machine (`Test-Path` false), so without a `CMakeCache.txt` in the build directory bench2 would
  add only a nonexistent directory. `build-rocm102/bin` itself contains the staged `amdhip64_7.dll`,
  `amd_comgr.dll`, `rocm_kpack.dll` (plus the ggml/llama DLLs), so the server currently starts without the SDK
  `bin` on PATH; this masks the mismatch.
- **Vulkan**: for any path containing `vulkan`, bench2 adds `C:\Strawberry\c\bin` on Windows; that path does
  not exist on this machine (`Test-Path` false). The MinGW runtime is now `..\toolchains\winlibs-ucrt\mingw64\bin`
  (on the user PATH since stage 0 and supplied per session by `scripts/lab/env.ps1`); `build-vulkan-gcc16/bin`
  currently has no DLLs. The hard-coded Strawberry line is stale but harmless (nonexistent PATH entry).
- **Other stale bench2 bits**: `configs/bench/hardware.profiles.json:5` still names the profile
  "llama.cpp-rdna-lab (2x RX 9070 XT, ROCm 7.1)"; `resolve_server_bin()` (791) searches `build-rocm`,
  `build-rocm72`, `build-rocm-linux` (not `build-rocm102`), `build-vulkan`, `build-vulkan-gcc16`, `build-cpu` —
  the ROCm auto-search therefore finds nothing on this checkout (`build-rocm102` is the active build), while the
  Vulkan and CPU entries match `build-vulkan-gcc16`/`build-cpu`. `_build_roots()` (51) and `_load_fallbacks()`
  (65) look for a sibling `llama.cpp-with-GUI`, which is the same path as `ROOT`, so the sibling branches are
  dead. `resolve_model()`'s fallback `models/Qwen3.8-27B-Q4_K_M.gguf` does not exist (the file is
  `Qwen3.8-27B-UD-Q4_K_M.gguf`); without `--model` the next fallback is the first sorted `models/*.gguf`, which
  is currently `mmproj-F16.gguf`.
- **Conclusion for stage 2.2**: the docs statement is stale; the code is half-updated (compiler-derived path is
  good in principle for A/B builds, but it resolves the compiler bin rather than the SDK runtime bin, and both
  hard-coded fallbacks are dead). `scripts/lab` should own toolchain PATH resolution (`scripts/lab/env.ps1`) and
  pass the environment explicitly to child processes; `bench2.runtime_path_prepend` should be replaced or
  taught the `_rocm_sdk_devel/bin` path and winlibs, with the `build-rocm102` name added to `resolve_server_bin`
  and the dead sibling/default-model logic cleaned up.

## Not analysed (paths only)

Other harnesses referenced by the `R17*`/`V17*`/`D160`-`D171` notes or in the same 2026-12-01+ folders, not read
in detail (the plan's cap is about 30 harness files; these are listed for follow-up):

- `build_logs/d155-ple-kld/run_ppl.ps1`
- `build_logs/d157-decode/perf_sum.py`
- `build_logs/d158-kv-host/run.ps1`
- `build_logs/d159-offload/predict_sim.py`
- `build_logs/d160-prefix-cache/cold_turns.py`
- `build_logs/d161-strata/{cache_sim.py,cpu_expert_bench.cpp,timeline.py}`
- `build_logs/d163-quality/{run_ppl.ps1,matrix.ps1,rocm.ps1,cmp_kld.cpp}`
- `build_logs/d164-fp8/{quality.ps1,fp8_ref.cpp}`
- `build_logs/d165-decode/`: `ppl.ps1`, `diag.ps1`, `envab.ps1`, `serve_force_mtp.ps1`, `nodesk_runs.ps1`,
  `x4_ub_runs.ps1`, `g3_abba.ps1`, `g3_dump.ps1`, `g3_rows.ps1`, `g3_win.ps1`, `h4_abba.ps1`, `m6_abba.ps1`,
  `m6_abba2.ps1`, `m6_conc.ps1`, `m6_q6kld.ps1`, `lang_ab.py`, `h5_paths.py`, `g3_conc.py`, `g1_census.py`,
  `m6_conc.py`, `s1_firstdraft.py`, `s1_sum.py`, `s1_textdiff.py`, `m6_textdiff.py`, `m6_lang_ctx.py`,
  `h1_compare.py`, `agree_pair.py`, `bench_text_cmp.py`, `g1_nodes.py`, `g2_shapes.py`, `g3_items.py`,
  `h1_table.py`, `json_diff.py`, `phase_sum.py`, `perf_by_ctx.py`, `split_gaps.py`, `tl_bubble.py`, `tl_sum.py`,
  `tl_seq.py`, `series_speed.py`, `q38_mtp_history.py`, `m5_sizes.py`, `cmp_kld3.cpp`;
  `run.ps1` is referenced by D165 section 8 but is not present in the folder today.
- `build_logs/d166-quality/{plan.ps1,ppl_sum.py,texts_sum.py,l2_probe.py,cjk_ctx.py,loop_ctx.py}`
- `build_logs/d167-matmul/perf.ps1`
- `build_logs/d168-power/set_amd_power.ps1`
- `build_logs/d169-ngram/`: `ltest.py`, `repeat.py`, `lcheck.py`, `ckpt.py`, `slotsr.py`, `agree.py`, `divshow.py`,
  `sim.py`, `sim24.py`, `steps.py`, `stage24.py`, `enm_loop.py`, `pertask.py`, `splitcmp.py`, `perfops.py`,
  `slowrun.py`, `edges.py`, `splitsync.py`, `srcmix.py`, `mix24.py`, `after24.py`, `after24n.py`, `tstep.py`,
  `findslow.py`, `summ.py`, `vstep.py`, `ftrace.py`, `vramwatch.ps1`, `gpumem.ps1`, `tgkld.ps1`, `vkkld.ps1`,
  `cpukld.ps1`, `tdump/{tdump.cpp,cmp.py,cmpub.py,hc0.py,mm0.py,ple1.py,ties.py}`
- `build_logs/d171-quality/rocm_matrix.ps1`
- `build_logs/r172-rocm/`: `build.ps1`, `census.ps1`, `ab_vk.ps1`, `ab_produce.ps1`, `perf_mmid.ps1`,
  `kern_cmp.ps1`, `mm_flaky.ps1`, `topk_perf.ps1`, `quality_k24.ps1`, `quality_k25.ps1`, `ops_test.ps1`,
  `runs.py`, `ubtiming.py`, `skipcensus.py`, `op_excess.py`, `ns_shape.py`, `census_sum.py`, `class_cmp.py`,
  `pairs.py`, `pp_series.py`, `pp_cmp.py`, `pp_diff.py`, `mm_insitu.py`, `amdlog_bursts.py`, `kern_census.py`,
  `dispatch_floor.cpp`, `l2_probe.cpp`, `worker_cost.cpp`
- `build_logs/r173-rocm/`: `repeat_check.py`, `forced_decode.py`, `gseq.py`, `verify_ops.py`, `prompt_ops.py`,
  `postverify.py`, `step_pair.py`, `prefetch_timeline.py`, `mtp_trace.py`, `slots_mem.ps1`, `single_gpu.ps1`,
  `quality_3w.ps1`, `quality_3w_dec.ps1`, `quality_3x.ps1`, `quality_sum.ps1`, `stock_series.ps1`,
  `mtp_trace.ps1`, `tbo_ds4.ps1`, `verify_run.ps1`, `h2d_probe.cpp`, `hostfn_probe.cpp`
- `build_logs/deferred-1220/`: `tie_capture.py`, `clock_ana.py`, `clock_minclk.py`, `clock_timeline.py`,
  `clock_enm.ps1`, `hashes.py`, `split_hunks.py`, `g2_gate.ps1`, `rocm_mask.ps1`, `onecard.ps1`, `rocm.ps1`,
  `test_serve_plan.sh`, `clocktrace/build.ps1`
- `build_logs/nail-report/{alloc_trace.py,agent_sum.py,gguf_meta.py,hashes.py,test_serve_awk.sh,test_serve_awk_env.sh}`
- `build_logs/rdna-boosts-pr/` (logs/patches only), `build_logs/silu-mul-bitwise/` (logs)
- `build_logs/qwen38-update/gguf_diff.py`
- `build_logs/d156-ple-disk/run.ps1`, `build_logs/d147-qwen4/{dec_kernels.ps1,gguf_meta.py}`

Uncertainties and notes: `docs/local/BENCH2.md` and `TOOLING_PLAN.md` were read for context; line numbers above
are from the files on 2026-12-21. The D165 note's `run.ps1` (speed/ABBA sections) could not be found in
`build_logs/d165-decode/` and was not analysed (it may be a removed/renamed script; `readme_run.ps1` and
`d162-easy/run.ps1` are the present lane entry points). `build_logs/d166-quality/plan.ps1`,
`build_logs/d163-quality/run_ppl.ps1`, `d171-quality/rocm_matrix.ps1` and the `r173-rocm/*` harnesses were only
skimmed via references/first lines and are in the not-analysed list. The only file created or modified by this
survey is this document.
