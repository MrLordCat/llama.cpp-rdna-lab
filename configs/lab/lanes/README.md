# Lab lanes

One lane is one server configuration plus the benchmark and answer checks run
against it: `python -I scripts/lab/lab.py lane <id>`. A run writes everything to
`build_logs/lab/lanes/<id>/<UTC timestamp>[-tag]/`: the resolved lane
(`lane.json`), the server log, bench2's output under `bench2/`, the record
answer files and `result.json`.

## Lane file schema

Lane files are `configs/lab/lanes/<id>.json`; the `lane` field must equal the
file name. The JSON is UTF-8, LF.

| Key | Meaning |
| --- | --- |
| `lane` | id of the lane (file name without `.json`) |
| `description` | one line shown by `lab lanes` |
| `binary` | `llama-server` path, relative to the repository root |
| `plan` | either `{"serve": {...}}` or `{"model": ..., "args": [...], "env": {...}}` |
| `requires` | command-line options the lane refuses to run without: `devices`, `ctx` |
| `defaults` | flags added only when the plan does not set them (bench2's old pre-plan server flags) |
| `set` | replace a flag's value (canonical name or alias); a `null` value is a no-value flag |
| `add` | extra argument strings appended after the plan (split like a shell command line) |
| `remove` | flags removed from the resolved command |
| `env` | extra server environment; a `null` value removes the variable |
| `bench` | bench2 options: `levels`, `runs`, `seed`, `temperature`, `top_p`, `warmup_shot`, `context_source` |
| `answers` | run the early-record/middle-record answer checks (`true`/`false`, default `true`) |
| `expect` | assertions after readiness: `devices_from_plan`, `n_ctx_from_plan` (booleans, default `false`) |
| `agent` | settings for `lab agent` (ignored by `lab lane`), merged over `labkit/agent.py` `DEFAULTS`: `sizes` (`quick`, `medium`, `max`, each with `ctx` (int or `"max"`; `quick` null = that of `max`), `fill_tokens` (null = as much as fits), `answer_tokens`, `idle_s`), `kv` (the cache type the plan's `-ctk`/`-ctv` must have, default `f8_e4m3`; `"any"` skips the check), `corpus` (`commit`, `dirs`, `exts`, `max_file_bytes`), `reasoning_tokens` (for a model that reasons first: room kept per request, and added to every answer limit), `reasoning_limit` (added to the limits instead of it, for single answers that think longer), `keep_reasoning` (send the reasoning of earlier answers back), `thinking`, `sampling` (`temperature`, default 0, `top_p`, `top_k`, `min_p`; null = the server's own value), `long_answer_tokens`, `recall_tokens`, `call_tokens`, `cancel_after_s`, `seed`, `thresholds` (`fill_tps`, `decode_tps`, `first_word_base_s`, `first_word_min_tps`, `reread_tokens`, `reread_rollback_tokens`, `spill_mib`, `spill_near_full_mib`), `watchdog` (`fill_abort_factor`, `min_elapsed_s`, `no_progress_s`, `spill_abort_mib`, `request_timeout_s`). Unknown keys are refused; `--config a.b=V` overrides one |

### Serve plan

```json
"plan": {"serve": {"preset": "q4", "mtp": false, "no_ngram": false, "ctx": null, "devices": null}}
```

`preset` is `q4`, `q6`, `qwen38`, `nemochonk` or `muse`. Resolution runs
`pwsh -NoProfile -File serve.ps1 <preset> -Json -Bin <binary>` (with `-Mtp`,
`-NoNgram`, `-Ctx`, `-Devices` when set, and the binary's runtime environment)
and reads the plan JSON from its output. `serve.ps1` queries the devices with
`llama-server --list-devices`, so the runner does this only after a clean
preflight. `--plan-file <path>` (or a saved plan) skips `serve.ps1`; the plan
must have the same shape (at least `args`, `model`, `env`).

### Direct plan

```json
"plan": {"model": "models/Qwen3.8-27B-UD-Q4_K_M.gguf", "args": ["-c", "32768", "-fa", "on"], "env": {}}
```

No `serve.ps1` call; `-m <model>` is prepended when `args` has none. `--ctx`
replaces `-c`, `--devices` replaces `-dev`.

## Resolution

The runner produces one argv with no duplicated flag (canonical names from
`common/arg.cpp`, see `scripts/lab/labkit/argv.py`):

1. plan `args`, without `--host`/`--port` (the runner binds a free or given port);
2. `defaults` for flags the plan does not mention;
3. `set`, `remove`, `add`;
4. `--ctx` (`-c`), `--devices` (`-dev`), `--set FLAG=VALUE`, `--add 'ARGS'`;
5. `-m` from the plan model when the args have none.

`env_extra` is the plan env, then the lane env, then `--env K=V` (first value as
is recorded in `result.json`'s env diff). The README lanes keep the effective
server options of the old chain: they add `--no-warmup`, `--seed 42`,
`--cache-ram 0` and `--ctx-checkpoints 0` as `defaults`, and set
`LLAMA_ARG_THREADS=8`, while `-c`, `-b`, `-ub`, `-fa`, `-np`, `-ngl`, `-t`,
`-fit`, `--jinja`, `-ctk`/`-ctv`, `-dev`/`-sm`/`-ts` and `--spec-type` stay as
the serve plan has them.

## Lanes

Two-card serve plans (`q4`, `q6`, `qwen38`, with and without MTP): `readme-q6`,
`readme-q4`, `readme-qwen38`, `readme-q4-mtp`, `readme-qwen38-mtp`. The
one-card lanes come in a separate file for every model and MTP choice:
`readme-q6-1card`, `readme-q4-1card`, `readme-qwen38-1card`,
`readme-q4-mtp-1card`, `readme-q6-mtp-1card`, `readme-qwen38-mtp-1card`. They
have `"requires": ["devices"]` because the Vulkan device numbering of the two
cards can swap after a device restart; pass the x8 card (`--devices Vulkan1` or
`Vulkan0`, as the plan's cards show). `readme-q4-rocm` is the ROCm example
(`build-rocm102`); `serve.ps1` reads the device names from the binary that
will run. `readme-q4-mtp-rocm`, `readme-q6-rocm`, `readme-qwen38-rocm`,
`readme-qwen38-mtp-rocm`, `readme-q4-1card-rocm`, `readme-q4-mtp-1card-rocm`, `readme-q6-1card-rocm`, `readme-qwen38-1card-rocm` and `readme-qwen38-mtp-1card-rocm`
(one card: `--devices ROCm0` or `ROCm1`, say which slot it is in) are the ROCm twins of the other plans.
`readme-qwen38-mtp-1card-rocm` says 48K itself, since `serve.ps1` takes 64K there by default. `readme-nemochonk`, `readme-nemochonk-mtp` (128K) and `readme-muse` exist on ROCm only.

The `readme-*` lanes stay in use: their L3 (64K prompt) is the quick speed check of every plan. Its table is in
`docs/RESULTS.md`; the main README shows the agent sessions.

`agent-q4-rocm`, `agent-q4-vulkan`, `agent-qwen38-rocm`, `agent-nemochonk-rocm` and `agent-muse-rocm` are for `lab agent`, the agent
session bench. They run the serve plan as users get it: no `defaults`, so warmup, the prompt cache, context
checkpoints and ngram-v2 stay as the plan has them. The context comes from the size of the run: 131,072 for
`medium`; 486,400 (Qwen4) or the model's own 262,144 (Qwen3.8, NemoChonk) for `max` and `quick`. NemoChonk always
reasons, so its lane adds room for that to every answer. `agent-q4-mtp-rocm`, `agent-q4-mtp-vulkan` and
`agent-qwen38-mtp-rocm` are the same sessions on the `-Mtp` plans; their `max` is 486,400 (Qwen4 on ROCm,
since R207), and 262,144 (Qwen4 on Vulkan, Qwen3.8).
Where MTP does not fit, a lane goes one context tier lower instead of close to the VRAM limit.
The lanes with `think` in their name are sessions as a user gets them: the model thinks as much as the server lets it by
default, samples with the recommended values and gets its earlier reasoning back. There is one for Qwen4, Qwen3.8 (also on
one card: `--devices ROCm1`), NemoChonk with and without MTP, and Muse Glimmer. The others run at temperature 0, Qwen without
thinking, NemoChonk and Muse Glimmer at `reasoning_effort` low.

## Running

```text
python -I scripts/lab/lab.py lanes
python -I scripts/lab/lab.py lane readme-q4-1card --devices Vulkan1
python -I scripts/lab/lab.py lane readme-q4 --dry-run
python -I scripts/lab/lab.py lane my-lane --levels 1 --runs 2 --tag ab --dry-run
```

Options: `--levels`, `--runs`, `--answers/--no-answers`, `--devices`,
`--ctx`, `--set FLAG=VALUE` (repeatable), `--add 'ARGS'` (repeatable),
`--env K=V` (repeatable), `--tag`, `--plan-file`, `--port`,
`--ignore-events`, `--dry-run`.

`--dry-run` still checks the preflight (GPU programs, port, free RAM) and
prints the resolved binary, argv, env diff and bench options as JSON; it
starts nothing, writes no run record and resolves serve plans only when the
preflight is clean. `--plan-file` skips `serve.ps1` entirely (no device
discovery).

The run starts the server with `labkit.server.Server`, asserts the
`using device ...` order and `llama_context: n_ctx` against the plan when
`expect` asks for it, runs bench2 in-process against the attached server with
`--save-exchanges`, writes `bench-l<level>.json` per level, asks the
early-record and middle-record questions after the last level when `answers` is
on, and stops the server gracefully. A fatal server log line stops the run as
`interrupted`.

Exit codes: `0` ok, `1` failed (a wrong recorded answer counts as failed),
`2` refused (preflight or resolution error), interrupted by a fatal log line
or a new system event, or an error.

## Run records

Every real (non-dry-run) run writes a row to `build_logs/lab/runs.sqlite`
(override the file with `LAB_RUNS_DB`). The record is opened after the
preflight passed and the lane is resolved, before the server starts:

- `kind` = `lane`, `name` = lane id (or `<lane>-<tag>` with `--tag`),
  `lane` = lane id, `path` = the run directory;
- `binary` (fingerprint in `binary_sha`), `model`, `argv` = the exact server
  command including `--host`/`--port` and the absolute `-m`, `env` = the child
  env summarized against `os.environ` (allow-listed variables and PATH
  prepends);
- finished with status `ok`, `failed`, `interrupted` or `error`, the exit code
  (`0`/`1`/`2`) and `result_json` with `levels`, `answers`, `fatal_lines`,
  `reason`, `events_before`, `events_during`, `devices` and the other result
  fields; a crashed runner leaves the row `running`.

The record uid is stored as `record_uid` in `result.json` and printed as
`record: <uid>`. A preflight refusal writes a `refused` record (exit code 2,
`result.problems`, no run directory, no `argv`); resolution errors and
`--dry-run` write no record.

## System events (2.6)

At the start of a run, system events since the previous run — WHEA-Logger,
Kernel-Power 41, BugCheck 1001, Display 4101 and amdkmdag — print a warning
(`warning: system events since the previous run: ...`) and are kept in
`result.events_before`. They do not stop the run.

During the run the runner calls `record.new_events()` at safe points: after the
server is ready, after every bench level (and shot), and after every answer
request. When a new alert event appeared (not already in `events_before`), the
current request or level finishes and the run stops before the next one: the
server is stopped gracefully (never killed), status becomes `interrupted` with
`reason` = `new system event: <provider> <event id> <time>`, and the levels
completed so far stay in the result. `--ignore-events` turns this in-run check
off; the warning for `events_before` and the fatal-log-line stop stay.

## A/B runs

`lab ab` runs two arms of one lane and compares them:

    python -I scripts/lab/lab.py ab readme-q4 \
        --arm old:bin=build-vulkan-gcc16/bin/llama-server.exe \
        --arm new:bin=build-vulkan-other/bin/llama-server.exe

An arm is `NAME:KEY=VALUE[,KEY=VALUE]`; keys are `bin=<server binary>`,
`set=<flag>=<value>` (one server flag; `set=--no-warmup` for a switch) and
`env=<K>=<V>`. Exactly two arms with distinct names are required. Options:
`--r2` (order A B B A instead of A B; at most two runs per arm), `--levels`,
`--answers/--no-answers`, `--devices`, `--plan-file`, `--ignore-events`,
`--dry-run`.

The serve plan is resolved once from arm A (or `--plan-file`) and reused for
both arms, so split, ctx and KV stay identical; each run goes through the lane
runner with its own record (`tag` = arm name, `--runs 1` per run) and the
server is stopped and settled before the next run. After the runs the records
are compared with `record.compare_conditions` using only the arm dimension
(`binary`, `argv:<flag>`, `env:<K>`); if anything else differs — model, driver,
tuning, commit, another flag — the delta is refused: exit code 2 and the
differences are listed.

When the conditions match, the report shows per level the mean prefill/decode
tok/s of each arm, the delta % of the second arm against the first, the r2
spread %, the draft acceptance and whether the bench and answer response
hashes are equal between arms (bitwise equality is only expected when the arms
should not change the bits; it is reported, not required). Files go to
`build_logs/lab/ab/<lane>/<UTC>/ab.json` and `ab.md` (the markdown is printed).
A record of kind `ab` summarizes the pair: `result` is the comparison and
`notes` lists the run uids. `--dry-run` checks the preflight, resolves the
plan without `serve.ps1` when `--plan-file` is given and prints the planned
sequence (order, argv and env diff per run) as JSON; it starts nothing and
writes no record.
