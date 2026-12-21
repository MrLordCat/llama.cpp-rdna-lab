# GUI 2.0 — handoff

This document is the operational reference for GUI 2.0 and also preserves the
original rewrite handoff. The old `gui-2.0` worktree handoff is historical.

## Where you are (2026-12-14)

| | |
|---|---|
| Repository root | `C:\Users\ChirsWork\Documents\GitHub\llama.cpp-with-GUI` |
| Branch | `master` |
| GUI | `gui2/` in this checkout |

There is no separate `gui-2.0` worktree or `D:` checkout on this machine. Never
revert changes you did not make.

## Inherited constraints that still apply

- Everything in `AGENTS.md` about **driver safety** stays in force.
- Real server and benchmark launches go through the GUI only when the user
  says the GPUs are free; before that, no `llama-server`, benchmarks, or
  hardware discovery from this worktree.
- `.vscode/tasks.json` was inherited from the performance lab and contains
  build/benchmark tasks. Do not run them from here.
- Supported backends remain CPU / Vulkan / ROCm. Do not reintroduce others.

## What is being built

GUI 2.0 is a **local web UI**, rewritten from the old PyQt6 GUI. The old
`gui/` package is deleted. `run.py`, `start-gui.bat` and `start-gui.sh`
remain and launch GUI 2.0; its module entry point is `python -m gui2` and its
requirements are in `gui2/requirements.txt`.

### Speculative decoding

The Server page defaults to `ngram-v2`, using the server defaults of 12 matched
and up to 63 drafted tokens. `ngram-v2 + MTP` also needs an MTP-enabled GGUF;
Draft tokens sets the MTP depth. Existing `ngram-mod` and `ngram-mod + MTP`
profiles remain available, and the three ngram-mod fields apply only to them.

With `LLAMA_VK_EXPERTS_HOST` or `LLAMA_VK_EXPERTS_DISK` in the run environment,
ngram without MTP warns that rejected drafts can stream experts over PCIe. For
`ngram-v2 + MTP` the GUI caps ngram drafts at the selected MTP depth. The VRAM
estimate uses approximate two-GPU Vulkan measurements: 140 MiB per device for
Qwen4, and for dense Qwen3.8 100 MiB without MTP or 200 MiB with it (D171: it
rolls long drafts back by replay there too). Other v2 costs are unpriced.

Autotune and bench2 measure `none`, `mtp`, `ngram-v2` and `ngram-v2-mtp`.
Draft-token sweeps apply to MTP modes; with offloaded experts the combined mode
uses the same ngram cap as the Server page for each selected MTP depth.

### Desktop launch on Linux (historical, 2026-09)

The former Linux worktree lived on a second NTFS volume mounted **on
demand**, not at boot. A shortcut pointing into the worktree therefore dies with
"No such file or directory" in a terminal that closes before the message can be
read when it is clicked in the first minutes after a reboot (measured
2026-09-16: boot 12:05:46, four clicks 12:07:19-12:07:34, mount point created
12:08:06). A second click while the GUI already runs looked the same, because
uvicorn's bind error also vanished with the window.

**Linux snapshot, 2026-09-18:** the launcher pointed at the then-current
`llama.cpp-with-GUI` checkout on `master`, rather than the retired
`llama.cpp-gui2` worktree. The Linux `build-rocm-linux`/`build-vulkan-linux`
builds had `RUNPATH` baked to that checkout; `gui2.config.json` kept
`data_root`/`builds_root` there too. The shortcut table below describes that
Linux setup, not the current Windows checkout.

| Step | File | What it does |
|---|---|---|
| Shortcut | `~/Desktop/llama-gui2.desktop` | `Exec=bash ~/.local/bin/llama-gui2 --open`, `Terminal=true` so a failure can be read |
| Home wrapper | `~/.local/bin/llama-gui2` | sits in `$HOME`, which is always mounted: waits for the volume, asks `udisksctl` to mount it, then hands over; `--mount-only` is what the login autostart runs. The NTFS mount carries no exec bit, so it looks for `start-gui.sh` rather than for an executable file |
| Autostart | `~/.config/autostart/llama-gui2-mount.desktop` | mounts the volume at login, so the shortcut works immediately after a reboot |
| Launcher | `start-gui.sh` (this checkout) | venv + dependencies, then `python -m gui2`; a second copy joins the running one instead of fighting for the port |
| Server | `gui2/__main__.py` | joins an instance that already holds the port and opens the browser only once the port answers |

Knobs used by the tests and by unusual setups: `GUI2_REPO_DIR`, `GUI2_VENV`,
`GUI2_HOST`, `GUI2_PORT`, `GUI2_MOUNT_WAIT`, `GUI2_OPEN_CMD`.

## Design

**Stack: FastHTML + HTMX + Jinja partials, SSE for log/metric streams.**
Server-rendered, no npm, no SPA build step, one language.

Rejected, with reasons:

| Option | Why not |
|---|---|
| Keep PyQt6 | no remote access, weak tables/charts, most code is manual widget layout |
| FastAPI + Svelte/React (+Tauri) | best UI control, but *more* total code in two languages plus a build pipeline |
| NiceGUI | good fit, but HTMX gives a smaller surface and no hidden state sync |
| Streamlit | script-rerun model breaks long-lived processes (server, benchmark) |
| Gradio / Reflex / Dash | built for ML demos and dashboards, not dense forms and process control |
| Rust core | would require rewriting the bench runner, log parsing and autotune — the most valuable and messiest part |

## Measurements that drove these decisions (2026-08-23)

Old GUI, `gui/*.py` — 15 458 lines total:

```
UI layer (tabs/widgets)    10 786
logic (builds, HF, monitor) 4 670   ← portable to any stack, keep it
```

Startup profile (`QT_QPA_PLATFORM=offscreen`, cProfile on the main window
constructor):

```
import PyQt6            0.04s
init_dependencies()     0.16s
import gui modules      0.27s
apply_modern_theme      0.09s
LlamaCppGUI()           3.36s
TOTAL                   3.96s
```

3.44 s of that 3.36 s is `subprocess.communicate` — synchronous external
processes started inside widget constructors:

| call | cost | cause |
|---|---|---|
| `hardware_tab.detect_hardware()` | 1.32s | `powershell (Get-CimInstance Win32_Processor)` |
| `server_monitor._query_gpu_counters()` | ~3.0s | GPU counters via external process |
| `builds_info_tab._get_directory_size()` | 0.62s | 35 000 `nt.stat` over seven `build-*` dirs |
| `download_tab.load_popular_models()` | 0.34s | network request at startup |

Conclusion: the stack was never the bottleneck. Blocking I/O in constructors
was. GUI 2.0 must keep **all** discovery lazy and off the first render.

Structural problems to not repeat:

- `server_tab` and `benchmark_tab` each compose almost the same `llama-server`
  argv independently. Adding `--rpc` / `-dev` / `-sm` / `-ts` required editing
  both files.
- State lives in widgets, so the code needs `_loading_settings`,
  `blockSignals`, `_user_overrode_device` guards, and settings migrations
  (`*_migrated_v1`, `*_migrated_v2`) scattered across UI handlers.

## Target architecture

```
core/     no web imports, pytest-covered
          RunSpec (frozen dataclass) — the single description of a run
          to_argv(spec) -> list[str]
          validate(spec) -> list[Problem]      (today's problems/notes)
          param schema — one declaration per llama-server flag; forms and
          argv are both generated from it
          presets/profiles with versioned migrations in one place
proc/     single supervisor owning llama-server / benchmark subprocesses.
          Exactly one GPU owner at a time. Windows: consoles must be hidden.
web/      FastHTML routes + Jinja partials, HTMX swaps, SSE for logs/metrics
```

One `RunSpec` serves both Server launch and Autotune. There must be no second
place that builds a command line.

Paths to models and builds are **configuration**, not constants: build
directories are gitignored. The current repository root is
`C:\Users\ChirsWork\Documents\GitHub\llama.cpp-with-GUI`.

## Scope

In scope: Server launch, Autotune, History & Analytics, Models. All four now
exist.

There is no separate "just benchmark it" page. Autotune with one value on every
axis *is* that benchmark, and the first GUI proved the two are one job; a second
mode would only be a second command line to keep in step with this one.

Out of scope, moved to CLI and VS Code tasks: building, build info, model
download, dependency install. That is ~3 300 lines of the old GUI
(`build_tab`, `builds_info_tab`, `download_tab`, `dependency_installer`,
`model_downloader`).

## Reference material

- The RPC and device-placement contract now lives on `master` (`--rpc` before
  `-dev`, `RPC0`-naming per device). Read `ggml/src/ggml-rpc/` and
  `tools/rpc/` for the wire protocol.
- Benchmark runner CLI: `scripts/bench2.py`. GUI 2.0 calls it the same way the
  lab does.
- History data, tracked in git: `build_logs/agent-workload/BENCH_RUNS.csv`
  (~1650 rows), `BENCH_RECENT.md`, `BENCH_LANES.md`.

## Facts worth not rediscovering

- `--rpc` must appear **before** `-dev` on the command line: `-dev` resolves
  device names while parsing. RPC devices are named `RPC0`, `RPC1`, … in
  `--rpc` order, one per remote device — *per device*, not per address, so a
  worker with two GPUs takes two of the names and shifts every one after it.
- Never probe `llama-server --help` / `--version` to detect capabilities: it
  starts backend discovery and risks a driver drop. Read `CMakeCache.txt`
  (`GGML_RPC:BOOL=ON`, `GGML_VULKAN:BOOL=ON`, `GGML_HIP:BOOL=ON`) or a sidecar
  `llama-server.exe.capabilities.json` instead.
- Child processes on Windows need hidden consoles; see `gui2/proc/hidden.py`.
  Server processes need a signalable console for graceful shutdown.
- `-sm layer` without `-ts` makes llama.cpp split by free VRAM, which is the
  right default for a mixed 16 GB + 10 GB set of devices.

## First milestone

**History & Analytics page, read-only.** `BENCH_RUNS.csv` → filterable table +
TPS chart. No process control, no GPU, nothing to break. It proves both the
stack and the code-size claim before anything risky is written. **Done.**

## What existed at the rewrite handoff (historical snapshot)

`gui2/` was 9 558 lines of Python plus 3 367 of tests, against the old GUI's
15 458 with none. The suite then had 234 tests and ran in about 20 seconds
without touching a GPU.

| Module | What it answers |
|---|---|
| `core/gguf.py` | what a model file says about itself — layers, context, head counts, SSM shape. Header only, a few KB, no binary |
| `core/params.py` | one `Param` per flag; forms and argv both generated from it |
| `core/runspec.py` | the single description of a run, `to_argv`, `validate`, and the slot arithmetic `slot_context` |
| `core/bench.py` | the same run handed to `bench2.py` as a sweep, plus `plan` — how many requests a choice of prompts, repeats and sweep axes comes to — and `fit`, which of those configurations the cards have room for |
| `core/memory.py` | what a run *will* cost: weights + KV + compute, from the header; and `capacity`, the context a model has room for on a given card |
| `core/measured.py` | what a run *did* cost, read from its own log as it is written |
| `core/memstore.py` | the same, kept between runs and rescaled across contexts |
| `core/machine.py` | cores, free ports, this machine's LAN address |
| `core/devices.py` | the device list, from past logs and the registry — never from a driver |
| `core/inventory.py` | the `build-*` directories and the model files, with each build dated by when its `llama-server` was last linked |
| `core/rpc.py` | the worker command to paste, and the handshake that checks it answered |
| `proc/` | one GPU slot, a bounded log with stable line numbers, a finish callback |
| `web/` | FastHTML routes; every panel is an htmx fragment |
| `web/controls.py` | the one on/off control the whole GUI uses |

Anything that is on or off is a button holding its own word: pressed means on,
and there is no box beside the label saying the same thing a second time. One
helper renders all of them — the sweep axes, the flags, the two history
filters, the RPC worker's two questions — and a device row is the same idea at
full width, the row itself being the button. The buttons are not scattered
into the field grid, which spaces a short pill as if it were a long text box:
each panel's grid of inputs comes first, and the buttons sit beneath it in one
left-aligned column, each with the sentence saying what it means under it. The
pressed look is decided by `:has(input:checked)` in CSS rather than by a class
chosen on the server, because most clicks are answered with a swap of the
preview alone; a class would go stale the moment the browser knew something the
last response did not.

The Server page is written for someone who has not read llama.cpp's help
text. Every section says what it is for; every number that a person cannot be
expected to know is either read from the machine or declared automatic with
the automatic value spelled out. The Model field answers its own question
before the eye reaches the right column: "fits — 18.8 GiB of 30.1 GiB free"
or "2.7 GiB over the 15.9 GiB installed", and it asks for itself once the
device scan lands, exactly as the device picker does.

The device picker keeps selection and order separate. Checking one card does
not hide the others; it moves the chosen cards to the front and leaves every
unchosen card available. Reordering uses the dedicated `⋮⋮` drag handle rather
than the checkbox label, because browsers treat native form controls as a
forbidden drag source. A completed drag updates the repeated `devices` fields,
the `-dev` preview and the matching tensor-split bars together. Its inline
initializer has a private scope because HTMX executes it again after every
device-field swap.

A few switches in this fork have no command-line flag at all — the MTP hybrid
KV tail, the MTP device handoff, the ROCm pipeline copy count are read with
`getenv` and nothing else — so the form carries an Environment box beside
Extra arguments: one `KEY=VALUE` per line, blank lines and `#` comments
ignored, exported to llama-server and to bench2 alike. The preview prints them
as `# env:` lines above the command, because a setting that changes the numbers
without appearing in the command is exactly the setting that gets forgotten
between two runs. A line that is not an assignment is reported and skipped
rather than becoming a variable named after the sentence someone meant to
write.

The header links are plain links, and each page opens on what it remembers:
Server and Autotune are pieces of one question, not four separate forms, so
moving between them does not cost the configuration. The pages that describe a
run keep it in the GUI's own state (`build_logs/gui2/`, so the same file is
written on Windows and on Linux) rather than in the address bar; the launch
settings are shared between the two forms because they describe the same run,
while Autotune keeps its sweep axes to itself.

The build list is dated and ordered by date rather than by name. Eight
`build-*` directories accrete over a few months of trying backends, and the
question asked of the list is never which is first alphabetically but which one
was just built; each entry reads `build-vulkan · vulkan · 9 h ago`, and the
date comes from the binary rather than from `CMakeCache.txt`, which survives
every rebuild that reuses it and so dates the wrong event.

The Models page answers the question a directory listing cannot: not "is the
file there" but "will it load here, and how much context is left once its
weights are down". Both come from the header and the device list, so the page
costs one stat and a few kilobytes per model and starts nothing.

The Autotune page describes the run once and edits it where it is. The model,
build, devices, layer split, workers, GPU layers, parallel slots and flash
attention sit in the first panel of the same form; the Server page keeps the
rest (threads, cache policy, metrics, mmproj), which still reaches the
benchmark through the command it is given. This page chooses what is asked of
that server and which configurations to try. Arriving from the Server page
ticks one value on each of the six sweep axes — batch, ubatch, KV,
speculation and draft tokens — so the page opens as a measurement of the run
being described and becomes a search the moment a second value is ticked
anywhere — which is why there is no second mode.

A search does not print a command per run into the right column: the runs are
one table, and the commands (identical except for batch, ubatch, KV,
speculation and draft count) stay folded behind "show the commands" — a
single run's command folds the same way. A ubatch above its batch is dropped
from the search with a warning instead of blocking it. Draft tokens are an
axis of their own: ticking 2 and 3 queues one run per count, and only where
speculation is on. Once a run starts, the Results panel follows it: one row
per run, filled in from bench2's own index as each scenario is recorded. The
Autotune history page groups every configuration queued by one press of Start
into a single series, filtered by lane, backend, speculation and build, sorted
by any column, with ▸ expanding the series into its runs and scenarios. Old
index rows without a series id remain one row per run. Each index row keeps the ordered
`devices` list and `tensor_split`; the history shows both in `GPU order / split`
and older rows fall back to the same values in `run.json`. Automatic placement
is written as `auto`, not as an ambiguous missing value. bench2 declares an
`mtp_draft_n` column in its index but never fills it, so the page reads the mode and the
lookahead from the run name, which is named after the configuration — that
is what makes a row legible as `mtp n2` rather than silently `none`.

Every form submission writes the run down, so the pages do not need a link to
know what was being worked on. The launch settings of the run — everything the
Server page launches — go to `build_logs/gui2/server-state.json`; they are
written by whichever page edited them last, because both forms describe the
same run. Autotune's own axes (levels, batch sizes, KV and the rest of the
sweep) go to `build_logs/gui2/autotune-state.json`, keeping every ticked value
rather than only the last. Opening `/server` or `/autotune` with no link at all
brings back the run and the sweep as they were left, across a GUI restart; a
link that names a few settings overwrites exactly those and leaves the rest as
the form was. The API key is never written down, so nothing that was not typed
into the address bar can come back through it. Autotune's workload and sweep
survive a Server link that changes only the model, build and devices.

bench2 spawns the server inside a Windows job with kill-on-close and stops
it hard after a short grace period, so no interrupted or RPC-hung bench
can leave its GPUs — or the worker machine's — busy longer than a minute.

The layer split is edited with one slider per device (however many cards the
build has) instead of a text list: the bars always sum to the scale and write
the `-ts` list the form submits. Every response that redraws the device picker
also carries the balancer out of band, so a third card draws a third bar in
the same answer and the face never needs a reload to catch up.

The second machine is reduced to one decision and one file. The form asks
for the machine's address, writes a `rpc-worker-<port>.bat` that opens the
firewall and starts the worker, and a button puts `address:port` into the
Worker addresses box — so the recipe is: run the file there as Administrator,
press Check here, tick `RPC0`. Nothing is executed remotely and no
credentials are held, because the worker machine belongs to whoever is
sitting in front of it, and reaching over would need a password the GUI has
no business keeping. A Check also remembers the worker in the Server form's
own state, so the Autotune page opens with it in the box, and pasting an
address there refreshes the device list in place instead of asking for the
Server page first. The two tabs are plain links over that shared state, so a
worker typed after the page loaded survives Server → Autotune → Server and
never has to be entered twice.

Nothing on it is typed that can be ticked or dragged instead. Each axis is a
row of values to tick rather than a comma-separated line to spell: one ticked
is a measurement of it, two is a search between them, and the difference is
visible without reading. The rows are also honest about what is possible — a
context the model was not trained for is not offered, because the sweep would
spend a whole startup timeout finding that out — while a value that arrived
from a link or an earlier sweep keeps its place whatever the ladder says.
Every bounded number is a slider with a caption in the unit a person judges it
by (`3 minutes`, `≈ 12 words`, `≈ 6.0K tokens in front of every prompt`), and
every on-or-off is a pressable word with its sentence underneath rather than a
bare box in a grid.

What it adds is the arithmetic: how many requests a prompt set, a repeat count
and five sweep axes multiply out to, and the longest the run's own timeouts
would let that take. Every error it reports is one the script would otherwise
announce by exiting — after it had been launched, and often after it had
already worked through part of the sweep.

It also prices the sweep against the cards before it starts. A configuration
too big to load is not skipped: the server fails, the script writes
`CONFIG FAILED` and moves on, so each one costs a whole startup timeout and
returns nothing. The page says how many of them there are, what the heaviest
wants, what the largest one that does fit is, and how much time the failures
would take — from the model header, so no process is started to find out.

And it closes the loop with the history. Every earlier measurement of the same
model is one row of a table — when, on which build, which level, the four
settings it ran with and the speed they produced — read down a column instead
of as paragraphs saying nearly the same thing. The settings come from that
run's own `run.json`, because bench2's index records what a run measured and
never what it was measured with; a row whose folder has since been deleted
keeps its numbers and loses only its link. Each row ends in `use`, which puts
that row back on the rows below — its level and its four settings, nothing
else — so the next attempt differs from a known one by a single thing.

Nothing is written over by accident, because a result folder is named after
what it holds: `vk-qwen3-8-27b-q4-k-m-l2-b8192-u1024-q8_0-none`. Trying one
combination after another used to land every attempt in the folder the last one
wrote, and the way out was typing a fresh name before each — which is the whole
of the work when the point is to try combinations. A clash can now only mean
the same thing measured twice, which is worth saying plainly: that is what
re-checking a build is, and the page says so instead of warning about a name.

## Facts about llama.cpp worth not rediscovering

- `--parallel N` **divides** the context: `n_ctx_seq = pad256(n_ctx / N)`, and
  `n_ctx` is then re-derived as `n_ctx_seq * N`. `--kv-unified` pools it
  instead. Source: `src/llama-context.cpp`.
- `--threads-http` left unset becomes `max(n_parallel + 4, hardware_concurrency
  - 1)`; `-t` unset becomes the *physical* core count. Sources:
  `tools/server/server-http.cpp`, `common/common.cpp`.
- In a shutdown memory breakdown, `CPU_Mapped` is the model file mapped into
  RAM and `Vulkan_Host` is pinned host memory. Neither is VRAM; counting
  either lands the total gigabytes high.
- A draft model's weights are missing from the breakdown table's `model`
  column and appear in `unaccounted`. Summing the allocation lines is more
  accurate than the table.
- RPC protocol: `HELLO` is pinned to command 14 by a `static_assert` so a
  client may ask the version before agreeing to anything. Every other command
  number is only valid within a matching major version. Framing is
  `cmd(1) | size(8) | payload` out, `size(8) | payload` back.
- `rpc-server` exposes **all** its accelerators unless `-d` says otherwise, so
  one address can occupy several `RPCn` names.
- A split model is `<stem>-00001-of-00003.gguf`, must be loaded through its
  *first* part, and llama.cpp finds the rest from that name itself
  (`llama_get_list_splits`). The later parts carry no architecture at all, so
  the name is the only way to recognise them; sizing a split model by the file
  it was handed underestimates it by however many parts follow.
- The GGUFs in this lab do not carry `nextn_predict_layers`, so an MTP
  conversion is recognisable only by its name and its one extra layer. Same
  rule as `agent_workload_bench.is_mtp_model_name`.

## Facts about the bench script worth not rediscovering

- `--tasks v2-mini` is **one** prompt (`v2_write_function`). Its own `--tasks`
  help text claims two; the code that filters `TASKS_V2` is what runs.
- `--ctx-size` above 131072 exits 4 before anything starts unless
  `--allow-ctx-above-16k` is given. The flag's name predates the limit.
- `--autotune-min-ctx` defaults to 131072 and **discards** every swept context
  below itself, so a sweep of smaller ones ends as "empty autotune config
  list" unless the minimum is lowered with it.
- The sweep is an `itertools.product`, checked against `--autotune-max-configs`
  before the first server starts: one more value on any axis multiplies the
  whole run. Exceeding the cap is only fatal with `--no-autotune-smart-prune`;
  with pruning on — the default — it prints a warning and works through the
  list anyway, so the GUI reports the same excess as a warning or an error
  depending on that one box.
- The autotune loop overwrites `ctx_size`, `batch_size`, `ubatch_size`,
  `cache_type_k` and `cache_type_v` on a copy of its own arguments for every
  configuration, and appends its own `--spec-type` to `--server-extra`. Naming
  any of the six alongside the sweep describes a run that does not happen — and
  in the speculative case actively misfiles it, because llama-server obeys the
  *last* `--spec-type` while `infer_spec_mode` reads the *first*.
- The priming pass is decided per configuration, from that configuration's
  speculative mode: a sweep of `none,ngram-mod` primes half of itself.
- A configuration whose server fails to start does **not** stop the sweep: the
  `TimeoutError` / "server exited before becoming ready" cases print
  `CONFIG FAILED` and continue to the next one. So an out-of-memory
  configuration costs a full `--startup-timeout` (900 s by default) and yields
  nothing — which is why the page weighs every configuration against the cards
  first.
- `parse_int_csv` keeps the values it can read and drops the rest, so `128k` on
  a numeric sweep axis shrinks the sweep without a word.
- A sweep writes **one** row to `BENCH_RUNS.csv` for the whole run: `batch`,
  `ubatch`, `kv_k` and `kv_v` hold the literal string `sweep`, the speed columns
  hold the winner's, and what it actually chose survives only in `best_config`
  (`ctx=12288 b=8192 ub=1024 kv=f8_e4m3 spec=none extra=base extra_args=<none>`).
  Per-configuration numbers live in the summary CSV beside it, not here.
- The script has no `auto` for flash attention. `--flash-attn` is a
  `BooleanOptionalAction` defaulting to on, and it passes `--flash-attn on|off`
  to llama-server, so the Server page's `auto` is sent as `on`.
- `--task-ids` is split on commas only, and an id that is not in the selected
  set exits 5.
- The script sends no `Authorization` header, so forwarding `--api-key` gives
  it a server that answers 401 to everything. It owns `--host` too, so the
  server it starts is loopback-only and the key would guard nothing.
- `--autotune-resume`, `--autotune-smart-prune` and `--write-diagnostics` are
  `BooleanOptionalAction` with default `True`: leaving the flag out does not
  turn them off, only `--no-...` does.

## Validation

```powershell
python -m compileall -q <new package>
python -m pytest tests/          # core must be testable without the web layer
git diff --check
```
