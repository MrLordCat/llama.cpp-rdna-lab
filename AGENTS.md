# Agent Instructions

This file describes the active `master` checkout: the folder that holds this
file. `GUI2.md` remains the operational reference for the local GUI and its
Windows/Linux launchers; its old `gui-2.0` worktree handoff text is historical.

## Project identity

This is `llama.cpp-rdna-lab`, a local fork for Windows and two AMD Radeon RX
9070 XT GPUs. It combines a local web GUI (GUI 2.0 in `gui2/`), long-context
benchmark/autotune tooling, MTP and local ggml performance work. Do not
treat it as a clean upstream checkout.

The repository root is the folder that holds this file; on the current machine
that is:

```text
C:\Users\ChirsWork\Documents\GitHub\llama.cpp-with-GUI
```

Resolve models, builds, logs, scripts and GUI launches from the repository
root, and the toolchains from its parent folder (`..\toolchains\winlibs-ucrt`,
`..\rocm102-venv`, the reference upstream build in `..\llama.cpp-upstream`).
Do not hard-code an absolute path in new scripts. Older notes name
`D:\GitHub\llama.cpp-with-GUI`, `C:\Users\Chris\...` or a `D:\GitHub\llama.cpp-gui2`
worktree: those are earlier machines and checkouts, historical only.

## Current focus (user, 2026-12-23)

- **ROCm only.** Do not change, tune, port to or benchmark Vulkan until the user says so. An idea for Vulkan goes to
  `DEFERRED.md`. A change of shared code (`src/`, `common/`, the ggml core, the server) must still build there, no more.
- Main model: Qwen4-35B-A3B (`qwen4exp`, Q4 and Q6). Control: Qwen3.8-27B Q4_K_M. NemoChonk Nano 95B-A7B has its own goal: a
  large context, prompts at 2000 t/s, writing at 40 t/s, without paying in quality. Muse Glimmer 1.5 30B Q6 is there for quality.
- Where the work stands: the newest `R###` note, its "Next" list, and `DEFERRED.md`.

## Working rules of the user

- Work on `master` only, no new branches. Commit locally when a stage is done. Push only on an explicit command; one
  command covers one push.
- The GPUs are free unless the user says otherwise; no permission is needed for a normal benchmark. Ask before a single GPU run
  longer than 10 minutes. Never run the full `test-backend-ops`, only `-o`/`-p` selections.
- No long chains of runs. The cheapest check that can fail comes first, long ones only when it passed. Name the duration in
  advance, show each result, write documents while a run goes on. The full gate runs once, before the commit.
- A mismatch or a drop in speed is searched with the shortest run that shows it: a difference from the first token needs a request of a few tokens,
  a slower prompt one lane level. Full agent sessions and the gate only run when the small tests show no error and no regression.
- What does not fit in VRAM runs one context tier lower (475K, 256K, 128K). No plans at the edge without a separate command.
- Universality is not traded for speed. No optimization may favour some languages or kinds of text (a shortened vocabulary, a
  shortlist of frequent tokens), not even in drafts or with an automatic fallback. Speed tests of drafts include Russian text.
- Do not spend time on a ROCm gap whose cause is how Windows allocates VRAM.
- Do not copy upstream by default. Something missing is a chance to build it better for this machine; upstream is the
  reference for correct output.
- Every adopted change gets a fresh neighbouring measurement and a correctness check, recorded in `docs/research/`.
- The main README keeps the main results only (agent sessions). Details and the L3 table (64K prompt, `readme-*` lanes) stay
  in `docs/RESULTS.md`; keep both. A new model gets a `readme-*` and an `agent-*` lane.
- Show live output of long commands (`| Tee-Object`), not an empty terminal.
- The cards run at stock voltage.
- Replies to people outside are written as "I": the project has one author. Draft them, do not post.
- Closed, do not reopen: turboquant, Q4_K16, DFlash, Q3_K_S, release v0.1.0, ROCm 7.x.
- Facts about the machine, traps of measuring and of the code: [docs/LESSONS.md](docs/LESSONS.md). Read the section that
  fits the task before starting; put new final lessons there, not into the agents' memory.

## Supported backends

Only these local compute backends are supported:

- CPU;
- Vulkan;
- ROCm/HIP.

The optional CPU BLAS backend was removed on 2026-12-20: it was not built in
this fork's profiles and is not needed for GPU inference.

RPC is an active transport, not a fourth local compute backend. It is compiled
only in the Vulkan profile and is used by GUI 2.0 to expose remote devices as
`RPC0`, `RPC1`, and so on. ROCm builds keep `GGML_RPC=OFF`.

Do not restore native CUDA, Metal, SYCL, OpenCL, CANN, MUSA, WebGPU or other
removed backends. `ggml/src/ggml-cuda` is retained only as the CUDA-compatible
source layer compiled by `ggml-hip`; its native CUDA CMake entry point is
intentionally removed. Read `docs/SUPPORTED_BACKENDS.md`.

## Supported models and tools

- Runtime model implementations are deliberately limited to the entire Qwen
  family (`qwen`, Qwen2/3/3.5/4-exp, MoE, Next and VL variants) and BitNet,
  which is the loader used by `Ternary-Bonsai-27B-PQ2_0.gguf`.
- Two other runtime models, both ROCm only and added by user decision: NemoChonk (`nemochonk`, R177, 2026-12-22) and Muse Glimmer 1.5
  30B (`muse-glimmer`, R190, 2026-12-25: UD-Q6_K_XL, no drafter).
- `src/CMakeLists.txt` is the authoritative model whitelist. The architecture
  metadata can still recognize older GGUF names so an unsupported file fails
  with a clear error; recognizing a name does not make its runtime available.
- Keep `tools/server/public/` and `LLAMA_BUILD_WEBUI=ON`. The built-in
  llama-server WebUI is the fast manual test surface; GUI 2.0 is the lab UI.
- `LLAMA_TOOLS_WHITELIST` and `LLAMA_EXAMPLES_WHITELIST` are the authoritative
  build lists. Add a target there only when a current Qwen/BitNet, MTP,
  long-context, model-preparation or RPC workflow needs it.

## Local hardware

- Windows 11, AMD Ryzen 7 5800X3D, 64 GB RAM.
- Two AMD Radeon RX 9070 XT 16 GB, target `gfx1201`.
- ROCm 10.2 Python SDK (`rocm[libraries,devel,device-gfx1201]==10.2.0`) in the
  active Windows `build-rocm102` profile. User rule of 2026-12-16: this fork
  works only with the newest TheRock ROCm, so do not open a 7.x profile again;
  the `build-rocm72` numbers in older notes stay historical and are not
  comparable with 10.2 (clang 24 reads prompts 18-26% slower there).
  Build recipe and its three easy-to-miss steps: `docs/build.md`.
- Vulkan normally uses `Vulkan1,Vulkan0`, with GPU1 first because GPU0 handles
  display/system load.
- ROCm production and long-context benchmarks use both GPUs as
  `-dev ROCm1,ROCm0 -sm layer`. Muse Glimmer and Qwen3.8 add `LLAMA_TP=1`: both
  cards compute one half of every layer (R191, R192). There the second device of
  the list also holds the MTP block of Qwen3.8.
- User directive (2026-10-05): all GPU benchmarks, including isolated kernel
  timing, must use both GPUs. Do not substitute single-GPU timing or two
  separate single-device runs for a dual-GPU benchmark. For standalone
  kernels, state the work partition and measure completion of both devices;
  use a single GPU only if the user explicitly requests that exception.
- Do not set `LLAMA_OUTPUT_DEVICE=ROCm1` for that ROCm order. The default output
  placement on the last device (`ROCm0`) keeps the layer pipeline monotonic;
  forcing output back to `ROCm1` adds a second cross-device boundary and can
  nearly halve long-prompt evaluation throughput.
- ROCm on Windows must use Ninja and ROCm clang, not the Visual Studio
  generator.

## Driver safety

This machine has experienced driver drops during discovery and process teardown.
The following rules are mandatory:

- call `hipMemGetInfo` only while no GPU server, model load, benchmark or other
  HIP/Vulkan discovery is active; an idle direct probe passed on both GPUs
  after the clean Windows installation on 2026-07-14, but concurrent use
  remains unvalidated;
- never run `bash scripts/stage-vulkan-dlls.sh`;
- never use `llama-server --version` or `llama-server --help` as a build probe;
- stop `llama-server` gracefully and wait for exit before considering a forceful
  fallback;
- do not hard-kill a GPU server during load, prompt evaluation or decode;
- do not run hardware discovery commands while a benchmark is active;
- do not start a benchmark when another `llama-server` is still listening.

Use process existence, file timestamps, CMake targets and HTTP readiness for
validation without launching extra backend discovery paths.

## Worktree and editing

- The worktree may contain changes from another agent. Never revert changes you
  did not make.
- Check `git status --short --branch` before editing.
- Use `apply_patch` for manual edits.
- **Search tool rule (mandatory): never run `grep` (or `find ... -exec grep`)
  in terminal commands. On this NTFS/ROCm workspace `grep` walks build trees
  and hangs; it is banned for all agents. Use `rg` (ripgrep, already
  installed) or `scripts/srcgrep.sh` instead. The VS Code `grep_search` tool
  is allowed - it is ripgrep-based and honors `.gitignore` (build*/*.o/*.so
  are excluded).**
- Never use `git reset --hard`, destructive checkout, or broad cleanup commands.
- There is no broad upstream sync. Import individual upstream changes only
  when they serve the supported Qwen/BitNet, CPU, Vulkan or ROCm surface.
- Avoid `cmd.exe` wrappers for long builds and benchmarks; use PowerShell or
  direct executables.

`.github/`, `.subharness/` and `.vscode/` left the repository on 2026-12-29 and exist only on this machine: git has no copy of later
changes, so never delete or clean them. The last tracked version is in commit `6fb6081d0`.

Protected local paths:

```text
.github/**
.subharness/**
.vscode/**
docs/**
README.md
AGENTS.md
AGENT_WORKFLOW.md
BENCHMARKS.md
MTP.md
QWEN_SPEED_RESEARCH.md
UPSTREAM_SYNC.md
gui2/**
scripts/bench2.py
```

## Instruction precedence and multi-agent work

- This file contains global mandatory rules. Task-specific instructions may
  tighten them, but never relax backend, driver-safety, worktree, or validation
  requirements.
- For subagents, parallel research, independent review, repository cleanup, or
  BYOK model routing, read and follow `AGENT_WORKFLOW.md`.
- The coordinating agent owns the plan, shared integration files, final
  validation, and user-facing answer. Subagents receive bounded scopes and
  explicit file ownership.
- Read-only investigation may run in parallel. GPU discovery, model servers,
  and benchmarks always have exactly one sequential owner.
- Shared agent definitions remain model-neutral. At dispatch time the
  coordinator must actively choose and pass an explicit BYOK model for each
  subagent; never rely on `auto`, and never store provider credentials or
  endpoints here.

## Performance policy

- The models and their goals are in "Current focus" above.
- Preserve model-scoped targets: a number measured on one model or quant is
  not a claim for another.
- MTP performance is measured against an adjacent `spec=none` decode baseline.
- MTP is expected to accelerate decode, not prompt evaluation.
- Compare only equal backend, model, context, batch/ubatch, KV, split, cache
  policy, prompt scale and background load.
- When a game or other GPU workload is active, record it and use an adjacent
  baseline under the same load.
- Use short runs for diagnosis and a long run only for final confirmation.
- User rule (2026-12-15): at most two runs per benchmark configuration (`-r 2`, two adjacent A/B pairs). The
  machine is stable and a third run adds nothing; more only when the user asks.
- Keep cold-first and steady-session results separate.
- Use `build_logs/agent-workload/BENCH_RUNS.csv`, `BENCH_RECENT.md` and
  `BENCH_LANES.md` as canonical generated history.
- Keep only benchmark records and artifacts dated `2026-07-01` or newer. Raw
  server logs, traces, screenshots and superseded aggregate files stay ignored.
- Record accepted/rejected changes in `docs/research/` and do not leave a
  rejected runtime experiment enabled by default.

Before new performance work, read:

- `BENCHMARKS.md`;
- `docs/research/major-topology/README.md`;
- `docs/research/decode-hotspots/C01_RESUME_PLAYBOOK.md` when present;
- `DEFERRED.md`, the single list of work that was measured and then put off;
- the latest relevant research note (`R###`/`V###`, earlier `D###`).

A new note starts from [docs/research/TEMPLATE.md](docs/research/TEMPLATE.md). Its Status block (state,
best result, open question, next step) stays at the top and is updated at the end of every session that
touches the note.

When a note's "Next" item is dropped rather than done, move it to `DEFERRED.md`
with its note, its reason and what would close it; remove the entry when it lands
or is rejected.

Work on the tooling itself (build and environment scripts, checks, the lab toolkit,
the quality gate) follows `TOOLING_PLAN.md`: take its next open item and tick it
off, with the commit, when it lands.

### Research note names (rule of 2026-12-16)

A research note under `docs/research/experiments/` begins with the letter of the
backend it studies, then the number, then the subject:

- `R` - ROCm/HIP, for example `R172_rocm_decode_kernels.md`;
- `V` - Vulkan, for example `V173_<subject>.md`;
- `C` - CPU, when a lane is about the CPU backend itself.

The number is one counter shared by all letters and continues the old `D###`
series: after `D171` comes `R172`, then `V173`, and so on, so the file name still
says in which order the notes were written. One note studies one backend; work
that spans two backends gets one note per backend, and each names the other.
A change that is not backend-specific (sampling, server, scripts, model loading,
documentation) keeps the letter of the backend it was measured on.

Notes up to `D171` keep their names. `D` means "written before this rule, mixed
backends"; do not rename them and do not reuse the letter for new notes.

## MTP status

MTP is implemented through the upstream NextN extraction pipeline. Vulkan has
local warm-cache and safe small-row dispatch optimizations. Measured on the
2026-12-15 README lanes (two cards, serve plans, one run per cell): Qwen4 Q4
`1.17x` at 8K and `1.30x` at 64K, Qwen3.8 Q4_K_M `1.68x` and `2.05x`. The
earlier `1.29-1.42x` range and the rule not to document `1.6-2x` described the
state before D165/D169; quote a measured lane, not a range.

For vision requests, validate with `Spec: None` first. MTP-enabled GGUF is
required for `--spec-type draft-mtp`.

## Minimum validation

The checks live in `.subharness/checks.json` (local, not in the repository); an agent runs them with the
`run_checks` tool (all of them, or by name), a person with the same commands
in PowerShell 7. None of them starts a GPU program.

| Check | Command | Run it for |
| --- | --- | --- |
| `python-compile` | `python -m compileall -q gui2 scripts run.py` | Python and GUI changes |
| `gui2-tests` | `uv run --no-project --with-requirements gui2/requirements.txt python -m pytest gui2/tests -q` | GUI 2.0 changes |
| `lab-selftest` | `pwsh -NoProfile -File scripts/lab/selftest.ps1` | changes to `scripts/lab/` |
| `lab-unit` | `python -I -m unittest discover -s scripts/lab/tests -t scripts/lab` | changes to `scripts/lab/`, `configs/lab/`, `scripts/bench2.py`, `serve.ps1` |
| `build-cpu` | `pwsh -NoProfile -File scripts/lab/build.ps1 -Profile cpu` | CPU and build-system changes |
| `build-vulkan` | `pwsh -NoProfile -File scripts/lab/build.ps1 -Profile vulkan` | Vulkan changes |
| `build-rocm` | `pwsh -NoProfile -File scripts/lab/build.ps1 -Profile rocm` | ROCm changes |
| `diff-check` | `git diff --check` | every change, last |

`scripts/lab/build.ps1` sets up its own environment (`scripts/lab/env.ps1`:
winlibs for cmake/ninja/gcc, the Vulkan SDK, or the ROCm 10.2 SDK with
`HIP_PATH`, `ROCM_PATH`, the SDK `bin` first, `CMAKE_RC_COMPILER` and
`--rocm-device-lib-path`), configures a build folder only when it has no cache,
writes the full log to `build_logs/build-<profile>.log` and refuses to build
while a `llama-server`, `llama-bench` or `test-backend-ops` runs. Other targets:
`-Targets llama-server,test-backend-ops`. To run a built binary from a shell,
dot-source the environment first: `. .\scripts\lab\env.ps1 -Profile rocm`.
The manual recipes behind it are in `docs/build.md`.

Benchmarks and quality runs go through `scripts/lab/lab.py` (see
`scripts/lab/README.md`): `lab lane <id>` for the README speed lanes with answer
checks, `lab agent <lane>` for an agent session with tool calls (about a minute;
`--size medium` and `--size max` are the main bench, 3 to 10 minutes each),
`lab ab` for an A/B pair, `lab matrix d171-quality` for the KLD table,
`lab runs` / `lab report` for the run history. They preflight (no other GPU
program, free port and RAM), stop the server gracefully, and record every run.

Before committing a kernel, fusion, graph or speculative-decoding change, run the
quality gate of the backend it touches: `python -I scripts/lab/lab.py gate vulkan`
or `gate rocm` (about 8 minutes, both models: zero-draft and fusion bitwise,
golden hashes, ngram-v2 at `-ub 32`, short KLD against cached upstream bases;
see `configs/lab/gate/README.md`). Build the profile first: the gate refuses a
`llama-perplexity` older than `llama-server`. A golden change is made on purpose
with `--update-golden --note "why"`. While debugging run only the check that
matters (`--models q4 --only zero-draft`, under 2 minutes) and the full gate once,
before the commit. After a change of a fusion or of `ggml-alloc`, run that check
with `GGML_ALLOC_BY_SIZE=2` as well: another tensor layout shows kernels that read
memory the allocator has already given away (R178).

The gate runs without the prompt cache. After a change of launches, synchronisation, reads
from a card or state copies run `lab ext repeat <lane>` as well (1.5 to 3 minutes: short
prompts, prompts from the cache and changing kinds of requests, each asked twice), on
`readme-q4-mtp-rocm` and `readme-nemochonk-mtp`. R200 passed the gate with wrong bytes in
every parked prompt (R202).

Always finish with `git diff --check`. Do not run GPU server probes merely to
print version/help output.

## Upstream sync

`UPSTREAM_SYNC.md` is a selective-import guide, not authorization for a broad
merge. Inspect upstream commits, then manually port the smallest useful
core/runtime portion. Reject backend or model-family reintroduction. Shared
`ggml-cuda` kernel changes may be imported only when needed by HIP and verified
with a ROCm build.

## Pause/resume

Before pausing a performance branch, update the active resume playbook with the
lane contract, current baseline, open hypothesis, artifacts and next command.
On resume, repeat the adjacent baseline before drawing a new speed conclusion.
