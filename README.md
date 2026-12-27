# llama.cpp-rdna-lab

> **Project status:** Active development will be limited for the near future, and significant updates are unlikely in the short term. The cost of the AI models used for development—particularly DeepSeek—has increased, while my subscription-based model access is currently being prioritized for other projects. Maintaining several AI-heavy projects in parallel is therefore not financially practical at the moment.
> The repository is not abandoned. I will continue to maintain it when necessary and may still make smaller fixes or improvements, but larger optimization and research work will resume when resources allow.

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for **AMD Radeon RX 9000
(RDNA4) 16 GB cards** on Vulkan and ROCm. It runs Qwen4-35B-A3B and Qwen3.8-27B on one or
two cards, NemoChonk Nano 95B-A7B and Muse Glimmer 1.5 30B on two, with long prompts (whole
repositories, agent tool output). Two scripts build it and start it with settings picked for your machine.

## What is different

- **Long prompts do not slow down.** Qwen4's sparse attention is used while reading the
  prompt, not only while writing: a 64K prompt is read as fast as an 8K one. Upstream
  Vulkan reads the prompt with full attention
  ([#34375](https://github.com/ggml-org/llama.cpp/issues/34375)). Same machine, Qwen4 Q4:
  **+35%** prompt speed at 64K, **+64%** with MTP
  ([details](docs/RESULTS.md)).
- **8-bit KV cache on Vulkan** (`f8_e4m3`), half the size of f16. Upstream aborts with it
  on Vulkan ([#32315](https://github.com/ggml-org/llama.cpp/issues/32315)).
- **Bigger than VRAM, still fast.** KV cache and MoE experts can live in RAM or be read
  from the NVMe drive. Qwen4 Q6 with a 98K context runs on **one** 16 GB card, and NemoChonk
  Nano, 50 GB of weights, on two with a 256K context.
- **Sized to your machine.** On Windows the fork sees what the desktop and other apps
  hold on each card and warns before Windows silently moves memory to shared RAM.
  `serve.ps1` / `serve.sh` pick where the weights, KV and experts go.
  Upstream's `-fit` moved all experts of one card to the CPU here: 1,330 t/s instead of 3,800.

LM Studio, Ollama and upstream llama.cpp run these cards too and are easier to install.
This fork is for long contexts and the larger quants on 16 GB cards.

## Results

What a coding agent's session feels like. The server reads a repository, then the model works through 13 tasks with real
tool calls: it reads and searches files, rewrites one, answers side requests, and gets old tool results cleared. All
times are measured at the client. The `serve` plans, 8-bit KV, Windows 11, Ryzen 7 5800X3D, 64 GB DDR4, two
RX 9070 XT 16 GB at stock settings.

| Model | Build | MTP | Context | First prompt, tokens | Reading it, t/s | Time | Next answer starts: typical / worst | Writing, t/s | Work after the first prompt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4 | ROCm | - | 128K | 102K | 4577 | 22 s | 0.3 s / 4 s | 96 | 55 s |
| Qwen4-35B-A3B Q4 | ROCm | yes | 128K | 102K | 4435 | 23 s | 0.3 s / 4 s | 123 | 49 s |
| Qwen4-35B-A3B Q4 | Vulkan | - | 128K | 102K | 4458 | 23 s | 0.4 s / 4 s | 93 | 62 s |
| Qwen4-35B-A3B Q4 | Vulkan | yes | 128K | 102K | 4441 | 23 s | 0.4 s / 7 s | 123 | 54 s |
| Qwen4-35B-A3B Q4 | ROCm | yes | 256K | 233K | 4468 | 52 s | 0.4 s / 6 s | 110 | 58 s |
| Qwen4-35B-A3B Q4 | Vulkan | yes | 256K | 233K | 4215 | 55 s | 0.5 s / 6 s | 110 | 63 s |
| Qwen4-35B-A3B Q4 | ROCm | - | **475K** | 456K | 3839 | 1 min 59 s | 0.4 s / 6 s | 76 | 75 s |
| Qwen4-35B-A3B Q4 | Vulkan | - | **475K** | 456K | 3804 | 2 min 00 s | 0.6 s / 6 s | 65 | 89 s |
| Qwen3.8-27B Q4_K_M | ROCm | - | 128K | 102K | 1683 | 60 s | 0.5 s / 14 s | 48 | 2 min 0 s |
| Qwen3.8-27B Q4_K_M | ROCm | yes | 128K | 102K | 1657 | 61 s | 0.7 s / 15 s | 70 | 93 s |
| Qwen3.8-27B Q4_K_M | ROCm | - | 262K | 233K | 1188 | 3 min 16 s | 0.6 s / 23 s | 41 | 2 min 27 s |
| Qwen3.8-27B Q4_K_M | ROCm | yes | 262K | 233K | 998 | 3 min 53 s | 1.0 s / 31 s | 67 | 2 min 11 s |
| NemoChonk Nano 95B-A7B Q4_K_XL | ROCm | - | 128K | 81K | 2492 | 33 s | 2.3 s / 9 s | 62 | 3 min 57 s |
| NemoChonk Nano 95B-A7B Q4_K_XL | ROCm | yes | 128K | 81K | 2504 | 32 s | 2.6 s / 9 s | 78 | 3 min 38 s |
| NemoChonk Nano 95B-A7B Q4_K_XL | ROCm | - | 256K | 211K | 2418 | 88 s | 2.7 s / 12 s | 58 | 4 min 20 s |
| Muse Glimmer 1.5 30B Q6_K_XL | ROCm | - | 128K | 80K | 1618 | 50 s | 0.8 s / 15 s | 42 | 4 min 12 s |
| Muse Glimmer 1.5 30B Q6_K_XL | ROCm | - | **475K** | 435K | 1052 | 6 min 54 s | 1.4 s / 31 s | 37 | 5 min 26 s |

- **The first prompt** is the repository the server reads at the start, once. After it the prompt cache works: every later
  request reads only what is new, 30 to 8,000 tokens.
- **MTP** (`-Mtp`) writes about 1.3x faster with Qwen4 and 1.5x with Qwen3.8 at 128K. It takes VRAM, so
  use it up to 256K with Qwen4 on these two cards; at 475K the script turns it off. With Qwen3.8 it fits up to the model's 262K.
  NemoChonk gains about 20%, and 43% when it writes a file back. Its MTP head is a file of its own, see the table of models.
- **Next answer starts** is the wait from sending a request to the first word. The worst case is the request after the
  client cleared three old tool results, when 16-20K tokens have to be read again.
- **Side requests** (a chat title, a subagent) do not push the main chat out: at 475K a title starts after 0.2 s and the next turn of
  the chat after 0.5 s ([R183](docs/research/experiments/R183_side_requests.md)).
- **Writing** is for new text. Text that the conversation already holds is copied much faster: Qwen4 rewrote a file at
  300-360 t/s ([ngram drafts](docs/RESULTS.md#with-and-without-ngram-drafts)).
- **NemoChonk** is 50 GB of weights on 32 GB of VRAM. The processor computes experts that are not in VRAM, while it writes
  ([R185](docs/research/experiments/R185_experts_on_the_cpu.md)) and in short prompts: 500-2000 new tokens are read in 0.6-1.4 s, 2.5-3.5 s before
  ([R195](docs/research/experiments/R195_nemochonk_short_prompts.md)). It always reasons before it answers, so its work takes longer.
- **Dense models use both cards on every layer.** They read all their weights for every token, so on ROCm each card computes one half of
  every layer at the same time: Muse Glimmer writes 42 t/s instead of 23 ([R191](docs/research/experiments/R191_two_cards_one_layer.md)),
  Qwen3.8 48 instead of 29, 70 instead of 52 with MTP ([R192](docs/research/experiments/R192_qwen38_both_cards.md)).
- **Muse Glimmer** is the quality choice: a dense model in 6 bits that reasons before every answer. It keeps 475K of context on the two cards
  ([R190](docs/research/experiments/R190_muse_glimmer.md)).
- All sessions in the table made every tool call as asked and recalled every hidden record. Measured on 2026-12-23, NemoChonk
  on 2026-12-24, Muse Glimmer and Qwen3.8 on 2026-12-25, one run each. The NemoChonk rows are older than the faster short
  prompts (R195), those without MTP also older than [R189](docs/research/experiments/R189_nemochonk_small_ops.md) (writing 7-10% faster in short tests).
- **Qwen4 on two ROCm cards writes faster than the table says**, by about 20%, with MTP by 50%: after the 64K prompt of the short test 126 t/s instead of 103, with
  MTP 191 instead of 128 ([R199](docs/research/experiments/R199_decode_kernels.md), [R200](docs/research/experiments/R200_no_idle_device.md),
  [R201](docs/research/experiments/R201_output_halves.md)). The sessions are not measured again yet; one of the two cards ran at PCIe 4.0 x4 then, both have x8 now.
  In short tests with MTP Qwen3.8 writes about 16% faster and NemoChonk 12% ([R202](docs/research/experiments/R202_halves_and_three_bugs.md)).

One card, Qwen4 Q6, the L3 bench (a 64K prompt on every plan) and the conditions of all runs: [docs/RESULTS.md](docs/RESULTS.md).
How the bench works and what it fixed: [R178](docs/research/experiments/R178_agent_sessions.md).

## Quality

KL divergence of the next-token probabilities against upstream llama.cpp with an f16 KV cache (wikitext-2, 0 = identical):

| Model | fork, f16 KV | fork, f8 KV | upstream against itself |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B Q6 | 0.018 | 0.019 | 0.016 |
| Qwen4-35B-A3B Q4 | 0.018 | 0.019 | 0.016 |
| Qwen3.8-27B Q4_K_M | 0.001 | 0.003 | 0.001 |
| NemoChonk Nano 95B-A7B Q4_K_XL (ROCm) | 0.001 | 0.002 | 0.001 |
| Muse Glimmer 1.5 30B Q6_K_XL (ROCm) | 0.001 | 0.002 | not measured |

"Upstream against itself" changes nothing but upstream's ubatch size or matmul route: that is how far correct kernels
drift apart. The Qwen rows are Vulkan with 3 x 16K tokens; ROCm reads the same or closer. NemoChonk was measured with
2 x 8K tokens, Muse Glimmer with 4 x 4K; up to 256K its plan keeps the keys in f16 (0.001). Drafts, MTP and the one-card plans are checked too: [all checks](docs/RESULTS.md#quality-all-checks).

## Quick start

### 1. Install the tools

- **Windows:** AMD driver, [Vulkan SDK](https://vulkan.lunarg.com/), [CMake](https://cmake.org/download/),
  [Ninja](https://github.com/ninja-build/ninja/releases), MinGW-w64 GCC 13+
  ([winlibs](https://winlibs.com/), UCRT).
- **Linux:** Mesa 25+ (RADV) or the AMD Vulkan driver, and
  `cmake ninja-build g++ glslc libvulkan-dev` (Fedora: `vulkan-loader-devel gcc-c++`).
- For the download: `pip install -U huggingface_hub`.

### 2. Build

```powershell
.\build.ps1 -MinGW C:\mingw64\bin     # Windows; the folder with g++.exe
```

```bash
./build.sh                            # Linux
```

The result is `build-vulkan/bin/llama-server`. If PowerShell refuses to run scripts:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### 3. Download a model

| Preset | Model | Download | Disk |
| --- | --- | --- | --- |
| `q6` | Qwen4-35B-A3B UD-Q6_K_XL, best quality | `hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir models/Qwen4-35B-A3B` | 49 GB |
| `q4` | Qwen4-35B-A3B UD-Q4_K_M, faster, less RAM | `hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir models/Qwen4-35B-A3B` | 33 GB |
| `qwen38` | Qwen3.8-27B, one card | `hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-IQ4_XS*" --local-dir models` | 13 GB |
| `qwen38` | Qwen3.8-27B, two cards | `hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-Q4_K_M*" --local-dir models` | 15 GB |
| `nemochonk` | NemoChonk Nano 95B-A7B UD-Q4_K_XL: `serve.ps1` only, ROCm build, two 16 GB cards, 64 GB RAM | `hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*" --local-dir models/NemoChonk-Nano-95B-A7B` | 50 GB |
| `muse` | Muse Glimmer 1.5 30B UD-Q6_K_XL: `serve.ps1` only, ROCm build, two 16 GB cards | `hf download unsloth/Muse-Glimmer-1.5-30B-GGUF --include "*UD-Q6_K_XL*" --local-dir models/Muse-Glimmer-1.5-30B/UD-Q6_K_XL` | 24 GB |

For `nemochonk -Mtp` also: `hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "mtp-*Q8_0.gguf" --local-dir models/NemoChonk-Nano-95B-A7B` (3.4 GB).
Keep Qwen4 and NemoChonk on an NVMe drive: parts of them are read from disk while they run.

### 4. Run

```powershell
.\serve.ps1 q6                  # or q4, qwen38, nemochonk, muse
.\serve.ps1 q4 -Mtp             # faster writing (MTP), where it pays
.\serve.ps1 q6 -NoNgram         # without ngram-v2 drafts (on by default)
.\serve.ps1 q6 -Ctx 65536       # smaller context, more room on the cards
.\serve.ps1 q6 -Devices Vulkan2 # one card (names: build-vulkan\bin\llama-server --list-devices)
.\serve.ps1 q6 -DryRun          # only print the plan and the command
```

```bash
./serve.sh q6        # or q4, qwen38; same options: --mtp --no-ngram --ctx N --devices Vulkan0 --dry-run
```

ngram-v2 drafts are on by default: the server proposes text the conversation already holds and checks up to
63 tokens of it in one pass, which pays when an agent rewrites a file. Prose is unchanged and the texts stay
the same ([details](docs/RESULTS.md#with-and-without-ngram-drafts)). Without MTP the scripts turn the drafts off when expert layers sit in
RAM (one card, or 2 cards when a desktop leaves too little VRAM): a long draft is checked in one pass that
reads every RAM expert over PCIe, and one rejected draft cost Q6 on one card 2 seconds.
`--spec-type ngram-mod` still selects the older drafter of
[D165 S1](docs/research/experiments/D165_decode_research_plan.md) for a comparison.

The script finds the discrete cards and their free memory, the RAM and the CPU cores,
chooses the plan, prints it with the exact command, and starts the server. Open
<http://127.0.0.1:8080> for the chat, or point any OpenAI-compatible client or coding
agent at `http://127.0.0.1:8080/v1`. Ctrl+C stops it.

The ROCm build compares the loaded weights with checksums before it answers and reads damaged parts again, because RAM that flips
a bit now and then gives slightly wrong answers without any error. The checksums are made at the first start (5-20 s) and
kept next to the model as `<model>.sums` ([R186](docs/research/experiments/R186_weights_check.md)).

Tips:

- The plan uses the memory that is free at start. Close games and other GPU-heavy apps
  first. On Windows the script also sees what other processes hold on each card: the card
  that drives a desktop gets the lighter part and stays within its memory budget (past it,
  prompt reading ran 4x slower there; a card of its own took it).
- A machine without monitors, reached by Remote Desktop: set the group policy "Use hardware
  graphics adapters for all Remote Desktop Services sessions" (Computer Configuration >
  Administrative Templates > Windows Components > Remote Desktop Services > Remote Desktop
  Session Host > Remote Session Environment) to Disabled, run `gpupdate /force` and sign out.
  The session then renders on the CPU and leaves the cards free (Q6 on 2 cards: 4856 instead
  of 2284 t/s prompt reading).
- The first request is slow (the GPU warms up); the next ones run at full speed.
- If the server warns `only N MiB ... are free`, lower `-Ctx` or close apps: a full card
  spills into shared RAM and runs 5-15x slower.
- Long contexts on one card: `q4` with `-Ctx 163840` or `-Ctx 204800` keeps 11 and 10 expert
  layers in VRAM. A 94K and a 189K prompt read at 2611 and 2394 t/s and write at 68 and 65 t/s,
  answers correct ([V174](docs/research/experiments/V174_one_card_oom_external_report.md) §10.2).
- One card with `q6`: the first start writes a padded copy of the disk-resident experts
  (~10 GB, `.vkpad`) next to the model.
- To run your own command, start from the one the script prints. Every switch is listed in
  [docs/research/ENV_VARS.md](docs/research/ENV_VARS.md). Do not add `--no-mmap`.

**ROCm/HIP** builds work too, and on most two-card plans they are faster
([ROCm against Vulkan](docs/RESULTS.md#rocm-hip-against-vulkan)). Build as in [docs/build.md](docs/build.md), put the SDK `bin`
on `PATH`, then pass the binary to the script: `.\serve.ps1 q4 -Bin build-rocm102\bin\llama-server.exe`
(`./serve.sh q4 --bin <path>`). The plans are the Vulkan ones with ROCm's extra VRAM counted where it was
measured. `.\serve.ps1 nemochonk` and `muse` need this build and find it in `build-rocm*` by themselves.

**GUI (optional):** `python -m pip install -r gui2/requirements.txt` and `python run.py`
start a local web UI for building, launching and benchmarking ([GUI2.md](GUI2.md)).

## How it works

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains in one page what the fork changes,
what each part buys, how to turn it off and where the measurements are. It covers sparse
prompt attention, 8-bit KV on Vulkan, the Qwen4 lookup table, KV and experts in RAM or on
disk, sizing to the machine, MTP and the disk prompt cache.

## Documents

- [docs/RESULTS.md](docs/RESULTS.md): all measurements, short prompts, upstream comparison, ROCm against Vulkan
- [docs/LONG_CONTEXT_QWEN4.md](docs/LONG_CONTEXT_QWEN4.md): long prompts up to 189K
- [docs/build.md](docs/build.md): every build option, ROCm
- [MTP.md](MTP.md), [BENCHMARKS.md](BENCHMARKS.md), [FORK_DETAILS.md](FORK_DETAILS.md),
  [docs/research/](docs/research/): experiments, accepted and rejected
- [DEFERRED.md](DEFERRED.md): what was measured and then put off, and what would close it

Contributors: read [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) and
[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) first.

## License

Derived from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT
[LICENSE](LICENSE); bundled third-party components keep their own notices. Security:
[docs/SECURITY.md](docs/SECURITY.md).
