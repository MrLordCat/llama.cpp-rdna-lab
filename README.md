# llama.cpp-rdna-lab

> **Project status:** Active development will be limited for the near future, and significant updates are unlikely in the short term. The cost of the AI models used for development—particularly DeepSeek—has increased, while my subscription-based model access is currently being prioritized for other projects. Maintaining several AI-heavy projects in parallel is therefore not financially practical at the moment.
> The repository is not abandoned. I will continue to maintain it when necessary and may still make smaller fixes or improvements, but larger optimization and research work will resume when resources allow.

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for **AMD Radeon RX 9000
(RDNA4) 16 GB cards** on Vulkan and ROCm. It runs Qwen4-35B-A3B and Qwen3.8-27B on one or
two cards and NemoChonk Nano 95B-A7B on two, with long prompts (whole repositories, agent
tool output). Two scripts build it and start it with settings picked for your machine.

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

Tokens per second, reading / writing: one long prompt, then 256 tokens of answer. The `serve` plans, 8-bit KV, Windows 11,
Ryzen 7 5800X3D, 64 GB DDR4, two RX 9070 XT 16 GB at stock settings with no display attached. More tables, short prompts
and the conditions of every run: [docs/RESULTS.md](docs/RESULTS.md).

### 64K prompt

| Machine | Model | ROCm | Vulkan | Where the model is |
| --- | --- | ---: | ---: | --- |
| 2 cards | Qwen4-35B-A3B Q4 | 5132 / 100 | 4905 / 100 | VRAM |
| 2 cards | Qwen4-35B-A3B Q4, MTP | 4976 / 131 | 4862 / 134 | VRAM |
| 2 cards | Qwen4-35B-A3B Q6 | 4481 / 97 | 4909 / 94 | VRAM; on ROCm one card's KV in RAM |
| 2 cards | Qwen3.8-27B Q4_K_M | 1512 / 34 | 1431 / 29 | VRAM |
| 2 cards | Qwen3.8-27B Q4_K_M, MTP | 1473 / 61 | 1503 / 58 | VRAM |
| 2 cards | **NemoChonk Nano 95B-A7B** Q4_K_XL | 2482 / 36 | no plan | 5 expert layers in VRAM, 9 in RAM, 14 on NVMe |
| 1 card | Qwen4-35B-A3B Q4 | 1704 / 48 | 1667 / 52 | KV and 29 of 40 expert layers in RAM |
| 1 card | Qwen4-35B-A3B Q6 | 1179 / 36 | 1155 / 40 | KV and 34 of 40 expert layers in RAM |
| 1 card | Qwen3.8-27B IQ4_XS, MTP, 31K prompt | does not fit | 866 / 57 | VRAM, 48K context |

- Measured on 2026-12-20, NemoChonk on 2026-12-23. The prompt is the same text for all: 64K tokens, 53K for NemoChonk.
- **One slow slot.** One card of this machine runs at PCIe 4.0 x4 because of a hardware fault, and the one-card rows use
  it. On the x8 card, Vulkan read and wrote 2582 / 71 (Q4) and 1980 / 61 (Q6) on 2026-12-15, with the cards tuned a few
  percent above stock.
- Qwen3.8's 34 t/s on ROCm include accepted drafts; without drafts ROCm writes at 30 and Vulkan at 29.
- **NemoChonk** writes faster in longer answers: 44 t/s over 1,400 tokens after a 60K prompt, 49 after a short one.
  The first long prompt after a start reads at 2270. Upstream on this machine read a 46K prompt at 537 t/s and wrote 16.5-19.5.
- **Copied text is much faster.** `ngram-v2` drafts, on by default, propose text the conversation already holds. Eight
  file edits with Qwen4 Q4: 117 t/s without drafts, **391** with them, **448** together with MTP. Prose stays the same
  ([table](docs/RESULTS.md#with-and-without-ngram-drafts)).

### Long context

| Model | Machine | Context | Prompt | Reading | Writing |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4 | 2 cards, ROCm | 475K | 462K | 3480 (133 s) | 73-77 |
| Qwen4-35B-A3B Q4 | 2 cards, Vulkan | 475K | 462K | 3660 (126 s) | 64-68 |
| **NemoChonk Nano 95B-A7B** Q4_K_XL | 2 cards, ROCm | 512K | 293K | 2270 (129 s) | 39.5 |
| **NemoChonk Nano 95B-A7B** Q4_K_XL | 2 cards, ROCm | 256K | 195K | 2458 (79 s) | 42; 33 in short agent turns |
| Qwen3.8-27B Q4_K_M | 2 cards, ROCm | 262K | 238K | 738 (323 s) | 22 |
| Qwen4-35B-A3B Q4 | 1 card (x8), Vulkan | 200K | 189K | 2394 (79 s) | 65 |

The Qwen rows on two cards are agent sessions: the server reads a repository as tool results, then answers 10 turns and
finds 8 of 8 hidden records; writing is for turns where no draft was found. NemoChonk also found 8 of 8 in such a session
at 235K. Its 42 and 39.5 t/s are the mean of 1,500 tokens. Details: [the 475K session](docs/RESULTS.md#a-475k-agent-session),
[NemoChonk](docs/RESULTS.md#nemochonk-nano-95b-a7b-rocm-2026-12-23), [R176](docs/research/experiments/R176_rocm_475k_context.md),
[V174](docs/research/experiments/V174_one_card_oom_external_report.md).

## Quality

KL divergence of the next-token probabilities against upstream llama.cpp with an f16 KV cache (wikitext-2, 0 = identical):

| Model | fork, f16 KV | fork, f8 KV | upstream against itself |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B Q6 | 0.018 | 0.019 | 0.016 |
| Qwen4-35B-A3B Q4 | 0.018 | 0.019 | 0.016 |
| Qwen3.8-27B Q4_K_M | 0.001 | 0.003 | 0.001 |
| NemoChonk Nano 95B-A7B Q4_K_XL (ROCm) | 0.001 | 0.002 | 0.001 |

"Upstream against itself" changes nothing but upstream's ubatch size or matmul route: that is how far correct kernels
drift apart. The Qwen rows are Vulkan with 3 x 16K tokens; ROCm reads the same or closer. NemoChonk was measured with
2 x 8K tokens. Drafts, MTP and the one-card plans are checked too: [all checks](docs/RESULTS.md#quality-all-checks).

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

Keep Qwen4 and NemoChonk on an NVMe drive: parts of them are read from disk while they run.

### 4. Run

```powershell
.\serve.ps1 q6                  # or q4, qwen38, nemochonk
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
measured. `.\serve.ps1 nemochonk` needs this build and finds it in `build-rocm*` by itself.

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
