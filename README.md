# llama.cpp-rdna-lab

> **Project status:** Active development will be limited for the near future, and significant updates are unlikely in the short term. The cost of the AI models used for development—particularly DeepSeek—has increased, while my subscription-based model access is currently being prioritized for other projects. Maintaining several AI-heavy projects in parallel is therefore not financially practical at the moment.
> The repository is not abandoned. I will continue to maintain it when necessary and may still make smaller fixes or improvements, but larger optimization and research work will resume when resources allow.

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for **AMD Radeon RX 9000
(RDNA4) 16 GB cards** on Vulkan. It runs Qwen4-35B-A3B and Qwen3.8-27B on one or two
cards with long prompts (whole repositories, agent tool output), and two scripts build
it and start it with settings picked for your machine.

## What is different

- **Long prompts do not slow down.** Qwen4's sparse attention is used while reading the
  prompt, not only while writing: a 64K prompt is read as fast as an 8K one. Upstream
  Vulkan reads the prompt with full attention
  ([#34375](https://github.com/ggml-org/llama.cpp/issues/34375)). Same machine, Qwen4 Q4:
  **+14%** prompt speed at 8K, **+35%** at 64K, **+64%** at 64K with MTP
  ([details](docs/RESULTS.md)).
- **8-bit KV cache on Vulkan** (`f8_e4m3`), half the size of f16. Upstream aborts with it
  on Vulkan ([#32315](https://github.com/ggml-org/llama.cpp/issues/32315)).
- **Bigger than VRAM, still fast.** KV cache and MoE experts can live in RAM or be read
  from the NVMe drive. Qwen4 Q6 with a 98K context runs on **one** 16 GB card.
- **Sized to your machine.** On Windows the fork sees what the desktop and other apps
  hold on each card and warns before Windows silently moves memory to shared RAM.
  `serve.ps1` / `serve.sh` pick where the weights, KV and experts go.
  Upstream's `-fit` moved all experts of one card to the CPU here: 1,330 t/s instead of 3,800.

LM Studio, Ollama and upstream llama.cpp run these cards too and are easier to install.
This fork is for long contexts and the larger quants on 16 GB cards.

## Results

Windows 11, Ryzen 7 7700, 32 GB RAM, RX 9070 XT 16 GB, Vulkan, KV `f8_e4m3`, 98K context
unless noted, 2026-12-11. Cells: prompt reading / writing speed, tokens per second.
Every run answers fixed questions about its prompt correctly.

| Machine | Model (`serve` preset) | 8K prompt | 64K prompt | What the script does |
| --- | --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q6 (`q6`) | 3779 / 66 | 4449 / 62 | KV and 4 expert layers in RAM (the desktop holds 1.5 GB of one card) |
| 2 cards, no desktop on them | Qwen4-35B-A3B Q6 (`q6`) | 3732-3845 / 83-87 | 4490-4499 / 80-82 | everything in VRAM (2026-12-06) |
| 2 cards | Qwen4-35B-A3B Q4 (`q4`) | 4987 / 75 | 4933 / 71 | everything in VRAM |
| 1 card | Qwen4-35B-A3B Q6 (`q6`) | 1704 / 41 | 1678 / 41 | KV and experts in RAM, 15 expert layers on NVMe |
| 1 card | Qwen4-35B-A3B Q4 (`q4`) | 2593 / 62 | 2435 / 56 | KV and experts in RAM |
| 2 cards | Qwen3.8-27B Q4_K_M (`qwen38`) | 1833 / 32 | 1518 / 27 | everything in VRAM |
| 1 card | Qwen3.8-27B IQ4_XS (`qwen38`) | 1175 / 35 | 31K: 1050 / 33 | everything in VRAM, 48K context |

With MTP (`-Mtp`: the model drafts 2-3 tokens ahead and checks them in one pass):

| Machine | Model | 8K prompt | 64K prompt |
| --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q6 | 3462 / 76 | 3978 / 76 |
| 2 cards | Qwen4-35B-A3B Q4 | 4569-4653 / 79-81 | 4812-4857 / 74-78 |
| 2 cards | Qwen3.8-27B Q4_K_M | 1784 / 45 | 1536 / 47 |
| 1 card | Qwen3.8-27B IQ4_XS, 48K context | 1095 / 54 | 31K: 894 / 58 |

On one card MTP does not pay at a 64K prompt. Qwen4 Q4 wrote 52 t/s with it and 56
without (its layer takes VRAM from the experts), and Qwen3.8 at a 98K context 20 against
32 (the KV moves to RAM). The scripts leave MTP off in these cases
([D164](docs/research/experiments/D164_fp8_cleanup_mtp_one_card.md)).
More tables, ROCm and the upstream comparison: [docs/RESULTS.md](docs/RESULTS.md).

## Quality

KL divergence of the next-token probabilities against upstream llama.cpp with an f16
KV cache (wikitext-2, 3 x 16K tokens; 0 = identical):

| Model | fork, f16 KV | fork, f8 KV | upstream against itself |
| --- | --- | --- | --- |
| Qwen4-35B-A3B Q6 | 0.019 | 0.019 | 0.016 |
| Qwen4-35B-A3B Q4 | 0.019 | 0.020 | 0.016 |
| Qwen3.8-27B Q4_K_M | 0.005 | 0.008 | 0.001-0.004 |

"Upstream against itself" changes nothing but upstream's ubatch size or matmul route:
that is how far correct kernels drift apart. With an f16 cache the fork stays at that
level and its perplexity is within 0.3% of upstream; sparse prompt reading and the
RAM/disk plans do not change it. The f8 cache costs Qwen4 nothing measurable and
Qwen3.8 a little (97.2% of tokens keep the same top-1, 97.5% with f16); q8_0 KV matches
f16 there. ROCm gives the same picture
([details](docs/research/experiments/D163_quality_gate_and_fp8_review.md)).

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

Keep Qwen4 on an NVMe drive: parts of it are read from disk while it runs.

### 4. Run

```powershell
.\serve.ps1 q6                  # or q4, qwen38
.\serve.ps1 q4 -Mtp             # faster writing (MTP), where it pays
.\serve.ps1 q6 -Ctx 65536       # smaller context, more room on the cards
.\serve.ps1 q6 -Devices Vulkan2 # one card (names: build-vulkan\bin\llama-server --list-devices)
.\serve.ps1 q6 -DryRun          # only print the plan and the command
```

```bash
./serve.sh q6        # same options: --mtp --ctx N --devices Vulkan0 --dry-run
```

The script finds the discrete cards and their free memory, the RAM and the CPU cores,
chooses the plan, prints it with the exact command, and starts the server. Open
<http://127.0.0.1:8080> for the chat, or point any OpenAI-compatible client or coding
agent at `http://127.0.0.1:8080/v1`. Ctrl+C stops it.

Tips:

- The plan uses the memory that is free at start. Close games and other GPU-heavy apps
  first. Cards are ordered by free memory, so the one that drives the display goes last.
- The first request is slow (the GPU warms up); the next ones run at full speed.
- If the server warns `only N MiB ... are free`, lower `-Ctx` or close apps: a full card
  spills into shared RAM and runs 5-15x slower.
- One card with `q6`: the first start writes a padded copy of the disk-resident experts
  (~10 GB, `.vkpad`) next to the model.
- To run your own command, start from the one the script prints. Every switch is listed in
  [docs/research/ENV_VARS.md](docs/research/ENV_VARS.md). Do not add `--no-mmap`.

**ROCm/HIP** builds work too (Qwen4 Q6, two cards: 3475-3782 / 70-73): see
[docs/build.md](docs/build.md). The scripts and the defaults above are for Vulkan.

**GUI (optional):** `python -m pip install -r gui2/requirements.txt` and `python run.py`
start a local web UI for building, launching and benchmarking ([GUI2.md](GUI2.md)).

## How it works

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains in one page what the fork changes,
what each part buys, how to turn it off and where the measurements are. It covers sparse
prompt attention, 8-bit KV on Vulkan, the Qwen4 lookup table, KV and experts in RAM or on
disk, sizing to the machine, MTP and the disk prompt cache.

## Documents

- [docs/RESULTS.md](docs/RESULTS.md): all measurements, upstream comparison, ROCm
- [docs/LONG_CONTEXT_QWEN4.md](docs/LONG_CONTEXT_QWEN4.md): long prompts up to 189K
- [docs/build.md](docs/build.md): every build option, ROCm
- [MTP.md](MTP.md), [BENCHMARKS.md](BENCHMARKS.md), [FORK_DETAILS.md](FORK_DETAILS.md),
  [docs/research/](docs/research/): experiments, accepted and rejected

Contributors: read [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) and
[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) first.

## License

Derived from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT
[LICENSE](LICENSE); bundled third-party components keep their own notices. Security:
[docs/SECURITY.md](docs/SECURITY.md).
