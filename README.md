# llama.cpp-rdna-lab

> **Project status:** Active development will be limited for the near future, and significant updates are unlikely in the short term. The cost of the AI models used for development—particularly DeepSeek—has increased, while my subscription-based model access is currently being prioritized for other projects. Maintaining several AI-heavy projects in parallel is therefore not financially practical at the moment.
> The repository is not abandoned. I will continue to maintain it when necessary and may still make smaller fixes or improvements, but larger optimization and research work will resume when resources allow.

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for **AMD
Radeon RX 9000 (RDNA4) GPUs**. It runs large local models faster than
upstream llama.cpp on the same hardware, especially with long prompts (whole
repositories, long chats, agent tool output). It also has a local web GUI,
**RDNA LLM Studio**.

The fork is built and measured on two RX 9070 XT 16 GB cards under Windows
11. It also builds on Linux. Other GPUs may work, but they are not tested.

## What you get

- **Qwen4-35B-A3B** (the main model) fits in two 16 GB cards with a 98K
  context window. It reads prompts at about **4,500-4,800 tokens per second**
  and writes about **80-90 tokens per second**.
- **Long prompts stay fast.** A 189K-token prompt is read at 3,700-4,100
  tokens/s; before this fork's sparse attention work it was 1,345.
- The **Q6 version** of Qwen4 (higher quality than Q4) now also runs fully on
  two 16 GB cards, at the same speed as Q4.
- Faster than upstream llama.cpp on the same machine, for both prompt reading
  and writing. With MTP speculative decoding the fork keeps almost all of its
  prompt speed, while upstream loses 12-18%.
- Two backends: **Vulkan** (simplest, recommended) and **ROCm/HIP** (AMD's
  compute stack; an additional sparse-attention kernel was written for it).
- An OpenAI-compatible server (`llama-server`) that works with chat UIs and
  coding agents, plus the web GUI.

## Headline results

Reference machine: Windows 11, Ryzen 7 7700, 32 GB RAM, 2x RX 9070 XT 16 GB.
"Prompt" is how fast the model reads your input (prefill), "decode" is how
fast it writes the answer. Both are in tokens per second; higher is better.
Every run also has to answer six fixed questions about its long prompt
correctly.

Test sizes: **L1** ~8K-token prompt, **L2** ~31K, **L3** ~64K, **L4** ~94K,
**L5** ~189K.

### Qwen4-35B-A3B vs upstream llama.cpp (Vulkan, two GPUs, 2026-12-04)

| Test | This fork, prompt / decode | Upstream, prompt / decode |
| --- | --- | --- |
| L1 | **4770 / 92.2** | 4497 / 89.9 |
| L3 | **3792 / 84.8** | 3552 / 82.2 |
| L3 with MTP (n=2) | **3759 / 99.4** | 2925 / 86.5 |

Same model file (`UD-Q4_K_M`), same machine and settings, KV cache f16.
Upstream is ggml-org master `59b716523`.

### Long prompts (Qwen4 Q4, KV cache f8, 2026-12-05)

| Test | Before sparse prefill | Vulkan now | ROCm now |
| --- | --- | --- | --- |
| L3 (64K) | 3438 / 85 | **4560-4800 / 85** | 4666 / 75.5 |
| L4 (94K) | 2617 / 80 | 4234 / 80 | **4533 / 75.3** |
| L5 (189K) | 1345 / 68 | 3711 / 71 | **4105 / 68** |

Qwen4 already picks only about 2,100 of the past tokens that matter for each
new token. The fork now computes attention over just those tokens while
reading the prompt, so long prompts barely slow down.

### Qwen4-35B-A3B Q6 (Vulkan, two GPUs, KV f8, 2026-12-05)

| Test | Prompt / decode |
| --- | --- |
| L1 | 4588-4689 / 88-90 |
| L2 | 4704-4829 / 80-81 |
| L3 | 4544-4737 / 81-83 |

Before the 2026-12-05 changes, Q6 had to keep part of the model in system RAM
and managed 1,711 / 70 at L3. Use Vulkan for Q6: ROCm leaves about 1 GB less
free memory per card, so it still needs that offload at L3 (2,316 / 69.5).

### Other setups

- **One 16 GB card, Qwen4 Q4** (part of the model in system RAM): L1 1543 /
  38, L2 1660 / 35.5, L3 1189 / 32.6.
- **Qwen3.8-27B** (dense model, kept as a control): ROCm L1 2015 / 28.5, with
  MTP 1822 / 56.4. It also fits on one 16 GB card as IQ4_XS.

All settings, more tests and the ROCm numbers: [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

### 1. Get the model

Qwen4-35B-A3B GGUF files come from
[unsloth on Hugging Face](https://huggingface.co/unsloth). The model has two
parts: the main weights (shard 1) and a large lookup table (shard 2, the "PLE"
table), which stays in system RAM.

| Variant | Files | Needs |
| --- | --- | --- |
| Q4 (recommended) | `UD-Q4_K_M/*-00001-of-00002.gguf` (22 GB) + `-00002` (10.7 GB) | 2x 16 GB GPU, 32 GB RAM |
| Q6 | `UD-Q6_K_XL/*-00001-of-00002.gguf` (28.4 GB) + the Q4 shard 2 (see below) | 2x 16 GB GPU, 32 GB RAM, Vulkan |

```powershell
pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir models/Qwen4-35B-A3B
```

<details>
<summary>Q6: combine the Q6 weights with the smaller Q4 lookup table</summary>

The Q6 shard 2 has a 20 GB q8_0 lookup table, which does not fit in 32 GB RAM
next to everything else. Use the 10.7 GB table from Q4 instead. Download the
Q6 shard 1 only, then create two hard links (no extra disk space) with
matching names:

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*00001-of-00002.gguf" --local-dir models/Qwen4-35B-A3B
$q = "models/Qwen4-35B-A3B"
mkdir "$q/UD-Q6_K_XL-pleIQ4"
New-Item -ItemType HardLink -Path "$q/UD-Q6_K_XL-pleIQ4/Qwen4-35B-A3B-Q6-pleIQ4-00001-of-00002.gguf" -Target "$q/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
New-Item -ItemType HardLink -Path "$q/UD-Q6_K_XL-pleIQ4/Qwen4-35B-A3B-Q6-pleIQ4-00002-of-00002.gguf" -Target "$q/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
```

On Linux use `ln` instead of `New-Item -ItemType HardLink`.

Without the Q4 files, download `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`
and `engram/set_split.py` from the same repo, run
`python engram/set_split.py <file> 2 2`, and move the file to the shard 2
path above (instructions in the repo's `engram/README.md`). Upstream's
`--ple` option is not in this fork yet.
</details>

### 2. Build (Vulkan)

You need the AMD driver, the [LunarG Vulkan SDK](https://vulkan.lunarg.com/),
CMake, Ninja and a C++ compiler.

**Linux:**

```bash
cmake -B build-vulkan -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j --target llama-server
```

**Windows** (MinGW GCC from Strawberry Perl, as in the reference build):

```powershell
$env:PATH = "$env:VULKAN_SDK\Bin;C:\Strawberry\c\bin;$env:PATH"
cmake -S . -B build-vulkan -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build-vulkan -j 4 --target llama-server
```

ROCm builds and every detail: [docs/build.md](docs/build.md).

### 3. Run

Find your GPU names first:

```bash
build-vulkan/bin/llama-server --list-devices
```

Then start the server for **two 16 GB GPUs, Qwen4 Q4, 98K context**. Replace
`Vulkan1,Vulkan2` with your two discrete cards; put the card that does *not*
drive your monitor first.

```bash
build-vulkan/bin/llama-server \
  -m models/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -dev Vulkan1,Vulkan2 -sm layer -ts 1,1 -ngl 999 \
  -c 98304 -b 8192 -ub 1024 --flash-attn on \
  --cache-type-k f8_e4m3 --cache-type-v f8_e4m3 \
  -ot per_layer_token_embd=CPU --jinja -t 8 -fit off \
  --host 127.0.0.1 --port 8080
```

Open <http://127.0.0.1:8080> for the built-in chat, or point any
OpenAI-compatible client at `http://127.0.0.1:8080/v1`. In PowerShell,
replace the `\` line endings with a backtick (`` ` ``).

Variations:

- **Q6:** use the `UD-Q6_K_XL-pleIQ4/...-00001-of-00002.gguf` path and set
  the environment variable `LLAMA_NO_INPUT_OFFLOAD=1` before starting.
- **One 16 GB card:** use one device (`-dev Vulkan1 -ts 1`), keep part of the
  experts in RAM with `-ncmoe 18` (16K context) to `-ncmoe 22` (98K context),
  set `-ub 4096` and `LLAMA_NO_INPUT_OFFLOAD=1`.
- **Faster writing with MTP:** add `--spec-type draft-mtp --spec-draft-n-max 2`
  (n=1 is best for short prompts on Vulkan).
- **Shorter context, more quality:** `-c 16384` with
  `--cache-type-k f16 --cache-type-v f16`.

### Or use the GUI

```powershell
python -m pip install -r gui2/requirements.txt
python run.py
```

**Build & Setup** builds the server, **Launch Server** starts a model, and
**Benchmark / Autotune** measures your own machine.

## FAQ

**Vulkan or ROCm?** Start with Vulkan: it is easier to build, writes faster
(about 85 vs 75 tokens/s on Qwen4) and leaves more free VRAM. ROCm reads very
long prompts (94K+) a bit faster.

**What is `f8_e4m3` KV cache?** The model's memory of the conversation is
stored with 8 bits per value instead of 16. That halves its size, which is
what lets a 98K context (and Q6) fit. Answers stayed correct in all tests.

**What does `-ot per_layer_token_embd=CPU` do?** It keeps Qwen4's 10.7 GB
lookup table in system RAM. That table is only read a few rows at a time, so
the GPU does not need it.

**Why is the first request slow?** The first run after loading a model warms
up the GPU; later requests reach full speed.

**Out of memory or sudden slowdown?** On Windows a full GPU silently spills
into system RAM and gets 5-15x slower. Lower `-c`, use f8 KV, or offload a few
expert layers with `-ncmoe N`. Keep about 1 GB free on each card, and more on
the card that drives your monitor.

**Can I run 256K context?** It is configured but not measured yet. At 189K
(L5) the model still reads at 3,700-4,100 tokens/s and writes at about 70.

## Documents

- [Detailed results](docs/RESULTS.md): all tables, settings, ROCm
  reproduction
- [Qwen4 long context](docs/LONG_CONTEXT_QWEN4.md): sparse prefill attention,
  8-bit indexer cache, L1-L5
- [Performance](PERFORMANCE.md): Qwen3.8 tables, Linux reference rows, model
  quality (PPL)
- [Build guide](docs/build.md): CPU, Vulkan, ROCm
- [Backends & models](docs/BACKENDS_AND_MODELS.md): supported backends,
  formats, vision
- [MTP](MTP.md): speculative decoding rules
- [Benchmarking](BENCHMARKS.md): methodology and history
- [Fork details](FORK_DETAILS.md): fork-only features and backend fixes
- [RPC backend](docs/RPC_BACKEND.md), [Active branches](docs/BRANCHES.md),
  [Supported backends](docs/SUPPORTED_BACKENDS.md)

## For developers

| Path | Purpose |
| --- | --- |
| `gui2/` | GUI 2.0: local web UI (FastHTML + HTMX) |
| `src/`, `common/`, `include/` | llama runtime and speculative pipeline |
| `ggml/src/ggml-vulkan/`, `ggml/src/ggml-cuda/`, `ggml/src/ggml-hip/` | GPU backends (the CUDA sources are also the HIP kernels) |
| `scripts/bench2.py` | Benchmark runner used for every number in this file |
| `docs/research/` | Accepted and rejected experiments |

Read [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) and
[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) before changing the fork. When reporting
performance, include the model, backend, device order, split, context,
actual prompt/output tokens, batch/ubatch, KV types, speculative mode, cache
policy and background load.

## License and security

Derived from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp),
MIT [LICENSE](LICENSE); bundled third-party components retain their own
notices. Security issues are handled privately per
[SECURITY.md](docs/SECURITY.md).
