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
  context window. It reads prompts at about **4,400-5,300 tokens per second**
  and writes about **80-90 tokens per second**, or **100-110** with MTP.
- **Long prompts stay fast.** A 189K-token prompt is read at about 4,000-4,100
  tokens/s; before this fork's sparse attention work it was 1,345.
- The **Q6 version** of Qwen4 now also runs fully on two 16 GB cards, at
  nearly the same speed as Q4. With 32 GB RAM it runs as a hybrid with a
  smaller lookup table, which keeps only part of the Q6 quality gain (see the
  [note](#qwen4-35b-a3b-q6-two-gpus-kv-f8-2026-12-06)).
- **Experts in system RAM are cheap now.** If the model does not fit, keeping
  some experts in RAM (`-ncmoe`, `-ot`) costs far less than before: up to 2.5x
  faster prompt reading than the old copy path.
- Faster than upstream llama.cpp on the same machine: up to 35% faster prompt
  reading without MTP, and with MTP speculative decoding the fork keeps its
  prompt speed (upstream loses 12-18%) while writing as fast as upstream's
  best MTP mode.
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

### Qwen4-35B-A3B vs upstream llama.cpp (Vulkan, two GPUs)

| Test | This fork, prompt / decode | Upstream, prompt / decode |
| --- | --- | --- |
| L1 | **5129 / 93.5** | 4497 / 89.9 |
| L3 | **4801 / 84.1** | 3552 / 82.2 |
| L3 with MTP (n=2) | **4785 / 102.5** | 2925 / 86.5 |

Same model file (`UD-Q4_K_M`), same machine, settings and benchmark runner,
KV cache f16. Fork rows: 2026-12-06. Upstream rows: ggml-org master
`59b716523`, 2026-12-04; the best upstream MTP decode at L3 is n=1 with
2909 / 102.5. In a warm server the fork's MTP n=2 writes 107-110 tokens/s at
L1-L3 ([details](docs/RESULTS.md)).

### Long prompts (Qwen4 Q4, KV cache f8, 2026-12-06)

| Test | Before sparse prefill | Vulkan now | ROCm now |
| --- | --- | --- | --- |
| L3 (64K) | 3438 / 85 | **4615 / 85** | 4586 / 79 |
| L4 (94K) | 2617 / 80 | **4777 / 80** | 4462 / 77 |
| L5 (189K) | 1345 / 68 | 4013 / **72** | **4107** / 69.5 |

Qwen4 already picks only about 2,100 of the past tokens that matter for each
new token. The fork now computes attention over just those tokens while
reading the prompt, so long prompts barely slow down.

### Qwen4-35B-A3B Q6 (two GPUs, KV f8, 2026-12-06)

| Test | Vulkan, prompt / decode | ROCm, prompt / decode |
| --- | --- | --- |
| L1 | **4489 / 89** | 3984 / 75 |
| L2 | **4801 / 80** | 4051 / 73 |
| L3 | **4748 / 82** | 3956 / 71 |

Before 2026-12-05, Q6 had to keep part of the model in system RAM and managed
1,711 / 70 at L3. Vulkan now runs it fully on the GPUs. ROCm leaves about 1 GB
less free memory per card, so it keeps one expert layer in RAM; since the
2026-12-06 copy fix that costs about 15% (L3 was 2,316 before).

> [!IMPORTANT]
> **This is not the full Q6 quality.** With 32 GB of system RAM the original
> Q6 lookup table (q8_0, 20 GB) does not fit, so these numbers use the smaller
> Q4 table (IQ4_NL, 10.7 GB). That table costs a noticeable part of the Q6
> advantage: measured against full Q6 (wikitext, KL divergence), this hybrid
> loses about 60% of what Q4_K_M loses (KLD 0.030 vs 0.049; same top token
> 92.9% vs 91.0%). Perplexity hides this (all within 0.6%). Re-quantizing the
> table to 5 bits barely helps (KLD 0.025 at 14.3 GB). Only the q8_0 table
> gives real Q6 quality, and that needs about 48 GB+ of system RAM. Details:
> [D155](docs/research/experiments/D155_q6_hybrid_ple_kld.md).

### Other setups

- **One 16 GB card, Qwen4 Q4** (part of the model in system RAM): L1 1543 /
  38, L2 1660 / 35.5, L3 1189 / 32.6 (2026-12-05, before the expert copy fix;
  not re-measured yet).
- **Qwen3.8-27B** (dense model, kept as a control, 2026-12-06): ROCm L1
  1996 / 30.9, with MTP 1833 / 61.5; Vulkan L1 1795 / 32.6. It also fits on
  one 16 GB card as IQ4_XS.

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
| Q6 (hybrid, see note above) | `UD-Q6_K_XL/*-00001-of-00002.gguf` (28.4 GB) + the Q4 shard 2 via `--ple` (see below) | 2x 16 GB GPU, 32 GB RAM, Vulkan |
| Q6 (full quality) | both `UD-Q6_K_XL` shards (28.4 + 20.3 GB) | 2x 16 GB GPU, 48 GB+ RAM (not tested here) |

```powershell
pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir models/Qwen4-35B-A3B
```

<details>
<summary>Q6: combine the Q6 weights with the smaller Q4 lookup table</summary>

The Q6 shard 2 has a 20 GB q8_0 lookup table, which does not fit in 32 GB RAM
next to everything else. Use the 10.7 GB table instead: download only the Q6
shard 1 and pass the Q4 shard 2 with `--ple` when starting the server (step 3).

**Quality cost:** this hybrid is better than Q4 but clearly below full Q6
(see the note under the Q6 results). If you have 48 GB+ RAM, use both Q6
shards without `--ple` instead.

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*00001-of-00002.gguf" --local-dir models/Qwen4-35B-A3B
```

Without the Q4 files, download `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`
from the same repo and pass that file to `--ple` instead. If the Q6 shard 2
is present, the server skips it.
</details>

### 2. Build (Vulkan)

You need the AMD driver, the [LunarG Vulkan SDK](https://vulkan.lunarg.com/),
CMake, Ninja and a C++ compiler.

**Linux:**

```bash
cmake -B build-vulkan -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j --target llama-server
```

**Windows** (MinGW-w64 GCC, e.g. [winlibs](https://winlibs.com/) UCRT, as in the reference build):

```powershell
$env:PATH = "$env:VULKAN_SDK\Bin;C:\mingw64\bin;$env:PATH"   # your MinGW bin folder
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

- **Q6:** use `-m .../UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`
  with `--ple .../UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`
  (the smaller lookup table, see step 1), and set the environment variable
  `LLAMA_NO_INPUT_OFFLOAD=1` before starting. On ROCm instead use
  `-ts 20,22 -ot "blk\.0\.ffn_.*_exps=CPU" --no-mmap`.
- **Model does not fit:** keep the experts of the first N layers in RAM with
  `-ncmoe N` and add `--no-mmap` (faster copies). Put the card in the faster
  PCIe slot first in `-dev`: the copied experts go to the first card.
- **One 16 GB card:** use one device (`-dev Vulkan1 -ts 1`), keep part of the
  experts in RAM with `-ncmoe 18` (16K context) to `-ncmoe 22` (98K context),
  set `-ub 4096` and `LLAMA_NO_INPUT_OFFLOAD=1`.
- **Faster writing with MTP:** add `--spec-type draft-mtp --spec-draft-n-max 2`
  (n=1 is as good for short prompts).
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
without MTP (about 84-91 vs 77-83 tokens/s on Qwen4) and leaves more free
VRAM. With MTP both write 106-110 tokens/s, and both read long prompts at
about the same speed.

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
expert layers with `-ncmoe N --no-mmap` (since 2026-12-06 this is much
cheaper than before). Keep about 1 GB free on each card, and more on
the card that drives your monitor.

**Can I run 256K context?** It is configured but not measured yet. At 189K
(L5) the model still reads at 4,000-4,100 tokens/s and writes at about 70.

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
