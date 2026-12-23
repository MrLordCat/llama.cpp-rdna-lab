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

Vulkan, KV `f8_e4m3`, 98K context unless noted. Cells: prompt reading / writing speed,
tokens per second; in brackets the previous measurement. Every run answers fixed questions
about its prompt correctly.

> **Current limitation of this machine.** One card runs at PCIe 4.0 x4 (7.2 GB/s) instead of
> x8 (14.4 GB/s) because of a fault in the CPU or the motherboard: the CPU's PCIe lanes 8-15 do
> not work (one card alone gets x8 instead of x16; with two cards the lower slot gets x4).
> Drivers and reseating the cards are ruled out. It stays so until the CPU or the motherboard
> is replaced. Plans that stream experts or KV from RAM over that link are slower
> on that card, so the "1 card" rows use the x8 card; a model that fits in the VRAM of both
> cards is not affected ([D168](docs/research/experiments/D168_two_card_planner.md)).

- **Now**, 2026-12-15: the AM4 machine. Windows 11, Ryzen 7 5800X3D, 64 GB DDR4, two
  RX 9070 XT 16 GB, one of them at PCIe 4.0 x4 (above). The cards drive no display: the
  machine is reached by Remote Desktop, which renders on the CPU (see Tips under Run).
  "1 card" is the x8 card. One run per cell. Includes all decode work of
  [D165](docs/research/experiments/D165_decode_research_plan.md), the two-card plan of
  [D168](docs/research/experiments/D168_two_card_planner.md), the f32 accumulators of
  [D170](docs/research/experiments/D170_qwen4_vulkan_precision.md), the ngram-v2 drafter of
  [D169](docs/research/experiments/D169_ngram_v2.md), and the current model files (Qwen4 with
  the 2026-12-07 MTP update, the November Qwen3.8).
  - **These Vulkan tables were measured with both cards tuned in Radeon Software**: -90 mV on the
    voltage curve and a raised clock limit. That is not a code change, and part of the gain over the
    earlier numbers comes from it: the one A/B we have (Qwen3.8 Q4_K_M, 2 cards, 64K) read 1541 t/s
    and wrote 27.4 with the tuning against ~1460 / 26.2 without it, about +5%
    ([D168](docs/research/experiments/D168_two_card_planner.md)). Since 2026-12-20 the cards run at
    stock: with the tuning the hot spot reached ~100 °C, and it is suspected of rare wrong results
    ([R173](docs/research/experiments/R173_rocm_feature_parity.md) §3t). A stock card is a few percent
    below these tables; the ROCm comparison below is at stock on both builds.
- **(Before)**, 2026-12-11: Ryzen 7 7700, 32 GB RAM, the same cards in PCIe 5.0 x8 and x4
  slots, before D165. With 32 GB, Q6 on one card read 15 expert layers from NVMe.
- ngram-v2 drafts (on by default) find almost nothing to copy in these synthetic prompts, so
  they do not change these numbers. Where the answer does repeat the prompt - an agent rewriting
  a file - they change everything: see "With and without ngram drafts" below.

| Machine | Model (`serve` preset) | 8K prompt | 64K prompt | What the script does |
| --- | --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q6 (`q6`) | 4771 / 107 (2284 / 79) | 4390 / 102 (2395 / 78) | everything in VRAM (brackets: 12-11, the plan then kept KV and 4 expert layers in RAM) |
| 2 cards | Qwen4-35B-A3B Q4 (`q4`) | 4889 / 110 (4987 / 75) | 4763 / 106 (4933 / 71) | everything in VRAM |
| 2 cards | Qwen3.8-27B Q4_K_M (`qwen38`) | 1837 / 34 (1833 / 32) | 1478 / 30 (1518 / 27) | everything in VRAM |
| 1 card | Qwen4-35B-A3B Q6 (`q6`) | 1807 / 57 (1704 / 41) | 1980 / 61 (1678 / 41) | KV and 34 of 40 expert layers in RAM (before: 15 of them on NVMe) |
| 1 card | Qwen4-35B-A3B Q4 (`q4`) | 2362 / 74 (2593 / 62) | 2582 / 71 (2435 / 56) | KV and 29 of 40 expert layers in RAM |
| 1 card | Qwen3.8-27B IQ4_XS (`qwen38`) | 1207 / 33 (1175 / 35) | 31K: 1085 / 36 (1050 / 33) | everything in VRAM, 48K context |

With MTP (`-Mtp`: the model drafts 2-3 tokens ahead and checks them in one pass):

| Machine | Model | 8K prompt | 64K prompt |
| --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q4 | 4709 / 129 (4569-4653 / 79-81) | 4647 / 138 (4812-4857 / 74-78) |
| 2 cards | Qwen3.8-27B Q4_K_M | 1856 / 57 (1784 / 45) | 1549 / 62 (1536 / 47) |
| 2 cards | Qwen4-35B-A3B Q6 | the script leaves MTP off (below) | |
| 1 card | Qwen3.8-27B IQ4_XS, 48K context, q4_0 KV | 1119 / 61 (1095 / 54) | 31K: 921 / 61 (894 / 58) |
| 1 card | Qwen4-35B-A3B Q4, 8 expert layers in VRAM (2026-12-20, stock) | 2934 / 77 | 2734 / 79 |
| 1 card | Qwen4-35B-A3B Q6, 3 expert layers in VRAM (2026-12-20, stock) | 1843 / 54 | 1982 / 60 |

How many drafts these synthetic prompts accept depends on how the layers are split between the
cards: the last bits of a sum differ at the card boundary and flip near ties. So a row moves by
a few percent when the plan changes (Q4 at 64K: 140-152 t/s for splits 21/21 to 23/19,
[D168](docs/research/experiments/D168_two_card_planner.md)).

MTP does not pay where it pushes weights or KV out of VRAM. With 2 cards, Q6 with MTP does not
fit next to the whole model (its block and buffers take ~1.7 GB on the last card): with 5 expert
layers in RAM it read 1613-1632 and wrote 84-86 t/s, against 4856 / 107 without MTP. Squeezed
into VRAM regardless it ran once at 4470 / 132, but with one layer more on the other card a 64K
prompt dropped to 427 t/s, so the script does not plan it.
On one card `-Mtp` is kept for Qwen4 where its block puts no expert layer on disk (64 GB RAM),
and turned off where it would: on the 32 GB machine before D165, Q4 at a 64K prompt wrote 52 t/s
with MTP and 56 without, and Qwen3.8 at a 98K context 20 against 32 (the KV moves to RAM)
([D164](docs/research/experiments/D164_fp8_cleanup_mtp_one_card.md)). On this 64 GB machine one card
with `-Mtp` gives up 3 expert layers of VRAM and writes faster: file edits Q4 88 against 65 t/s,
Q6 65 against 51; prose Q4 85 against 76, Q6 69 against 66; Q6 reads prompts 2-3% slower
([D169](docs/research/experiments/D169_ngram_v2.md) §16).
Since D165 M1, Qwen4 MTP keeps the whole KV in f8; the earlier MTP rows held the attention KV
in f16.
More tables, ROCm and the upstream comparison: [docs/RESULTS.md](docs/RESULTS.md).

### With and without ngram drafts

The prompts above are synthetic text, and nothing in the answer repeats them. Real work often does: an
agent rewrites a file, a model copies a function and changes two lines, fixes the typos in a paragraph, or
extends a JSON block. The `ngram-v2` drafter (on by default) proposes what the conversation already holds -
up to 63 tokens - and the model checks them in one pass, so a copied passage costs one step instead of 63.

Qwen4-35B-A3B Q4, two cards, writing speed in tokens per second (one run each, greedy, 32K context;
[D169](docs/research/experiments/D169_ngram_v2.md) S1):

| What the model writes | no drafts | ngram-v2 | MTP | ngram-v2 + MTP |
| --- | ---: | ---: | ---: | ---: |
| eight file edits, the mean | 117 | **391** | 191 | **448** |
| fix five typos in a Russian paragraph | - | 256 | 190 | 275 |
| copy a 2.4K-token function out of a 59K prompt | 108 | 772 | - | **795** |
| six prose answers, nothing to copy | 118 | 117 | 152 | 154 |

Qwen3.8-27B Q4_K_M on the same edits: 36 -> 192 t/s without MTP, 86 -> 259 with it. Since 2026-12-15 the
dense model rolls a rejected draft back on the device as Qwen4 does, so it drafts up to 63 tokens next to
MTP too ([D169](docs/research/experiments/D169_ngram_v2.md) §14: 146 -> 192 alone, 110 -> 259 with MTP).

- **Prose does not pay for it:** with nothing to copy the drafter finds no match, and its lookup costs about
  1 us per step.
- **The text does not change:** in our checks ngram-v2 wrote the same answer as the run without it in 12-14
  of 14 tasks, and every difference is a near-tie the model also writes without drafts (the order of two
  independent lines, a second wording of one sentence).
- `-NoNgram` / `--no-ngram` turns the drafts off. The scripts also turn them off themselves when expert
  layers sit in RAM and MTP is not on: a long draft is checked in one pass that reads every RAM-resident
  expert over PCIe.

### A 475K agent session

Agent work runs at contexts of several hundred thousand tokens. `python -I scripts/lab/lab.py longctx
longctx-q4-rocm` (`longctx-q4` on Vulkan) runs one such session on the plan of `serve q4 -Ctx 486400`
through the chat API:

- **Fill.** 461,568 tokens of repository sources read as tool results, with 8 sealed records to
  recall.
- **Turns.** 10 agent turns of ~2K new tokens each, reusing the cached prefix.
- **Checks.** Fill time, the records, recalls, decode, turn prompts, prompt cache reuse, and spill to
  shared memory. A watchdog stops a broken plan within minutes.
- **Other models.** `--ctx max` runs at the model's own context length.

Qwen4-35B-A3B Q4, two cards, f8 KV, ngram-v2 on, 2026-12-22
([R176](docs/research/experiments/R176_rocm_475k_context.md) §10-12):

| Backend | First fill | Records | Turn prompt | Decode: no draft / draft rejected / drafts accepted | Spill |
| --- | ---: | ---: | ---: | ---: | ---: |
| ROCm | 133 s | 8/8 | 0.9-1.3 s | 73-77 / 68-69 / ~600 t/s | 223 MiB |
| Vulkan | 126 s | 8/8 | 1.0-1.5 s | 64-68 / 69 / 152-677 t/s | 2 MiB |

- The bench found three bugs that only show at this size. Since their fixes, ROCm also reads a 90K
  chat prompt 44% faster: 21.7 s instead of 31.1.
- ROCm's QSA top-k and indexer kernels then caught up: a 1024-token prompt at 262K of KV takes
  432.7 ms, against 460.6 before and 436.2 on Vulkan.
- With ngram-v2 the server copied the whole token list for the drafter at every decoded token. That
  cost ~1 ms per token at 470K: 70 instead of 76 t/s, even where nothing was drafted.
- f8 against f16 KV at 475K: KL 0.0079, the same as a change of ubatch size.

### ROCm (HIP) against Vulkan

The same `serve` plans built with ROCm 10.2 (`build-rocm102`) and run next to the Vulkan build in one
session on 2026-12-20, both builds at stock voltage, one run per cell, every answer correct
([R173](docs/research/experiments/R173_rocm_feature_parity.md) §3u, the MTP rows §3v; the ROCm cells of the
Qwen4 Q4 and Qwen3.8 rows again after §3x):

| Machine | Model | ROCm 8K | ROCm 64K | Vulkan 8K | Vulkan 64K |
| --- | --- | --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q4 | 5310 / 101 | 5132 / 100 | 4794 / 98 | 4905 / 100 |
| 2 cards | Qwen4-35B-A3B Q4, MTP | 5174 / 117 | 4976 / 131 | 4677 / 117 | 4862 / 134 |
| 2 cards | Qwen4-35B-A3B Q6 | 4730 / 102 | 4481 / 97 | 4682 / 101 | 4909 / 94 |
| 2 cards | Qwen3.8-27B Q4_K_M | 1916 / 33 | 1512 / 34 | 1782 / 32 | 1431 / 29 |
| 2 cards | Qwen3.8-27B Q4_K_M, MTP | 1855 / 55 | 1473 / 61 | 1797 / 57 | 1503 / 58 |
| 1 card (x4) | Qwen4-35B-A3B Q4 | 1693 / 52 | 1704 / 48 | 1695 / 56 | 1667 / 52 |
| 1 card (x4) | Qwen4-35B-A3B Q6 | 1159 / 34 | 1179 / 36 | 1153 / 39 | 1155 / 40 |
| 1 card | Qwen3.8-27B IQ4_XS 48K, MTP | does not fit | | 1056 / 62 | 31K: 866 / 57 |

- **Without MTP** ROCm reads prompts 5-11% faster with Qwen4 Q4 and Qwen3.8 on two cards and as fast on
  one card, and writes as fast or faster (Qwen4 Q4 at 8K: 101 against 98). Q6 on two cards is the
  exception at 64K (below).
- **With MTP** ROCm reads 3-11% faster at 8K and at 64K +2% (Qwen4) / -2% (Qwen3.8), and writes within
  -4% / +5% of Vulkan; how many drafts are accepted depends on the text. Until §3v MTP cost ROCm 9-10% of
  its prompt speed: the plan gave the last card one layer less for the MTP head (now both scripts keep the
  split of the plan without MTP, which also lifts Vulkan's Q4 64K prompt by 3%), and Qwen3.8's history
  capture drained the pipeline before the prompt tail.
- **Windows VRAM.** On Windows the HIP runtime holds ~230 MB per card more than Vulkan. Qwen4 Q6 on two
  cards therefore does not fit whole on ROCm: its plan keeps the first card's KV in RAM, and a 64K prompt
  reads 9% slower. Qwen3.8 with MTP on one card does not fit at all: the server warns that 0 MiB are left,
  and prompts read at ~110 t/s. Without MTP it fits.
- §3x (below, Quality) changed ROCm's Qwen4 texts and Qwen3.8's at 64K and with MTP. On the new Qwen4 8K
  text the ngram drafter tries one 63-token draft and loses it: 101 t/s, against 106 on the old text with
  the same kernels.
- Qwen3.8 at 64K writes 34 against 29 because the ngram drafts found text to copy only in ROCm's answer:
  the two builds round differently and write different near-tie texts. Without drafts, earlier the same
  day: 30.1 against 28.6.
- The one-card rows use the x4 card and were measured earlier the same day. ROCm's plan keeps 60 instead of
  64 expert slots and the texts differ, so their writing speeds do not compare. On a fixed text with equal
  slots ROCm is within +4% / -6% of Vulkan (R173 §3o).
- Quality: the ROCm build reads prompts as close to upstream as the Vulkan fork or closer (KLD at f16:
  0.016 Qwen4 Q4, 0.017 Q6, 0.001 Qwen3.8), and decodes and checks drafts at upstream's level (R173 §3w,
  §3x). Until §3x Qwen3.8's ngram-v2 check (64 rows) read 3x that: the q8_1 matrix kernel applied the
  q4_K/q5_K block offset to the sum of the activations before rounding, while the rest of the dot product
  used the rounded ones. At stock voltage the ROCm texts are the same across reboots. With the undervolt on, hipBLAS sometimes gave another result for the same Qwen3.8 prompt
  (R173 §3t).

## Quality

KL divergence of the next-token probabilities against upstream llama.cpp with an f16
KV cache (wikitext-2, 3 x 16K tokens; 0 = identical). Measured again on 2026-12-15, on the
code this README describes ([D171](docs/research/experiments/D171_quality_recheck.md)):

| Model | fork, f16 KV | fork, f8 KV | `serve` plans, 1 card | upstream against itself |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B Q6 | 0.018 | 0.019 | 0.019 | 0.016 |
| Qwen4-35B-A3B Q4 | 0.018 | 0.019 | 0.019 | 0.016 |
| Qwen3.8-27B Q4_K_M | 0.001 | 0.003 | - | 0.001 |

"Upstream against itself" changes nothing but upstream's ubatch size or matmul route:
that is how far correct kernels drift apart.

The ROCm build, same gate on 2026-12-20 ([R173](docs/research/experiments/R173_rocm_feature_parity.md)
§3w, §3x): f16 KV 0.016 / 0.017 / 0.001 and f8 KV 0.017 / 0.018 / 0.003 (Qwen4 Q4 / Q6 / Qwen3.8), the
Vulkan fork of the same session 0.018 / 0.018 / 0.001 at f16. Qwen4 Q4 on ROCm is the closest fork run so
far: its expert matmuls run on the q8_1 matrix kernel at every prompt size, and that kernel now applies
the q4_K/q5_K block offset to the rounded activations (§3x); it reads 0.0004 above upstream against itself.

- **Qwen4.** The fork stays at that level, and its perplexity is within 0.2% of upstream with both
  signs (+0.07% Q4 and +0.03% Q6 at f16, where upstream against itself reads +0.07%). The two-card
  plans are bit-identical to the f8 column, and 32K prompts on one card read the same.
- **Qwen3.8.** f8 costs a little (98.7% of tokens keep the same top-1, 99.1% with f16, 99.2% for
  upstream against itself), and q8_0 KV matches f16. q4_0 KV, the one-card plan's fallback when f8 does
  not fit, costs about twice f8 (KLD 0.006, 97.7% same top-1; D171 §5). Perplexity reads 0.3% above
  upstream.
  - It was 0.5% before D167, which gave the output layer f32 accumulators at no cost.
  - The rest came from the f16 accumulators of the other matmuls. Since D170 they are f32 too
    (+0.2% above upstream in D167's run; `GGML_VK_MM_F32ACC=0` brings f16 back for the dense models,
    `LLAMA_QWEN4_PREC_F32=0` for Qwen4, whose matmuls ask for f32 on their own).

**Own reference** ([D170](docs/research/experiments/D170_qwen4_vulkan_precision.md)). Against the same
weights computed all in f32 on the same cards, the Vulkan defaults since 2026-12-15 drift:
- Qwen4 Q4: prefill 0.0186 -> 0.0099 (top-1 94.3% -> 97.0%), decode 0.0082 -> 0.0052;
- Qwen3.8: prefill 0.00045 -> 0.000001, decode 0.00041 (unchanged, MMVQ).

The price is prompt reading at 64K: -0.7% Qwen4, -0.5...-1.5% Qwen3.8; decode the same. The upstream
table above was measured again after D170 and reads the same, so the f32 accumulators moved the fork
towards its own f32 reference without moving it away from upstream.

**Writing** is as close to upstream as upstream's own decode: decode, MTP verify and ngram verify
(KLD with ubatch 1, 3-4 and 64). The ngram-v2 rollback was measured too: with every ubatch replayed,
llama-perplexity gives the same digits as without it.

**Texts.** Greedy texts in every `serve` mode and plan, with 2 and 1 cards:
- ngram drafts write the same text as the run without them, also on top of MTP (ngram-mod in every task,
  ngram-v2 in 12-14 of 14, where the rest are near-ties the model also writes without drafts).
- MTP writes different text of the same quality: its verify batch rounds differently from one-token
  decode.
- No wrong answers, and the code words in 6K and 24K prompts are found - except Q6 on one card, which
  found 6 of 10: its 24K answer continues the prompt instead of answering, and that first token is a near
  tie on every route, upstream included
  ([D166](docs/research/experiments/D166_quality_all_modes.md)).
- Sampled Russian answers mix in Chinese words as often as upstream's, checked per token as well: Qwen4
  samples a Chinese token in about one answer of nine in both builds, Qwen3.8 in none of 96
  ([D166](docs/research/experiments/D166_quality_all_modes.md) Block E).

Fixed on 2026-12-14: the one-card plans read prompts at twice this distance (KLD 0.036). A D165 change
broke ubatches above 1024. ([D166](docs/research/experiments/D166_quality_all_modes.md) and
[D167](docs/research/experiments/D167_output_layer_f32_accumulation.md), 2026-12-14, upstream 59b716523;
ROCm: [D163](docs/research/experiments/D163_quality_gate_and_fp8_review.md))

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
| `nemochonk` | NemoChonk Nano 95B-A7B UD-Q4_K_XL: ROCm build, two 16 GB cards, 64 GB RAM | `hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*" --local-dir models/NemoChonk-Nano-95B-A7B` | 50 GB |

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
./serve.sh q6        # same options: --mtp --no-ngram --ctx N --devices Vulkan0 --dry-run
```

ngram-v2 drafts are on by default: the server proposes text the conversation already holds and checks up to
63 tokens of it in one pass, which pays when an agent rewrites a file (file edits: Qwen4 Q4 117 -> 391 t/s
alone, 191 -> 448 next to MTP; Qwen3.8 36 -> 146 and 81 -> 105). Prose is unchanged and the texts stay the
same; the table above has the details. Without MTP the scripts turn the drafts off when expert layers sit in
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
([ROCm against Vulkan](#rocm-hip-against-vulkan)). Build as in [docs/build.md](docs/build.md), put the SDK `bin`
on `PATH`, then pass the binary to the script: `.\serve.ps1 q4 -Bin build-rocm102\bin\llama-server.exe`
(`./serve.sh q4 --bin <path>`). The plans are the Vulkan ones with ROCm's extra VRAM counted where it was
measured.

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
- [DEFERRED.md](DEFERRED.md): what was measured and then put off, and what would close it

Contributors: read [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) and
[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) first.

## License

Derived from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT
[LICENSE](LICENSE); bundled third-party components keep their own notices. Security:
[docs/SECURITY.md](docs/SECURITY.md).
