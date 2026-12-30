# How the fork works

What this fork changes against upstream llama.cpp, in the order it matters for
running Qwen4-35B-A3B, NemoChonk Nano 95B-A7B, Qwen3.8-27B and Muse Glimmer 1.5 30B
on 16 GB RDNA4 cards. Each item says what
it does, what it buys, how to switch it, and where the measurements are.
Upstream moves fast; the comparisons are dated.

## Long prompts: sparse attention while reading the prompt

Qwen4 has an indexer that picks about 2,000 earlier tokens for every new one.
Upstream uses that selection while writing, but on Vulkan it reads the prompt
with dense attention and a mask, so prompt speed falls with depth (upstream
issue [#34375](https://github.com/ggml-org/llama.cpp/issues/34375), 2026-12-11).
The fork gathers only the selected cells in the prompt FlashAttention on Vulkan
and ROCm, and keeps the indexer cache K-only in q8_0 (255 MiB at 98K instead of
960). A 64K prompt is read as fast as an 8K one: on two RX 9070 XT, Qwen4 Q6,
4742-4853 t/s at 64K vs 4757-4935 t/s at 8K on Vulkan (2026-12-14). On ROCm Qwen4 Q4
reads a 64K prompt at 7846 t/s (2026-12-27) and 456K tokens at 5300-5400.

- Against upstream on the same machine (Qwen4 Q4, Vulkan, upstream `59b716523`,
  2026-12-04): prompt +14% at 8K, +35% at 64K, +64% at 64K with MTP.
- Off switch: `GGML_VK_FA_SPARSE_DISABLE=1` (Vulkan), `GGML_CUDA_FA_SPARSE=0` (ROCm).
- Details: [LONG_CONTEXT_QWEN4.md](LONG_CONTEXT_QWEN4.md), [RESULTS.md](RESULTS.md).

## 8-bit KV cache on Vulkan

`-ctk f8_e4m3 -ctv f8_e4m3` stores the context in 8-bit floats: half of f16,
which is what lets Qwen4 Q6 keep a 98K context on two 16 GB cards. Upstream added
the type in v1.0.0, but on Vulkan it aborts at load (upstream issue
[#32315](https://github.com/ggml-org/llama.cpp/issues/32315), open). Answers
stayed correct in every long-prompt check. With MTP on Vulkan, Qwen3.8 keeps the last
8 KV layers (12 with f8 at 98K+) in f16 for the draft head; Qwen4 keeps the whole KV
in f8 (D165 M1), and there is no automatic tail when the KV lives in RAM
(`LLAMA_VK_MTP_KV_LAST_F16=N` sets one; on ROCm the tail is opt-in). Writing is as
fast as with f16; the quality cost is nil on Qwen4 and small on Qwen3.8 (KLD 0.003
against 0.001 with f16, [D167](research/experiments/D167_output_layer_f32_accumulation.md); D166:
0.005 against 0.002; D163 with the August file: 0.008 against 0.005).

- Details: [FP8_ATTENTION.md](FP8_ATTENTION.md) (format, routes, tests),
  [D131](research/major-topology/D131_VULKAN_FP8_KV_STATE_REVIEW.md),
  [D161](research/experiments/D161_strata_items.md) (f8 tail under host KV),
  [D164](research/experiments/D164_fp8_cleanup_mtp_one_card.md).

## Qwen4's 20 GB lookup table stays out of VRAM

Qwen4 has a per-layer embedding (PLE) table of 10.7 GB (Q4) or 20.3 GB (Q6)
that is read a few rows per token. The fork keeps it on the CPU by default
(no `-ot` needed) and streams it from the NVMe drive when it would take more
than 40% of the RAM (the serve scripts also stream it when experts are in RAM):
the rows of each batch are prefetched in one request.
That costs 5-14% prompt speed and is what let full Q6 run on the previous machine
with 32 GB RAM.
Upstream streams PLE rows from disk too (lazy mmap and row prefetch).

- Switch: `LLAMA_PLE_STREAM=1` / `=0` forces streaming / RAM.
- Details: [D156](research/experiments/D156_ple_table_from_disk.md).

## More than fits in VRAM: KV and experts in RAM or on disk

The switches below work on both backends, although their names say `VK`.

- **Attention KV in RAM** (`LLAMA_VK_KV_HOST_LAYERS=N`, `LLAMA_VK_KV_HOST_DIRECT=1`):
  the KV of the last N attention layers lives in pinned RAM; the GPU reads it
  directly, a VRAM block cache and a prefetch on the transfer queue hide most of
  the PCIe time. Upstream only has `--no-kv-offload` (all KV on the CPU).
  [D158](research/experiments/D158_kv_cache_in_host_ram.md)
- **MoE experts in RAM** (`LLAMA_VK_EXPERTS_HOST=<regex>`): the experts of the
  matching layers live in pinned RAM; prompt batches upload them on the
  transfer queue, decode uses a VRAM cache of the most used experts
  (`GGML_VK_EXPERT_CACHE_SLOTS`). Upstream has a similar cache (`--moe-cache-mib`,
  in-graph on CUDA). [D159](research/experiments/D159_vram_offload_beyond_kv.md)
- **Experts on disk** (`LLAMA_VK_EXPERTS_DISK=<regex>`): beyond what Windows lets
  a GPU pin (about half of the RAM), experts are read from the NVMe drive through
  the file cache. Q3_K/Q6_K tensors get a padded copy next to the model once
  (`<model>.vkpad`). [D160](research/experiments/D160_prompt_cache_disk_and_single_gpu.md)

Together these run Qwen4 Q6 at 98K on one 16 GB card on Vulkan (1805 / 59 t/s at an 8K prompt,
1990 / 59 at 64K, 2026-12-14) and keep two cards working when a desktop or other
apps hold 1.5-2 GB of one of them.

ROCm goes further:

- **One pool for the experts** (`GGML_CUDA_EXPERT_ARENA`, set by `serve.ps1`): what is left of the
  card is one block. Prompts borrow it for their buffers, answers keep the experts of all
  layers there that are used most ([R180](research/experiments/R180_one_card_expert_arena.md),
  [R198](research/experiments/R198_expert_pool.md)). That is how one card runs Qwen4 Q4, Q6 and
  NemoChonk with 475K of context ([R210](research/experiments/R210_one_card_475k.md)).
- **Missing experts on the processor** (NemoChonk): an expert that is not in VRAM is computed where
  it lies instead of being copied ([R185](research/experiments/R185_experts_on_the_cpu.md)).

## A dense model with its KV in RAM (ROCm, one card)

Qwen3.8 reads its whole KV for every token, and behind 250K tokens one pass over a KV in RAM takes half a
second, for one token or for 49. So the model writes a draft of up to 48 tokens with an approximate attention
over groups of KV cells in VRAM, and one pass over the full KV checks all of it. Only checked tokens reach the
text. `serve.ps1 qwen38 -Cards 1 -Ctx 262144` turns this on:

- **Drafts on groups** (`LLAMA_SPEC_KV_GROUPS`, 0 = off): 20 instead of 5 t/s behind 250K tokens
  ([R216](research/experiments/R216_drafts_by_groups_in_the_server.md)); passes of a draft made shorter in
  [R224](research/experiments/R224_draft_passes.md), 23-32 t/s now at temperature 0. Where the text repeats an earlier one, that is the draft
  ([R218](research/experiments/R218_copies_next_to_groups.md)).
- **The same random numbers for draft and check** (`LLAMA_SHARED_DRAWS=0` = off, [R225](research/experiments/R225_shared_draws.md)): above temperature 0
  the full model draws its tokens. The draft draws with the same numbers, so it guesses the draw itself, and the text still follows the distribution
  of the full model exactly. Thinking, behind 62K tokens: 29 instead of 11 t/s. This part works for every model with MTP; short drafts gain little.
- **The check beside the next draft** (`LLAMA_SPEC_BESIDE=0` = off, [R228](research/experiments/R228_check_beside_the_next_draft.md)): the check waits for the link, a draft does not need it. So a second context of the same model writes the
  next draft meanwhile, in memory that only prompts use. If the check finds a wrong token, that draft is thrown away. Thinking: 31 instead of 29 t/s behind 62K tokens, 22 instead of 20 behind 250K.
- **The KV on the link**: in pieces while the card computes ([R220](research/experiments/R220_kv_in_pieces.md)), and packed
  without loss to 0.83 of its bytes for 6.9 GiB more RAM (`GGML_CUDA_KV_PACK=0` = off, [R221](research/experiments/R221_packed_kv.md)).
- **Prompts**: an attention kernel of our own (`GGML_ROCM_FATTN_PROMPT=0` = off, [R222](research/experiments/R222_prompt_attention.md)) and the
  weights in f16 ([R223](research/experiments/R223_prompt_weights.md)): 250K tokens at 1067 t/s, 625 before both.

## Two cards on one layer (ROCm, dense models)

A dense model reads all its weights for every token. With the usual split by layers one card waits while the other works.
`LLAMA_TP=1`, set by `serve.ps1` for Muse Glimmer and Qwen3.8, lets each card compute one half of every layer: Muse Glimmer writes
42 t/s instead of 23 ([R191](research/experiments/R191_two_cards_one_layer.md)), Qwen3.8 48 instead of 29
([R192](research/experiments/R192_qwen38_both_cards.md)). Qwen4 keeps the split by layers, but both cards compute its logits
([R201](research/experiments/R201_output_halves.md)).

## Sized to the machine

- **Free VRAM as Windows sees it.** The AMD driver reports a fixed budget (15419
  of 16304 MiB) whatever the desktop, browser or games hold. On Windows the fork
  caps it with the OS counter Task Manager uses (`GPU Adapter Memory\Dedicated
  Usage`), so the layer split, `-fit` and the rules below see a card that also
  drives a desktop as it is. Off: `GGML_VK_OS_MEMORY_USAGE=0`. `GGML_VK_FREE_OS=1` reports the OS
  figure without the budget cap; `serve.ps1` reads both to find the card that also
  holds a desktop ([D168](research/experiments/D168_two_card_planner.md)).
- **Warning before a silent spill.** When a GPU has less than 128 MiB free after
  loading, the server says so: Windows would otherwise move the overflow to shared
  RAM and run 5-15x slower without an error.
- **Input embedding placement.** The fork puts the token embedding on the first
  GPU unless the weights leave less than 3 GiB there; then it stays on the CPU,
  which costs nothing measurable. `LLAMA_NO_INPUT_OFFLOAD=1` / `=0` forces CPU / GPU.
- **`serve.ps1` / `serve.sh`** read the GPUs, their free memory and the RAM and
  pick a tier: everything on the GPUs, KV in RAM, or KV plus expert layers in RAM
  (and on disk for one card). The constants come from the measured runs in
  [D162](research/experiments/D162_easy_start.md). On two cards (Qwen4) they
  estimate each card's peak, prefill buffers and MTP included, and choose the
  card order and the layer split that leave the most room; the card with a
  desktop must stay within its budget, a card of its own may go past it
  ([D168](research/experiments/D168_two_card_planner.md)). Upstream's `-fit` does not
  know these tiers; on two cards it moved all experts of the second card to the
  CPU (1330 t/s instead of 3800).

## MTP (multi-token prediction)

`--spec-type draft-mtp --spec-draft-n-max 2` uses the model's own MTP head to
draft tokens (Qwen4: n=2, Qwen3.8: n=3). Upstream runs Qwen4 MTP as well. The
fork keeps the prompt speed with MTP on (upstream lost 12-18% in the 2026-12-04
comparison) and runs it next to KV and experts in RAM. Two cards, a 64K prompt, writing with and
without it: Qwen4 Q4 190 against 127 t/s on ROCm (2026-12-27) and 140 against 105 on Vulkan (2026-12-14),
Qwen3.8 96 against 58 and 63 against 31. On ROCm it fits next to 475K of context
([R207](research/experiments/R207_mtp_at_475k.md)).

The serve scripts turn it off where it does not pay: Qwen4 Q6 on two cards (no room), and one card with
experts on disk or too few of them in VRAM. On one ROCm card Qwen4 writes faster with it, 111 against 92 t/s. Qwen3.8 there
needs it from 64K of context on, the default there, and `serve.ps1` turns it on by itself.
[MTP.md](../MTP.md), [D161](research/experiments/D161_strata_items.md),
[D164](research/experiments/D164_fp8_cleanup_mtp_one_card.md)

## Prompt cache on disk

`--cache-disk <dir>` adds a disk tier to the server's prompt cache: a returning
conversation, or one after a restart, skips its prompt (1.2-1.4 s instead of
6.2-6.6 s for a long agent prompt).
[D160](research/experiments/D160_prompt_cache_disk_and_single_gpu.md)

## Backend work

Fused Vulkan ops (`RMS_NORM+MUL`, `SSM_CONV+SILU`, `UNARY+MUL`), the
`MUL_MAT_ID` prepass, radix `TOP_K`, in-place recurrent states, a device
keepalive for two-card decode (on its own queue since
[D168](research/experiments/D168_two_card_planner.md)), and on ROCm a warp-per-row MMVQ kernel and a
sparse FlashAttention WMMA kernel. Dense models with one chat on ROCm send the kernel two numbers per token
instead of an attention mask, which took up to 1.5 GB per card at 475K
([R190](research/experiments/R190_muse_glimmer.md)). The cards do not stand idle between two graphs
([R200](research/experiments/R200_no_idle_device.md)). ROCm loads the weights in several threads, and `llama-perplexity`
uses both cards ([R219](research/experiments/R219_faster_perplexity.md)). Older fork-only fixes and profiles:
[FORK_DETAILS.md](../FORK_DETAILS.md). All switches:
[research/ENV_VARS.md](research/ENV_VARS.md).
