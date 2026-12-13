# Detailed results

Full benchmark tables moved from the main README on 2026-12-05. The README keeps
the headline numbers; this file keeps the settings behind them.

## Performance Summary

### Benchmark levels L1-L3

All rows use one server slot, FlashAttention, cold prompt processing, no
prompt-cache reuse, no prime pass, `batch 8192 / ubatch 1024`, `-ngl 999`,
`seed 42`, temperature 0.2, top-p 0.9, `--no-warmup`. Three-tier agent
workload: L1/L2 use a repository snapshot, L3 uses a deterministic synthetic
context (repo-snapshot is capped at ~53K tokens). Every published run must
also answer 6 fixed long-context questions correctly.

| Lane | Context | Actual prompt | Output | Context source |
| --- | ---: | ---: | ---: | --- |
| L1 | 16,384 | ~7.9-8.4K | 128 | repo-snapshot |
| L2 | 49,152 | ~30.6-33.9K | 256 | repo-snapshot |
| L3 | 98,304 | ~64.3K | 256 | synthetic |

### The serve-script plans after D165 (2026-12-13)

Ryzen 7 5800X3D, 64 GB DDR4, two RX 9070 XT: Vulkan1 in a PCIe 4.0 x8 slot without a
display, Vulkan0 at x4 with the remote desktop (1.4 GB). "1 card" is Vulkan1 alone.
KV `f8_e4m3`, 98K context unless noted, the plans of `serve.ps1`
(`build_logs/d165-decode/readme_run.ps1` feeds its `-DryRun` plan to
`build_logs/d162-easy/run.ps1`; record checks correct in every run). Model files: Qwen4
with the 2026-12-07 MTP update, the November Qwen3.8 Q4_K_M. Cells are prompt / decode
tok/s, MTP acceptance in brackets. ngram-mod (the serve default since D165 S1) proposed
no draft in these prompts, except one short draft per Qwen3.8 run on one card.

| Machine, model | Plan | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| 2 cards, Qwen4 Q6 | KV and 4 expert layers in RAM | 2284 / 79.4 | | 2395 / 78.1 |
| 2 cards, Qwen4 Q6, MTP n2 | KV and 5 expert layers in RAM | 1613 / 84.3 (66%) | | 1692 / 82.0 (65%) |
| 2 cards, Qwen4 Q4 | all in VRAM | 4991 / 109.7 | | 4881 / 105.4 |
| 2 cards, Qwen4 Q4, MTP n2 | all in VRAM | 4899 / 141.5 (66%) | | 4842 / 151.7 (75%) |
| 2 cards, Qwen3.8 Q4_K_M | all in VRAM | 1895 / 34.9 | | 1545 / 30.6 |
| 2 cards, Qwen3.8 Q4_K_M, MTP n3 | all in VRAM | 1912 / 56.6 (53%) | | 1603 / 61.6 (75%) |
| 1 card, Qwen4 Q6 | KV and 34 of 40 expert layers in RAM, b/ub 4096 | 1804 / 57.5 | | 1957 / 59.7 |
| 1 card, Qwen4 Q6, MTP n2 (not a serve plan) | KV and 35 expert layers in RAM | 1816 / 57.7 (73%) | | 1904 / 63.5 (81%) |
| 1 card, Qwen4 Q4 | KV and 29 of 40 expert layers in RAM, b/ub 4096 | 2345 / 71.8 | | 2545 / 72.0 |
| 1 card, Qwen4 Q4, MTP n2 (not a serve plan) | KV and 30 expert layers in RAM | 2439 / 71.7 (58%) | | 2486 / 79.0 (76%) |
| 1 card, Qwen3.8 IQ4_XS 48K | all in VRAM | 1237 / 37.3 | 1103 / 34.8 | |
| 1 card, Qwen3.8 IQ4_XS 48K, MTP n3 | q4_0 KV, all in VRAM | 1136 / 58.7 (52%) | 930 / 64.9 (66%) | |

- The Qwen3.8 MTP rows on 2 cards include the H4 small-graph limit
  (`GGML_VK_GRAPH_REPLAY_MIN_NODES`, D165 §8.20); without it they ran 48.1 / 53.1.
- `serve.ps1` still turns MTP off for Qwen4 on one card (D164, measured on a 32 GB
  machine before D165); the two "not a serve plan" rows use a copy of the script
  without that rule.
- One Qwen3.8 one-card session right after the one-card Q6 run (3.9 GB of RAM left at its
  minimum) decoded at half speed from its warm-up on; the rows above are a clean repeat.

### MTP with the serve-script plans (D164, 2026-12-11)

KV `f8_e4m3`, 98K context unless noted, the desktop on Vulkan0, the plans of
`serve.ps1` (`build_logs/d162-easy/run.ps1`, record checks correct in every run).
Cells are prompt / decode tok/s, MTP acceptance in brackets.

| Machine, model | Plan | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| 2 cards, Qwen4 Q6, MTP n2 | KV and 6 expert layers in RAM | 3462 / 76.1 (65%) | | 3978 / 76.2 (69%) |
| 2 cards, Qwen4 Q4, MTP n2 | all in VRAM | 4569-4653 / 79-81 (60%) | | 4812-4857 / 74-78 (63%) |
| 2 cards, Qwen4 Q4, no MTP | all in VRAM | 4828-4841 / 76.7-77.5 | | 4712-4908 / 72.8-73.2 |
| 2 cards, Qwen4 Q4, no MTP, KV f16 | all in VRAM | 4893-4941 / 75.6-77.0 | | 5004-5047 / 71.7-72.3 |
| 2 cards, Qwen3.8 Q4_K_M, MTP n3 | all in VRAM | 1784 / 44.9 (52%) | | 1536 / 47.1 (67%) |
| 1 card, Qwen3.8 IQ4_XS 48K, MTP n3 | q4_0 KV, all in VRAM | 1095 / 54.1 (56%) | 894 / 57.8 (67%) | |
| 1 card, Qwen3.8 IQ4_XS 98K, no MTP | q4_0 KV, all in VRAM | 1125 / 35.5 | | 712 / 31.7 |
| 1 card, Qwen3.8 IQ4_XS 98K, MTP n3 | f8 KV, 11 of 16 KV layers in RAM | 1054 / 47.5 (64%) | | 585 / 19.5 (70%) |
| 1 card, Qwen4 Q4, MTP n2 | experts 7 VRAM / 25 RAM / 8 disk | 2370 / 53.6 (64%) | | 2309 / 52.3 (62%) |

Without MTP, one card Qwen4 Q4 runs 2593 / 62.2 and 2435 / 56.4 (D162, 11 / 27 / 2).
The scripts leave MTP off for Qwen4 on one card and for Qwen3.8 when its KV would not
fit on the GPU with MTP. Details: [D164](research/experiments/D164_fp8_cleanup_mtp_one_card.md).

### Qwen4-35B-A3B Q6, full quality (main model, D156, 2026-12-06)

Both original `UD-Q6_K_XL` shards (28.4 GB + 20.3 GB q8_0 PLE table), KV
`f8_e4m3`, server context 98K, `-ot per_layer_token_embd=CPU`, no `--no-mmap`,
`LLAMA_PLE_STREAM=1` (the table is streamed from disk: per-ubatch prefetch of
the exact rows, no whole-file prefetch). Other settings as below. One server
per backend runs L1-L3; every row answered its 6 questions. Cells are
prompt / decode tok/s.

| Lane | Vulkan, all on GPU | ROCm, `blk.0` experts in RAM |
| --- | --- | --- |
| L1 | 3732-3845 / 83-87 | 3475 / 73.3 |
| L2 | 4375-4402 / 78-81 | 3778 / 72.3 |
| L3 | 4490-4499 / 80-82 | 3782 / 69.9 |

- Vulkan: also `LLAMA_NO_INPUT_OFFLOAD=1`. MTP n2 at a 16K context: L1
  3940 / 104.1 (acceptance 60%). At 49K/98K contexts the MTP head does not
  fit in VRAM and prefill collapses to 300-470 tok/s; run Q6 without MTP there.
  (All-in-VRAM recipe; the serve plan with KV and 6 expert layers in RAM runs MTP
  at 98K, see the D164 table above.)
- ROCm: `-ts 20,22 -ot blk\.0\.ffn_.*_exps=CPU`. With `LLAMA_PLE_STREAM=1`
  the offloaded experts are loaded into pinned memory (`ROCm_Host`) while the
  table stays file-mapped; before that fix ROCm reached 2881/3301/3351.
- Minimum free physical RAM during the Vulkan run: 2.6 GB (reclaimable file
  cache). Against the Q6 hybrid below, streaming costs 5-14% prefill on
  Vulkan and gives full Q6 quality (hybrid KLD 0.030 vs full Q6, D155).
- Details: [D156](research/experiments/D156_ple_table_from_disk.md).

### Qwen4-35B-A3B Q4 (2026-12-06)

Model `Qwen4-35B-A3B-UD-Q4_K_M`, two GPUs, layer split `-ts 1,1`, KV
`f16 / f16`, `-ot per_layer_token_embd=CPU` (the PLE n-gram table stays in
system RAM), 8 threads. Vulkan route `-dev Vulkan2,Vulkan1`, ROCm route
`-dev ROCm1,ROCm0` with `HIP_VISIBLE_DEVICES=1,2`. Actual prompt L1 7876,
L2 30584, L3 64262 tokens. One server per row runs L1-L3 after a warm-up shot
(`build_logs/d147-iq4xs/answers_generic.py`); every row answered its 6
questions correctly (30/30). Cells are prompt / decode tok/s, MTP acceptance
in brackets.

| Backend | Spec | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| Vulkan | none | 4831 / 91.4 | **5285** / 90.2 | **5119** / 84.3 |
| Vulkan | MTP n1 | 4543 / **108.7** (90%) | 5129 / 106.0 (81%) | 4917 / 102.4 (82%) |
| Vulkan | MTP n2 | 4517 / 107.9 (60%) | 5149 / **109.9** (63%) | 5038 / **109.1** (66%) |
| ROCm 10.2 | none | 4723 / 82.6 | 4596 / 80.7 | 4450 / 77.4 |
| ROCm 10.2 | MTP n2 | 4626 / 108.0 (64%) | 4696 / 109.1 (64%) | 4574 / 106.5 (64%) |

**Fork vs upstream** (Vulkan). Upstream is ggml-org master `59b716523` built on
the same machine (2026-12-04, two runs each, averaged). For this comparison the
fork rows use the same single-level runner as upstream (`qm_run.ps1`, no warm-up
shot, 2026-12-06).

| Lane | Spec | Fork | Upstream | Fork vs upstream |
| --- | --- | --- | --- | --- |
| L1 | none | **5129 / 93.5** | 4497 / 89.9 | +14% / +4% |
| L3 | none | **4801 / 84.1** | 3552 / 82.2 | +35% / +2% |
| L3 | MTP n1 | **4816** / 100.4 (77%) | 2909 / **102.5** (90%) | +66% / −2% |
| L3 | MTP n2 | **4785 / 102.5** (58%) | 2925 / 86.5 (69%) | +64% / +18% |

- The fork is ahead of upstream on prompt everywhere and on decode without
  speculation. With MTP the fork keeps its prompt speed (upstream loses
  12-18%); its best MTP decode now matches upstream's best (n2 102.5 vs n1
  102.5 at L3).
- MTP decode follows acceptance: the same build gives 109 tok/s at L3 when the
  draft hits 66% (warm server) and 102.5 at 58% (single cold run).
- MTP draft length: n=1 and n=2 are equal at L1, n=2 is best at L2/L3 and on
  ROCm; n=3 is a net loss for this model. Pass `--spec-n` explicitly.
- ROCm now reaches Vulkan with MTP (106-109 tok/s) and is 8-9% behind without
  it; on 2026-12-04 it was 20% behind.
- Main fork changes behind these rows (D147-D153): incremental k-pool layout
  update for the QSA indexer (the per-token cell scan cost 0.67 ms at 64K),
  sparse FlashAttention over the indexer's top-k cells, in-place recurrent
  state reads, the PLE n-gram gather done once per graph, fused
  `RMS_NORM+MUL`, `SSM_CONV+SILU` and `UNARY+MUL` on Vulkan, radix `TOP_K`,
  the `MUL_MAT_ID` prepass, and on ROCm small-copy staging plus a
  warp-per-row MMVQ kernel for short rows.
- Useful switches: `LLAMA_KPOOL_VERIFY=1` checks every k-pool layout update
  against a full rebuild; `GGML_VK_FA_SPARSE_DISABLE=1` turns sparse FA off
  (Vulkan; `GGML_CUDA_FA_SPARSE=0` on ROCm);
  `LLAMA_TG_GRAPH_SLOTS=0` turns off draft graph reuse. Do not enable
  `LLAMA_QWEN4EXP_MTP_EMBD_COPY=1` on 16 GB cards: the extra ~0.5 GB pushes
  the output card into WDDM paging.

### Qwen4-35B-A3B Q4 long context (D151, re-run 2026-12-06)

Same model and route, KV `f8_e4m3 / f8_e4m3`. QSA keeps about 2.1K cells per
query token; prefill FlashAttention now gathers only those cells on both
backends (Vulkan: sparse FA extended to prefill; ROCm: new WMMA kernel, HIP had
no sparse FA before and upstream has none for RDNA). The indexer cache is now
K-only and q8_0 (98K context: 960 -> 255 MiB). Cells are prompt / decode tok/s;
L3-L5 run in one server per backend (`qm_run.ps1 -Level 3,4,5`, no answer
harness for L4/L5).

| Lane | Prompt | Vulkan before D151 | Vulkan now | ROCm dense | ROCm now |
| --- | ---: | --- | --- | --- | --- |
| L3 | 64.3K | 3438 / 85.1 | **4615 / 85.3** | 3738 / 72.5 | 4586 / 78.9 |
| L4 | 94.2K | 2617 / 80.3 | **4777 / 80.2** | 3233 / 67.2 | 4462 / 77.1 |
| L5 | 189K | 1345 / 68.4 | 4013 / **72.1** | - | **4107** / 69.5 |

- L5 prefill is 3x faster on Vulkan than before D151. Both backends now read
  long prompts at about the same speed; Vulkan writes faster.
- 2026-12-05 values for comparison: Vulkan L4 4234, L5 3711; ROCm L3 4666,
  L4 4533, L5 4105. L1 is unchanged by D151 (sparse prefill starts at 4x the
  budget).
- Qwen3.8 has no QSA selection, so it is unaffected (control runs unchanged).
- Details, kernel microbenchmarks and switches:
  [docs/LONG_CONTEXT_QWEN4.md](LONG_CONTEXT_QWEN4.md).

### Qwen4-35B-A3B Q6 hybrid (D151, re-run 2026-12-06, superseded by D156)

Kept for reference: faster than full Q6 but with lower quality (KLD 0.030
against full Q6, [D155](research/experiments/D155_q6_hybrid_ple_kld.md)).

Experts and attention from `UD-Q6_K_XL` shard 1 (28.4 GB), PLE n-gram table
from `UD-Q4_K_M` shard 2 (IQ4_NL, 10.7 GB) instead of the 20.3 GB q8_0 one,
which does not fit next to the model in 32 GB RAM. Both shards are hard links
named `Qwen4-35B-A3B-Q6-pleIQ4-0000{1,2}-of-00002.gguf`. KV `f8_e4m3`, other
settings as above. One server (98K context) per backend runs L1-L3; both
answered all 6 questions. Cells are prompt / decode tok/s.

| Lane | Vulkan, all on GPU | ROCm, `blk.0` experts in RAM |
| --- | --- | --- |
| L1 | 4489 / 89.1 | 3984 / 74.8 |
| L2 | 4801 / 80.4 | 4051 / 73.3 |
| L3 | 4748 / 81.8 | 3956 / 70.9 |

- Vulkan: `LLAMA_NO_INPUT_OFFLOAD=1`; without it L3 overflows VRAM
  (~290 tok/s). 2026-12-05: 4588-4689 / 4704-4829 / 4544-4737.
- ROCm: `-ts 20,22 -ot blk\.0\.ffn_.*_exps=CPU --no-mmap`. ROCm leaves about
  1 GB less VRAM per card than Vulkan (15.1-15.4 vs 16.3 GB), so one expert
  layer stays in system RAM and is copied to the GPU every ubatch. After D153
  this costs ~15% instead of half: L3 was 2316 / 69.5 with `blk.39` offloaded.
  Pick the first layer, on the first card (here the PCIe x16 slot); a late
  layer on the second card (x4) gave 2655. Vulkan is still faster for Q6.
- Before D151 the Q6 model needed expert offload on Vulkan too and reached
  1711-1727 / 70.4 at L3.
- The first run after switching models can be cold (L1 1700-3100); repeat it.

### Experts in system RAM (`-ncmoe` / `-ot`, D153, 2026-12-06)

When part of the experts stays in RAM, their weights are copied to the GPU every
ubatch during prefill. D153 fixed the copy path: the copy goes to the GPU that
owns the layer, both Vulkan cards read the pinned host memory by DMA, Q6_K/Q3_K
are expanded on the GPU instead of the CPU, and on the second GPU the whole
tensor is queued without stalling on the router ids. Q4, two GPUs, L1, prompt
tok/s; answers 6/6 for every new path.

| Offload | Vulkan before | Vulkan D153 | ROCm before | ROCm D153 |
| --- | ---: | ---: | ---: | ---: |
| `-ot blk\.38\.ffn_.*_exps=CPU` (562 MB) | ~2640 | **4855** | 2809 | **4627** |
| `-ot blk\.3[2-8]\.ffn_down_exps=CPU` (Q6_K) | 1772 | **4491** | 2445 | **3493** |
| `-ncmoe 6` | 2104 | **2944** | 3719 | 3697 |

- The PCIe link is not the limit by itself: measured host-to-GPU 14.4 GB/s on
  the x4 slot and 28.5 GB/s on the x16 slot (pinned).
- With `-ncmoe` put the card in the faster slot first: Vulkan `-ncmoe 6` with
  `-dev Vulkan1,Vulkan2` (x16 first) gives 3665.
- Details and switches: [D153](research/experiments/D153_offloaded_expert_upload.md).

### Qwen4-35B-A3B on one 16 GB card (Vulkan, 2026-12-05, before D153)

`UD-Q4_K_M`, one RX 9070 XT (not driving a display), `LLAMA_NO_INPUT_OFFLOAD=1`,
`-ub 4096`, part of the experts in system RAM via `-ncmoe`. Their weights are
copied to the GPU every ubatch during prefill, so a larger ubatch pays off.

| Lane | Settings | Prompt / decode |
| --- | --- | --- |
| L1 | `-ncmoe 18`, KV f16 | 1543 / 38.0 |
| L2 | `-ncmoe 19`, KV f8 | 1660 / 35.5 |
| L3 | `-ncmoe 22`, KV f8 | 1189 / 32.6 |

- Keep about 1 GB of VRAM free at start: the attention mask grows with the
  context (98K x 4096 tokens is about 0.8 GB). `-ub 8192` runs into paging.
- L3 uses about 21 GB of system RAM (PLE table + 22 expert layers); L4 on one
  card will likely run out of 32 GB RAM.

### Qwen3.8-27B (control model, Windows 2026-12-06)

Same settings as the table below, re-run on the current code; 24/24 answers.
Cells are prompt / decode tok/s, acceptance in brackets.

| Backend | Spec | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| ROCm 10.2 | none | **1996** / 30.9 | **1911** / 29.7 | **1654** / 28.1 |
| ROCm 10.2 | MTP n3 | **1833 / 61.5** (65%) | **1878** / 51.1 (52%) | **1615 / 54.0** (61%) |
| Vulkan | none | 1795 / **32.6** | 1723 / **30.4** | 1498 / 27.6 |
| Vulkan | MTP n3 | 1799 / 46.8 (49%) | 1823 / **52.4** (64%) | 1590 / 51.5 (72%) |

Prompt is within -1..+2% of the 2026-12-02/03 rows; ROCm decode is 7-9% faster,
Vulkan decode 3%. Full table with aggregates: [PERFORMANCE.md](../PERFORMANCE.md).

### Qwen3.8-27B (control model, Windows 2026-12-02/03)

Model `Qwen3.8-27B-UD-Q4_K_M.gguf`, KV `f8_e4m3 / f8_e4m3`, two GPUs. ROCm
rows: D145 code, `-dev ROCm1,ROCm0`, profile `GGML_SCHED_PIPELINE_COPIES=2`,
`GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`, MTP rows add
`LLAMA_SPEC_PREFILL_WINDOW=320`. Vulkan rows: D146 code, `-dev Vulkan2,Vulkan1`,
MTP rows use `LLAMA_VK_MTP_KV_LAST_F16=8`. Actual prompt L1 7901, L2 30609,
L3 64287 tokens; every run answered its 6 questions correctly.

| Backend | Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ROCm 10.2 | L1 | none | **2014.62** | 28.54 | **15.225** | - |
| ROCm 10.2 | L1 | MTP n3 | **1822.07** | **56.39** | **19.376** | 65.1% |
| ROCm 10.2 | L2 | none | **1925.45** | 27.48 | **10.153** | - |
| ROCm 10.2 | L2 | MTP n3 | **1874.98** | 47.18 | 11.769 | 51.5% |
| ROCm 10.2 | L3 | none | **1659.99** | 26.08 | **5.274** | - |
| ROCm 10.2 | L3 | MTP n3 | **1609.47** | 50.96 | **5.693** | 63.3% |
| Vulkan | L1 | none | 1778.96 | **31.55** | 15.062 | - |
| Vulkan | L1 | MTP n3 | 1774.58 | 44.37 | 17.445 | 46.5% |
| Vulkan | L2 | none | 1697.71 | **29.55** | 9.591 | - |
| Vulkan | L2 | MTP n3 | 1787.70 | **58.17** | **11.894** | 77.7% |
| Vulkan | L3 | none | 1469.00 | **26.96** | 4.807 | - |
| Vulkan | L3 | MTP n3 | 1559.36 | **52.38** | 5.552 | 76.3% |

- Vulkan decodes faster than ROCm without speculation (+3..+11%); with MTP
  the two are within acceptance noise. ROCm keeps 10-12% more prompt
  throughput.
- The D147/D148 work made Qwen3.8 ROCm decode ~3% faster again (2026-12-04
  control: L1-L3 2021/29.6, 1924/28.5, 1655/27.0; MTP L2 acceptance
  unchanged at 154/299).
- `Qwen3.8-27B-UD-IQ4_XS` measures within a few percent of Q4_K_M on two
  GPUs and also runs on a single 16 GB card (KV `q4_0`, decode 31.6 tok/s,
  56 tok/s with MTP at 16K): [IQ4_XS results](PERFORMANCE_IQ4_XS.md).
- Key backend fixes behind these rows: a 50 us keepalive kernel that stops an
  idle GPU from running its next small-kernel graph 15-20% slower in a dual
  split (`GGML_HIP_KEEPALIVE_US`, Vulkan has its own keepalive), MTP verify
  kernels on ROCm that no longer re-decode scales per column or re-read K/V
  per head, and GQA packing in the FP8 WMMA flash attention.
- Keep at least 3 GiB free on the display card at server start, and do not
  poll `\GPU Engine\Utilization Percentage` during a run (it halves decode).

Linux ROCm 10 reference rows, the Windows-vs-Linux comparison, MXFP4/NVFP4
formats and model quality (PPL) are in [PERFORMANCE.md](../PERFORMANCE.md).

## Reproducing the ROCm results

The ROCm rows need more than a default build. In short:

1. Build with the ROCm 10.2 Python SDK as in
   [docs/build.md](build.md#rocmhip-on-windows-rdna4-rocm-102-python-sdk-reference),
   including the `--rocm-device-lib-path` flag and the three runtime DLLs
   copied next to `llama-server.exe`. Every shell that starts the server also
   needs the SDK `bin` directory on `PATH`; without it the server exits at
   once with `0xC0000135`.
2. If ROCm exposes an integrated Radeon GPU, select the discrete cards with
   `HIP_VISIBLE_DEVICES` (`1,2` on the reference machine). After checking the
   resulting device names, use `-dev ROCm1,ROCm0 -sm layer -ts 1,1` for the
   published dual-GPU profile.
3. For the Qwen3.8 rows, set the benchmark profile via environment variables:
   `GGML_SCHED_PIPELINE_COPIES=2`, `GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`,
   `LLAMA_ARG_THREADS=8`, and for MTP `LLAMA_SPEC_PREFILL_WINDOW=320`.
   The Qwen4 rows only need `LLAMA_ARG_THREADS=8` and
   `-ot per_layer_token_embd=CPU` on the server command line.

The build was verified in a fresh build directory on Windows 11 with the
RX 9070 XT (`gfx1201`). Builds for other GPU targets are unverified. MTP decode
varies with draft acceptance. Across seeds 42, 7 and 123, L1 MTP ranged from
42.7 to 56.4 tok/s. See [PERFORMANCE.md](../PERFORMANCE.md#windows-rocm-102-q4_k_m-l1-l3-2026-12-02)
for the full benchmark settings and results.

