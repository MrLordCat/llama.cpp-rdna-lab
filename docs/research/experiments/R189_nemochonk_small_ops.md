# R189: NemoChonk writes 7-10% faster, small operations merged (ROCm, 2026-12-24)

## Status

| | |
| --- | --- |
| Adopted | five merges of small neighbouring operations in decode graphs, on by default |
| Effect at 32K | 64.7 -> 70.9 t/s without drafts, 79.2 -> 85.7 t/s with MTP; without the MTP head loaded 65.3 -> 69.7 |
| Quality | the same text to the last character in all 15 comparisons (five tasks, three modes) |
| Other models | the merge of copies also applies to Qwen4 with MTP: same texts, no measurable gain |

Related: [R187](R187_mtp_round_costs.md) (where this came from), [R185](R185_experts_on_the_cpu.md) (the experts), R172 (the same work for Qwen4).
Harness (git-ignored, `build_logs/nemochonk/`): `mtpacc.py`, `cmpres.py`, `repeat.py`, `cpuexp/layer.py` (launches of one layer).

## 1. Where the launches were

One token of NemoChonk took 1651 launches. Two groups of tiny ones stood out:

- **The three residual streams.** Every block reads a weighted sum of them, and its result is mixed back in. That is five launches between
  two blocks, for 36 KB of data, about 70 times per token.
- **The linear attention.** 14 launches per layer only prepare its inputs and finish its output (norms, padding, sigmoid, softplus), in 32 layers.

Before writing kernels the groups were priced: launch the same nodes a second time into a scratch buffer and see how much slower a token gets. The
result does not change, so the experts and the text stay the same. All groups together cost 1.27 ms of 15.5 ms. The merges saved
1.4 ms, because the merged kernels also write the quantized copy for the next matmul.

## 2. The merges

| Name | Replaces | Launches |
| --- | --- | ---: |
| `HC_STREAMS` | write, mix and read of the streams, norm of the next block | 5 -> 1 |
| `GDP_INPUTS` | norm and padding of queries, keys and values | 6 -> 1 |
| `GDP_GATES` | decay and beta | 3 -> 1 |
| `GDP_OUTPUT` | gate, norm and scale of the output, quantized copy | 5 -> 1 |
| `MULTI_CPY` | neighbouring small copies: the rows kept for a replay after a rejected draft | 4 -> 1 |

| Turned off, t/s | no drafts | MTP |
| --- | ---: | ---: |
| nothing | 70.9 | 85.7 |
| `HC_STREAMS` | 66.5 | 81.4 |
| the three `GDP` merges | 66.5 | 81.0 |
| `MULTI_CPY` | 68.9 | 82.5 |

One run each, 2600 tokens, runs differ by 1-2%.

- **The graph order had to change.** The parts were not neighbours: the streams were mixed for the next write only after the block in
  between. For batches of up to 32 tokens the model code now computes the mix, and the matmuls behind the gates, early. Prompts keep the old order,
  because the early results would stay in memory (up to 300 MB at ubatch 8192).
- **Outputs may lie on inputs.** The allocator reuses the memory of a value after its last reader, and a merged kernel writes its output while other
  tokens still read. In a pass with drafts half of the merges were refused for that at first. Now one workgroup takes up to 8 tokens and reads everything before it
  writes.
- **Bits.** `silu(x) * y` must stay one expression, because the compiler reorders it in the original kernel too. Fixing the value in between changed the
  text after 225 characters. Everything else needed values pinned where the original wrote them to memory.

**Agent session at 128K with MTP**, one run before (R185) and one after: short answers 67 -> 73 t/s, long answer 70 -> 78, a file written back 83 -> 89.
Every tool call and all three late recalls were right. Drafts now gain 21% over plain decoding in the five short tasks, 43% in the edit.

`GGML_CUDA_HC_STREAMS_FUSE=0`, `GGML_CUDA_GDP_FUSE=0` and `GGML_CUDA_MULTI_CPY_FUSE=0` turn the merges off, `GGML_CUDA_FUSION_SKIP=NAME` one of them.

## Next

1. The convolution before the linear attention: two concatenations, the gather of its history, its store and the convolution itself are still 6
   launches per layer. Estimated 2%.
2. The output matrix on both cards ([R188](R188_mtp_draft_race.md), "Next", item 1).
