# R184: MTP for NemoChonk Nano, and experts without host functions (2026-12-24)

## Status

| | |
| --- | --- |
| State | done, 2026-12-24. MTP is an option (`serve.ps1 nemochonk -Mtp`), the expert feeder is on for every plan |
| Best result | the feeder: NemoChonk writes 45 / 48 t/s in the 256K agent session (short / long answers), 37 / 40 before |
| MTP | five short tasks at 32K: 59.4 t/s against 55.0. In agent sessions it only pays when text is repeated (a file written back: 56 against 49 t/s at 128K) |
| Limit | the PCIe links. A verified draft token brings its own missing experts |
| Next step | "Next", item 1 |

Related: [R177](R177_nemochonk_rocm.md) ("Next", item 1), [R182](R182_arena_rows_after_a_turn.md), [R178](R178_agent_sessions.md).
Harness (git-ignored, `build_logs/nemochonk/`): `mtpacc.py` (speed and acceptance per task), `width.py` (cost of a pass by
width), `draftsim.py`, `draftsim2.py` (draft policies on recorded confidences), `cachesim.py` (cache policies on recorded
routing), `parktest.py`.

## 1. The head

The MTP block comes as a file of its own (`mtp-...-Q8_0.gguf`, 3.4 GiB, layer 40).

- `--shard HEAD` attaches it to the main model. The loader sees that a file with `nextn_predict_layers` joins one without,
  takes over its keys and skips the two tensors that exist twice (`token_embd`, `output`).
- The layers of the main model stay as they were. The block has attention with the sparse indexer and a MoE, no
  hyper-connections and no recurrent state.
- A rejected draft has to take back the recurrent state. NemoChonk's delta-net layers update it three times per token, so
  the replay rollback of Qwen4 now takes any number of updates per token. KLD against upstream (c512, 2 chunks): 0.00129
  without replay, 0.00130 with it, 0.00126 with ubatch 1.
- For drafting, the block stores keys and values of the prompt and skips the rest: about 1 ms per 256 tokens.

## 2. The expert feeder

A cache miss used to end in a host function on the stream: HIP stops the stream, a runtime thread copies the expert, the
stream goes on. Now the kernel that picks the slots writes the list of missing experts into pinned memory. Two CPU threads
copy them out of the mapped file in pieces and raise a flag per piece. The fill kernel is already on the card and
waits for the flags.

| | before | feeder |
| --- | ---: | ---: |
| pass of 1 token, code / prose | 18.3 / 22.6 ms | 14.6 / 18.0 ms |
| pass of 3 tokens, code / prose | 28.9 / 42.0 ms | 24.0 / 34.5 ms |
| server at 32K, code, prose and edit | 46.2 t/s | 56.4 t/s |
| agent session 128K, short / long answers | 40 / 43 t/s | 49 / 52 t/s |
| agent session 256K, short / long answers | 37 / 40 t/s | 45 / 48 t/s |
| Qwen4 Q6, one card (x4 slot) | 49.8 t/s | 50.8 t/s |

- The texts are the same bit for bit with and without it, on NemoChonk and on Qwen4 Q6 with one card.
  `GGML_CUDA_EXPERT_CACHE_CHECK`: 323K cached experts, 0 wrong.
- Both links are now full: 12.8 GB/s on the x8 card (0.26 ms per expert), 6.5 GB/s on the x4 card (0.52 ms). More threads
  add nothing.
- A wait that lasts longer than 1 s stops the server with a message instead of hanging the card.

## 3. How long a draft should be

With experts behind PCIe a pass gets slower with every token in it: 17.6 / 23.1 / 28.9 / 37.8 / 45.0 ms for 1 to 5 tokens.
A fixed length or a fixed confidence loses here (41.0 t/s against 46.1 without MTP, before the feeder).

The server now ends a draft where the next token stops paying. The confidence of the head goes through a measured
table to the chance that the token is accepted, the chances multiply along the draft, and the product has to beat the
cost of one more token (0.20 of a one-token pass for the draft step, 0.32 for its check). The rule sees only the draft, so equal prompts
give equal drafts.

Two causes of slow drafts went as well:

- **A cold head.** The empty run at the start covered only the main model. The first request read the head's experts from
  the file and laid out the arena again: one draft took 155 ms, the first task ran at 49 instead of 60 t/s. The head now gets
  an empty run too (1.6 s at load).
- **A new graph per width.** Drafts of 0-6 tokens rotate seven graphs. Each keeps its own scheduler now
  (`LLAMA_TG_GRAPH_SLOTS_TARGET`), which takes 0.1-0.6 GB per card, growing with the context.

| 32K context, greedy | plain | MTP | accepted |
| --- | ---: | ---: | ---: |
| code | 55.6 | 59.8 | 76% |
| prose | 57.8 | 59.2 | 66% |
| Russian | 53.7 | 53.4 | 69% |
| review of a source file | 51.3 | 56.1 | 70% |
| edit of a source file | 56.2 | 66.4 | 80% |
| all | 55.0 | 59.4 | 73% |

## 4. Long prompts

- The draft context starts at the tail of a long prompt. For models without M-RoPE a hole in the positions was an error, so
  a prompt over 8K tokens stopped the server. The block has no position encoding: the hole is now allowed for it.
- The tail for the head was cut off as a ubatch of its own. For NemoChonk that is one more pass over the experts: a prompt of 841 tokens
  took 4.9 instead of 2.6 s. The tail now starts at a ubatch boundary, as for Qwen4, and the boundaries are counted
  from the first token the request really reads (2.8 s; the last layer has to compute every row for the head).
- The checkpoint four tokens before the end of the prompt stays, also with MTP. Without it a chat that drops the
  reasoning of the last answer would read up to 8K tokens again in every turn.

## 5. Agent sessions

`lab agent`, one run each, all records, recalls and tool calls right:

| | 128K plain | 128K MTP | 256K plain | 256K MTP |
| --- | ---: | ---: | ---: | ---: |
| First prompt, t/s | 2489 | 2467 | 2409 | 2384 |
| Next answer starts, median / worst | 2.35 / 9.03 s | 2.63 / 9.44 s | 2.77 / 11.16 s | 3.09 / 13.32 s |
| Writing, short / long answers, t/s | 48.7 / 52.2 | 48.5 / 53.5 | 45.2 / 48.4 | 44.6 / 46.8 |
| A file written back, t/s | 49.0 | 56.3 | 45.6 | 51.4 |
| Work after the first prompt | 290 s | 291 s | 311 s | 326 s |

- After every turn the caches are partly cold, and MTP needs about twice the experts per pass. So the gain of the short tasks is gone.
- At 256K the graphs and the head take 1.4 GB, mostly from the cache of the x8 card. That run went 34 MiB over the bench's
  limit for shared memory. The plan now leaves more room there, and with `-Mtp` it takes 128K unless `-Ctx` says otherwise.
- The 128K MTP row ran with an arena 250 MiB smaller on the second card than the plan now gives.
- Side requests do not change the chat with MTP either (`parktest.py`: 4 of 4 turns with exact logprobs).

## 6. What will not help

- A better cache policy: LRU or LFU save 5% of the misses on recorded routing. Only knowing the future would halve them.
- Another split of the cache between the cards: it is balanced already.
- A smaller output matrix for drafts: the first 64K of 262K tokens cover 90% of the texts.

## Next

1. Done in [R185](R185_experts_on_the_cpu.md): compute a missing expert on the CPU, straight from the mapped file: 3 KB over PCIe instead of 3.2 MB, and the expert goes to the
   cache in the background. The simulation gives about 80 t/s without MTP and 100 with it. The CPU result has to equal the GPU's
   bit for bit, or the text depends on what the cache holds.
2. Share one compute buffer between the graph slots: up to 0.6 GB for the expert cache with MTP.
3. Done in [R250](R250_what_one_model_has_and_another_lacks.md) section 6: `ngram-v2` drafts without MTP on plans with experts outside VRAM.
