# R250: what one model has and another lacks, an audit (2027-01-02 opened)

## Status

| | |
| --- | --- |
| State | audit done; items 1 to 4 are in, the small ones of section 2 are left |
| Best result | two findings with numbers: the pause of NemoChonk before every answer is gone: 0.92 -> 0.13 s behind 409K tokens, 19.6 -> 0.65 s in a chat with 1,000 tool calls, same text; Qwen4 Q4 reads 385K tokens at **6664 instead of 5824 t/s on two cards and 4117 instead of 3470 on one** with the search kernel of NemoChonk; two cards overlap on a prompt: another **+16% at 119K tokens (7680 -> 8905) and +14% at 385K**, 4K tokens in 465 instead of 592 ms; NemoChonk without MTP returns files with changes at **116-130 instead of 90-93 t/s** |
| Open question | 475K of context on two cards: since noon of 2027-01-02 Windows puts the KV of the second card into RAM, with every build (section 5). Muse: f8 keys now, or a prompt kernel for f16 keys (section 7) |
| Next step | section 7: the attention kernel for prompts with f16 keys |

Harness: `build_logs/audit-0102/` (git-ignored): `pause2.cpp` (template, tokenizer and sampler without a GPU), `body.py`, `nemo-break.jinja`. Related: [R243](R243_nemochonk_indexer_in_prompts.md), [R247](R247_nemochonk_batch_in_parts.md), [R236](R236_muse_reads_less.md), [R222](R222_prompt_attention.md), [R249](R249_nemochonk_matrices_read_f16.md).

## 1. How it was done

Every switch of `ENV_VARS.md` and every plan of `serve.ps1` was compared with the conditions in the code, and the fusion traces of 69 logs were counted by model (only 3 of them from Muse, so a zero there proves little). No GPU was used. Values marked "calculated" come from older measurements, not from a run.

## 2. Useful and not transferred

| # | What | Has it | Lacks it | Why | Expected |
| --- | --- | --- | --- | --- | --- |
| 1 | A chat template whose time grows with the chat, not with its square | Qwen4, Qwen3.8, Muse | NemoChonk | the template in the file scans all later messages at every turn of the assistant | measured, section 3 |
| 2 | The search kernel for prompts (`li_prompt_kernel`, R243) | NemoChonk | Qwen4 | it takes q8_0 keys without an index (`lightning-indexer.cu`); Qwen4 hands over f32 rows gathered by `GET_ROWS`. Same shape: 4 heads of 128 | calculated, section 4 |
| 3 | Batches above 1024 tokens on two cards | NemoChonk 32768, Qwen3.8 4096 | Qwen4 Q4 | 4096 was tried with Q6 only, where it does not fit (D168) | not known. Q4 reads 6981 t/s on two cards and 5095 on one (R196), so two cards are far from twice as fast. The first card peaks at 13.1 GB at 128K and 13.9 at 256K; at 475K there is no room |
| 4 | Two copies of the split inputs (`GGML_SCHED_PIPELINE_COPIES=2`) | Muse and Qwen3.8 without `LLAMA_TP` | Qwen4, NemoChonk | never tried in the server | not known, 5-8% for the other two |
| 5 | Drafts from the text without MTP | Qwen4 and Qwen3.8 in VRAM, Muse | NemoChonk without MTP | `serve.ps1` turns `ngram-v2` off where experts lie outside VRAM: a rejected draft streamed them all. Since R185 the CPU computes missing experts, and a further token costs 3.3 ms next to 14 for the pass (R187). Open since R184, "Next" 3 | nothing for new text, 2-3 times for text that is copied, such as edits of files (calculated, drafts of up to 6) |
| 6 | Short drafts from the last one or two words (`--spec-ngram-v2-n-short`, R236) | Muse | Qwen4 Q6 on two cards, where MTP does not fit | only `muse` sets it | not known. Muse gained 8-15%; a further token costs Qwen4 a larger part of a pass |
| 7 | Experts cross the link once for several parts of a batch (R247) | NemoChonk | Qwen4 on one card | built into the graph of NemoChonk | Q6 mostly: at 8192 tokens its experts need about 1.3 of 1.6 s. Behind 390K tokens at most 10%, the distance between Q6 and Q4 there |
| 8 | Only the best logits are read from the card (`LLAMA_LOGITS_TOPK`) | Qwen4, Qwen3.8, Muse | NemoChonk | its sampling has no top-k, only min-p 0.005. The 64 best are enough if the last one is below the limit of min-p, else the full row is read | 0.3 ms of CPU (measured) and about 0.1 ms of transfer per token: 2-4% |
| 9 | The attention kernel for prompts (R222) | Qwen3.8, NemoChonk | Muse up to 256K of context | it takes f8 keys, the plan keeps them in f16 there | measured, section 7: +25% over 110K tokens with f8 keys |
| 10 | Kernels in front of q8_0 matrices write f16 (R249) | NemoChonk | Qwen4 | not in `hc-prompt.cu` | about 2%, its q8_0 matrices are small (calculated) |
| 11 | An exchange between the cards with as many packets as a row needs (R205: 293 instead of 1024 for 2048 values) | nobody, found for Qwen4 and not built | Muse, Qwen3.8 | noted in R205, not tested | small, their rows are wider |

## 3. The pause of NemoChonk before every answer

`DEFERRED.md` held a guess: the chat becomes tokens again with every request. That is wrong, the tokens are cached and cost 2 ms. The time goes into the chat template, which the server runs twice per request.

| Chat | Qwen4 | Qwen3.8 | Muse | NemoChonk | NemoChonk with `break` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 409K tokens, 406 messages | 62 ms | | 97 ms | 923 ms | **144 ms** |
| 100 tool calls, 23K tokens | 31 | 23 | 42 | 252 | **61** |
| 400 tool calls, 91K tokens | 118 | 85 | 164 | 3,297 | **289** |
| 1,000 tool calls, 227K tokens | 288 | 215 | 412 | 19,556 | **1,017** |

At the first message of every turn the template goes through `messages[idx:]` up to the end of the chat, although the run it looks for ends at the next role. With `break` in place of the flag `run.open` the text is the same in all 16 compared prompts (4 chats, 4 turns each). The agent bench has few and large tool results, so it shows only the first row.

**Done on 2027-01-02**, in two places:

- `common_chat_templates_init` (`common/chat.cpp`) puts the `break` into the template when it loads it, beside the two older corrections there. So every start of the server has it, not only `serve.ps1`.
- The `for` of the template engine (`common/jinja/runtime.cpp`) prepared a function with a copy of the variable name for every item before the first step, also in a loop that ends at the second. It sets the variable in the step now.

| Chat, NemoChonk | before | `break` | and the loop |
| --- | ---: | ---: | ---: |
| 409K tokens, 406 messages | 919 ms | 144 | **130** |
| 400 tool calls | 3,307 | 289 | **232** |
| 1,000 tool calls | 19,619 | 1,017 | **651** |

The other models keep their times within noise. Same text in 48 prompts (4 models, 3 chats, 4 turns). `test-chat` compares the corrected template with the one of the file on 5 chats (runs of messages, images, tool results out of order), and the other five template tests pass.

## 4. The search of Qwen4

Qwen4 scores groups of 4 cells in 10 layers. 65,344 groups x 128 tokens take 902 us (R176), and NemoChonk's kernel was 8 times as fast at every size. With the sessions of 2027-01-01:

| Plan | Prompt | Search now | Faster with the kernel |
| --- | ---: | ---: | ---: |
| Q4, two cards, 128K | 47K | 2% | 2% |
| Q4, two cards, 256K | 178K | 8% | 7% |
| Q4, two cards, 475K | 390K | 15% | 15% |
| Q4, one card, 475K | 390K | 18% | 19% |
| Q6, one card, 475K | 390K | 16% | 17% |

Calculated before it was built.

**Done on 2027-01-02.** The keys did not fit the kernel: once per layer and batch `GET_ROWS` picks the keys of all groups and turns them into f32, 512 bytes each. When all its readers are indexers that the kernel can compute (`LI_KEYS`, `ggml_cuda_li_keys_gather`), it now copies the q8_0 rows as they are, 136 bytes each, into the same place. The kernel of R243 reads them unchanged, and no tensor lives longer or elsewhere. Batches of up to 32 tokens keep the kernels of writing. `GGML_CUDA_LI_PROMPT=0` turns it off.

Q4 with MTP, 475K of context, one prompt of 385,071 tokens per arm, same build (`deep.py` in `build_logs/r250/`), new tokens per second:

| Up to token | two cards, before | now | | one card, before | now | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 57K | 7429 | 7504 | +1% | 5810 | 5945 | +2% |
| 115K | 6792 | 7215 | +6% | 4367 | 4720 | +8% |
| 172K | 6247 | 6991 | +12% | 3891 | 4417 | +14% |
| 229K | 5761 | 6657 | +16% | 3443 | 4142 | +20% |
| 287K | 5352 | 6429 | +20% | 3159 | 3895 | +23% |
| 344K | 5039 | 6167 | +22% | 2917 | 3703 | +27% |
| **whole prompt** | **5824** | **6664** | **+14%** | **3470** | **4117** | **+19%** |

| Check | Result |
| --- | --- |
| 8 hidden records in each of the four prompts | 8 of 8 every time |
| KLD against upstream, 16K x 2, f8 cache, batches of 256, 512, 768, 1024, 2048 | tile kernel 0.01946 on average (0.0192-0.0198), this one 0.01956 (0.0194-0.0197); upstream against itself with another batch 0.0162 |
| `test-backend-ops -o LIGHTNING_INDEXER`, both cards | 420 of 420, 48 new cases with slices over one gather |
| `lab gate rocm` | 12 of 12, golden hashes unchanged; zero-draft also with `GGML_ALLOC_BY_SIZE=2` |

**The gate says nothing about the search.** Its KLD runs have 1024 tokens, and below 2048 every token is chosen anyway. The 16K runs above are the check for a change of the indexer.

## 5. Two cards at the same time

Tried with switches first, Qwen4 Q4 with MTP, 128K of context, one prompt of 118,877 tokens:

| | `-ub 1024` | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| as it was | 7680 t/s | 8020 | 8577 |
| two copies of the split inputs | 8143 | 8794 | 9070 |
| three copies | | 8848, **0 of 8 records, garbage** | |
| **the copy between the cards in their queues** | **8927** | 9565 | 9585 |

**Two copies are not safe.** Since R177 the scheduler does not wait before a new layout of the compute buffer. With several copies the host writes one as soon as its own last use is over, and in a new layout that memory can belong to inputs the card still reads. With `GGML_SCHED_LAYOUT_NO_WAIT=0` three copies answer right and are slower than one (5299 t/s with two). Two copies gave right texts in every run here, but nothing guaranteed it. The scheduler now waits when there are several; nothing in the fork sets them any more.

**What took their place** existed as an option (`GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE`): the first card copies its hidden rows into pinned memory, the second one fetches them, and both commands stand in the queues of the cards. The host does not wait, so the first card starts the next part while the second still computes. The queues keep the order, whatever the layout. It was judged neutral in D104, before R177, when every new layout stopped both cards anyway. It is on by default now, for copies of up to 64 MiB and about 128 MiB of pinned memory. NemoChonk with its batches of 32768 tokens took 1.9 GB for it and was not faster (7274 and 7159 t/s), so such copies stay with the host.

**It broke NemoChonk first.** `lab ext repeat readme-nemochonk-mtp`: 9 of 14 parked prompts differed, most with a NaN, then the server fell; the gate had passed. `synchronize` waits for a small kernel at the end of the queue (R200), and HIP orders commands only if they touch the same allocation: the mark overtook the copy. The host took the card for idle and gave the buffers of the prompt to the experts while the hidden rows were still being copied from there. A queue with such a copy is now waited for through HIP (`async_host_stage_open`). After that 0 of 73 differ with NemoChonk and with Qwen4.

Final build, neighbouring runs, one each:

| Qwen4 Q4 with MTP, two cards | before | now | |
| --- | ---: | ---: | ---: |
| 118,877 tokens, 128K of context | 7680 t/s | 8905 | +16% |
| 385,071 tokens, 384K of context | 6752 | 7667 | +14% |
| 385,071 tokens, 475K of context (before the repair above) | 6664 | 7429 | +11% |

| New tokens in a request | 500 | 1000 | 2000 | 3000 | 4000 | 6000 | 8000 | 12000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before, ms | 106 | 162 | 411 | 480 | 592 | 819 | 1057 | 1562 |
| now, ms | 102 | 160 | 390 | 373 | 465 | 634 | 830 | 1275 |
| now with `-ub 2048`, ms | 101 | 164 | 288 | 351 | 515 | 690 | 889 | 1346 |

Qwen4 Q6 without MTP, 128K: 5238 -> 5625 t/s (+7%). Qwen3.8 without `LLAMA_TP`: 2800 with two copies, 2990 now. With `LLAMA_TP=1` (Qwen3.8, Muse) nothing changes. The texts of Qwen4 and Qwen3.8 are the same to the last character in every pair. Muse wrote another text, but so did two runs of the old build: same numbers for the first token, apart from character 1006 on.

**Batches stay at 1024.** 2048 reads 5-7% faster above 30K tokens and 6-11% slower between 4K and 12K, the size of a turn of an agent, and takes 130-170 MiB more per card at 475K.

`lab gate rocm`: 12 of 12, golden hashes unchanged (again after section 6).

**475K on two cards, open.** At 11:45 this plan ran at 7429 t/s. From 12:27 on it ran at 4400, also with the build of the morning: right after loading, the KV of the second card (2320 MiB) lies in shared memory. Plan, other programs on the card (384 MiB) and the budget Windows reports (15,450 MiB) are unchanged, and at 384K of context the same card holds more without trouble. Something in the placement by Windows; the server that fell at 12:15 may have left it behind. Look again after a restart of the PC. Still so at 14:33: 12,709 MiB on the card and 2,433 in shared memory right after loading.

## 6. Drafts from the text without MTP

**NemoChonk.** `ngram-v2` was off where experts lie outside VRAM. Since R185 the CPU computes the missing ones, so a check of several tokens no longer streams them. 128K of context, the model's own sampling and thinking, drafts of up to 15 tokens on two cards and 9 on one:

| t/s | two cards, without | with | one card, without | with |
| --- | ---: | ---: | ---: | ---: |
| a source file with a renamed parameter and new comments | 89.5 | **121.5** / 115.9 | 66.6 | **85.4** |
| a Russian text with another word and typos corrected | 92.9 | **129.8** / 123.3 | 71.5 | **90.1** |
| new code | 87.9 | 88.6 | | |
| Russian answer | 91.7 | 90.9 | 67.5 | 66.2 |
| new code behind 50K tokens of code | 83.2 | 84.3 | | |

One card at 475K: the same two edits 63.0 -> 69.8 and 70.9 -> 78.7, four tasks of new text 64.6 -> 63.2 t/s.

- **A limit had to be found.** Drafts of 31 tokens on two cards and of 15 on one were slower than none: 54 and 38 t/s, 32-48 ms per pass instead of 13-15. The cache of a layer has to hold the experts of every row, ten each (`n_in >= in_use()`), or the pass takes the path for prompts. 107 experts fit on one card at 128K, 82-87 at 475K, 190 or more on two. `serve.ps1` computes the longest draft from the arena: 15 on two cards, 9 on one, 7 on one at 475K.
- **Same answers?** Greedy, five tasks: the texts part at near ties only (25.9 / 25.5%, 24.8 / 21.6%, 27.7 / 25.0%, 22.0 / 20.5%), the log-probabilities before differ by 0.002-0.009. The Russian answer, where nothing was drafted, is equal bit for bit. `lab ext repeat readme-nemochonk`: 0 of 73 differ.
- 60-70 MiB per card, taken from the arena.

**Qwen4 Q6 on two cards** gets the short drafts of Muse (R236), but one token instead of three: a second token costs 1.8-2.7 ms next to 8.4 for the first, with Muse 1 next to 22. Eight tasks of 760 tokens, two sets of seeds:

| Short drafts | first seeds | other seeds |
| --- | ---: | ---: |
| none | 111.6 | 112.3 |
| one token from a chance of 5% on | 118.7 | 114.8 |
| one token, 15% | 112.7 | 116.3 |
| **one token, 25%** | **115.8** | **117.6** |
| two tokens, 5% | 112.9 | |
| two tokens, 25% | 113.6 | |
| three tokens, 5% | 109.2 | |

25% it is: with 5% the Russian tasks and the story lose 1-4%, with 25% none does, arithmetic gains 10-17% and code 4-6%. The sums are safer than single rows, every run writes its own text.

**Same answers?** The greedy texts of Q6 with and without drafts part at places that are not near ties (45 / 22% became 27 / 24%), unlike those of NemoChonk. So both were held against a clean state: every 4th place of four answers was read again as a fresh prompt (`truth.py`).

| KL against a fresh prompt, Q6 | mean | largest |
| --- | ---: | ---: |
| writing without drafts, 396 places | 0.0196 | 1.19 |
| writing with short drafts, 265 places | 0.0214 | 0.89 |

Qwen4 is that far from its own prompt path without any draft, and the places within 8 tokens behind a draft are no worse than the rest. The rollback leaves nothing behind. A comparison of two greedy texts cannot tell this for Qwen4, the comparison with a fresh prompt can.

The first try with a limit above 15% drafted nothing at all: every class starts with a chance of 15% and learned only from guesses that were drafted. Now a guess that was too weak is compared with the next token as well. Muse, which uses the same code: 49.5 and 50.7 t/s over four tasks.

## 7. Muse and the attention kernel for prompts

Measured with one switch, `-ctk f8_e4m3`, 128K of context, 110,443 tokens, one run each:

| Up to token | f16 keys (the plan) | f8 keys | |
| ---: | ---: | ---: | ---: |
| 24,576 | 2327 t/s | 2449 | +5% |
| 49,152 | 1938 | 2250 | +16% |
| 73,728 | 1708 | 2162 | +27% |
| 98,304 | 1521 | 2094 | +38% |
| whole | 1747 | **2181** | **+25%** |

The cards hold 260 to 370 MiB less. Writing 53 and 54 t/s, 5 of 8 records in both answers.

**Not switched on:** f8 keys cost quality. R190 measured a KLD against upstream of 0.0010 with f16 keys and 0.0020 with f8, the same best token in 99.01 and 98.56%. The plan for 475K has f8 keys anyway and this kernel with them. The way without a loss is a body of the kernel of R222 that takes f16 keys. How much of the gain is left then is not known: the matrix units do f16 products at a lower rate than f8.

## 8. Looked at, and right as it is

- **Experts before attention** (R240, R244): only NemoChonk. The experts of Qwen4 read what attention has just written (`qwen4exp.cpp`, `build_hc_combine`, then `build_hc_mix`).
- **Half of every layer on each card** (R191, R192): Muse and Qwen3.8. Closed for Qwen4 by the user in R205: writing +20%, long prompts 20% slower, no room at 475K.
- **Packed KV, drafts on groups of cells, the check beside the next draft** (R216-R228): answers to a dense KV in RAM, which only Qwen3.8 on one card has.
- **The draft length rule and the KV step of 1024** (R184, R187): tried on Qwen in R188, slower.
- **Shorter drafts after a missed one** (R204): rejected for Qwen4 and Qwen3.8.
- **Missing experts of Qwen4 on the CPU** is known, item 2 of [DEFERRED.md](../../../DEFERRED.md), and so is **one cache for all layers of NemoChonk**, 2-3% ([R237](R237_nemochonk_far_into_the_context.md) section 4).
- **Slices of attention in place** (R243): Qwen4 still joins them, but it has 8 per batch.
- **Shared by all models they fit:** the f16 kernels for prompts, the delta net kernel, output halves, async checkpoints, kept tokens of the last answer, shared draws, the small draft context, parked graphs, parallel loading, the early transfer of experts.

## Next

1. Done: the template of NemoChonk (section 3).
2. Done: the search kernel for Qwen4 (section 4).
3. Done: two cards at the same time (section 5).
4. Done: drafts from the text without MTP (section 6).
5. The attention kernel for prompts with f16 keys, for Muse up to 256K (section 7).
6. Items 7 (Qwen4 Q6 on one card), 8 (NemoChonk, 2-4% in writing), 10 and 11 of section 2.
