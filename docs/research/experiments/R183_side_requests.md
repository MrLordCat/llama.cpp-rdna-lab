# R183: side requests without waiting (2026-12-23)

## Status

| | |
| --- | --- |
| State | done, 2026-12-23; on by default |
| Best result | Qwen4 Q4 at 475K, chat of 431K tokens: a title request starts after 0.14 s instead of 1.59, the next turn of the chat after 0.27 s instead of 1.24 |
| Also | three old faults of restored chats fixed: Qwen4 answers after a side request are now those of a chat without one |
| Limit | one slot (`-np 1`); with more slots, SWA or without flash attention the whole state is copied as before |
| Next step | "Next", item 1 |

Related: [R178](R178_agent_sessions.md) ("Next", item 2), [R176](R176_rocm_475k_context.md).
Harness (git-ignored, `build_logs/nemochonk/`): `switch.py` (times), `parktest.py` (exact logprobs), `tailtest.py` (samplers),
`parkstress.py` (many switches with byte checks).

An agent sends small requests between the turns of its chat: a title, a subagent, a summary. Each one cost twice.

## 1. The schedulers were reserved again

The graphs carry a small tail that finds the best logits on the card, so that the host reads 64 values instead of the
vocabulary (D165). A request with tools, a grammar or a reasoning budget needed all logits, so its graphs had no tail, and
every change between the two kinds reserved the schedulers again, twice per side request.

The tail now stays in the graphs from the load on. Requests with tools, a grammar or a budget read the best logits too.
The full row stays on the card and is fetched only when the grammar rejects the token or the budget forces its end.

- No reserve during requests any more. The main chat, which has tools, writes 2.5-4% faster (Qwen4 Q4, 128K).
- `tailtest.py`: 13 of 13 cases with the same text as before (tools, JSON schema, grammar, budget), with and without MTP.
- `LLAMA_LOGITS_TOPK=2` is the old rule.

## 2. The whole chat was copied

A side request takes the slot, so the server saved the chat to RAM and loaded it back for the next turn: 5.9 GiB at 475K,
1.8 s and 1.4 s.

Now the chat is parked. Its rows stay in the KV cache in VRAM, and only its cell table moves out. When another request is about to
write into a block of 1024 rows, that block is copied to RAM first. The return copies back only those blocks. A title so
moves one block, 13 MiB, and the recurrent state of 72 MiB. Copies in RAM stay valid until their rows change, so two
large chats that take turns need few copies.

The prompt cache counts a parked chat by the RAM it needs: the blocks already copied and those that the next prompt will
overwrite. So more chats fit into `--cache-ram`: at 475K a second chat of 55K tokens used to be dropped at the 8 GiB
limit and was read again at each visit (12 s).

Copies that remain go through 4 MiB pinned pieces, 4 threads per card, in a stream of their own. In the stream of the graphs they
waited for the graphs in flight and broke the overlap of the two cards: a 43K prompt took 13.6 s instead of 8.8.

## Results

`switch.py`, ROCm, f8 KV, two cards, one run per arm. "Before" is the full copy, with the faster copy code. First word at the client:

| Request | 128K, chat of 100K: before | after | 475K, chat of 431K: before | after |
| --- | ---: | ---: | ---: | ---: |
| Title (45 tokens) | 0.41 s | **0.12 s** | 1.59 s | **0.14 s** |
| Next turn of the chat | 0.36 s | **0.18 s** | 1.24 s | **0.27 s** |
| Back from a second large chat | 0.48 s | **0.25 s** | 1.43 s | **0.40 s** |

The switch itself: 278 -> 26 ms (title) and 236 -> 40 ms (return) at 128K, 1281 -> 49 and 1021 -> 46 ms at 475K. The code
before R183 took 454 and 397 ms at 128K, 1842 and 1418 ms at 475K. A second large chat reads its first prompt nearly as fast
as before: 43K tokens in 9.0 against 8.8 s at 128K, 55K in 12.0 against 11.8 s at 475K.

In the agent session (`lab agent agent-q4-rocm --size medium,max`, one run each):

| | 128K before | 128K after | 475K before | 475K after |
| --- | ---: | ---: | ---: | ---: |
| Title, first word | 0.79 s | **0.18 s** | 2.29 s | **0.18 s** |
| Turn after the side requests, first word | 0.76 s | **0.23 s** | 1.88 s | **0.45 s** |
| First word of a turn, median | 0.33 s | 0.26 s | 0.46 s | 0.43 s |
| Writing a file back | 363 t/s | 416 t/s | 314 t/s | 357 t/s |
| Work after the first read | 58 s | **55 s** | 81 s | **75 s** |

## 3. A restored chat did not answer like one that never left

The texts after a side request differed from those of the same chat without one, with the old code too. The state left
three things out:

1. **The n-gram history of the PLE table** (Qwen4) lived in the model and was cut to the last 256-512 tokens. After a return
   from the cache, the first tokens of a turn were hashed as if they stood at the start of a text. The history is now kept
   whole and saved with the state.
2. **The pooled indexer keys** were computed again from the raw keys after a restore, with slightly other values. The rows
   carry them, so they are used as they are.
3. **The 2D part of the M-RoPE positions** is missing in the indexer cache's state, so the pool across the end of
   a restored chat got the wrong rotation. It is now read from the attention cache.

`parktest.py` compares the logprobs of a chat with side requests against the same chat without: identical on Qwen4 Q4,
Q4 with MTP, Q4 with the KV in RAM, Qwen3.8 and NemoChonk, for the parked state and the full copy (NemoChonk's full copy differed
slightly in one run and not in the next). Also identical after a restart of the server with `--cache-disk` and after a slot file.

The state files changed, so their version went up: files saved by older builds are refused.

## Bad RAM, not a race

`LLAMA_STATE_PARK_VERIFY=1` compares every byte of the state before parking, parked and after the return. On chats of 100K tokens it
reported differences in 3 of about 440 comparisons of 1.4 GiB. Each time it was one bit in one byte; two of them were gone in a second
read, the third stayed. A race in 4 MiB pieces would damage more than a bit. This is the known fault of this machine's RAM
([LESSONS](../../LESSONS.md), "Machine and memory limits"), here about one bit per 200 GB of state read. Parking moves far fewer
bytes through RAM than the full copy, so it is also hit less often.

## Checks

- Gate rocm 12/12 (`20261223T214619Z`).
- Vulkan: `parktest.py` with byte checks on two cards, identical logprobs. The CPU build compiles.

## Next

1. More than one slot: parking needs one sequence that owns all cells.
2. `seq_cp` does not copy the PLE history (parallel answers to one request).
3. Decoding under a JSON schema is slow (about 58 t/s on Qwen4), because the grammar rejects many first choices.
