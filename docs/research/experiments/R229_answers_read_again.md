# R229: the next request does not read the last answer again (2026-12-30)

## Status

| | |
| --- | --- |
| State | adopted, on by default |
| Best result | Qwen3.8 on one card: a follow-up in a chat reads its 19-24 new tokens only. Before, most of them read the last answer again, up to 3,000 tokens |
| Open question | an answer in which the model itself writes a control token is still read again: 9,266 tokens once ([R231](R231_as_a_user.md) §4). Rarer since files keep such strings as text ([R232](R232_text_stays_text.md)). The agent session of §4 ran before the last fix and was not run again |
| Next step | none |

Harness: `build_logs/r229-keep-tokens/` (git-ignored; `run.ps1` starts and stops the server, `keep.py` asks). Related: [R226](R226_thinking_with_tools.md) §5, where it was seen, [R178](R178_agent_sessions.md).

## 1. What was wrong

A client sends the whole chat with every request, and the server goes on where its cache and the new prompt part. A model with a recurrent state (Qwen3.8, Qwen4, NemoChonk) cannot go back by a few tokens. It goes back to a checkpoint in front of the
last answer, or to nothing in a short chat, and reads the rest again. So one token that differs costs a whole answer. Three things made tokens differ.

**Drafts went on behind the end of an answer.** An MTP draft held `<|im_end|>`, a new line, `<|endoftext|>`, `<|im_start|>`. The full model agreed with them, so they stayed in the cache. The next prompt has the message of the user there. With Qwen3.8 this hit
nearly every follow-up of a chat under 24K tokens. Drafts on groups of KV cells, which take over behind that on one card, always ended at the end of an answer, so the agent session of R226 did not show it. Neither did the sessions of Qwen4.
The end itself does harm as well when it is not the one of the template: `<|endoftext|>` also ends an answer, and the client sends the answer back with `<|im_end|>` (§4).

**The model writes a word in other tokens than the tokenizer cuts it into.** Above temperature 0 that happens now and then: one token for `" жидкость"` where the tokenizer makes three. The client sends text, the tokenizer cuts it its own way.
In three of six long answers (seeds 1 and 2) there were 2-7 such places, at temperature 0 none in three.

**An answer with drafts ended too early at its token limit.** The server counted all accepted tokens of a draft before it sent the first one. A draft that reached the limit so ended the answer at its first token: the client got a few
tokens less than it asked for, and the cache kept the others. The server counts like this since it has drafts (`52f9ee791`, upstream, November 2024).

## 2. What changed

- **Accepted tokens are counted one by one**, so an answer has exactly the tokens the client asked for, and the cache holds no others.
- **A draft stops in front of the end of an answer**, whichever drafter wrote it (`draft_cut_end` in `server-context.cpp`). What stands behind is never of use: the answer is over, or the end was refused and the rest with it. The end itself is drawn by the
  check, which costs no pass more, and stays out of the cache, as without drafts.
- **Prompts are compared by text where their tokens differ** (`server_tokens::get_prefix`). Where both sides spell the same bytes, the cached tokens take the place of the new ones (`take_prefix`), and the comparison goes on behind them. The model then
  sees what it wrote itself, and the text is exactly what the client sent.
- Control tokens and user defined tokens (`<|im_end|>`, `<think>`) are the same only by their id. Text that spells one of them stays text.
- The choice of the slot, parking, the cache in RAM and on disk and the start of a request all use the same comparison. They have to: a parked chat leaves only the common rows in the slot. The kept tokens also move the first difference by ids to the
  front of a long chat, and the cache drops candidates that share less than a quarter.
- Not for prompts sent as token ids, `cache_prompt: false`, `n > 1`, infill, embeddings and aLoRA. `LLAMA_SERVER_KEEP_TOKENS=0` compares by ids only, as before.

The number of prompt tokens in the reply can differ by a few from what `/tokenize` says.

## 3. Results

Qwen3.8 IQ4_XS, one card, `serve.ps1 qwen38 -Cards 1 -Ctx 131072`, thinking, temperature 1.0, top-p 0.95, top-k 20, min-p 0. Three questions, two follow-ups each, seed 1. Tokens read by the follow-ups:

| | Comparison by text only | and drafts end with the answer | and the limit counts right | and the end stays out of drafts |
| --- | ---: | ---: | ---: | ---: |
| Long answers (about 3,000 tokens), first follow-up | 3023, 21, 3090 | 19, 20, 3089 | not run again | not run again |
| the same, second follow-up | 706, 399, 537 | **19, 18, 18** | not run again | not run again |
| Short answers, both follow-ups of two questions | 133, 335, 108, 234 (the whole chat) | **19, 18, 19, 18** | **19, 18, 19, 18** | **20, 19, 20, 19** |
| Answers cut at 45 tokens, 12 follow-ups | - | 9 of 12 read 19-23, the others 85, 119, 83 | **19-24 in all 12** | **20-24 in all 12** |

The last column reads one token more: the end of the answer, which was in the cache before.

The 3,089 tokens follow an answer that the limit of 3,000 tokens had cut off, the case of the last row.

A prompt of 30,000 tokens whose cached copy has other tokens at three places (10, 50 and 90% of its length), the next request sent as text:

| | From the cache | Read | Time with 48 tokens of answer |
| --- | ---: | ---: | ---: |
| `LLAMA_SERVER_KEEP_TOKENS=0` | 0 | 30,028 | 20.6 s |
| default | 29,748 | 284 | 1.75 s |

After a side request in between, the parked chat is found as well (15 tokens read).

## 4. The agent session again

`lab agent agent-qwen38-mtp-1card-think-rocm --devices ROCm1 --size medium` on commit `2c95c4540`, that is without the last fix, against the session of R226 §5. The bench now lets an answer think for up to 8,192 tokens instead of 2,048.

| | R226 (`20261230T113130Z`) | R229 (`20261230T125641Z`) |
| --- | ---: | ---: |
| First prompt, 46,637 tokens | 1515 t/s | 1564 t/s |
| Records found, recalls, tool calls as asked | 8 of 8, 3 of 3, 13 of 13 | 8 of 8, 3 of 3, 13 of 13 |
| Next answer starts, median / worst | 0.85 / 19.74 s | **0.56** / 19.82 s |
| Writing, short / long answers | 44 / 33 t/s | 43 / 37 t/s |
| Tokens written, work after the first prompt | 19,711 in 493 s | 20,834 in 524 s |
| Recall behind an answer of 2,304 / 2,773 tokens: read again, first word | 2,560, 2.29 s | **0, 0.26 s** |
| Requests that read an answer again | 3 | 1 |
| Tokens read again | 8,182 | 5,386 |

**One answer was still read again, the longest one**, and the session failed its limit once more. The model had stopped in the middle of a sentence about chat templates (`` user message, ` ``). One word of the answer in other tokens was kept as it should be, and
only the last of its 5,197 tokens was another one in the next prompt. Its id was not logged. An end token other than `<|im_end|>` fits, most likely `<|endoftext|>`, which a model writes when it wants to quote it. Made on purpose in half a minute
(`keep.py 30000 end`, `<|im_end|>` forbidden for one answer): the cache holds `<|endoftext|>`, the next prompt `<|im_end|>`, everything before is equal, and the answer is read again. With the end out of the drafts that request takes 35,846 tokens from the
cache and reads 34 (before: 35,805 and 75).

**The wait of 20 s that is left** comes when the client replaces old tool results by a placeholder. It is not a fault of the cache. The common part ended at token 47,562, the server went on from its checkpoint at 47,416, so 146 of the 25,455 tokens were read
without need (0.1 s). The others stand behind the change, and the recurrent state and the attention of all of them depend on it. They were read at 1,286 t/s; the speeds of R223 give about 1,320 at that depth, so half a second at most is lost elsewhere.
Only a server that keeps the old results in the prompt while the context has room would avoid the wait, and then the model sees what the client took out. The user decided against that, 2026-12-30 (`DEFERRED.md`).

## 5. Checks

- **The same tokens as if the client had sent them itself.** The chat of 30K tokens with three turns and side requests between them, once as text and once as token ids with the very tokens the model wrote, each on a fresh server at temperature 0: all three
  answers equal, token by token.
- `tests/test-server-tokens.cpp`: 18 cases on a small vocabulary that the test writes itself (overlapping tokens, halves of a UTF-8 character, a cached prompt that ends inside a token, text that spells a control token).
- With all changes: `lab gate rocm` 12 of 12 (`20261230T131641Z`), golden texts unchanged. `lab ext repeat`: 0 of 71 answers differ for Qwen4 Q4 with MTP (`20261230T131244Z`), 0 of 71 for NemoChonk with MTP (`20261230T131402Z`).
- `test-chat`, `build-cpu`, `build-vulkan`. The change is in the server, so it holds for every backend; it was run on ROCm only.
- Not run: prompts with images (the comparison handles them, no test has one), the disk cache, an agent session with the last fix.
