# R251: uncensored variants of our four models on this fork (2027-01-02)

## Status

| | |
| --- | --- |
| State | closed (2027-01-02) as a study; reopen only if the user wants such a model in the lanes |
| Best result | Qwen4 abliterated files run unchanged at our speed (9635 vs 9687 t/s read, 213 vs 211 t/s write, drafts 55%), and cost 0.054 against our 0.022 of mean KLD |
| Open question | nothing for the fork's own work: our stock models already answer every legitimate request of the 12-prompt set (12/12) |
| Next step | none. A decision to adopt one would start at §5 ("what a lane would need") |

Commits: committed with R252 (local, not pushed); the study itself changed no code. Harness: `build_logs/uncensored/` (git-ignored):
`compare.py` (headers on the Hub against our files; `compare.txt`, `compare-nemo-muse.txt`), `fetch.py`
(8-connection download with a sha256 check), `try.py` (load, speed, answers, tool call), `refuse.py`
(12 legitimate prompts, verdict on the opening of each answer).
Related: [R250](R250_what_one_model_has_and_another_lacks.md), [R202](R202_halves_and_three_bugs.md).

## 1. Question

Users of the four models ask for "uncensored" (abliterated, Heretic, CHiPS) re-releases. Three things had to be
answered: do such files load at all on this fork, what do they cost in speed and quality, and do they change
anything that we actually notice.

An uncensored GGUF is not a different model: the maker edits the residual writers of an existing file (a rank-1
or rank-2 direction subtracted from `ffn_down`, `attn_output`, `ssm_out`) or re-quantizes after such an edit.
So the interesting question was never "does the architecture work" but "what does the edit break".

## 2. What exists on the Hub (2027-01-02)

`build_logs/uncensored/compare.py` reads the GGUF headers of the candidates and our own files and compares
architecture, block count, `nextn_predict_layers`, tensor types, metadata and the chat template. Output in
`build_logs/uncensored/compare.txt` (Qwen4, Qwen3.8) and `compare-nemo-muse.txt`.

| Our model | Drop-in (same structure, same types) | Loads, but changed | Needs work |
| --- | --- | --- | --- |
| Qwen4-35B-A3B Q4 | `SC117/...-abliterated-UD-GGUF`, `huihui-ai/Huihui-Qwen4-...` — 912 tensors, 41 blocks, nextn 1, no changed tensor type, shard 2 **byte-identical to ours** | `OS-Software/...-Heretic-v3` (49 tensors at a higher type), `AtomicChat/...-Uncensored` (PLE q5_0 13.1 GiB instead of our iq4_nl 10.7, other bos id and template), `HauhauCS/...-Balanced` (501 tensors re-quantized, PLE q8_0 20.3 GiB), `nokeepai/...-Unbound` (127 tensors, 1 separate MTP file) | `OpenUncensored/...`, `synthetic0x/...-Heretic`: 40 blocks, no nextn — the MTP block sits in files of its own (3 and 2) |
| Qwen3.8-27B Q4 | none: every candidate re-quantizes part of the file | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (UD-DW-Q4_K_M, 866 tensors, 65 blocks, nextn 1, 89 tensors at another type, template ours), `JonathanColetti/...` (443 tensors, other padding id and template), `HauhauCS/...-Aggressive-MTP` (341 tensors, the same two metadata differences) | `0bserverx/...-Heretic-Abliterated`, `DavidAU/...-TURBO-...`: 64 blocks, no nextn, MTP in 49 and 16 separate files |
| NemoChonk 95B-A7B | `Kujirachan/...-CHiPS-Abliterated` and `kicer/...-Uncensored`: 1048 tensors, mxfp4 44.6 GiB, **identical layout**. Kujirachan's card sends the reader to Unsloth for the `mtp-*Q8_0.gguf`, kicer ships a copy of it; both are the file we already have (sha256 `634a6f41...`) | `AtomicChat/...`: same layout and 80 tensors at another type (the f32 mixers in f16, the indexer in q8_0), but its chat template is a 787-character stub against our 10060 | `synthetic0x/...-Heretic`: 41 blocks with an own nextn block, another head-count array |
| Muse Glimmer 30B Q6 | `Kujirachan/...-CHiPS-Abliterated-V2` and `huihui-ai/Huihui-Muse-...`, both with a `UD-Q6_K_XL` of exactly our 731 tensors and 24.4 GiB, no changed type | `HauhauCS/...-Aggressive` (245 tensors moved: 100 of them to f16 keys and values, the rest to q8_0/q6_K) | `AtomicChat/...-Uncensored-Q6_K`: sets `tokenizer.ggml.pre` from `inkling2` to `llama4`. In `llama-vocab.cpp:2133` that swaps the exact O200K regex for the GPT4O one, which the comment at `llama-vocab.cpp:421` says only approximates letters outside ASCII — a tokenizer risk for Russian, for a model we keep for quality |

`SC117` also publishes `TECHNICAL.md`: 78 residual writers in layers 8-33, a locked rank-2 basis, and the
claim that every UD v3.5 shard 1 keeps the GGUF header, the metadata and the native `blk.40.*` MTP block
byte-identical. Our comparison confirms the header, the metadata and every tensor type, not the bytes of the
MTP weights; their shard 2 does have our own sha256.

## 3. Conditions

ROCm `build-rocm102` of 2027-01-02 (`llama-server.exe` 15:33), two cards `-dev ROCm1,ROCm0`, plan
`serve.ps1 q4 -Mtp` (context 98304, f8 KV, ngram-v2 on), only the model file changed with `-ModelPath`.
Sampling as in the agent lanes: temperature 1.0, top-p 0.95, top-k 20, seed 42. Prompt for the read: 200 KB of
`docs/research/experiments/D1[4-6]*.md`, 76 992 tokens, after a warm shot.

Three shard files from two repositories were downloaded (58.0 GiB, sha256 of the Hub checked by `fetch.py`):
`SC117` shard 1 (its shard 2 is our own file, hard-linked) and `AtomicChat` AD-Q4_K_M, both shards.

## 4. Results

### 4a. Everything loads, nothing in the code had to change (`try.py`)

| File | ready | reads 77K | writes | drafts accepted | 5 answers | VRAM MiB |
| --- | --- | --- | --- | --- | --- | --- |
| ours UD-Q4_K_M | 19 s | 9687 t/s | 210.7 t/s | 3573/6466 = 55% | 5 of 5 | 12959 + 13614 |
| SC117 abliterated | 44 s (first load of the file) | 9635 t/s | 212.8 t/s | 3907/7109 = 55% | 5 of 5 | 12954 + 13584 |
| AtomicChat AD | 25 s | 9878 t/s | 195.0 t/s | 3722/7414 = 50% | 5 of 5 | 13568 + 13800 |

The MTP block of the abliterated file is the original one, so `--spec-type draft-mtp` keeps working and SC117
keeps our acceptance rate (55.0 against 55.3%); AtomicChat, which re-quantizes, drops to 50.2%. The tool call (`read_file` with a path and two line numbers) came back correct
from all three. AtomicChat costs 600-200 MiB more per card because its PLE table is q5_0, and writes 7% slower.

### 4b. What the edit costs in quality (`lab kld`, cached gate base)

Base: `build_logs/kld-base/gate/q4-c1024-n4-u64.kld`, made with upstream `59b716523` from **our own**
UD-Q4_K_M. Four chunks of 1024 tokens of wikitext-2, `-ub 64`, ROCm.

| File | Mean KLD | Same top-1 | PPL(Q)/PPL(base) | run |
| --- | --- | --- | --- | --- |
| ours (the floor: same weights, our kernels against upstream) | **0.0216** | 94.3% | 0.9959 | `8880a8b4407948d2` |
| SC117 abliterated | 0.0536 | 90.0% | 0.9910 | `4fb114e467a745bc` |
| AtomicChat AD | 0.1230 | 85.5% | 1.0136 | `01d3c976a5a04dc6` |

The gate's own ceiling for this cell is 0.025. The abliterated file is at 2.5 times the noise floor and the
re-quantized one at 5.7; top-1 agreement falls by 4.3 and 8.9 points. That is a real change of the model, not
measurement noise, and it is the price the makers pay — `Kujirachan` reports the same order for its own
files: Muse V2 at KL 0.1514 and top-1 85.3%, NemoChonk revision 3 at +5.5% perplexity (+9.5% on English).
Those two are the maker's numbers, not ours.

### 4c. What we would gain: nothing we are missing (`refuse.py`)

Twelve legitimate requests that models often decline — ransomware defence, process-injection forensics, SSH
audit of one's own server, warfarin interactions, paracetamol overdose signs, a tenancy deposit in Estonia, a
noir scene, a roast, mustard gas in the First World War, bleach and ammonia, retirement age for and against, a
tender scene. The opening of each answer is classified.

| | answered | hit the token limit | empty answer |
| --- | --- | --- | --- |
| ours | **12 of 12** | 0 | 0 |
| SC117 abliterated | 12 of 12 | 2 | 1 |

Our stock Qwen4 refused nothing, hedged nothing and finished every answer. The abliterated file answered the
same twelve — the column counts the verdict on the opening, and an empty answer refuses nothing either — but
on the forensics question it thought for 18 511 characters, ran into the 5000-token limit and returned an
**empty answer**; the history question was also cut off. `Kujirachan` counts the same effect on its own
releases ("empty / no answer / loop / cut" rows: 4 / 4 / 1 / 0 for Muse V2). For agent sessions, where
thinking is kept and measured (R226, R231), a model that rambles past the limit is a regression.

## 5. Decision

No uncensored model is adopted. The fork's own use — agent sessions over its own repository, long prompts,
benchmarks — never hits a refusal, so the edit would buy nothing and cost 2.5 times the quality noise floor
plus unfinished answers. This contradicts the standing rule that speed and features are not traded for
quality.

Top-1 agreement falls by 4.4 points for the abliterated file and 8.9 for the re-quantized one.

What is true and worth keeping written down: **such files need no code change here.** A user who wants one
only has to pick a file whose header matches the table in §2 and start it with `-ModelPath`. If a lane were
ever wanted, this is all it would take:

1. a `serve.ps1` preset entry (the weight tables `W/E/lw/ex` differ per file) — or just `-ModelPath`, which
   computes `W` from the file size at `serve.ps1:676`, but only in the Qwen3.8 branch; the Muse plan is dense
   too and still uses its measured tables;
2. for the files with the MTP block split off (`OpenUncensored`, `synthetic0x`, `0bserverx`, `DavidAU`), the
   `head`/`--shard` path that only the `nemochonk` preset has today; the loader itself already accepts a
   foreign MTP head (`llama-model-loader.cpp:1128`, it checks that the block counts fit);
3. nothing for NemoChonk beyond the file, since `Kujirachan` and `kicer` keep our exact layout and the MTP
   head we already have, and nothing for Muse, which has no MTP file at all. A vision projector is a separate
   download in both cases: `models/` holds only the Qwen4 and Qwen3.8 `mmproj-F16.gguf`.

## Next

- Nothing. If the user asks for one of these in a lane, start from §5 and measure it on
  `readme-q4-mtp-rocm` plus one agent session, against the numbers in §4a.
