# R193: benchmarks from other projects, run on our backend (2026-12-25)

## Status

| | |
| --- | --- |
| State | measured with five tools; only the full BetterBench is left. **Measured again on 2026-12-28: [R206](R206_tests_again.md)** |
| Best result | Qwen4 Q4 on two cards: 5,640 t/s reading 16K, 133-139 writing with MTP. The tests found one crash of ours, fixed in `2e21a9d88` |
| Open question | why NemoChonk and Qwen4 on one card are slow at short prompts |
| Next step | full BetterBench, 20 passes, after the user agrees |

Harness: `build_logs/r193-external/` (git-ignored): `src/` (sources), `venv/` (one environment per tool), `runs/`, `*.lock.txt`. This is a testing
note: it changes no runtime code.

## 1. Question

How does our server do in the benchmarks other people use, with their prompts and their formulas? The first draft of the task also asked to run six other
engines. **Decision of the user, 2026-12-25: no other engine is built or run. Everything is measured on our backend only.** Numbers that others published
are quoted as references, with their hardware and quant next to them, and never as a speedup.

## 2. Rules

- Each source is pinned to a commit. Its code is read before the first start: what it runs, downloads and sends. Downloaded files stay in their own directory.
- The original settings are one profile, called *original*. Anything we change or add is called *extended*. The two are never in one table.
- ROCm, both cards, stock voltage, one request at a time. The shortest version first; at most two runs per configuration; a single run over 10 minutes only
  after the user agrees.
- Every row names the model file, context, KV type, batch, drafts, sampling and thinking mode. Failed runs stay in the note.
- A claim about drafts needs its acceptance next to it.

## 3. Sources

| Tool | Pinned to | Licence | What it downloads or sends | State |
| --- | --- | --- | --- | --- |
| llama-bench | our own tree | MIT | nothing | ready |
| [BetterBench](https://github.com/GGZ14/BetterBench) 26.12.2.2 | `fee1c8078f8c` | Apache-2.0 | a version check on GitHub, off with `BETTERBENCH_NO_UPDATE_CHECK=1` | installed; its self-test against a mock server passes |
| [llama-benchy](https://pypi.org/project/llama-benchy/0.4.0/) 0.4.0 | wheel sha256 `9d380f97bd5e` | MIT | a book from Project Gutenberg, a tokenizer from Hugging Face | installed, used |
| [RDNA Boosts](https://github.com/stew675/llama-cpp-rdna-boosts) (method and results) | `56fe145b17bf` | MIT | only read | read |
| [SpeedBench](https://github.com/gpdev-Pilcothink/SpeedBench) | `ac80b02cf4d3` | **no licence file** | about 1 GB of datasets and 12 questions from Hugging Face and GitHub | installed locally by decision of the user, nothing copied |
| [Strata](https://github.com/Niko1221/Strata) `bench run` | `464a7bde8c67` | MIT | nothing; its requests and scoring are used, its runner only accepts Strata (7b) | used through our script |
| [rx9070-local-llm-benchmarks](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks) | `b39d9057930f` | MIT | the agent uses Gradle, Docker and a web documentation tool | blocked |
| [mofumofu](https://github.com/qweqweewqe7-create/mofumofu) (results) | `4d2d6f1e2549` | MIT | only read | read |

## 4. Review of the draft task

The links, the tools and the quoted numbers are real. The table of NemoChonk on Radiance and the Strata numbers match their sources. What has to change:

| # | In the draft | Found | Change |
| ---: | --- | --- | --- |
| 1 | compare seven engines | we run only our own | published numbers become references |
| 2 | Qwen4 UD-Q4_K_XL | our file is **UD-Q4_K_M** (32.8 GiB) | name the real file; Strata's and mofumofu's rows use another quant |
| 3 | reference: NemoChonk on Radiance | measured with `--quick`, 5 passes; BetterBench says that is too thin to publish. 2 x 32 GB cards, and the files were rebuilt since | quote with these limits |
| 4 | llama-bench: a table of prompt + generation pairs | `-p 512,2048,8192 -n 128,256` runs five separate tests, not pairs | name them pp and tg |
| 5 | llama-bench `-ngl 99 -fa on` | that is not our plan: f16 KV, batch 512, cards in turn | two profiles: *original*, and the values of the `serve` plan |
| 6 | depth 262144 for all | Qwen3.8 ends at 262,144 tokens, prompt included | last depth is the context minus prompt and answer |
| 7 | llama-benchy as RDNA Boosts ran it | they used Qwen3.8 in Q8_0, Q6_K and Q4_K_XL on 32 GB cards, KV f16 / bf16; we have none of these files | same method, no direct comparison |
| 8 | BetterBench `run` | the context is read from `max_model_len`, a vLLM field; the combined score leaves out chat and math | pass `--max-model-len`; show all eight categories |
| 9 | SpeedBench "thinking disabled" | the tool has no switch for it; the server decides | set it in the server's arguments and write it down |
| 10 | SpeedBench `--png`, scripts copied into `scripts/lab` | without a licence nothing may be copied | run it locally only if the user agrees |
| 11 | Strata's own benchmark | first read as "works against any server"; in fact it stops unless `/health` says `strata`. Its protocol is a draft for Qwen3.8-Flash-Next with thinking at `xhigh` | its requests and scoring with our own sender, labelled as not a Strata result |
| 12 | Java agent task, 3 runs per configuration | needs Docker, Java 21 and Gradle, none is installed; 20-50 minutes per run for its author, and a reviewer model for the score | left out; `lab agent` covers agent work |
| 13 | profiles A, B, C, D for all models and tools | far more runs than they answer questions | two profiles: without drafts, and the plan as users run it |
| 14 | one-card and two-card profiles | our rule is both cards; mofumofu's rows are from one RX 9070 XT, the only published numbers from our card | one-card rows where others published them (decision of the user) |
| 15 | eight wrappers and eight documents | one runner is enough: start our server, call the tool, keep its report, write our record | `lab ext <tool> <lane>`, this note, one table in `RESULTS.md` |

## 5. Published numbers, for orientation

Not measured by us, other quants or other hardware.

| Source | Hardware | Model | Test | Reading, t/s | Writing, t/s |
| --- | --- | --- | --- | ---: | ---: |
| mofumofu | 1 x RX 9070 XT | Qwen4-35B-A3B Q4_K_XL, MTP | SpeedBench, 2,048 tokens | 4,369 | 154.6 |
| the same table, llama.cpp b13578 | 1 x RX 9070 XT | the same | the same | 1,437 | 69.6 |
| mofumofu | 1 x RX 9070 XT | NemoChonk MXFP4, MTP | the same | 951 | 80.1 |
| mofumofu | 1 x RX 9070 XT | Muse Glimmer 1.5 Q4_K_XL | the same | 1,609 | 35.8 |
| rx9070-local-llm-benchmarks, Strata | 1 x RX 9070 | Qwen4-35B-A3B UD-Q4_K_XL, MTP | `strata bench run`, 4K / 16K | 4,218-4,228 / 4,549-4,568 | 91-96 / 88-90 |
| 1337Hero, Radiance IQ8R | 2 x R9700 32 GB | NemoChonk, MTP | BetterBench `--quick`, prompts 1.5K / 47.7K | 5,273 / 3,365 | median 123.6 |
| the same card, llama.cpp Vulkan | 2 x R9700 32 GB | NemoChonk Q8_0 + MXFP4, MTP | the same | 557 / 536 | median 76.7 |
| RDNA Boosts, bf16 KV | 2 x R9700 32 GB | Qwen3.8-27B Q8_0 | llama-benchy, depth 0 / 64K / 128K | 1,370 / 1,313 / 1,010 | 32.5 / 29.2 / 26.5 |

Rows with DFlash2 are left out, as the task asks.

## 6. Plan

1. **Runner** `lab ext`: resolves a lane, starts our server as `lab lane` does, checks that nothing else uses the cards, calls the tool, stops the server, keeps the
   original JSON and HTML, writes a run record. Tried first against BetterBench's mock server.
2. **BetterBench** `--quick --decode` for Qwen4 Q4, Qwen3.8, NemoChonk and Muse Glimmer, on the plan as users run it. About 20K generated tokens per model.
3. **llama-bench**: pp and tg at depths 0, 32K, 64K and 128K, plan values, without drafts.
4. **llama-benchy**, original method, Qwen3.8 first: 550-830K prompt tokens per row, about 5-8 minutes at our reading speed.
5. Full BetterBench with 20 passes, only after the user agrees: about 77K generated and 1.2M prompt tokens per model, which is 15-45 minutes depending on the model.
6. SpeedBench and Strata's benchmark after the open questions.

## 7. Results

All rows: ROCm, stock voltage, the `serve` plan of the model unless it says otherwise, one request at a time, 8-bit KV (Muse Glimmer: keys f16).
"x8" is one card, in the PCIe 4.0 x8 slot. Files: Qwen4-35B-A3B **UD-Q4_K_M**, Qwen3.8-27B UD-Q4_K_M (one card: IQ4_XS), NemoChonk UD-Q4_K_XL, Muse
Glimmer UD-Q6_K_XL. One run per row, with the repeats of the tool inside it. NemoChonk and Muse Glimmer Q6 have no plan for one card.

### 7a. SpeedBench: 2,048 tokens in, 256 out

mofumofu's settings: 32K context, temperature 0, 3 rounds. Thinking off for Qwen, effort `low` for the others. Reading is the average of the workloads;
writing is the range over prose, code, JSON, random, literature, math and reasoning.

| Cards | Model | Drafts (accepted) | Reading, t/s | First word | Writing, t/s | Checks |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1, x8 | Qwen4 Q4 | none | 1,928 | 1.16 s | 79-98 | 6/12 |
| 2 | Qwen4 Q4 | MTP (0.67) | 3,381-3,590 | 0.62 s | 103-173 | 7/12 |
| 1, x8 | Qwen3.8 IQ4_XS | ngram | 1,270-1,305 | 1.66 s | 37 (new text) | 8/12 |
| 2 | Qwen3.8 | MTP (0.74) | 1,939-1,999 | 1.12 s | 69-119 | 8/12 |
| 2 | NemoChonk | MTP, ngram | 595-738 | 3.4-3.6 s | 76-82 | 12/12 |
| 2 | Muse Glimmer | ngram | 1,897-1,988 | 1.14 s | 44-47, two up to 72 | 12/12 |

- **Ngram drafts flatter this test.** With them "code" wrote 546 +- 222 t/s: the model repeats the prompt and the draft copies it. The Qwen rows for two cards
  therefore use MTP only; "literature" of Qwen3.8 still varies (84 +- 34).
- **The failed Qwen checks are about format**, except one wrong number. With thinking off the model explains instead of writing one letter. With thinking on it passes 12 of 12,
  with and without MTP.
- Next to mofumofu's own numbers for one RX 9070 XT (section 5): we write 80 t/s on one card without MTP, they 154.6 with it; llama.cpp b13578 in
  their table 69.6. Our one-card plan has no room for the drafter.
- The first Muse Glimmer run had thinking off and "wrote" 320-438 t/s: it copied the prompt. Discarded.

### 7b. Strata's requests: short, 4K and 16K prompts

`strata bench run` refuses a server that does not say it is Strata. We send its 22 frozen requests with our own script and use its scoring
(`lab ext strata-prompts`), so **this is not a Strata result**. Temperature 1, thinking at `xhigh` (NemoChonk and Muse Glimmer: see below), medians of 3.

| Cards | Model | Drafts (accepted) | 4K: reading / writing / first word | 16K: reading / writing / first word | Checks |
| --- | --- | --- | ---: | ---: | ---: |
| 1, x8 | Qwen4 Q4 | none | 2,585 / 80.4 / 1.61 s | 2,840 / 82.4 / 5.79 s | 10/12 |
| 2 | Qwen4 Q4 | MTP (0.67) | 4,514 / 139.4 / 0.92 s | 5,640 / 133.2 / 2.96 s | 9/12 |
| 1, x8 | Qwen3.8 IQ4_XS | none | 1,234 / 36.6 / 3.34 s | 1,168 / 35.4 / 14.07 s | 12/12 |
| 2 | Qwen3.8 | MTP (0.53) | 2,214 / 79.7 / 1.91 s | 2,232 / 73.7 / 7.41 s | 12/12 |
| 2 | NemoChonk, effort `low` | MTP, ngram (0.71) | 836 / 69.8 / 3.70 s | 1,674 / 66.6 / 7.32 s | 12/12 |
| 2 | Muse Glimmer | ngram (0.10) | 1,878 / 44.0 / 1.60 s | 1,947 / 44.5 / 5.91 s | 11/12 |
| *published: 1 x RX 9070 XT, Linux* | *Strata 0.1.75.1, Qwen4 UD-Q4_K_XL* | *MTP* | *5,248 / 94.7 / 0.79 s* | *5,838 / 88.0 / 2.83 s* | *11/12* |

- The published row is the closest reference we have: the same card and the same requests. **On one card Strata reads about twice as fast as we do**, at a
  slightly larger quant. It runs on Linux, and the PCIe link of that card is not published. The reason is not studied yet.
- The five failed Qwen4 checks have the right value inside a code fence or bold type. The published run fails I2 in the same way.
- Muse Glimmer's T3 is a correct call with `3.0` where the test wants `3`. Its tokenizer and template make the prompts 2.9K and 11.3K tokens. Strata's scoring leaves
  its speeds out, because the shared template is longer than the test allows for; the medians here are ours.
- **On one card Qwen4 reads very short prompts slowly**: 46-222 tokens at 90-175 t/s, 0.3-1.3 s to the first word, against 0.1 s on two cards.

### 7c. llama-benchy 0.4.0: 2,520 tokens on top of a depth, 240 out

The method of RDNA Boosts: no cache, 2 runs, no drafts. Reading / writing in t/s.

| Cards | Model | 0 | 4K | 8K | 16K | 32K | 64K |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, x8 | Qwen4 Q4 | 1,676 / 84.6 | 2,476 / 84.2 | 2,554 / 85.9 | 2,706 / 82.5 | 2,674 / 85.6 | - |
| 2 | Qwen4 Q4 | 3,856 / 109.0 | 4,973 / 109.3 | 5,162 / 108.1 | 5,187 / 107.8 | 5,057 / 106.3 | 5,031 / 103.6 |
| 1, x8 | Qwen3.8 IQ4_XS | 1,211 / 36.7 | 1,208 / 36.2 | 1,191 / 35.8 | 1,153 / 35.3 | 1,078 / 34.2 | - |
| 2 | Qwen3.8 Q4_K_M | 2,036 / 59.0 | 2,206 / 58.5 | 2,233 / 58.2 | 2,211 / 57.0 | 2,095 / 55.6 | 1,874 / 52.8 |

- The Qwen4 rows are counted with the tokenizer of gpt2, to which the tool falls back (found in [R206](R206_tests_again.md)): their token counts are approximate.
- The depth of 124,000 tokens was refused: the plans have 98,304 tokens of context. Both two-card runs are marked `failed` for this reason only.
- RDNA Boosts on two 32 GB cards, Qwen3.8 in **Q8_0** with 16-bit KV: 1,370 / 32.5 at 0 and 1,313 / 29.2 at 64K. One card, Q4_K_XL: 1,090 / 29.8 at 0,
  1,010 / 27.1 at 32K. Other files and other KV, so no factor is given.

### 7d. BetterBench `--quick --decode`

5 passes over 8 categories. The tool itself calls this too thin to publish; the full run has 20 passes.

| Model, 2 cards | Drafts (accepted) | Writing, weighted | Slowest / fastest category | First word, median |
| --- | --- | ---: | ---: | ---: |
| Qwen4 Q4 | MTP (0.53) | 141.4 | - | 0.12 s |
| Qwen3.8 | MTP (0.48) | 91.7 | chat 66.7 / file edits 113.2 | 0.17 s |
| NemoChonk | MTP, ngram (0.75) | 87.1 | chat 79.3 / JSON 99.4 | **0.95 s** |
| Muse Glimmer | ngram (0.19) | 47.2 | prose 44.2 / file edits 54.1 | 0.23 s |

Reading, median t/s by the length of the prompt:

| Model, 2 cards | 1.5K | 6K | 12K | 24K | 47K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q4 | 3,410 | 4,889 | 5,255 | 5,328 | 5,332 |
| Qwen3.8 | 1,700 | 2,103 | 2,219 | 2,130 | 1,976 |
| NemoChonk | 610 | 1,292 | 1,673 | 2,219 | 2,466 |
| Muse Glimmer | 1,632 | 1,857 | 1,884 | 1,853 | 1,755 |
| *published: NemoChonk, Radiance IQ8R, 2 x 32 GB* | *5,273* | *5,519* | *5,243* | *4,662* | *3,365* |

Qwen3.8 and Muse Glimmer used 3 passes here instead of 8. Radiance had 64 GB of VRAM; with our 32 GB a part of the experts is in RAM and on the NVMe drive.

### 7e. llama-bench: reading 8,192 tokens / writing 128

| Model, 2 cards | Plan, depth 0 | Plan, 32K | Plan, 64K | *Original*, depth 0 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 Q4 | 5,617 / 109.2 | 4,805 / 103.6 | 4,606 / 98.9 | 4,818 / 109.6 |
| Qwen3.8 Q4_K_M | 2,423 / **58.3** | 1,866 / 55.7 | 1,519 / 53.1 | 1,897 / 34.4 |
| Muse Glimmer Q6_K_XL | 1,999 / **43.8** | 1,660 / 42.9 | 1,428 / 42.0 | 2,082 / 23.4 |

*Original* is what other people type: `-ngl 99 -fa 1` and defaults, so the cards work in turn. Both cards on every layer (R191, R192) write 1.7x and 1.9x
as fast in a tool we did not write. Muse Glimmer reads 4% slower with the plan. Prompts of 512 and 2,048 tokens are in `runs/llama-bench/`.

## 8. What the tests found

1. **A crash in our server**, by SpeedBench on Qwen3.8 with MTP: `GGML_ASSERT` in `xchg.cu` when the last 2-8 rows of a prompt share memory. It is in the pushed R192
   (`759a735f1`) and fixed in `2e21a9d88`; the same session passes. Details in the [R192 note](R192_qwen38_both_cards.md#6-what-did-not-work).
2. **NemoChonk is slow at short prompts**: 60 t/s at 50 tokens, about 600 at 2K, 2,466 at 47K. The first word takes 0.4-1.0 s even for a short question. This is
   the largest distance to a published number here.
3. **NemoChonk uses up the reserve of memory**: 990 MiB went to shared memory in the longest BetterBench run, and our limit is 1,024.
4. **Qwen4 on one card**: short prompts take up to 1.3 s, reading is half of Strata's, and there is no room for MTP.

## 9. Not done

- Full BetterBench, 20 passes: 15-45 minutes per model, last and separate, as agreed.
- The Java agent task: needs Docker, Java 21 and Gradle.
- Depth 128K: does not fit the context of the Qwen plans.
