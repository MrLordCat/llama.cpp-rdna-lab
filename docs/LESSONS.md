# Lessons: machine, measuring, traps

Knowledge that is not obvious from the code and cost runs to find. Moved here on 2026-12-23 from the agents' private
memory. The rules everyone must follow are in [AGENTS.md](../AGENTS.md); speeds are in [RESULTS.md](RESULTS.md); variables in
[ENV_VARS.md](research/ENV_VARS.md); open work in [DEFERRED.md](../DEFERRED.md). Read the section you need, not the whole file.

Add an entry only if it is final and would be hit again. A result of one study belongs in its note.

- [Machine and memory limits](#machine-and-memory-limits)
- [Measuring](#measuring)
- [ROCm on Windows](#rocm-on-windows)
- [Experts and KV outside VRAM](#experts-and-kv-outside-vram)
- [Qwen4 graph and MTP](#qwen4-graph-and-mtp)
- [Quality checks](#quality-checks)
- [Build](#build)
- [Vulkan (paused)](#vulkan-paused)
- [Other](#other)

## Machine and memory limits

- **WDDM budget.** 15,419-15,421 MiB of 16,304 per card. Past it prompts get 2-10x slower. The card with the output layer must
  stay inside it (305 MiB over gave 1708, 3559 or 4805 t/s from run to run); the other card ran at full speed 326 MiB over,
  but not when a desktop lives on it (128 MiB over cut prompts 4x). `serve.ps1` knows this (D168). An idle program with up to 90 MiB is not a desktop (R194, ROCm).
- AMD Software starts again by itself after it is closed and may hold 78 MiB on a card. Look at `others_mib` in `lane.json` before blaming code.
- **Slow prompt at normal decode speed means spilled VRAM**, not a slow kernel. Memory counters of a fast and a slow run can
  be equal to the MiB, because they do not show which heap a buffer is in.
- **PCIe.** Since 2026-12-27 the machine has another board (ASUS GA35DX) and both cards x8 Gen4: 13.4-13.8 GB/s each way. Older notes speak of an x4 slot with 7.2 GB/s: that was the MSI X570 ACE.
  Two-card plans in VRAM read 2-5% faster for it. Card numbers can swap after a reboot.
- **Windows shows the link of a card's own bridge** (gen 5 x16), not the one to the CPU. Measure it: `build_logs/r191-tp/bw.exe`.
- **RAM speed.** At 3200 MT/s this board (1.2 V, cannot be raised) crashed with bugcheck 0x7E in a plain CPU copy test; at 3000 the same test copied 0.86 TB without an error. After a change of the
  hardware run `ramcopy.py` (below) before any benchmark.
- **Pinned memory.** Vulkan gets about half of the RAM; HIP about 24 GiB per process when it sees both cards, because each block is mapped on both. With one card visible
  (`HIP_VISIBLE_DEVICES`) 31 GiB of 64 went well, and old blocks copied at 13.7 GB/s instead of 12.1 (R210).
- **RAM flips bits.** Four mixed DIMMs at 3933 MT/s: 2 flips in 4.09 TB of plain CPU copies, 3 in 0.64 TB of KV states read
  from the cards (R183). About one start of NemoChonk in ten computes slightly other numbers until it is restarted, probably a weight damaged
  while loading (R185): repeat a mismatch in a new process before you look for a bug. Since R186 ROCm builds check the weights after
  loading; "wrong bit" in a server log names what was repaired. A damaged page of a GGUF in the
  file cache once failed the gate on both backends. Before blaming code for one different golden or logprob:
  `python -I build_logs/nemochonk/cachecheck.py <gguf>` (cached against unbuffered SHA-256),
  `uv run --no-project --with numpy python -I build_logs/nemochonk/ramcopy.py 480 8`, then repeat the gate once. With
  other RAM settings the odd prompts are gone: the code and the settings that gave 8 of 280 on the old board gave 0 of 114 at 3000 MT/s (R248).
- **An odd result belongs to the hardware of its day.** The 8 odd prompts kept a feature off for five days, and the board had been changed one day after them. Look first at what else was different then: the board, the RAM, other models in the same hour.
- **Drafts change what an answer says about its prompt.** Tokens from an accepted draft carry no probabilities, and other groups of tokens round differently. To compare how a prompt was read, ask for one token (R248).
- **Crashes** come at the start or exit of a GPU server, not under load: WHEA 18 (CPU) and `dxgmms2.sys`. Read the System log
  before blaming code, prefer one server with many requests over many restarts, and ask before repeating a test that rebooted
  the machine.
- **A hard-killed GPU server** can leave all GPU work 3.4x slower without an error until the driver is reset
  (Win+Ctrl+Shift+B) or the machine reboots.
- **Undervolt** is dropped for good: the hot spot reached 100 C and hipBLAS gave rare wrong results with it (R173 3t).
- Binaries built on the older Ryzen 7700 machine use AVX-512 and die here with 0xC000001D.
- A sawtooth in VRAM use is the prompt scheduler giving its buffer back (`LLAMA_TG_DROP_PP_SCHED=0` keeps it). Counters that grow
  1-2 MiB per request and stop near +230 MiB are the driver, not a leak (D169 section 10).

## Measuring

- Do not poll `\GPU Engine(*)` counters during a run: decode halves. `\GPU Adapter Memory` and `\GPU Process Memory` are safe.
- `serve.ps1 -Json`, `-DryRun` and `lab ... --dry-run` list the devices, which is GPU discovery: only while no server runs.
- A lane with one card is repeated with the card in `plan.gpus` of its `lane.json`, not with the `-dev` of its arguments: `HIP_VISIBLE_DEVICES` hides the other card, and `ROCm1` is called `ROCm0` there. The card of the desktop can get another plan: Qwen3.8 at 128K wrote 18 instead of 45 t/s on it (2027-01-01).
- Remove `AMD_LOG_LEVEL` and other `AMD_`/`HIP_`/`GGML_`/`LLAMA_` variables from the shell first. A left-over log level cost
  11-18% of prompt speed. `serve.ps1` left its own there until 2026-12-29: Qwen4 started after Qwen3.8 in the same window wrote 92 instead of 109 t/s.
- The lanes start with `--no-warmup` and a long prompt, a person starts with a warm-up and "hello". On one card at 475K that alone took 959 MiB more VRAM
  since R213, and no lane saw it. After a change of plans or of memory start `serve.ps1` as a person does, ask something short first and read the VRAM of the process.
- Timing code inside a kernel (`clock64`) is not neutral and hits two variants differently (up to -32%). Keep it behind a
  compile-time flag and repeat the comparison without it.
- Compare neighbours within one session: heat and background move absolute numbers by 3-10% over a series. A run after six
  others is no baseline.
- Compare one card with two only within one harness: `llama-bench` does not sample, the server does.
- Decode depends on the length of the answer. State how many tokens a number covers.
- Repeat a long prompt with other text: the same text finds its PLE rows in the file cache and hides 0.3-0.5 s per 4096
  tokens. Also try a short prompt first, it leaves other buffer layouts behind (R180).
- The first run after a model switch or a new binary is slower (cold file mapping, on Vulkan also shader compilation: 4.2 s
  against 0.04). Discard it.
- **Measure writing as a user gets it: thinking, with the sampling the model card recommends.** At temperature 0 without thinking Qwen3.8 on one card wrote 44 t/s behind 62K, as a user starts it 11 (29 since
  [R225](research/experiments/R225_shared_draws.md)), and no note before 2026-12-30 saw it. Short drafts on two cards lost up to 18%. `deep.py`, `twice.py` and `lab agent` send temperature 0; `build_logs/serve-one-card/recommended.py` does not.
- **The width of a batch alone changes 1 to 1.5 draws in 100 at temperature 1.0.** Qwen3.8 with the same tokens in batches of 1, 2, 4 or 64: every pair of widths differs that much, most likely because K, V and the activations are rounded to 8 bits and any last digit moves
  some of them by a whole step. So a text that parts with the same seed is no sign of a fault, and a draft cannot agree better than that. Do not count errors in a few answers: the chance of a different draw follows from the two distributions
  ([R227](research/experiments/R227_errors_of_drafts_on_groups.md) §2).
- **Print the errors of the drafts next to the speed.** With drafts of 10 to 48 tokens one wrong token costs 0.4 to 0.9 s, and nine answers of 384 tokens had 59 or 73 of them by luck: that hid a gain of 14%, and three lucky answers had shown one before the base was measured
  (R228). Take answers of 1,000 tokens, measure the base in the same session, and check a simulation of the rounds against both.
- After Ctrl+C PowerShell drops the rest of the line. `$env:X = 1; server; Remove-Item env:X` leaves X behind, and it cost the next run 4%. Use `try { $env:X = 1; server } finally { Remove-Item env:X }` (R225, again in R228).
  Temperature 0 is for comparing runs and never advice to a user: the recommended values are in [RESULTS](RESULTS.md#one-card-475k-of-context-rocm-2026-12-28).
- `llama-bench`: `-fa` takes 0 or 1, `-dev` and `-ts` separate with `/` (a comma starts a sweep), traces need `-v`. It is
  useless for Qwen4 Q6, which spills there.
- ROCm trace per node: `GGML_HIP_DISABLE_GRAPHS=1 GGML_TRACE_CUDA_NODE_TIMING=1` plus `_EVENTS=1`. `GGML_TRACE_CUDA_TIMELINE=1`
  ties GPU events to host time. Without `_SYNC`, `GGML_TRACE_MMVQ_TIMING` shows only the launch.
- `bench2`: success is the line `bench2: DONE`, not the exit code; 98K lanes need `--task-hard-timeout 180`; never
  `--no-start`; `--spec-type` adds up when it is given twice.
- **Count the ceiling before you tune a rule.** Replay the recorded answers with perfect foresight. Ngram drafts of the best length would give quotes 9%; 40 rules in a simulator found 2-3% and two in the server nothing that lasted (R204).
- Leave out the best task and look again. A gain of 2% on eight tasks was one task with 12% (R204).
- **Tasks that a change cannot touch are the control.** If answers with equal drafts get slower too, either the machine was slow in that run or the change has a side effect; two runs tell which. Do not average a slow run in, not even when it
  helps the change (R204).
- **Price a large change on a test bench first, with everything it touches:** the kernels it speeds up, prompts, memory at the context that is really used, and a whole session. Both cards on every layer of Qwen4 write 20% faster and
  win nothing in a session (R205).
- **A tool that prints "the last run" lies when the run did not start.** Two arms equal to the last digit, or a missing line of peak memory, mean old numbers. Print the run's
  own folder and its context, and nothing after an error (R210).
- **Measure prompts of odd lengths.** Sweeps with 1024, 2048 and 4096 tokens missed that 2,100 to 4,000 took up to a third longer: round lengths took another path (R208).

## ROCm on Windows

- **Idle cards are slow cards** (D145). A card without commands for a few ms runs the next graph of small kernels 15-20% slower,
  and a layer split idles each card for half a token. An empty kernel every 50 us fixes it (`GGML_HIP_KEEPALIVE_US`, on with two
  or more devices). Power settings, ULPS, HAGS and ASPM did not help.
- **A graph starts only after its predecessor finished** (D149). The runtime processes `hipGraphLaunch` once the work before it
  is done, 1.6-2 ms before the GPU starts, and every dependency between queues is resolved on the host. So the first kernel of
  the next card's graph spins on a flag in coherent pinned memory that the other card's last kernel sets
  (`GGML_ROCM_SPIN_HANDOFF`, 1 s limit): Qwen4 72.8 -> 79.3 t/s. A graph that may take longer must not use it.
- **A card has four hardware queues, dealt to the streams in turn.** Copies on a stream that shares the queue of the graphs stop
  the graph for milliseconds, and one new stream moves all later ones: the prompt lost 15% that way. A stream for background copies is made with
  `ggml_cuda_stream_apart`, which tests it (R185).
- **A graph that is used again makes two cards work in turns.** `process_ubatch` waits for all devices before it writes the inputs of a reused graph; a
  graph built anew (2 ms) does not wait. Qwen3.8 without `LLAMA_TP`: 1,840 -> 2,350 t/s with two scheduler copies (R219). Since R250 the copy
  between the cards stands in their queues and one copy is enough; several are not safe without a wait before every new layout.
- **One stream leaves 0.1 ms between two copies,** two streams that copy in turns close the gap. For pieces of 16 MiB that is the difference between a gain and a loss: 731 against
  663 ms for 8 GiB with work in between (R220, `streambench.hip`).
- **"Shared GPU memory" holds pinned RAM as well as VRAM that was paged out.** On a card that is nearly full `scripts/lab` counts its growth as a spill, so code that pins RAM
  after the load has to say so (`pinned since the load`, R221). VRAM in use that goes down is the sure sign of paging.
- **A mapped file is read at 3 GB/s,** one page fault per 4 KiB. `ReadFile` gives 10 per thread from the file cache (R219).
- **Commands of a stream are ordered only if they touch the same allocation.** A copy into another buffer can overtake; wait for the
  event of the first one. Copies below 4 KiB take 0.12 ms longer (R185). That holds for the mark kernel of `synchronize` too: whoever puts
  a copy to or from pinned memory into the queue of a context sets `async_host_stage_open`, or the host takes the card for idle too early (R250).
- **A write from another context is not ordered with the graph that still reads the buffer.** The scheduler no longer waits before a
  new layout on ROCm (R177), so whatever writes straight into a compute buffer on the card must wait for the stream that uses it. The
  hidden rows for the MTP draft did not: texts changed from run to run (R188).
- **Runs that agree can agree on the wrong value.** Turning graph capture off made that race repeatable, not right. To find the side of a race, put
  a `hipStreamSynchronize` before and then after the suspect graph (not inside a capture) and see which one changes the numbers (R188).
- **Every pointer argument is looked up, used or not.** A pointer one past the end of a buffer belongs to the next
  allocation; if that has no memory on the kernel's card, the queue thread dies in `amdhip64_7.dll` (R178). `gdb` hides this
  crash; a vectored exception handler that prints registers found it.
- **Freed VRAM stays committed** below about 2 GiB, and the runtime holds ~230 MB more than Vulkan. Keep one block and lend
  it out (the expert arena, R177) instead of freeing and allocating. Growing pinned buffers must grow geometrically.
- **The runtime itself takes about 310 MiB of an empty card**: 183 with the first small allocation and 42 for each further hardware queue. `GPU_MAX_SUBALLOC_SIZE=0`,
  `GPU_STAGING_BUFFER_SIZE=1` and `GPU_RESOURCE_CACHE_SIZE=0` give back 140 per card at the same speed; the last one also ends the commitment of freed VRAM.
  `serve.ps1` sets them, a server started by hand does not (R207).
- A layer split serializes a token: the second card adds memory, not decode speed. `-sm row` gave 1.4 t/s, peer copies do
  not exist on RDNA4 under Windows (D104, D138). Kernels that exchange halves through coherent host memory, without the runtime, do:
  a dense model went from 23 to 42 t/s (R191).
- **Single copies leave the link idle while the CPU is busy:** 0.91 ms per expert of 3.3 MB where 0.50 is possible (x4), 0.69 against 0.25 (x8). A kernel that
  copies four experts from pinned memory at once keeps the full speed (R195).
- **Activations stored row by row in shared memory cost four times the time.** 16 lanes that read the same column of 16 rows meet in one bank when the row is 256 or
  512 bytes long. Keep tiles of 16 x 16 together, and let every lane fetch its own row from VRAM: such loads are cheap (R196).
- `__syncthreads()` also waits for loads from VRAM and drops the cache. A barrier for shared memory alone lets data for the next round load during this one (R196).
- **Time a kernel in series of 10-20 launches.** A single launch is only good to 0.3 ms on Windows (R196).
- **Compare a slow kernel on a small and on a large matrix before touching its code.** 74 TFLOPS on 1003 rows and 40 on 12288 meant memory, not the decoder: the weights did not stay in the
  8 MiB of L2. Another order of the blocks alone gave 1.8x (R197).
- The order of the columns in a sum is free. Permute it, the same for weights and activations, so that a lane loads 16 bytes at once (R197).
- A kernel that wins on 8192 tokens can lose on 100. Measure short prompts too before it becomes the default (R197).
- When faster kernels stop helping, look at who waits. On one card the prompt was limited by kernels, then by PCIe, and each step moved the limit (R196).
- **Before memory changes hands, stop everything that writes to it.** The background loader of the expert caches was stopped at the start of the next graph, after its inputs had
  been uploaded into the same memory (R196). A log of writes into lent memory proved it in one short run, which many repeated prompts had not.
- Do not put a copy right before a captured graph that reads the target. 4 of 80 prompts seem to have read the old data; a kernel that does the copy fixed it (R195).
- **A query does not reliably submit a stream.** HIP on Windows submits launches in groups of 129. The rest that a `hipStreamQuery` submits
  did not start about once in 100 times while a kernel of another queue ran. If that kernel waits for it, both cards stop. Fill the
  group up with empty kernels (R191).
- While a kernel waits for the other card, free nothing: a free waits for all kernels of all cards (R191). `hipMemset` on VRAM does not wait at all;
  put it into the stream.
- **HIP grows a kernel's private memory (scratch) inside the launch and waits for an idle card first.** If the running kernel waits for the
  other card, nothing moves. Launch one kernel with a large private array before the first exchange (R192).
- Two graphs that talk to each other need the same nodes around every exchange. One `VIEW` more on one side stopped a fusion there, and
  both cards waited forever (R192).
- The memory plan may let an output overlap an input, and differently on each card. A fused kernel over several rows needs a path for that, not an assert.
- Weights count as an input too when they lie in RAM as plain CPU tensors: the scheduler copies them into the compute buffer, and their place is free after one node. A fusion that reads weights asks
  `ggml_cuda_in_compute_buffer()` first. The gate does not see this, `-ot ffn_gate_exps=CPU` with `llama-perplexity` does in 20 s (R233).
  Our own tests always had 1 or many rows; a foreign benchmark hit 3 (R193).
- Over PCIe a separate "ready" flag costs two more ways. Put a sequence number into every 16 bytes instead: 21 -> 12 us (R191).
- fp8 matrix units are 1.9x faster than f16 alone, but attention waits for its operands, so f8 KV saves memory, not time, in
  decode. A wrong attention kernel can ruin the prompt without any effect on speed: always compare tokens.
- q8_0 KV drops NemoChonk to dense attention (561 t/s); use `f8_e4m3`. NVFP4 files ran at 79 t/s on ROCm 7.2.
- Bit-exact kernels under `-ffast-math`: `#pragma clang fp reassociate(off)`, `fmaf`, and `asm volatile("" : "+v"(v))`. Pin a value only where
  the original wrote it to memory: inside one expression of the original the compiler reorders too (`silu(x) * y`, R189).
  A copy of a kernel gives its bits only with the same body for one type: a branch over the type inside of it changed the sums (R234).
- The compiler does not fuse a square with the first addition when a loop lies between them. Written as one expression it does, and the last bit changes: `#pragma clang fp
  contract(off)` around the square. To find the order of a sum, try all orders against the old kernel in a small test, 24 for four terms (R199).
- **A fusion that fits only one of two graph shapes must give the exact bits of the nodes.** With and without rollback snapshots the graphs differ, and so did the text (R199).
- **Look at the registers of a kernel before its arithmetic.** An unrolled loop loads all its rows at once; 224-256 registers let 6 waves run per SIMD, 94-200 made the same kernel 1.3x
  faster (`#pragma unroll 1`). `-S` prints the count (R199).
- **A kernel with f8 or i8 tiles that goes through shared memory runs at a sixth to a third of the card** (53-106 of 300 TFLOPS). One warp that owns its tokens and keeps the result in
  registers reached 148 at the first try (R222). The result of one 16 x 16 x 16 product has the layout of the second operand of the next, and the order of the summed or the free dimension
  inside a tile may be chosen so that a lane loads neighbours and turns the bytes around itself.
- Measure the limit first: a kernel with the bare tiles, and the real one with all reads folded onto a few KB (`c & 16`). The first says whether the work is worth it, the second when to stop (R222).
- **The limit depends on the type of the numbers and on what stands beside the matrix instruction.** f16: 160-190 TFLOPS alone, 136-149 with four or two other vector instructions. i8 and f8: 270-310
  alone, about 200 with four. R222 held an f16 kernel against the 300 of f8 and promised twice too much (R223).
- **Emulate a rounding in the engine before writing its kernel**: round to the grid and back in f32, then KLD. That showed the price of i8 for the weights before any kernel was written (R223). With few pieces of text one passage
  can carry nearly the whole mean KLD; the running mean before it, or the median, tells variants apart, and there the shares of the matrices add up to the sum.
- Loads moved ahead of the work to hide the latency cost registers. With 6 waves per SIMD the others hide it already, and the spills made it 1.3x slower (R222).
- Matrix rows for one to eight tokens: give a lane 64 columns next to each other and keep their activations in registers for all rows. That reaches 85-97% of the memory speed (R199).
- **Look at the kernels of the rare weight types too.** A "4-bit" file is a mix: 16% of UD-IQ4_XS lies under four bits, and those of the IQ types reached 240-390 of 550-610 GB/s. Loads of 16 bytes instead of 2 and 4, and
  their grid in shared memory instead of VRAM, made them 1.5-2.4x faster. The kernels of IQ4_XS, Q4_K and Q5_K are at the memory limit (R224).
- On the processor, data out of the cache costs by the piece, not by the byte. Cells in i8 were no faster than f8 while their scales lay apart; scales, K and V in one piece gave a third. Prefetch instructions did nothing in
  the engine, plain loads did (R224).
- The HIP header sends `__shfl_xor_sync` through the LDS hardware. `permlane16` / `permlanex16` do the same in the ALU, bit for bit (R199).
- With one workgroup only, a register array with a computed index is slow: it goes through memory (R199).
- **Work that shall run next to another queue has to be submitted.** HIP keeps launches back until something sends them. The attention of a layer stood unsent until the sum behind it, and nothing overlapped although every stream was right.
  `ggml_cuda_submit` every few nodes (R244).
- **A kernel that copies over PCIe needs few workgroups.** 512 of them took the wave slots of the card and only waited in them; 8 fill the link as well, and the graph beside it runs on (R240, R244).
- To keep a scratch tensor alive, name the last node of its in-place chain as an unread source, not the first: a second reader of the first one stops the chain, and the memory doubles. Such a source also stops every fusion that counts
  readers. Speed alone did not show that, a comparison of the bits did (R244).
- **No branch around a load in a kernel's loop.** Where the paths meet, the compiler waits for all loads, also for those it has just sent. Clamp the index and load the last item once more: a fifth less time (R245).
- **Loads that are sent ahead need a barrier behind them** (`asm volatile("" ::: "memory")`). Without it the compiler moved them up, a third set of inputs was alive, and 256 registers overflowed: 9.4 instead of 7.4 ms. Look at `.vgpr_count` and
  `.vgpr_spill_count` of `-S` after every change of a kernel; that needs no run (R245).
- **A source that only keeps memory is no reader.** A merge that counts the uses of a tensor has to leave such sources out, or it stores a result for nobody: 576 MiB per layer for four notes, and only a trace of the bytes showed it (R246).
- **A setting measured under one limit is out of date when the limit moves.** The ring was 3% slower on one card while the kernels were the limit, and is 2-3% faster now that the link is (R240, R246). Before faster kernels, look whether the card waits.
- **A node that got slower beside a faster one is waiting.** With faster matrices the expert step of NemoChonk grew by half of what they saved: two cards share the RAM that feeds them. A trace by node slows the prompt by a third and shows too little of it; `GGML_TRACE_CUDA_TIMELINE=2` costs nothing (R249).
- **What a kernel rounds anyway, the kernel in front can store rounded:** the same bits with half the traffic (R249).
- **Work that is divided leaves a rest, and the rest is a case of its own.** Batches cut into parts of 8192 were right at every tested length, but one of 18,433 tokens would have left a part of one token and stopped the server. Give the rest
  to the last part, and check the division for every length on paper (a loop of a few lines); a review found this, not the runs (R247).
- **Look into the log whether a setting arrived.** `serve.ps1` sets some variables itself and won over the one of the test: a check of the ring with two slots ran with three and passed (R247).
- **Faster reading can cost writing.** The draft context of MTP got the last 16K tokens of a prompt instead of 30K, the drafts accepted fell from 73% to 67%, and only answers of 400 tokens showed it, not of 100 (R247).
- **Shared memory that grows by the same amount on both cards is pinned RAM, not a spill.** A spill shows as dedicated memory that falls on one card while its shared memory rises. The benches count all growth of a nearly full card, so look at `memwatch.csv` before
  blaming a plan (R247).
- Count the blocks of a launch against the 64 compute units: 48 blocks of 256 threads leave a quarter of the card idle, 192 of 64 do not (R245).
- **Do not use `hipStreamQuery` to send launches off.** The worker thread of HIP then waits for the end of all work before it encodes the next: 0.15-0.25 ms of idle card. Record an event
  instead (R200). The source of the runtime (ROCm/rocm-systems, `projects/clr/rocclr/device/pal`) explains such things faster than tests.
- **`hipStreamQuery` does not tell when work has ended either.** It said "not ready" in 81 of 82 cases where everything was done. Launch the mark kernel of R200 behind the work and read its word (`ggml_backend_cuda_idle`, R228).
- **The compute buffer for prompts is free VRAM while an answer is written**, about 240 MiB for Qwen3.8 at `-ub 1024`. What lies there has to go before the next prompt graph and before the scheduler is made anew, and whoever takes it back waits for all queues that used it (R228).
- End a submission with a short kernel. Behind one of more than 20 us the card needs 70-90 us to start the next submission (R200).
- Work can be launched before its input is known: behind a kernel that waits for a word in coherent memory it starts 4 us after the host sets it, a launch takes 100-250 us (R200).
  Wait in the same queue: a spinning kernel in a second queue slows the others.
- A step that is tried and refused must put back everything it touched, also the counters of results that nobody has read yet (R200).
- The output matrix is the largest one a token reads, and with whole layers per card the first card is idle by then. Give it half of the rows and let each card pick its own top-k: nothing but
  two short lists travels (R201).
- The scheduler does not know the device of a view of a weight: such a product runs on the CPU unless its nodes are pinned (R201).
- **An asynchronous read has two ways to end: a `synchronize` of the backend and an event.** The copies of a sequence state wait for an event only. A read that finished in `synchronize` gave them old
  bytes, and parked prompts came back wrong (R202).
- **Equal long texts do not prove that a change of the synchronisation is right.** Turn the prompt cache on, ask short prompts of many lengths twice, change the kind of request, and pause in between:
  `lab ext repeat <lane>` (R202).
- A card is idle when everything launched has ended, not when the results are there: work behind a gate may still need the host (R202).
- A captured HIP graph may hold a kernel of rocBLAS. Its arguments are in `extra`, not in `kernelParams`, and its grid counts threads (R202).
- **An address that is only lent must not stay in a captured graph.** The scratch of a prompt graph goes back to the expert cache after the prompt; the replay wrote 4 KiB of logits into a cached expert (R203).
- What a layer does once, at its first use, runs in the middle of somebody's first request. It wrote zeros into the tensors of that prompt. Ask the very first prompt after a start again later and compare (R203).
- **To find the first wrong value,** let `GGML_CUDA_NODE_HASH` hash every launch of two equal requests. If the output of a node differs and its inputs did not when they arrived, hash the inputs again right before that node:
  somebody may have written over them in between (R203).
- A test that finds no error proves something only if it finds the error without the fix (R203).
- To compare an answer with itself, turn drafts off. After a prompt from the cache the draft head has seen other tokens, proposes another number of drafts, and another batch width rounds differently (R202).
- A KLD over 1,000 tokens can move by 20% through rounding alone. Decide on 8,000 against the f32 reference (R199).
- **Price small operations before you merge them:** launch them a second time into a scratch buffer. Text and expert misses stay the same, the slowdown is
  their cost. A launch removed from a captured graph saved about 2 us on NemoChonk (R189).
- A merge needs neighbours, and the allocator puts its output on inputs that other tokens still read. Reorder the graph in the model code (small batches
  only, prompts pay with memory) and let one workgroup read everything before it writes (R189).
- **The dense attention mask is not free.** Cells x ubatch x 4 bytes on the host, half of that on each card, filled and sent with every
  ubatch: 1 GiB and 512 MiB at 262K. One sequence needs two numbers per row (R190). Look at what an estimate of memory consists of before
  you call a plan too large.
- Wider tiles are not faster: 32 query columns per block took 35 ms where 16 took 22 (R190).
- With several query heads per K/V head, put those heads into one tile, so K and V are loaded once. In decode this is worth more than any
  change of the arithmetic (R190, D138).
- `small` is a macro in the Windows headers.

## Experts and KV outside VRAM

- An f8 KV packs to 0.83 of its bytes without loss: sign and mantissa are noise, the exponents of a dimension are mostly three neighbours. One digit
  of 2 bits at a fixed place and the rest in a row per lane unpack at 275 GB/s, twenty times the link (R221). Q4 weights and f16 were not tried.
- A miss of the expert cache costs link speed, about 61 us per expert at 31 GB/s and 130 us at 14.6; an expert from a cold
  drive about 1 ms. Decode loss is misses times that price, so slots and the x8 card decide.
- One pool of cached experts for all layers beats equal shares: 40% fewer misses with the same VRAM, half with drafts. Layers kept in VRAM whole waste
  it on cold experts. Replay a recorded routing (`GGML_CUDA_EXPERT_TRACE`) before you build a policy; LRU was as good as any count of uses (R198).
- A victim list that is renewed in the middle of a step must leave out what the step has already taken. Two experts in one slot give fluent, slightly
  wrong text; only `GGML_CUDA_EXPERT_CACHE_CHECK` shows it (R198).
- Do not put a host function between two kernels of a decode graph: the stream stops for it. A kernel that waits for a flag
  while CPU threads copy costs only the copy (the expert feeder, -20% per token, R184).
- With experts outside VRAM a draft token is not free: it brings its own misses (+5 to 9 ms per token on NemoChonk, +3 to 4 since the CPU
  computes them). Judge MTP in an agent session, where every turn starts with cold caches (R184, R185).
- Do not shorten the vocabulary of the drafts. The first 64K tokens hold 98% of code but 72% of Russian text with Qwen4, so one language pays
  for another. Ruled out in R184, tried again in R187: read the "will not help" lists of the notes before you start.
- Overlapping the two cards does not pay with MTP: draft steps run on the slower card and a guess must hold for the whole draft (+0.1% on
  NemoChonk in a simulation). The lever is the time of a draft step (R188).
- Send the input of a missing expert to the CPU, not the expert to the card: 3 KB instead of 3.2 MB, about 0.1 ms with 6 threads. Both sides
  need the same arithmetic to the bit, or the text depends on the cache (R185).
- Coarse copies of vectors that are summed by the thousand (the tail of an attention) need estimates without bias, not the smallest error: random errors cancel, systematic ones stay. A principal-component
  basis halved the error of the scores and doubled the KLD (R211).
- A kernel reads single 512-byte cells out of pinned RAM at the full speed of the link, 13 GB/s; the f8 attention over a KV in RAM gets 6 (R211).
- Measure small batches too when data lies in RAM. 1,024 tokens behind 102K took 1.4 s and 32 took 5.9: a limit made for another model sent them to a kernel that read the KV twelve times, and a captured graph had no prefetch (R213).
- A verdict on MTP holds for the cost of a pass at that time. "Slower with the KV in RAM" (D164) turned into 2-3 times faster when a pass of 4 tokens stopped costing twice a pass of one (R213).
- Before blaming the RAM for a slow loop on the processor, run it with all its data in the cache. The exact cells of R212 took 9.7 of 10.5 ms there: it was the arithmetic, and 5.5 ms were possible. An f8 conversion through denormal floats alone cost 1 ms of 6.6.
- Let one lane on the card wait for the processor, not every group. 96 groups that polled one flag over the link slowed the processor's reads from RAM to 60%; a pass of four tokens went from 23.2 to 16.2 ms with one (R214).
- Give every emulator run a control that must show only noise. The exact scheme at 0.07 instead of 0.0003 showed that answers over 64 tokens lost cells; the schemes under test alone looked plausible (R214).
- A second attention may be wrong as long as the exact one checks it. Where one pass costs the same for 1 and 32 tokens, let the model itself write the draft on a coarse KV: 5 -> 20 t/s behind 250K tokens on one card (R216).
- Look at the outliers of a round, not at its mean. The state before a draft took 1 ms in most rounds and 100-240 in some: a pinned buffer that was allocated again whenever the state grew. And copy what is overwritten, not all there is (R220).
- A limit belongs to the cost it was made for. ngram-v2 drafted at most 31 tokens after an edit, right for a check that costs more per row; where 1 and 49 rows cost the same it made edits of a Russian text slower than no copies at all (24 against 27 t/s, 31 without the limit). Look for such constants when a drafter moves to another plan (R218).
- An optimization that copies only what the first reader needs breaks without an error when a graph reads the same weights again. A model that runs its layers more than once is the test for that: KLD 0.123 instead of 0.023
  with 8 expert layers in RAM (R217).
- Nothing that follows a clock may decide what a draft holds: length from measured times, sums in the order in which threads finish, lists filled by atomics. Each of them gave another text for the same request. Test it with the same question twice and another chat in between: that also shows state which the prompt cache does not bring back (R216).
- The cache of a layer has to hold the experts of every row of a check (rows x 10 with NemoChonk), or the pass takes the path for prompts: 48 instead of 15 ms. A limit for drafts
  follows from the arena, not from the model (R250).
- A missing expert is not worth a cache slot by itself. Copy it only if it was used later than the expert it replaces: a third of the copies, the same hits. On one card the copies
  had taken the bandwidth of the RAM from the CPU threads, NemoChonk +20%; on two cards, with half the misses, it changes nothing (R210).
- In a short prompt most experts serve a few tokens only. Sort the missing ones by tokens, let the link take the frequent and the CPU the rare ones, from both
  ends at once: 1000 tokens in 0.9 s instead of 3.0 (R195).
- The answer uses other experts than the prompt: 3.2-3.7 of 8 shared with the last prompt tokens, 4.8-5.1 with the end of
  the last answer. Warm-up at the tail of the queue saves 24% of the misses and is close to the best possible policy; LFU
  is worse, predicting layer l+1 from layer l finds under 1% (D159).
- Experts read from disk come out of the file cache at 9-12 GB/s: RAM beyond the pinned limit for free.
- The kernels know the padded blocks of q3_K (112 bytes instead of 110) by the allocation size that the buffer type reports. A buffer that the CPU
  functions fill has to report the plain size. Try a file with a new weight type in all three places, VRAM, RAM (`LLAMA_EXPERTS_HOST`) and drive
  (`LLAMA_EXPERTS_DISK`): the results have to be equal to the last digit, and in RAM they were NaN (R253).
- With KV in RAM measure at 2-4K tokens too. Short contexts take other attention kernels, and a lane at 8K or 64K never sees
  them: Q6 on two cards wrote at 69 instead of 102 t/s there (R181).
- The arena's log line "N next to a prompt" is the plan, not the state: pieces lent later may lie lower and leave a hole.
  When misses look too high, compare them with a model of the cache fed with the recorded routing; that found 2.6 GiB (R182).
- Large ubatches need VRAM (about 2.5 GB per card from 1024 to 4096 without slices), which eats what moving experts out saved.
- Only weights may be read from host memory while the queue runs. CPU compute memory is reused earlier, which once
  produced wrong answers that any debug callback made disappear (D159).
- A new cache or prefetch path is compared with the old one bit for bit: `build_logs/nemochonk/seltest.py`.
- The PLE table (`per_layer_token_embd`) lives on the CPU; Q6 streams it from the drive (`LLAMA_PLE_STREAM=1`, never with
  `--no-mmap`). It is very sensitive to quantization: only q8_0 keeps Q6 quality (D155, D156).

## Sequence states and the prompt cache

- **A restored chat must answer like one that never left.** Compare exact logprobs of the next turn with and without a side
  request (`build_logs/nemochonk/parktest.py`); the text alone hides small faults for a long time. Everything a turn depends
  on belongs into the state, also what lives in the model or is derived from the rows: Qwen4's PLE history, the pooled
  keys, the 2D positions (R183).
- **One token that differs costs a whole answer** with a recurrent state, which only goes back to a checkpoint. Count what each turn of a real chat reads (`cache_n`, `prompt_n`), at the recommended temperature: at 0, and in long sessions
  with other drafts, two such faults did not show (R229). `LLAMA_SERVER_SLOTS_DEBUG=1` prints the tokens around the first difference.
- Whatever decides about the rows of a cached prompt has to compare prompts in the same way: choice of the slot, parking, loading, start (R229).
- State copies need a stream of their own. In the stream of the graphs they wait for the graphs in flight and break the
  overlap of the two cards (a 43K prompt 13.6 s instead of 8.8, R183).
- Every write into the KV tensors must go through `llama_kv_park::touch` first, also writes outside the cells of the
  ubatch (pooled keys, K-shift). Test with `LLAMA_STATE_PARK_VERIFY=1` on a chat of 100K tokens. One differing bit is
  RAM, more is a bug.

## Qwen4 graph and MTP

These notes replace the missing D147-D149 reports.

- A condition on `cont` in `qwen4exp.cpp` must test `ubatch.n_tokens > 1`, not `ggml_is_contiguous`. The last prompt layer
  narrows to the output rows, the topology changes and the allocator takes 115 ms per ubatch (prompt -35%).
- Rebuilding the hyper-connection block for a SCALE-SIGMOID-SCALE fusion: decode 0%, prompt -35%. Rejected.
- A second `tok_embd` on the output card for the draft costs 0.5 GB and dropped MTP from 90 to 23 t/s, hence
  `LLAMA_QWEN4EXP_MTP_EMBD_COPY` is off.
- After a change of the k-pool layout run with `LLAMA_KPOOL_VERIFY=1`.
- Duplicate expert ids of a row collapse in the `MUL_MAT_ID` prepass; buffers sized for `n_tokens * n_used` then have an
  unwritten tail. Reading it as row numbers crashed HIP.
- The Qwen4 target keeps graphs for three batch widths next to MTP: 3, 32 and 64 rows. A draft of another length pushes one out, and the next steps pay for a new graph (R204).
- Rejected drafts are rolled back by replay on the device for `qwen4exp` and `qwen35` (`LLAMA_RS_REPLAY=0`: state snapshots);
  `qwen35moe` still uses snapshots.
- The MTP draft of Qwen4 reads the tail of a prompt and what is written, never a whole prompt, so its context need not be as large as the target's: 32K tokens on ROCm (R207).
- The MTP window: a row of the tail costs ~1 ms because the draft context decodes it. The device handoff has a limited
  number of rows; a tail of 913 aborted the server.
- After a context checkpoint is restored, the MTP carry-over must be reset (`common/speculative.cpp`). The break for a
  checkpoint must not cut the draft window (`server-context.cpp`): acceptance 57 -> 83%.
- Check MTP output on a prompt that must continue. On a finished sentence greedy decoding may stop or go on, both correct.
- In views of the K-scale cache the stream offset is `row_size(n_blk) * kv_size * s0`.
- The 682 MiB of Qwen3.8 in RAM are its input layer, not a missing offload.

## Quality checks

- **Equal digits from a change that must change them mean that it did not run.** The first KLD of a new kernel matched the old one to the last digit: `llama-perplexity` had an f16 cache, the server f8, and the kernel takes only the keys of
  the latter. Give a quality run the cache type and the batch sizes of the server (R243).
- **Tensors that are written in place need a chain in the graph.** Outputs copied into views of a tensor do not tell the allocator when that tensor is done: 1 GiB more of compute buffer and prompts slower by a third. `ggml_set_*_inplace`, each step on
  the result of the last, does (R243).
- Qwen4 is chaotic (top-k of the indexer and of the router): upstream against itself at another ubatch gives KLD 0.016. Judge
  a change against that floor, not against zero. Qwen3.8's floor is 0.0012 (D163, D171).
- Two correct attention kernels differ in the last digits, and the fp8 softmax makes more of it. Judge them by their distance to upstream and by
  `test-backend-ops` against the CPU, not by equal bits (R190).
- A check for stale or wrong data has to be seen failing once: take out the line it guards and run it (R221, `GGML_CUDA_KV_PACK_CHECK`).
- With `--kl-divergence` the tool reports the base PPL about 0.2% too low; compare with the reference's own final estimate.
- MTP verification is judged with `llama-perplexity -ub 3` against a Q6 reference.
- Compare PPL only at the same `-ub`: Qwen4 Q4 gives 6.458 at 512 and 6.486 at 2048 on the same 40 chunks (R219).
- An early greedy divergence is a signal, not "expected quantization": a bug that cost 37% of quality was visible at token 5.
- Nonsense with one KV type only: compare cache bytes with the other backend. It was an index error once.
- Upstream's `quantize_mmq_q8_1` summed unquantized activations; ours does not (`GGML_CUDA_MMQ_SUM_UNQUANTIZED=1`: old way).
- The system numpy (MinGW) crashes at random on import. Use C++ or `uv run --with numpy`.

## Build

- `build-rocm102` is shared: look for new strings in `ggml-hip.dll`, `llama.dll`, `llama-common.dll`. The Vulkan build is static.
- ROCm needs the Visual Studio Build Tools 2022 (`rc.exe`). In any shell that starts a server the SDK `bin` comes first, or
  the process ends with 0xC0000135. `serve.ps1` then says so and takes the Vulkan build, or stops if there is none. `scripts/lab/env.ps1` sets it up.
- `third_party/rocwmma` is used by `build-rocm102` although the SDK has its own.
- PowerShell 5.1 writes `git diff > file` as UTF-16. In PowerShell a function named `R` is hidden by the alias `r`.

## Vulkan (paused)

Kept for the day the work goes on; see AGENTS.md, "Current focus".

- Decode of Qwen4 is bound by launches and barriers, not bytes (D157): 2065 dispatch groups and 1433 barriers per token, about
  1.35 us per barrier. Rejected: large workgroups for mat-vec (-8 to -12%), more rows per group.
- `vkQueueSubmit` costs 15-60 us, so command buffer replay makes at most two calls per graph (D165).
- The keepalive needs a queue of its own, or it waits behind the graph of the other card (D168).
- A shader can wait for the host in the middle of a command buffer only through `VK_AMD_device_coherent_memory` (2-8 us per
  exchange). Ordinary host-visible memory is cached by the GPU. `atomicAdd(x, 0)` as a read hangs it.
- `unary_mul.comp` needs `precise`, or the fused result differs by 1-2 ulp from the separate one (D169 section 17).
- `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` is set in every harness: placement of buffers was unpredictable without it.
- MTP with a quantized KV keeps the last 8-12 layers in f16; `LLAMA_VK_MTP_KV_LAST_F16=N` overrides that.
- `.spvasm`: run `spirv-as --target-env=spv1.5` and `spirv-val`; ninja misses an edit within the same second, `touch` the file.
- The backend is one translation unit: `GGML_VULKAN_LTO` compiles it in parallel (65 -> 27 s for an edit).

## Other

- GUI 2.0 does not reload code; restart it. The form state lives in `build_logs/gui2/*-state.json`, not in the URL. A device scan
  without a backend hint must ask both backends.
- RPC: client and server must come from the same build. The size of a quantized tensor is asked from the server
  (q3_K and q6_K are padded there). A NULL mask means full attention. Status and levers: `docs/research/rpc-vulkan/`.
- The disk prompt cache and the state of the QSA indexer in saved sequences: D160.
- `git gc` deletes commits without a ref once they are two weeks old. Put a ref on them first, check that it is there, and run `gc`
  as a separate command: `;` runs it even after a failed step. On Windows `git ... --stdin` needs LF: Python's `text=True` and
  PowerShell pipes send CRLF (2027-01-02, `docs/local/CLEANUP_2027-01-02.md`).
