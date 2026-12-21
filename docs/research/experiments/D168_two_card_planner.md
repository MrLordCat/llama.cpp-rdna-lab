# D168: the two-card plan, the desktop and the x4 link

Question (2026-12-14): can prompt reading come back on the AM4 machine, where one RX 9070 XT runs at
PCIe 4.0 x4? On 12-13 `serve.ps1 q6` read 8K prompts at 2284 t/s with 4 expert layers in RAM, against
3779 on the Ryzen 7700 machine.

Machine: AM4, Ryzen 7 5800X3D, 64 GB DDR4-2133, two RX 9070 XT 16 GB (one at x8, one at x4), Windows 11,
`build-vulkan-gcc16` at `b79b94456` plus this change. Runs: `build_logs/d165-decode/nodesk_runs.ps1`
(the answers harness of D162 at L1 = 8K and L3 = 64K prompts, 98K context, f8 KV; every run answered
its 4 questions correctly), peak memory per card from the server's memory breakdown ("peak": the
process's device-local high-water mark).

## The desktop was the problem, not the link

The remote desktop rendered on one card (about 1.3 GB). With the group policy "Use hardware graphics
adapters for all Remote Desktop Services sessions" set to Disabled (`bEnumerateHWBeforeSW=0`), the
session renders on the CPU (Microsoft Basic Render Driver). One card still holds 143-269 MiB of other
processes: the console session's dwm on the virtual display driver.

| Q6, 2 cards | 8K | 64K |
| --- | ---: | ---: |
| 12-13, desktop on a card: KV and 4 expert layers in RAM | 2284 / 79 | 2395 / 78 |
| 12-14 morning, desktop on a card, `serve.ps1` chose "everything in VRAM" | 162 / 105 | 156 / 101 |
| 12-14, desktop off the cards, everything in VRAM | 4757-4935 / 104-107 | 4742-4853 / 98-103 |
| 12-12, before D165, same machine without the desktop | - | 4722 / 73 |

With everything in VRAM the x4 link carries nothing per token that matters. With experts in RAM it
did not matter either: 5 expert layers in RAM on the x8 card read 1632 / 1696 t/s, on the x4 card
1613 / 1692 (12-13).

## What a card can take

Per-card peaks (MiB) on 2026-12-14. Vulkan1 holds nothing else; Vulkan0 also holds the dwm of the
console session (143-269 MiB). Both report 15419 MiB free: the WDDM budget, 94.6% of 16304.

| Q6 run | first card | last card | 8K | 64K |
| --- | --- | --- | ---: | ---: |
| Vulkan1 21 layers / Vulkan0 19 + output (`-ts 5,5`) | **15745** | 14861 | 4856 / 107, 4757 / 104 | 4780 / 103, 4742 / 98 |
| Vulkan1 20 layers / Vulkan0 20 + output | 15058 | **15547** | 1177 / 97, 1140 / 96 | 2720 / 96, 2181 / 96 |
| Vulkan0 20 layers / Vulkan1 20 + output | 15058 | **15547** | 4935 / 107 | 4853 / 102 |
| MTP: Vulkan1 21 / Vulkan0 19 + output + MTP | 15749 | **16410** | 4526 / 142 | 4470 / 132 |
| MTP: Vulkan1 22 / Vulkan0 18 + output + MTP | **16436** | 15723 | 3852 / 83 | 427 / 69 |
| MTP, ubatch 512: Vulkan1 21 / Vulkan0 19 + ... | 15472 | 15893 | 3104 / 137 | 3469 / 135 |
| 12-14 morning: Vulkan0 21 / Vulkan1 (desktop, 1268 MiB) 19 + output | 15745 | 14861 | 162 / 105 | 156 / 101 |

- A card of its own ran 326 MiB past the budget at full speed (15745); 1017 MiB past it (16436) a 64K
  prompt fell to 427 t/s.
- On the card that also holds the dwm, 128 MiB past the budget cut prompt reading 4x (rows 2 and 3:
  the same memory, the cards swapped). The MTP row ran 991 MiB past it on that card and lost only 7%:
  which allocation Windows moves to shared memory is not under our control.
- With an active RDP desktop on the card (1268 MiB), the card's own 14861 MiB peak was 175 MiB under
  what the desktop left, and prompt reading still fell to 160 t/s.

The peak is not what stays after loading. During a prompt the compute buffer of the prefill graph
(about 495 MiB per card at ubatch 1024) comes on top, and with MTP the draft context's buffers
(about 673 MiB) and the MTP block (873 MiB for Q6) on the last card. `serve.ps1` counted 221 MiB of
buffers and 400 MiB for MTP and split the layers in tenths, so its "fits with 114 MiB to spare" was
about 1.3 GB short at the peak.

## Change

- `GGML_VK_FREE_OS=1` (Vulkan, Windows): a device reports its total minus what all processes hold,
  without the WDDM budget cap. Default behaviour is unchanged.
- `serve.ps1` / `serve.sh`, two cards with Qwen4:
  - each preset carries the file size of every layer, its experts, the output layer, the MTP block and
    the input embedding; the Vulkan buffers add 0.9% (Q6) or 0.15% (Q4);
  - the peak of a card is its weights (the input embedding where llama-model.cpp puts it), its KV and
    indexer cache, 65 + 157 MiB of lasting buffers (261 with the KV in RAM), the 495 MiB prefill
    buffer, and on the last card the MTP block, its KV and 673 MiB of draft buffers; RAM experts add
    the prefetch ring and 64 cache slots per layer. Against the measured peaks: 15754 (15745), 14857
    (14861), 16525 (16410), 15548 (15547), 14339 (14323), 15379 (15374); Q4 12882 (12853), 11864
    (11878), 13400 (13380), 12706 (12570);
  - the limit of a card is its total minus 350 MiB if other processes hold less than 64 MiB of it, and
    otherwise its free memory (the budget) minus 150 MiB and a quarter of what the others hold;
  - the script tries both card orders (unless `-Devices` gives one) and every layer split, with
    `-ts n0,42-n0` (`n_layer` counts the MTP block, so 42 split units place exactly `n0` layers), and
    takes the first tier that fits: everything in VRAM, then the attention KV in RAM, then 1..20 expert
    layers of the last card in RAM;
  - with `-Mtp`, MTP stays on only if it does not move the plan to a lower tier or more expert layers;
  - the plan prints each card's layers, its estimated peak and its limit.
- `-Devices Vulkan0,Vulkan1` works unquoted in PowerShell.

Plans on this machine (desktop off the cards):

| Preset | Plan | Split |
| --- | --- | --- |
| `q6` | everything in VRAM | Vulkan1 0-20, Vulkan0 21-39 + output (the fast row above) |
| `q6 -Mtp` | MTP off, everything in VRAM | as `q6` |
| `q6 -Devices Vulkan0,Vulkan1` | everything in VRAM | Vulkan0 0-19, Vulkan1 20-39 + output (4935 / 4853) |
| `q4` | everything in VRAM | Vulkan1 0-21, Vulkan0 22-39 + output |
| `q4 -Mtp` | everything in VRAM, MTP | Vulkan1 0-22, Vulkan0 23-39 + output + MTP |
| `q6 -Ctx 262144` | KV in RAM | Vulkan1 0-20 |
| `q6 -Ctx 1048576` | 4 expert layers in RAM | Vulkan0 0-18, Vulkan1 19-39 + output |

The Q4 split changed (22 or 23 layers on the first card instead of 21); back to back on 12-14:

| Q4 | 8K | 64K | MTP drafts accepted 8K / 64K |
| --- | ---: | ---: | --- |
| D168, 22 layers first | 4917 / 110, 4876 / 107 | 4762 / 102, 4750 / 104 | |
| `-ts 21,21` | 4848 / 110 | 4795 / 105 | |
| D168 MTP, 23 layers first | 4746 / 143, 4856 / 147 | 4676 / 142, 4698 / 142 | 74/106, 146/216 |
| MTP `-ts 21,21` | 4847 / 140 | 4792 / 150 | 72/109, 153/204 |

Prompt reading is within the run-to-run spread. The accepted drafts depend on the split and repeat
exactly for each split (the last bits of a fused add + RMS norm differ at the card boundary, so near
ties in one synthetic prompt flip); decode follows them in both directions.

Qwen3.8 keeps its free-memory split; its peaks were 10.1 / 10.6 GB (13.0 GB with MTP), far from either
limit.

## Qwen3.8 decode after the desktop left the cards: the keepalive gets its own queue

Qwen3.8 Q4_K_M, 2 cards, without MTP, 64K prompt: 29.4-30.9 t/s in 11 runs on 12-12 and 12-13,
26.2-27.9 on 12-14 once the remote desktop rendered on the CPU. 8K and one card were not affected.

Cause. The H2 cross-device path (D165, `vk_backend_buffers.inc`) submits the second card's graph while the
first card still computes, behind a wait on a timeline semaphore. The D146 keepalive submitted its fill to the
same compute queue, so the fill waited behind that graph and the second card got no work for the whole stage of
the first card (14 ms per token at 8K, 16 ms at 64K): it ran its graph cold (D145/D146). Until 12-14 the desktop
ran on exactly that card and kept it awake. Evidence:

- `GGML_SCHED_SPLIT_TIMING` with log timestamps (`split_gaps.py`): the host submits both graphs in 0.2 ms per
  token; the rest is waiting for the cards (28.2 ms at 8K, 34.8 ms at 64K).
- `GGML_VK_PERF_LOGGER` (`perf_by_ctx.py`, H2 is off under the logger): kernel time 29.1 ms at 8K, 33.0 ms at 64K
  (FA +3.7 ms, linear in the key length: 259 us per layer at 64K, 128 us on one card at 31K). The token took
  6.6 ms longer at 64K, so about 2.7 ms per token at 64K were outside the kernels.
- `GGML_VK_ASYNC_XDEV=0` (H2 off): 64K 30.48 against 27.21; `GGML_VK_ASYNC_HOST_INPUT=0` (H1 off) 26.62;
  `GGML_VK_ASYNC_XDEV_SPIN=1` 27.12 (not the relay thread's wake-up).
- Qwen4 Q4 still gains from H2 (110.5 / 105.9 against 106.0 / 102.4): its stage is about 4.5 ms.

Fix (`vk_device.inc`, `vk_keepalive.inc`): a second queue of the compute family, used only by the keepalive;
`GGML_VK_KEEPALIVE_QUEUE=0` keeps it on the compute queue. Measured 12-14 (x8 card first, adjacent runs, answers
unchanged: the same accepted drafts, Qwen4 4/4):

| Lane | Old keepalive (compute queue) | Own queue |
| --- | ---: | ---: |
| Qwen3.8 none, `-ts 14419,13884`, 8K / 64K | 35.00 / 27.11 | 34.98 / 30.65, 30.63 |
| Qwen3.8 MTP n3 + ngram, 8K / 64K | 46.42 / 57.81 | 53.44 / 62.26 |
| Qwen4 Q4 none, `-ts 21,21` | 110.47 / 105.62 | 110.65 / 107.01 |
| Qwen4 Q4 MTP n2, `-ts 23,19` | 144.96 / 140.62 | 146.81 / 142.46 |

Prompt reading is unchanged. The first Qwen4 run after Qwen3.8 runs read prompts at 1071-1203 / 2085-2344 t/s
with either keepalive: the 11 GB PLE table (CPU, mmap) was out of the file cache; the next run was normal.

Ruled out on the way (12-14): the code since 12-13 (the README binary 36d347520 rebuilt in a separate worktree
gave the same), D167 (`LLAMA_OUTPUT_F32ACC=0`), D165 H4 (`GGML_VK_GRAPH_REPLAY_MIN_NODES=0`), ngram-mod, the
keepalive period (50 us) and a keepalive that writes 1 or 16 MiB, PCIe ASPM, `EnableUlps=0` with
`PP_GPUPowerDownEnabled=0` (kept at 0 after a full reboot, no change), Radeon Software, RAM speed (3933). The
Radeon undervolt resets on a reboot: without it 64K decode was 26.2 and prompt reading ~1460 instead of 27.4 / 1541.

Details of the investigation, in the order measured:
  - 8K is not affected once the split is the same: with `-ts 14419,13884` (the 12-13 split, the desktop
    took 515 MiB of Vulkan0 then) 34.79-34.90 against 34.9. With the D168 split `14419,14419` the text
    differs at the card boundary and ngram-mod drafts 36 tokens of which 1 is accepted: 29.4-31.9.
  - One card is not affected: IQ4_XS on Vulkan1 37.21 / 34.94 (8K / 31K), on Vulkan0 37.17 / 34.88,
    README 37.31 / 34.80. The 31K single-card run reads as much KV per card and token as 2 cards at 64K.
  - Not the code: the 12-13 README binary (36d347520, built again in a separate worktree) gives the same
    today, 64K 27.48 / 26.69 (x8 / x4 card first) against 27.01 / 26.81 for the current binary. Earlier:
    `LLAMA_OUTPUT_F32ACC=0` (D167) 26.50, `GGML_VK_GRAPH_REPLAY_MIN_NODES=0` (D165 H4) 26.48. The server
    log of the 12-13 run matches today's line by line (buffers, input layer on the first card, keepalive
    200 us / 50 ms); only the free memory of the desktop card differs (14904 against 15419 MiB).
  - Not memory: peaks 10.2-10.5 GB dedicated per card, shared 0.6-1.1 GB (pinned host buffers) as on 12-13.
  - Per token at 64K: 32.6 ms on 12-13, 36.4 ms now; at 8K 28.7 ms on both days. Prefill at 64K is the same
    (1545 / 1522 t/s).
  - The Vulkan order of the cards swapped after the device restart (`pcie_probe_chris.exe`): on 12-12 and
    12-13 Vulkan0 = bus 47 (x4, 7.2 GB/s), Vulkan1 = bus 50 (x8, 14.4 GB/s); now Vulkan0 = bus 50,
    Vulkan1 = bus 47. The x8 card first is about 1 t/s faster at 64K (27.0-27.9 against 26.4-26.8), but
    does not explain the drop.
  - Not Radeon Software: with `RadeonSoftware`, `AMDRSSrcExt` and `cncmd` closed 27.01.
  - `EnableUlps=0`, `PP_GPUPowerDownEnabled=0` (set 12-14, applied by restarting both devices with
    `pnputil /restart-device`, not by a reboot): 64K 27.92 (x8 first) / 26.41 (x4 first), no clear change.
  - Not ngram-mod (`-NoNgram` 26.76), not the keepalive period (50 us 26.19), not a keepalive that writes
    1 or 16 MiB each time (26.58 / 26.51), not PCIe ASPM off in the power plan (27.42).
  - The power state of a card that idles about 16-18 ms per token: the previous Windows had `EnableUlps=0`,
    `PP_GPUPowerDownEnabled=0` (D145). `build_logs/d168-power/set_amd_power.ps1` sets both (administrator,
    then reboot); after the reboot at 13:10 64K was 26.28 / 25.83 / 26.20 (undervolt lost), so not this.
- During the 12-14 runs a Palworld dedicated server ran on the CPU (0.1-0.5 cores, bursts of 3.5-7.3
  cores when an instance starts, two instances at 11:51), and Radeon Software started its services
  (`AMDRSServ`, `AMDRSSrcExt`) the second llama-server started.

## 2026-12-20: ubatch 4096 on Q6 and `-ts 22,20`, under the current plan

Two items of [DEFERRED.md](../../../DEFERRED.md) §3, both closed. Stock voltage, two cards, the answers
harness of D162 at L3 (64K prompt, 98K context), `build_logs/d165-decode/readme_run.ps1`.

| Run | `-ub` | `-ts` | prompt t/s | decode t/s | VRAM peak, MiB per card | answers |
| --- | ---: | --- | ---: | ---: | --- | --- |
| Q6, plan | 1024 | plan | 4867 | 94.0 | 15933 / 15085 | 2/2 |
| Q6, plan with ub 4096 | 4096 | plan | 1085 | 57.0 | 16074 | 2/2 |
| Q4 + MTP, plan | 1024 | 22,20 (the plan's own pick) | 4905 | 131.1 | 13046 / 12934 | 2/2 |
| Q4 + MTP, fixed | 1024 | 23,19 | 4724 | 131.9 | - | 2/2 |

- **ub 4096 on Q6: rejected.** The Q6 plan fills the cards at ub 1024. The bigger prompt buffer pushes
  one card past its VRAM (peak 16074 MiB): the driver pages and the prompt reads 4.5 times slower. The
  plan stays at ub 1024.
- **`-ts 22,20`: no longer a separate question.** The current Q4 + MTP plan picks 22,20 itself and reads
  4905 t/s at 64K, above the old one-run 4658 (D169 §9). The fixed 23,19 is 4% slower on the prompt and
  equal on decode.
