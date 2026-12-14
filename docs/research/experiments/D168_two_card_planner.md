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

## Open

- Qwen3.8 Q4_K_M, 2 cards, without MTP wrote 29.4-31.9 / 26.2-26.5 t/s (8K / 64K) on 12-14 against
  34.9 / 30.6 on 12-13; prompt reading and Qwen3.8 MTP (47.0 / 59.2 against 48.1 / 53.1) did not
  drop. Not the code since 12-13: `LLAMA_OUTPUT_F32ACC=0` (D167) gave 31.7 / 26.5,
  `GGML_VK_GRAPH_REPLAY_MIN_NODES=0` (D165 H4) 31.9 / 26.5. A ~10% lower memory bandwidth would fit
  (Qwen3.8 decode reads 16 GB per token, Qwen4 Q4 2.5 GB and lost 0-3%): the memory clock without a
  desktop on the cards, or heat after an hour of runs. To check with a cold machine and with the
  desktop back on a card.
- A Palworld dedicated server ran on the CPU during all 12-14 runs.
