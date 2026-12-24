# R186: loaded weights are checked and repaired (ROCm, 2026-12-24)

## Status

| | |
| --- | --- |
| State | done, 2026-12-24, on by default on ROCm (`LLAMA_WEIGHTS_CHECK=0` turns it off) |
| Result | after loading, every MiB of the model is compared with a checksum; a damaged one is read from the drive again before the server is ready |
| Cost | 0.2 s (Qwen3.8), 1.2 s (Qwen4 Q4), 2.2 s (Q6); once per model file 5-20 s to make the checksums |
| NemoChonk | 8.3 s, but the first request starts after 3.3 s instead of 14.4: the check brings the disk layers into RAM |

Related: [R185](R185_experts_on_the_cpu.md), section 5 (about one start in ten computed slightly other numbers),
[lessons](../../LESSONS.md) ("RAM flips bits").
Harness (git-ignored, `build_logs/nemochonk/`): `wctest.py`, `lpcheck.py`.

## 1. How it works

- **The reference** is one 64-bit sum per MiB of every tensor. It is made at the first start from the model file, read past the
  file cache, because a page there can be damaged as well. It is kept next to the model as `<model>.sums` (about 8 KB per GB), or in the
  temp directory if the model's directory cannot be written. A new size or date of the model file makes it anew.
- **The check** makes the same sums where the weights lie: on the card for VRAM, by 8 CPU threads for pinned memory and for the parts
  that stay mapped (the disk layers of NemoChonk, Qwen4's PLE table). Q3_K tensors that the card stores padded are copied back and summed on
  the CPU (none of the models here has any, so this path is not tested).
- The sum is that of the 32-bit words, each times an odd number that depends on its place. One or two flipped bits in a MiB always change
  it, and card and CPU can add in any order.
- **A block that differs** is read from the drive and written again, up to five times. The log names the tensor and the
  wrong bits. A page of the file cache is replaced by a private copy for this process, the file is never written.
- If a fresh read of the drive agrees with the loaded weights and not with the reference, the reference was wrong and is corrected.
- If a block stays damaged, loading fails with a message. A bench then stops before its first request.
- Mapped parts larger than three quarters of the free RAM are not checked: they are read as needed and would only push each other out.

`lab agent` writes the result of the check into its summary.

## 2. Tests

`LLAMA_WEIGHTS_CHECK_FAULT=N` flips one bit in N random places after loading.

| Model | flipped bits | found and repaired | logprobs of a short answer |
| --- | ---: | ---: | --- |
| NemoChonk (VRAM, pinned RAM, disk layers) | 12 + 40 | all, two of them in the same MiB | equal to the reference |
| Qwen3.8 Q4_K_M | 6 | 6 | equal |
| Qwen4 Q4 (with the PLE table) | 6 | 6 | equal |
| Qwen4 Q6 (with the PLE table) | 6 | 6 | equal |

A changed sum in the stored file was corrected, a cut file was made again (Qwen3.8).

## 3. Speed

NemoChonk, `lab lane readme-nemochonk --levels 3`, one run each:

| | with the check | without |
| --- | ---: | ---: |
| First request after the start (447 tokens) | 3.3 s | 14.4 s |
| First long prompt, 53K tokens | 2479 t/s | 1872 t/s |
| Whole run with loading | 122 s | 131 s |

## Open

- It is not proven yet that damaged loads caused the odd starts of R185. From now on the server log tells: search the logs for "wrong bit".
- Memory that is damaged later, while the server runs, is not found.
- Vulkan: the card does not sum there, so the check is off; `LLAMA_WEIGHTS_CHECK=1` copies the weights back (not tested).
