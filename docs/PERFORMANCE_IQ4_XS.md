# Qwen3.8-27B UD-IQ4_XS performance (Windows ROCm, 2026-12-03)

Results for `models/Qwen3.8-27B-UD-IQ4_XS.gguf` (Unsloth UD, 13.37 GB). It is
about 2 GB smaller than `UD-Q4_K_M` and runs at the same speed or slightly
faster. The main tables in [README.md](../README.md#windows-results-2026-12-03-vulkan-2026-12-02-rocm)
and [PERFORMANCE.md](../PERFORMANCE.md) therefore also hold for this model.
Unlike Q4_K_M, IQ4_XS also fits on a single 16 GB card.

Machine and build: Windows 11, Ryzen 7 7700, two RX 9070 XT 16 GB, Adrenalin
26.11.2, `build-rocm102` (ROCm 10.2 pip SDK, `b9529-fecd013bc`). The lane
contract is the same as in README: `bench2` L1/L2/L3 (7,901 / 30,609 / 64,287
prompt tokens, context 16K / 48K / 96K), `b8192/ub1024`, FlashAttention, one
slot, cold prompt, `--no-warmup`, seed 42, temperature 0.2, top-p 0.9, one run
per cell. The runtime profile is `GGML_SCHED_PIPELINE_COPIES=2`,
`GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024` and 8 threads. MTP rows add
`LLAMA_SPEC_PREFILL_WINDOW=320` with `--spec-draft-n-max 3`.

## Two GPUs (`-dev ROCm1,ROCm0 -sm layer -ts 1,1`), KV `f8_e4m3`

| Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | ---: | ---: | ---: | ---: |
| L1 | none | 1961.55 | 30.07 | 15.450 | - |
| L1 | MTP n3 | 1761.77 | 52.48 | 18.487 | 79/144 (54.9%) |
| L2 | none | 1876.09 | 28.81 | 10.159 | - |
| L2 | MTP n3 | 1815.75 | 57.54 | 12.015 | 170/253 (67.2%) |
| L3 | none | 1622.15 | 27.39 | 5.227 | - |
| L3 | MTP n3 | 1564.36 | 56.67 | 5.613 | 173/245 (70.6%) |

Compared with UD-Q4_K_M on the same machine, prompt throughput is 2..3% lower
and spec-none decode is about 5% higher. The MTP rows mostly follow acceptance.
The fixed long-context answer checks passed 6/6 with MTP.

## One GPU (`-dev ROCm0`), KV `q4_0`

This is the configuration for 16 GB cards. With `-fit off`, the model and KV
cache must fit in VRAM. Otherwise the driver moves part of them to system memory
(prompt cost rises from about 1 ms to 6..12 ms per token), and those runs are
not valid.

| Lane | Context | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance | VRAM free |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| L1 | 16K | none | 1140.85 | 31.58 | 11.659 | - | 1112 MiB |
| L1 | 16K | MTP n3 | 1095.27 | 56.07 | 13.478 | 81/136 (59.6%) | 0 MiB |
| L2 | 48K | none | 971.76 | 28.99 | 6.348 | - | 36 MiB |
| L2 | 48K | MTP n3 | does not fit | | | | |
| L3 | 96K | none / MTP | does not fit | | | | |

Decode on one card matches the dual-GPU lane, and MTP reaches 56 tok/s. The
second card mainly helps prompt processing (about 1.7x through the layer
pipeline) and the context size. On a single 16 GB card the practical limits are
about 48K context without speculation and 16K with MTP.

Artifacts: `build_logs/d147-iq4xs/` (`runs/`, `single/`, `answers-rocm-mtp2/`).
