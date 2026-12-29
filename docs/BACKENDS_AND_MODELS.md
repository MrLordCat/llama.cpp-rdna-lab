# Supported Backends, Models and Vision

Current reference as of 2026-12-29. See the [README quick start](../README.md#quick-start)
for build and launch commands and [results](../README.md#results) for
measurement details.

## Backends

| Backend | Role | Status |
| --- | --- | --- |
| ROCm/HIP | The fastest path and the one under active work. The only one for NemoChonk, Muse Glimmer and Qwen3.8 past its VRAM on one card | Supported on Windows with ROCm 10.2; see [build instructions](build.md) and [README results](../README.md#results) |
| Vulkan | Easier to build, Windows and Linux, Qwen4 and Qwen3.8 | Supported; `build.ps1` / `build.sh` build `build-vulkan/bin`; `serve.ps1` / `serve.sh` choose the launch plan |
| CPU | Local fallback, conversion, sanity checks, and tests | Supported |
| RPC transport | Remote devices exposed to the Vulkan client | Transport, not a local compute backend; compiled in the Vulkan profile, not ROCm |

ROCm still builds HIP-compatible kernels from `ggml/src/ggml-cuda`. That is an
internal HIP implementation detail and does not mean that this fork supports
NVIDIA hardware. See [Supported Backends](SUPPORTED_BACKENDS.md).

## Model and Format Matrix

| Model | Preset / role | MTP and backend notes |
| --- | --- | --- |
| Qwen4-35B-A3B (`qwen4exp`) | Main model: `q6` = UD-Q6_K_XL, `q4` = UD-Q4_K_M | NextN MTP works on Vulkan and ROCm with an MTP-enabled GGUF |
| Qwen3.8-27B | Control model: `qwen38` selects UD-Q4_K_M on two cards and UD-IQ4_XS on one card | NextN MTP works on Vulkan and ROCm with an MTP-enabled GGUF |
| NemoChonk Nano 95B-A7B (`nemochonk`) | `nemochonk` = UD-Q4_K_XL: ROCm, one or two 16 GB cards and 64 GB RAM ([R177](research/experiments/R177_nemochonk_rocm.md), [R210](research/experiments/R210_one_card_475k.md)) | MTP with the separate head file (`-Mtp`, [R184](research/experiments/R184_nemochonk_mtp.md)). Vulkan has no plan and was not measured |
| Muse Glimmer 1.5 30B (`muse-glimmer`) | `muse` = UD-Q6_K_XL: ROCm, two 16 GB cards, up to 475K context ([R190](research/experiments/R190_muse_glimmer.md)) | No MTP head exists; ngram-v2 drafts work. Images are not ported. Vulkan has no plan and was not measured |
| Ternary Bonsai 27B (`Ternary-Bonsai-27B-PQ2_0.gguf`) | BitNet loader | CPU and HIP kernels; Vulkan does not implement the fork's `PQ2_0` kernels |

`serve.ps1` takes the ROCm build if there is one, for one card and for two, and the Vulkan build
otherwise or when the cards are named (`-Devices Vulkan1,Vulkan0`). `serve.sh` is for Vulkan.

The scripts enable ngram-v2 drafts by default, except for plans with experts
in RAM and no MTP. MTP is optional: for example, `.\serve.ps1 q4 -Mtp` or
`./serve.sh q4 --mtp`. Only Qwen3.8 on one ROCm card gets it by itself, from 64K of
context on, which is the default there. The scripts turn MTP off and say so where it does not fit or does not pay:
Qwen4 Q6 on two cards, and one card with experts on disk. See the
[detailed results](RESULTS.md#current-tables) for the measured trade-offs.

The runtime source whitelist is limited to the Qwen family, NemoChonk, Muse Glimmer
and BitNet/Ternary Bonsai. Qwen3.5/3.6 benchmark lanes are historical. Other architecture names
may still be recognized by the GGUF metadata layer, but their model
implementations are not compiled. `PQ2_0` is an experimental Prism format,
not conventional `Q2_0` quantization. Historical benchmark evidence is in
[BENCHMARKS.md](../BENCHMARKS.md) and [Q4_K_M_RESULTS.md](../Q4_K_M_RESULTS.md).

## Measurement machine

Since 2026-12-13 the reference machine is AM4 with a Ryzen 7 5800X3D, 64 GB
DDR4 and two RX 9070 XT 16 GB cards, both at PCIe 4.0 x8 since 2026-12-27 (one had x4
before, on another board). Neither card drives a display; Remote Desktop renders on the CPU.
Vulkan numbering can change between boots, so the serve scripts choose the
order and split; see [D168](research/experiments/D168_two_card_planner.md).

## Historical Qwen results

D094 (2026-08-07, `Qwen3.6-27B-Q4_K_M.gguf` and
`Qwen3.6-27B-Q3_K_S_mtp.gguf`, 2x RX 9070 XT) fixed a Vulkan q8_0
vec/mmq numerical divergence versus ROCm: CUDA-style dp4a accumulation,
round-half-away q8_1 quantize, and mmq variant-B math. MTP acceptance
recovered from 0.33 to 0.80+ on 52k-token drafts (target 0.53). Earlier
results are archived in [BENCHMARKS.md](../BENCHMARKS.md) and
[Q4_K_M_RESULTS.md](../Q4_K_M_RESULTS.md).

Qwen3.8 Q4_K_M later became the primary practical model; it shares the qwen35
architecture family with Qwen3.6 and the same MTP/vision paths. The one-copy
ROCm scheduler and bounded Q8 Flash Attention route supported its measured 49K
and 98K lanes. Qwen3.6 Q3_K_S served as a headroom, vision and kernel-research
lane. These are historical model-specific results, not current defaults.

## Vision

Vision requires a compatible `mmproj-*.gguf` projector that matches the text
model. In the GUI, enable Vision and select that projector; the equivalent
server option is `--mmproj <path-to-projector>`. Use `Spec: None` for the
first image request to isolate vision-pipeline issues.
