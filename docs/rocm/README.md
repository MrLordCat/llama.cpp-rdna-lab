# The ROCm backend from inside

The ROCm backend is built from `ggml/src/ggml-cuda`: CMake compiles these sources with HIP and Clang through `ggml/src/ggml-hip`. The name of the folder is
historical. The fork has no CUDA build.

- Building it: [docs/build.md](../build.md#rocmhip-on-windows-rdna4-rocm-102-python-sdk-reference)
- What its parts bring and how to turn them off: [docs/HOW_IT_WORKS.md](../HOW_IT_WORKS.md)
- Traps: [docs/LESSONS.md](../LESSONS.md)

## Modules of the runtime

`ggml-cuda.cu` only includes the files of `ggml/src/ggml-cuda/runtime`, in this order. A file may use what an earlier one declares, so the order matters.

| Module | What it does |
| --- | --- |
| `runtime_prelude.inc` | includes, helpers, error handling, shared declarations |
| `runtime_device.inc` | finding and starting the cards, their abilities, streams |
| `runtime_host_io.inc` | results of a graph and its end reach the host through coherent memory (R200) |
| `runtime_buffers.inc` | buffers on the card, in RAM and split ones, transfers |
| `runtime_weights_check.inc` | checksums of the loaded weights (R186) |
| `runtime_compute.inc` | which kernel computes an operation, matrix routes |
| `runtime_expert_feed.inc` | missing experts on their way from RAM or the drive into VRAM (R184) |
| `runtime_expert_cpu.inc` | missing experts of NemoChonk computed on the CPU (R185) |
| `runtime_expert_prompt.inc` | the same for short prompts (R195) |
| `runtime_kv_groups.inc` | attention over groups of KV cells for drafts (R215, R216) |
| `runtime_score.inc` | statistics of logits for `llama-perplexity` (R219) |
| `runtime_backend.inc` | reading, writing and copying tensors |
| `runtime_graph.inc` | running a graph, replay, fusions, synchronisation. Includes `runtime_decode_rows.inc` (fusions for 1 to 8 rows, R199) and `runtime_expert_pool.inc` (one pool of cached experts, R198) |
| `runtime_kv_stream.inc` | a KV in RAM that comes in pieces while the card computes (R220) |
| `runtime_device_api.inc` | the public interface of a device |
| `runtime_registry.inc` | registration and exported functions |

They are one translation unit on purpose: symbols stay internal and the compiler can inline across them. Splitting it into separate `.cu` files would have to be measured.

## Kernels of this fork

| File | For |
| --- | --- |
| `fattn-prompt.cu` | attention of many tokens over an f8 KV (R222) |
| `dense-prompt.cu`, `prompt-mma.cuh` | weights of a dense model in prompts, with f16 activations (R196, R223) |
| `moe-prompt.cu`, `hc-prompt.cu` | experts and hyper-connections of Qwen4 in prompts (R196) |
| `moe-decode.cu` | a MoE layer in two launches while writing (R199) |
| `latent-moe.cu`, `latent-moe-cpu.cpp` | the experts of NemoChonk, the same arithmetic on the card and the CPU (R185) |
| `kv-groups.cu`, `kv-groups-cpu.cpp` | groups of KV cells (R215) |
| `kv-pack.cu`, `kv-pack-cpu.cpp` | f8 KV packed without loss for the link (R221) |
| `mmvq-grid.cuh` | weights under four bits times 1 to 4 tokens (R224) |
| `xchg.cu` | two cards that compute halves of one layer (R191) |

The notes are in [docs/research/experiments/](../research/experiments/).

## MSVC headers

HIP headers have clashed with the `<cmath>` of newer MSVC versions. CMake therefore looks for an installed 14.44 toolset, uses its headers first and warns if there is none.
`GGML_HIP_MSVC_COMPAT_DIR` names one outside the usual Visual Studio folders.

## After a change

Build with `pwsh -NoProfile -File scripts/lab/build.ps1 -Profile rocm`, test the operation with `test-backend-ops -o <OP>` and run `python -I scripts/lab/lab.py gate rocm` once before the
commit. Measure reading and writing separately: a route that helps wide prompt batches can slow down the small ones.
