# D156: Qwen4 PLE table read from disk instead of RAM

Date: 2026-12-06. Model: Qwen4-35B-A3B UD-Q4_K_M, Vulkan, two GPUs (`Vulkan2,Vulkan1`),
KV f16, b8192 / ub1024, level L3 (64,262-token prompt), `qm_run.ps1`, one run per point.

## Question

The PLE table (`per_layer_token_embd`, shard 2, 10.7 GB IQ4_NL) normally sits in RAM.
How much speed is lost if it is read from the NVMe disk on demand?

## Method

- `ple-ram`: default load (mmap, whole-file prefetch, the D147 re-warm of CPU ranges).
- `ple-disk-cold`: shard 2 copied with `robocopy /J` (unbuffered, so not in the file cache),
  shard 1 hard-linked; `LLAMA_NO_MMAP_PREFETCH=1` (new diagnostic switch in
  `src/llama-model.cpp`) and `LLAMA_NO_PREFETCH_KEPT=1`. Table pages come from disk on fault.
- `ple-disk-2nd`: same files again. The 22 GB shard 1 load evicts the cached table pages,
  so this run also reads from disk - the realistic "not enough RAM" case.
- Sampler: process working set and `PhysicalDisk Disk Read Bytes/sec` every 0.5 s
  (`build_logs/d156-ple-disk/run.ps1`, CSVs next to it).

## Results

| Variant | Prefill t/s | Prompt time | Decode t/s | Disk read during prefill |
|---|---:|---:|---:|---:|
| ple-ram | 4777 | 13.5 s | 85.3 | ~0 |
| ple-disk-cold | 1895 | 33.9 s | 76.7 | 250-420 MB/s |
| ple-disk-2nd | 2046 | 31.4 s | 73.8 | 190-330 MB/s |

- Prefill drops 2.3-2.5x (+18-20 s on L3); decode about -10-13%.
- The working set grows by only ~0.85 GB during the L3 prompt: that is the part of the
  table this prompt touches. The disk reads several GB for it (fault read-ahead clusters),
  at only ~300 MB/s: faults are synchronous on 8 CPU threads, so queue depth is low and the
  NVMe is latency-bound, not bandwidth-bound.

## Conclusions and options

- Plain mmap from disk is not viable for prefill; it is acceptable only for chat-length decode.
- The touched set is small (~1 GB for L3, synthetic prompt). Possible fixes if needed:
  async prefetch of the next ubatch's PLE rows with high queue depth, unbuffered reads of just
  the needed rows, or a ~1-2 GB RAM cache of hot rows. None implemented.

## Fix: prefetch of the gathered rows (accepted, opt-in)

`llm_graph_input_ple::set_input` already computes every PLE row of the ubatch on the host.
It now hands the OS the pages of those rows in one `PrefetchVirtualMemory` call
(`llama_prefetch_memory`, `src/llama-mmap.cpp`; `posix_madvise WILLNEED` elsewhere), so the
reads run at high queue depth and without fault read-ahead.

Switch: `LLAMA_PLE_STREAM=1` = no map-time prefetch, no D147 re-warm, row prefetch on.
(`LLAMA_PLE_PREFETCH=1` enables only the row prefetch; `LLAMA_NO_MMAP_PREFETCH=1` only drops
the map-time prefetch.) Default behaviour is unchanged (Q4 L1 default check: 4901 / 90.0).

Q4, L3, same method as above:

| Variant | Prefill t/s | Decode t/s | Disk read during prefill |
|---|---:|---:|---:|
| table in RAM | 4777 | 85.3 | ~0 |
| disk, page faults | 1895-2046 | 74-77 | 250-420 MB/s, several GB |
| disk + row prefetch | **4395-4424** | 83.8-84.3 | 30-100 MB/s, ~0.8 GB |

Full Q6 (both original `UD-Q6_K_XL` shards, PLE q8_0 20.3 GB on disk), KV f8, 6/6 answers each:

| Backend | L1 | L2 | L3 | Note |
|---|---|---|---|---|
| Vulkan | 3732-3845 / 83-87 | 4375-4402 / 78-81 | 4490-4499 / 80-82 | `LLAMA_NO_INPUT_OFFLOAD=1`, all on GPU |
| ROCm, experts mapped | 2881 / 72.6 | 3301 / 71.9 | 3351 / 69.6 | `-ts 20,22 -ot blk\.0\.ffn_.*_exps=CPU`, mmap |
| ROCm, experts pinned | 3475 / 73.3 | 3778 / 72.3 | 3782 / 69.9 | same, offloaded experts in `ROCm_Host` |
| Vulkan MTP n2, 16K server | 3940 / 104.1 | - | - | acceptance 69/115 |
| Vulkan hybrid (PLE IQ4_NL in RAM, D154) | 4489 / 89 | 4801 / 80 | 4748 / 82 | for comparison |

Full Q6 costs Vulkan 5-14% prefill against the hybrid and gives full Q6 quality (D155: the
hybrid has KLD 0.030 vs full Q6). Minimum free physical memory during the Vulkan run: 2.6 GB
(the standby cache fills up and stays reclaimable).

ROCm fix: the first ROCm run was slow because the blk.0 experts stayed file-mapped; the fast
pinned upload path of D153 needed `--no-mmap`, which would also pull the 20 GB table into RAM.
`src/llama-model-loader.cpp` now keeps tensors named `*_exps` in the device host buffer
(pinned, `ROCm_Host`, 630 MiB here) even with mmap when `LLAMA_PLE_STREAM=1`
(or `LLAMA_PIN_CPU_EXPERTS=1`; `=0` turns it off). The PLE table stays `CPU_Mapped`. ROCm
now reaches 3475-3782, 13-16% below the hybrid (3984-4051) and 9-19% below Vulkan.

MTP: with full Q6 the MTP head does not fit at 49K/98K contexts (both cards at 0 MiB free,
prefill 300-470 t/s). Offloading one or two expert layers (`blk.39`, `blk.(0|39)`) only
partly helped (L1 1700-2060) and slowed the non-MTP path. At a 16K context it fits
(3940 / 104.1). Recommendation: MTP with Q6 only for short contexts; otherwise run without.

## Limits

- One run per point; synthetic bench prompt (repetitive vocabulary, so fewer distinct rows
  than real text); one NVMe drive.
- On HDD or SATA SSDs the row prefetch has far less bandwidth and IOPS; not measured.
