# Canonical Benchmark Recent Runs

Автоматически обновляется `scripts/agent_workload_bench.py`.
Содержит последние прогоны с метриками, полезными для быстрого сравнения.

Retention: `2026-07-01` and newer; latest 80 rows from `BENCH_RUNS.csv`.

| Timestamp | Scope | Backend | Label | Model | Ctx | Batch/UBatch | KV | Spec | TPS | Prompt tok/s | Decode tok/s | Errors |
|---|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
| 2026-10-12T09:48:14+03:00 | cold-first | rocm | d143-output-normal-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4569 | 1756.4239 | 22.6395 | 0 |
| 2026-10-12T09:47:27+03:00 | cold-first | rocm | d143-output-control-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.3969 | 1753.0096 | 22.286 | 0 |
| 2026-10-12T09:46:40+03:00 | cold-first | rocm | d143-output-batch | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.3366 | 1716.8839 | 22.6396 | 0 |
| 2026-10-12T09:45:53+03:00 | cold-first | rocm | d143-output-control-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4697 | 1759.8586 | 22.657 | 0 |
| 2026-10-12T09:45:06+03:00 | cold-first | rocm | d143-output-normal-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4901 | 1767.0741 | 22.648 | 0 |
| 2026-10-12T09:29:44+03:00 | cold-first | rocm | d143-batch-normal-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.439 | 1753.5875 | 22.573 | 0 |
| 2026-10-12T09:28:57+03:00 | cold-first | rocm | d143-batch-control-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.0232 | 1615.364 | 22.6792 | 0 |
| 2026-10-12T09:28:09+03:00 | cold-first | rocm | d143-batch-batch | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 7.8858 | 1577.2345 | 22.5638 | 0 |
| 2026-10-12T09:27:20+03:00 | cold-first | rocm | d143-batch-control-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.039 | 1623.256 | 22.6041 | 0 |
| 2026-10-12T09:26:32+03:00 | cold-first | rocm | d143-batch-normal-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4569 | 1767.2821 | 22.4088 | 0 |
| 2026-10-09T10:04:40+03:00 | cold-first | rocm | d143-graph-repeat-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 7.3552 | 1649.3288 | 17.5217 | 0 |
| 2026-10-09T10:03:49+03:00 | cold-first | rocm | d143-graph-repeat-graph | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 4.6984 | 832.5845 | 17.6789 | 0 |
| 2026-10-09T10:02:37+03:00 | cold-first | rocm | d143-graph-repeat-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 7.3949 | 1618.6703 | 18.2324 | 0 |
| 2026-10-09T09:57:26+03:00 | cold-first | rocm | d143-graph-control-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 6.839 | 1506.9396 | 16.7 | 0 |
| 2026-10-09T09:56:31+03:00 | cold-first | rocm | d143-graph-graph-wide | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 4.8115 | 855.6185 | 17.9306 | 0 |
| 2026-10-09T09:55:20+03:00 | cold-first | rocm | d143-graph-control-mid | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 7.375 | 1626.1842 | 17.9908 | 0 |
| 2026-10-09T09:54:28+03:00 | cold-first | rocm | d143-graph-node-wide | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 5.1181 | 933.3946 | 17.8597 | 0 |
| 2026-10-09T09:53:21+03:00 | cold-first | rocm | d143-graph-control-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 7.3669 | 1653.7853 | 17.523 | 0 |
| 2026-10-05T20:54:54+03:00 | cold-first | rocm | d143-sync-repeat-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.5092 | 1769.9057 | 22.7229 | 0 |
| 2026-10-05T20:54:10+03:00 | cold-first | rocm | d143-sync-repeat-fp16-sync | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 6.4129 | 1162.6387 | 22.7135 | 0 |
| 2026-10-05T20:53:16+03:00 | cold-first | rocm | d143-sync-repeat-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.6015 | 1792.7215 | 22.8925 | 0 |
| 2026-10-05T20:48:44+03:00 | cold-first | rocm | d143-sync-control-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.3126 | 1707.2322 | 22.6815 | 0 |
| 2026-10-05T20:47:56+03:00 | cold-first | rocm | d143-sync-fp8-wide | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 5.1883 | 947.6895 | 18.0342 | 0 |
| 2026-10-05T20:46:51+03:00 | cold-first | rocm | d143-sync-fp16-sync | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 5.2626 | 954.0171 | 18.6426 | 0 |
| 2026-10-05T20:45:46+03:00 | cold-first | rocm | d143-sync-control-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 7.4439 | 1647.1154 | 18.0681 | 0 |
| 2026-10-05T20:33:05+03:00 | cold-first | rocm | d143-phase-control-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 6.8522 | 1535.496 | 16.339 | 0 |
| 2026-10-05T20:32:11+03:00 | cold-first | rocm | d143-phase-untraced-wide | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 5.5805 | 1075.8749 | 17.1642 | 0 |
| 2026-10-05T20:31:09+03:00 | cold-first | rocm | d143-phase-phase-wide | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 6.0569 | 1096.2806 | 21.5437 | 0 |
| 2026-10-05T20:30:12+03:00 | cold-first | rocm | d143-phase-control-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.3656 | 1735.5199 | 22.4372 | 0 |
| 2026-10-05T19:44:29+03:00 | cold-first | rocm | d143-model-hash-eager-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4704 | 1754.6675 | 22.7752 | 0 |
| 2026-10-05T19:43:44+03:00 | cold-first | rocm | d143-model-hash-ffn-gate-up | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 6.3706 | 1152.1782 | 22.7033 | 0 |
| 2026-10-05T19:42:49+03:00 | cold-first | rocm | d143-model-hash-eager-mid | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.5233 | 1772.5213 | 22.7678 | 0 |
| 2026-10-05T19:42:04+03:00 | cold-first | rocm | d143-model-hash-single-ffn | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4647 | 1747.2653 | 22.8974 | 0 |
| 2026-10-05T19:41:20+03:00 | cold-first | rocm | d143-model-hash-eager-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.5451 | 1774.1149 | 22.8895 | 0 |
| 2026-10-05T19:35:58+03:00 | cold-first | rocm | d143-model-normal-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.5171 | 1764.8927 | 22.8888 | 0 |
| 2026-10-05T19:35:13+03:00 | cold-first | rocm | d143-model-eager-after | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4788 | 1757.3194 | 22.778 | 0 |
| 2026-10-05T19:34:28+03:00 | cold-first | rocm | d143-model-ffn-gate-up | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 6.372 | 1151.5185 | 22.754 | 0 |
| 2026-10-05T19:33:33+03:00 | cold-first | rocm | d143-model-eager-mid | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.5319 | 1769.3601 | 22.8974 | 0 |
| 2026-10-05T19:32:48+03:00 | cold-first | rocm | d143-model-single-ffn | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.4361 | 1745.0215 | 22.739 | 0 |
| 2026-10-05T19:32:03+03:00 | cold-first | rocm | d143-model-eager-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.5532 | 1776.3552 | 22.8993 | 0 |
| 2026-10-05T19:31:18+03:00 | cold-first | rocm | d143-model-normal-before | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | q8_0/q8_0 | none | 8.5818 | 1779.3675 | 23.0388 | 0 |
| 2026-09-27 12:32:20 | autotune | rocm | rocm-qwen3-8-27b-ud-q4-k-m-l0-b8192-u1024-f8_e4m3-none | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | 8192/1024 | f8_e4m3/f8_e4m3 | none | 12.52 | 1314 | 30.88 | 0 |
| 2026-09-27 12:31:22 | autotune | vk | vk-qwen3-8-27b-ud-q4-k-m-l0-b8192-u1024-f8_e4m3-none | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | 8192/1024 | f8_e4m3/f8_e4m3 | none | 2.219 | 149 | 31.53 | 0 |
| 2026-09-27 10:10:06 | autotune | rocm | rocm-qwen3-8-27b-ud-q4-k-m-l0-b8192-u1024-f8_e4m3-none | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | 8192/1024 | f8_e4m3/f8_e4m3 | none | 12.49 | 1311 | 30.82 | 0 |
| 2026-09-27 10:03:52 | autotune | vk | vk-repro-old-l3 | Qwen3.8-27B-UD-Q4_K_M.gguf | 98304 | / | f8_e4m3/f8_e4m3 | mtp | 4.72 | 1362 | 36.4 | 0 |
| 2026-09-27 10:02:24 | autotune | vk | vk-repro-user-l3 | Qwen3.8-27B-UD-Q4_K_M.gguf | 98304 | / | f8_e4m3/f8_e4m3 | mtp | 4.726 | 1365 | 36.17 | 0 |
| 2026-09-27 09:59:45 | autotune | vk | vk-qwen3-8-27b-ud-q4-k-m-l3-b8192-u1024-f8_e4m3-mtp-n3 | Qwen3.8-27B-UD-Q4_K_M.gguf | 98304 | 8192/1024 | f8_e4m3/f8_e4m3 | mtp | 4.766 | 1378 | 36.23 | 0 |
| 2026-09-27 09:58:26 | autotune | vk | vk-qwen3-8-27b-ud-q4-k-m-l2-b8192-u1024-f8_e4m3-mtp-n3 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | 8192/1024 | f8_e4m3/f8_e4m3 | mtp | 10.44 | 1636 | 43.98 | 0 |
| 2026-09-26 15:48:04 | autotune | vk | vk-mtp-fixed-l13 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 9.089 | 1408 | 39.86 | 0 |
| 2026-09-26 15:46:55 | autotune | vk | vk-mtp-nohostvis-ts60-l2 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 9.283 | 1412 | 43.4 | 0 |
| 2026-09-26 15:41:40 | autotune | vk | vk-mtp-nohostvis-l13 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 2.137 | 269.9 | 40.05 | 0 |
| 2026-09-26 15:38:58 | autotune | vk | vk-mtp-l1-nohostvis | Qwen3.8-27B-UD-Q4_K_M.gguf | 16384 | / | f8_e4m3/f8_e4m3 | mtp | 14.67 | 1734 | 30.71 | 0 |
| 2026-09-26 15:28:46 | autotune | vk | post-d138-vk-mtp-clean2 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 0.9908 | 121.6 | 38.32 | 0 |
| 2026-09-26 15:13:38 | autotune | vk | post-d138-vk-mtp-final | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 0.9961 | 122.2 | 39.02 | 0 |
| 2026-09-26 15:07:30 | autotune | vk | vk-mtp-l2-nosample | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 10.04 | 1562 | 43.27 | 0 |
| 2026-09-26 15:02:57 | autotune | vk | post-d138-vk-mtp-clean | Qwen3.8-27B-UD-Q4_K_M.gguf | 16384 | / | f8_e4m3/f8_e4m3 | mtp | 14.2 | 1567 | 32.22 | 0 |
| 2026-09-26 15:00:29 | autotune | vk | vk-mtp-ctx48k-clean | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | / | f8_e4m3/f8_e4m3 | mtp | 13.59 | 1378 | 35.34 | 0 |
| 2026-09-26 14:56:57 | autotune | vk | vk-mtp-ctx48k-plain | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | / | f8_e4m3/f8_e4m3 | mtp | 0.931 | 59.97 | 30.05 | 0 |
| 2026-09-26 14:54:15 | autotune | vk | vk-mtp-ts70-ctx48k | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | / | f8_e4m3/f8_e4m3 | mtp | 10.78 | 1005 | 32.63 | 0 |
| 2026-09-26 14:53:30 | autotune | vk | vk-mtp-ts60-ctx48k | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | / | f8_e4m3/f8_e4m3 | mtp | 11.3 | 1109 | 31.07 | 0 |
| 2026-09-26 14:52:04 | autotune | vk | vk-mtp-ctx48k-phase | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | / | f8_e4m3/f8_e4m3 | mtp | 0.9394 | 60.56 | 29.62 | 0 |
| 2026-09-26 14:46:13 | autotune | vk | vk-mtp-l0-ctx32k | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | / | f8_e4m3/f8_e4m3 | mtp | 11.75 | 1197 | 30.31 | 0 |
| 2026-09-26 14:38:32 | autotune | vk | vk-mtp-l1-ctx16k | Qwen3.8-27B-UD-Q4_K_M.gguf | 16384 | / | f8_e4m3/f8_e4m3 | mtp | 13.51 | 1530 | 29.7 | 0 |
| 2026-09-26 14:13:07 | autotune | vk | vk-mtp-nodevhandoff-l0 | Qwen3.8-27B-UD-Q4_K_M.gguf | 8192 | / | f8_e4m3/f8_e4m3 | mtp | 13.49 | 1319 | 37.32 | 0 |
| 2026-09-26 14:01:35 | autotune | vk | post-d138-vk-mtp | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 0.8938 | 109.4 | 38.19 | 0 |
| 2026-09-26 13:53:37 | autotune | vk | post-d138-vk-none | Qwen3.8-27B-UD-Q4_K_M.gguf | 16384 | / | f8_e4m3/f8_e4m3 | none | 12.91 | 1588 | 25.91 | 0 |
| 2026-09-26 13:52:05 | autotune | rocm | post-d138-rocm-mtp | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11.2 | 1799 | 43.75 | 0 |
| 2026-09-26 13:50:27 | autotune | rocm | post-d138-rocm-none | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | none | 9.758 | 1879 | 25.74 | 0 |
| 2026-09-26 13:22:13 | autotune | rocm | d138-mtpnode3-l2 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 10.85 | 1750 | 41.92 | 0 |
| 2026-09-26 13:20:34 | autotune | rocm | d138-mtpnode2-l2 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11 | 1781 | 42.13 | 0 |
| 2026-09-26 13:16:26 | autotune | rocm | d138-mtpnode-l2 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11.28 | 1812 | 44.14 | 0 |
| 2026-09-26 13:14:59 | autotune | rocm | d138-mtpfa-abl | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 8.552 | 2174 | 16.15 | 0 |
| 2026-09-26 13:14:14 | autotune | rocm | d138-mtpfa-ctrl | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11.39 | 1835 | 44.22 | 0 |
| 2026-09-26 12:09:57 | autotune | rocm | d138-sp2-l2-a2 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11.24 | 1810 | 43.59 | 0 |
| 2026-09-26 12:09:20 | autotune | rocm | d138-sp2-l2-e1 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11.06 | 1800 | 41.61 | 0 |
| 2026-09-26 12:08:42 | autotune | rocm | d138-sp2-l2-d1 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 10.82 | 1816 | 37.64 | 0 |
| 2026-09-26 12:08:04 | autotune | rocm | d138-sp2-l2-c1 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 9.193 | 1531 | 32.59 | 0 |
| 2026-09-26 12:07:21 | autotune | rocm | d138-sp2-l2-b1 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11.51 | 1872 | 43.43 | 0 |
| 2026-09-26 12:06:45 | autotune | rocm | d138-sp2-l2-a1 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 11.37 | 1828 | 44.35 | 0 |
| 2026-09-26 11:57:46 | autotune | rocm | d138-sparse-l2-a2 | Qwen3.8-27B-UD-Q4_K_M.gguf | 49152 | / | f8_e4m3/f8_e4m3 | mtp | 9.73 | 1607 | 35.21 | 0 |
