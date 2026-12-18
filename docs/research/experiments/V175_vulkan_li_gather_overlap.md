# V175: Vulkan G5 could read indices its own output had overwritten

Date: 2026-12-18. Backend: Vulkan (`build-vulkan-gcc16`). The ROCm side of the same fusion is R172 section 4y.

## Finding

D165 G5 (`ggml_vk_find_li_gather`, `vk_backend_execution.inc`) lets the qwen4exp lightning indexer read its keys as
q8_0 cache rows through the indices of the GET_ROWS that gathered them, and skips that GET_ROWS. One condition is
that no node from the GET_ROWS to the indexer writes the rows or the indices. The loop stopped before the indexer
itself (`j < i`).

ggml-alloc does not know that the indexer now reads the indices. With one scheduler copy the indices are the
scheduler's input copy, without the INPUT flag, so the allocator frees them after their last reader in the graph,
the GET_ROWS. The indexer of the last indexer layer of a split (19 on Vulkan1, 39 on Vulkan0) can then get its
output allocated over the indices. Its workgroups write scores where other workgroups still read indices.

The ROCm port of G5 hit this as a memory fault at the end of every 64K prompt (R172 section 4y). On Vulkan a
counter showed the overlap on `indexer_score-19` and `indexer_score-39`, in decode graphs only and in a few graph
evaluations per run. In decode each workgroup reads its own tile of indices before it writes the same tile, so the
overlap is usually harmless, but not always:

| L3, Qwen4 Q4, two cards, same session | decode t/s | first response hash |
| --- | ---: | --- |
| old bound, earlier run | 101.29 | `53427b32` |
| old bound | 100.92 | **`4f1ffd69`** |
| `j <= i` (with the counter) | 100.64 | `53427b32` |
| `j <= i` | 100.53 | `53427b32` |
| `j <= i` | 100.28 | `53427b32` |

One of the two runs with the old bound answered differently. Every run with the fix gave the record hash. L1 with
the fix: answers 2/2, hashes `84148edf,e8f95fda,745da65c`.

## Change

The overlap check now runs up to and including the indexer (`j <= i`). The indexer of an affected layer then keeps
its GET_ROWS in that graph, and the other layers still read through the indices. The decode difference
(about -0.6%) is within the run-to-run spread of these runs.

## Status

Fixed locally. The G5 code with the old bound is on `origin/master` (D165), so the fix is a candidate for a
separate Vulkan push, as V174 was.
