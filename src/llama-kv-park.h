#pragma once

#include "llama-io.h"
#include "llama-kv-cells.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

// R183: states of a KV cache set aside ("parked") without copying them.
//
// The rows of a parked sequence stay in the KV tensors, only its cells move out of the cache. A block of rows is copied to
// host memory when another sequence is about to write into it (touch), and copied back when the parked state returns
// (unpark). A title or subagent request of an agent so moves a few MiB, not the 5.9 GiB of a 475K chat.
//
// For every block of a parked state at least one of the two holds:
//   vram[b]: the rows are still in the KV tensors
//   host[b]: they have a copy in host memory
// A state that returns keeps its host copies ("clean") until its sequence writes into the block, so two large chats that
// take turns copy each block to the host only once.
class llama_kv_park {
public:
    static constexpr uint32_t BLOCK = 1024; // rows

    // a tensor with one row per cell
    struct row_tensor {
        ggml_tensor * tensor;
        size_t        row_size;
    };

    bool initialized() const { return !tensors.empty(); }
    void init(std::vector<row_tensor> row_tensors, uint32_t n_cells, llama_range_copy_fn copy_fn);

    // cells/head: the cache's own, they keep the positions of seq_id below p_keep (those rows are shared with the parked state)
    void park  (int32_t id, llama_kv_cells & cells, uint32_t & head, llama_seq_id seq_id, llama_pos p_keep);
    // cells/head get the parked state back, whatever they held is dropped
    bool unpark(int32_t id, llama_kv_cells & cells, uint32_t & head);

    bool has  (int32_t id) const { return states.find(id) != states.end(); }
    void drop (int32_t id)       { states.erase(id); }
    void reset(); // the contents of the tensors are gone, and every state with them

    // rows about to be written: call it before the write is submitted
    void touch(const uint32_t * rows, size_t n);
    void touch(const int64_t  * rows, size_t n);
    void touch_range(uint32_t row0, uint32_t row1);

    // R215: the rows before this have not been written since the last call
    uint32_t written_take() { const uint32_t r = written; written = UINT32_MAX; return r; }

    bool busy() const { return !states.empty() || !clean.empty(); }

    // bytes of host memory a state takes once the first n_rows rows of the cache are overwritten; id 0: the clean copies of the active sequence
    size_t size(int32_t id, uint32_t n_rows) const;
    void   clean_drop() { clean.clear(); }

    // for the standard state format
    const llama_kv_cells & cells_get(int32_t id) const { return states.at(id).cells; }
    llama_seq_id           seq_get  (int32_t id) const { return states.at(id).seq_id; }
    void write_rows(llama_io_write_i & io, int32_t id, const ggml_tensor * tensor, uint32_t row0, uint32_t row1) const;

private:
    using block_ptr = std::shared_ptr<uint8_t>;

    struct state {
        llama_seq_id seq_id = 0;
        uint32_t     head   = 0;
        uint32_t     n_rows = 0;

        llama_kv_cells cells; // of n_rows cells for a small state, else of the whole cache

        std::vector<block_ptr> host;
        std::vector<uint8_t>   vram;
    };

    block_ptr block_alloc();
    void      block_ranges(std::vector<llama_tensor_range> & ranges, uint8_t * host, uint32_t b, uint32_t n_rows) const;

    // the blocks are about to be overwritten in the tensors: give the parked states that live there a host copy
    void evict(const std::vector<uint32_t> & blocks, int32_t id_except);

    std::vector<row_tensor> tensors;
    std::vector<size_t>     offsets; // of each tensor's rows in a host block
    size_t                  block_size = 0;
    uint32_t                n_cells    = 0;
    llama_range_copy_fn     copy;

    uint32_t written = 0; // the first row written since written_take()

    std::map<int32_t, state> states;
    std::vector<block_ptr>   clean; // host copies that still match the rows of the active sequence
    llama_kv_cells           spare; // empty cells of the size of the cache

    // freed blocks are kept for the next side request: fresh memory costs a page fault per 4 KiB
    using block_pool = std::vector<std::unique_ptr<uint8_t[]>>;
    std::shared_ptr<block_pool> pool = std::make_shared<block_pool>();
};
