#include "llama-kv-park.h"

#include "llama-impl.h"

#include <algorithm>
#include <new>

void llama_kv_park::init(std::vector<row_tensor> row_tensors, uint32_t n_cells, llama_range_copy_fn copy_fn) {
    tensors       = std::move(row_tensors);
    this->n_cells = n_cells;
    copy          = std::move(copy_fn);

    offsets.clear();
    block_size = 0;
    for (const auto & t : tensors) {
        GGML_ASSERT(t.tensor->nb[1] == t.row_size && t.tensor->ne[1] == (int64_t) n_cells);
        offsets.push_back(block_size);
        block_size += t.row_size*BLOCK;
    }
}

void llama_kv_park::reset() {
    states.clear();
    clean.clear();
    written = 0;
}

llama_kv_park::block_ptr llama_kv_park::block_alloc() {
    static constexpr size_t n_pool_max = 8;

    std::unique_ptr<uint8_t[]> mem;
    if (!pool->empty()) {
        mem = std::move(pool->back());
        pool->pop_back();
    } else {
        mem.reset(new uint8_t[block_size]); // not zero-filled
    }
    return block_ptr(mem.release(), [pool = pool](uint8_t * p) {
        if (pool->size() < n_pool_max) {
            pool->emplace_back(p);
        } else {
            delete[] p;
        }
    });
}

void llama_kv_park::block_ranges(std::vector<llama_tensor_range> & ranges, uint8_t * host, uint32_t b, uint32_t n_rows) const {
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & t = tensors[i];
        ranges.push_back({ t.tensor, (size_t) b*BLOCK*t.row_size, n_rows*t.row_size, host + offsets[i] });
    }
}

void llama_kv_park::evict(const std::vector<uint32_t> & blocks, int32_t id_except) {
    std::vector<llama_tensor_range> ranges;
    std::vector<int32_t>            lost;

    for (const uint32_t b : blocks) {
        // states that share a prefix live in the same rows and get one copy
        uint32_t n_rows = 0;
        for (const auto & [id, st] : states) {
            if (id != id_except && b < st.vram.size() && st.vram[b] && !st.host[b]) {
                n_rows = std::max(n_rows, std::min(BLOCK, st.n_rows - b*BLOCK));
            }
        }

        block_ptr mem;
        if (n_rows > 0) {
            try {
                mem = block_alloc();
            } catch (const std::bad_alloc &) {
                LLAMA_LOG_ERROR("%s: no host memory for a block of %.1f MiB, dropping the parked states that need it\n",
                        __func__, block_size/1024.0/1024.0);
            }
            if (mem) {
                block_ranges(ranges, mem.get(), b, n_rows);
            }
        }

        for (auto & [id, st] : states) {
            if (id != id_except && b < st.vram.size() && st.vram[b]) {
                if (!st.host[b]) {
                    st.host[b] = mem;
                    if (!mem) {
                        lost.push_back(id);
                    }
                }
                st.vram[b] = 0;
            }
        }
    }

    if (!ranges.empty()) {
        copy(ranges, true);
    }
    for (const int32_t id : lost) {
        states.erase(id);
    }
}

void llama_kv_park::park(int32_t id, llama_kv_cells & cells, uint32_t & head, llama_seq_id seq_id, llama_pos p_keep) {
    GGML_ASSERT(initialized() && !has(id) && cells.size() == n_cells);

    auto & st = states[id];

    st.seq_id = seq_id;
    st.head   = head;
    st.n_rows = cells.used_max_p1();

    const uint32_t n_blocks = (st.n_rows + BLOCK - 1)/BLOCK;

    st.host = std::move(clean);
    st.host.resize(n_blocks);
    st.vram.assign(n_blocks, 1);
    clean.clear();

    if (st.n_rows < n_cells/4) {
        st.cells = cells.cp(0, st.n_rows);
        cells.reset();
    } else {
        if (spare.size() != n_cells) {
            spare.resize(n_cells);
        }
        st.cells = std::move(cells);
        cells    = std::move(spare);
        spare    = llama_kv_cells();
    }

    head = 0;
    for (uint32_t i = 0; i < st.n_rows && p_keep > 0; ++i) {
        if (st.cells.is_empty(i) || !st.cells.seq_has(i, seq_id) || st.cells.pos_get(i) >= p_keep) {
            continue;
        }
        cells.pos_set(i, st.cells.pos_get(i));
        cells.ext_set(i, st.cells.ext_get(i));
        cells.seq_add(i, seq_id);
        head = i + 1;
    }

    clean.assign(st.host.begin(), st.host.begin() + (head + BLOCK - 1)/BLOCK);
    if (head == n_cells) {
        head = 0;
    }
}

bool llama_kv_park::unpark(int32_t id, llama_kv_cells & cells, uint32_t & head) {
    const auto it = states.find(id);
    if (it == states.end()) {
        return false;
    }
    auto & st = it->second;

    std::vector<uint32_t> blocks;
    for (uint32_t b = 0; b < st.vram.size(); ++b) {
        if (!st.vram[b]) {
            blocks.push_back(b);
        }
    }

    evict(blocks, id);

    std::vector<llama_tensor_range> ranges;
    for (const uint32_t b : blocks) {
        block_ranges(ranges, st.host[b].get(), b, std::min(BLOCK, st.n_rows - b*BLOCK));
    }
    if (!ranges.empty()) {
        written = std::min(written, blocks.front()*BLOCK);
        copy(ranges, false);
    }

    if (st.cells.size() == n_cells) {
        std::swap(cells, st.cells);
        st.cells.reset();
        spare = std::move(st.cells);
    } else {
        cells.reset();
        cells.set(0, st.cells);
    }
    head  = st.head;
    clean = std::move(st.host);

    states.erase(it);

    return true;
}

void llama_kv_park::touch(const uint32_t * rows, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        written = std::min(written, rows[i]);
    }
    if (!busy() || n == 0) {
        return;
    }

    std::vector<uint32_t> blocks;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t b = rows[i]/BLOCK;
        if (blocks.empty() || blocks.back() != b) {
            blocks.push_back(b);
        }
    }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());

    for (const uint32_t b : blocks) {
        if (b < clean.size()) {
            clean[b].reset();
        }
    }
    if (!states.empty()) {
        evict(blocks, 0);
    }
}

void llama_kv_park::touch(const int64_t * rows, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        written = std::min(written, (uint32_t) rows[i]);
    }
    if (!busy()) {
        return;
    }
    const std::vector<uint32_t> tmp(rows, rows + n);
    touch(tmp.data(), tmp.size());
}

void llama_kv_park::touch_range(uint32_t row0, uint32_t row1) {
    written = std::min(written, row0);
    if (!busy()) {
        return;
    }
    std::vector<uint32_t> tmp;
    for (uint32_t r = row0/BLOCK*BLOCK; r < row1; r += BLOCK) {
        tmp.push_back(r);
    }
    touch(tmp.data(), tmp.size());
}

size_t llama_kv_park::size(int32_t id, uint32_t n_rows) const {
    if (id == 0) {
        return block_size*(clean.size() - std::count(clean.begin(), clean.end(), nullptr));
    }
    const auto it = states.find(id);
    if (it == states.end()) {
        return 0;
    }
    const auto & st = it->second;

    size_t res = 0;
    for (uint32_t b = 0; b < st.host.size(); ++b) {
        if (st.host[b] || b*BLOCK < n_rows) {
            res += block_size;
        }
    }
    return res;
}

void llama_kv_park::write_rows(llama_io_write_i & io, int32_t id, const ggml_tensor * tensor, uint32_t row0, uint32_t row1) const {
    const auto & st = states.at(id);

    size_t i = 0;
    while (i < tensors.size() && tensors[i].tensor != tensor) {
        ++i;
    }
    GGML_ASSERT(i < tensors.size());
    const size_t row_size = tensors[i].row_size;

    while (row0 < row1) {
        const uint32_t b = row0/BLOCK;
        if (st.host[b]) {
            const uint32_t end = std::min(row1, (b + 1)*BLOCK);
            io.write(st.host[b].get() + offsets[i] + (row0 - b*BLOCK)*row_size, (end - row0)*row_size);
            row0 = end;
            continue;
        }
        uint32_t e = b + 1;
        while (e*BLOCK < row1 && !st.host[e]) {
            ++e;
        }
        const uint32_t end = std::min(row1, e*BLOCK);
        io.write_tensor(tensor, row0*row_size, (end - row0)*row_size);
        row0 = end;
    }
}
