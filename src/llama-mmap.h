#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false);
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    // Unmap the whole remaining mapping and release its file handle. Safe to
    // call more than once; used after model load when no tensor still
    // references the file-mapped pages (e.g. weights fully copied to device
    // buffers), so a fully offloaded model does not keep the file pinned in
    // host memory for its lifetime.
    void unmap();

    // Keep only the given [first, last) intervals (sorted, non-overlapping,
    // within the file) and release the file pages for everything else. Used
    // after model load: CPU-side / zero-copy tensors keep their ranges, while
    // ranges whose weights were uploaded into device buffers stop consuming
    // host memory. POSIX unmaps the gaps; Windows remaps the kept ranges at
    // their original addresses because a file view cannot be partially
    // released.
    void unmap_ranges(const std::vector<std::pair<size_t, size_t>> & keep);

    // D147: ask the OS to read the given [first, last) intervals into RAM
    // (async hint). Used after load for the ranges that stay CPU-resident:
    // the whole-file prefetch at map time is evicted again while the device
    // weights stream through, so CPU-side tensors (e.g. a large token-embedding
    // table kept on the host) would otherwise page-fault from disk at runtime.
    void prefetch_ranges(const std::vector<std::pair<size_t, size_t>> & ranges);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

size_t llama_path_max();

// D156: asynchronous read-ahead hint for arbitrary [addr, addr + size) ranges of file-mapped memory
// (PrefetchVirtualMemory / posix_madvise WILLNEED). Ranges should be page-aligned.
void llama_prefetch_memory(const std::vector<std::pair<const void *, size_t>> & ranges);
