#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct ggml_tensor;

// bytes of a tensor and their place in host memory
struct llama_tensor_range {
    ggml_tensor * tensor;
    size_t        offset;
    size_t        size;
    uint8_t *     host;
};

// copies the ranges to the host or to the tensors, done when it returns
using llama_range_copy_fn = std::function<void(const std::vector<llama_tensor_range> & ranges, bool to_host)>;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};

// R183: a state of unknown size in memory: the writes are collected and carried out by finish()
class llama_io_write_ranges : public llama_io_write_i {
public:
    void write(const void * src, size_t size) override;
    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override;

    size_t n_bytes() override { return size_written; }

    // what write() was given
    const std::vector<uint8_t> & head_get() const { return head; }

    // the memory is not zero-filled first
    std::unique_ptr<uint8_t[]> finish(const llama_range_copy_fn & copy);

private:
    std::vector<uint8_t>            head;     // what write() was given, in order
    std::vector<llama_tensor_range> ranges;   // host is not set yet
    std::vector<size_t>             head_end; // bytes of head in front of each range
    size_t                          size_written = 0;
};

// reads such a state back: the tensor data is copied by finish()
class llama_io_read_ranges : public llama_io_read_i {
public:
    llama_io_read_ranges(uint8_t * p, size_t len) : ptr(p), left(len) {}

    void read(void * dst, size_t size) override;
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override;

    size_t n_bytes() override { return size_read; }

    void finish(const llama_range_copy_fn & copy);

private:
    uint8_t * advance(size_t size);

    uint8_t *                       ptr;
    size_t                          left;
    size_t                          size_read = 0;
    std::vector<llama_tensor_range> ranges;
};
