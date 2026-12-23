#include "llama-io.h"

#include <cstring>
#include <stdexcept>
#include <vector>

void llama_io_write_i::write_string(const std::string & str) {
    uint32_t str_size = str.size();

    write(&str_size,  sizeof(str_size));
    write(str.data(), str_size);
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t str_size;
    read(&str_size, sizeof(str_size));

    std::vector<char> buf(str_size);
    read(buf.data(), str_size);

    str.assign(buf.data(), str_size);
}

void llama_io_write_ranges::write(const void * src, size_t size) {
    head.insert(head.end(), (const uint8_t *) src, (const uint8_t *) src + size);
    size_written += size;
}

void llama_io_write_ranges::write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) {
    ranges.push_back({ const_cast<ggml_tensor *>(tensor), offset, size, nullptr });
    head_end.push_back(head.size());
    size_written += size;
}

std::unique_ptr<uint8_t[]> llama_io_write_ranges::finish(const llama_range_copy_fn & copy) {
    std::unique_ptr<uint8_t[]> res(new uint8_t[size_written]);

    uint8_t * ptr  = res.get();
    size_t    done = 0; // bytes of head
    for (size_t i = 0; i <= ranges.size(); ++i) {
        const size_t end = i < ranges.size() ? head_end[i] : head.size();
        if (end > done) {
            memcpy(ptr, head.data() + done, end - done);
            ptr += end - done;
            done = end;
        }
        if (i < ranges.size()) {
            ranges[i].host = ptr;
            ptr += ranges[i].size;
        }
    }
    copy(ranges, true);

    return res;
}

uint8_t * llama_io_read_ranges::advance(size_t size) {
    if (size > left) {
        throw std::runtime_error("unexpectedly reached end of buffer");
    }
    uint8_t * res = ptr;
    ptr       += size;
    left      -= size;
    size_read += size;
    return res;
}

void llama_io_read_ranges::read(void * dst, size_t size) {
    memcpy(dst, advance(size), size);
}

void llama_io_read_ranges::read_tensor(ggml_tensor * tensor, size_t offset, size_t size) {
    ranges.push_back({ tensor, offset, size, advance(size) });
}

void llama_io_read_ranges::finish(const llama_range_copy_fn & copy) {
    copy(ranges, false);
    ranges.clear();
}
