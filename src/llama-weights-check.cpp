// R186: weights are checked after loading. On a machine whose RAM flips a bit now and then, a model of 50 GB is loaded with a
// wrong bit in one start out of ten: nothing fails, every answer is only slightly off until the next start.
//
// The reference are checksums per MiB of every tensor, made once from the model file, read past the file cache, and kept next
// to it (<model>.sums). After loading, the same sums are made where the weights lie: on the card for VRAM, by the CPU
// for pinned memory and for mapped parts of the file. A block that differs is read from the drive again.

#include "llama-weights-check.h"

#include "llama-impl.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

static constexpr size_t BLOCK    = 1u << 20;
static constexpr size_t PAGE     = 4096;
static constexpr int    MAX_TRY  = 5;

typedef const void * (*weights_host_ptr_t)(const ggml_tensor * t);
typedef bool         (*weights_sums_t)    (const ggml_tensor * t, size_t offset, size_t size, size_t block, uint64_t * out);

// the 32-bit words, each times 2 * index + 1, modulo 2^64; the same as ggml_cuda_weights_sum_kernel
static uint64_t sum_block(const uint8_t * p, size_t n) {
    uint64_t       s = 0;
    const uint32_t m = (uint32_t) (n / 4);
    for (uint32_t i = 0; i < m; i++) {
        uint32_t v;
        memcpy(&v, p + (size_t) i * 4, 4);
        s += (uint64_t) v * (2 * i + 1);
    }
    if (n % 4 != 0) {
        uint32_t v = 0;
        memcpy(&v, p + (size_t) m * 4, n % 4);
        s += (uint64_t) v * (2 * m + 1);
    }
    return s;
}

static size_t n_blocks(size_t size) {
    return (size + BLOCK - 1) / BLOCK;
}

static fs::path fs_path(const std::string & utf8) {
#if defined(__cpp_lib_char8_t)
    return fs::path(std::u8string(utf8.begin(), utf8.end()));
#else
    return fs::u8path(utf8);
#endif
}

// fn(i, thread) for i < n
static void parallel(size_t n, int n_threads, const std::function<void(size_t, int)> & fn) {
    std::atomic<size_t>      next{0};
    std::mutex               mutex;
    std::exception_ptr       error;
    std::vector<std::thread> threads;
    const auto work = [&](int thread) {
        try {
            for (size_t i; (i = next.fetch_add(1)) < n;) {
                fn(i, thread);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            error = std::current_exception();
            next  = n;
        }
    };
    for (int t = 1; t < n_threads; t++) {
        threads.emplace_back(work, t);
    }
    work(0);
    for (auto & t : threads) {
        t.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

// reads the model file past the file cache, whose pages may be damaged themselves
struct drive_file {
    explicit drive_file(const std::string & path) : path(path) {
#if defined(_WIN32)
        h = CreateFileW(fs_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            throw std::runtime_error(format("weights check: cannot open '%s'", path.c_str()));
        }
        buf = (uint8_t *) VirtualAlloc(nullptr, CAP, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (buf == nullptr) {
            CloseHandle(h);
            throw std::runtime_error("weights check: out of memory");
        }
#else
        file.open(path, std::ios::binary);
        store.resize(CAP);
        buf = store.data();
#endif
    }
    ~drive_file() {
#if defined(_WIN32)
        VirtualFree(buf, 0, MEM_RELEASE);
        CloseHandle(h);
#endif
    }
    drive_file(const drive_file &) = delete;
    drive_file & operator=(const drive_file &) = delete;

    static constexpr size_t MAX = 16 * BLOCK;

    const std::string path;

    // valid until the next read, n <= MAX
    const uint8_t * read(uint64_t off, size_t n) {
        GGML_ASSERT(n <= MAX);
#if defined(_WIN32)
        const uint64_t a    = off & ~(uint64_t) (PAGE - 1);
        const size_t   skip = (size_t) (off - a);
        const size_t   want = GGML_PAD(skip + n, PAGE);
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) (a & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (a >> 32);
        DWORD got = 0;
        if (!ReadFile(h, buf, (DWORD) want, &got, &ov) || got < skip + n) {
            throw std::runtime_error(format("weights check: cannot read '%s'", path.c_str()));
        }
        return buf + skip;
#else
        file.clear();
        file.seekg((std::streamoff) off);
        if (!file.read((char *) buf, (std::streamsize) n)) {
            throw std::runtime_error(format("weights check: cannot read '%s'", path.c_str()));
        }
        return buf;
#endif
    }

    // n bytes of a tensor
    const uint8_t * read(const llama_weights_check_item & it, size_t off, size_t n) {
        if (it.stride == 0) {
            return read(it.offs + off, n);
        }
        GGML_ASSERT(n <= MAX && it.stride <= MAX);
        parts.resize(n);
        for (size_t done = 0; done < n;) {
            const size_t    r0   = (off + done) / it.piece;
            const size_t    rows = std::min((off + n - 1) / it.piece - r0 + 1, MAX / it.stride);
            const uint8_t * p    = read(it.offs + r0 * it.stride, (rows - 1) * it.stride + it.piece);
            for (size_t r = 0; r < rows; r++) {
                const size_t skip = (off + done) % it.piece;
                const size_t m    = std::min(it.piece - skip, n - done);
                memcpy(parts.data() + done, p + r * it.stride + skip, m);
                done += m;
            }
        }
        return parts.data();
    }

private:
    std::vector<uint8_t> parts;
    static constexpr size_t CAP = MAX + 2 * PAGE;
    uint8_t *   buf = nullptr;
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    std::ifstream        file;
    std::vector<uint8_t> store;
#endif
};

// the sums of a model file, by offset and size of the tensors
struct sums_file {
    using key = std::pair<uint64_t, uint64_t>;

    static constexpr uint64_t MAGIC = 0x31534d5553574cull;  // "LWSUMS1"

    std::string                          model;
    uint64_t                             size  = 0;
    int64_t                              mtime = 0;
    std::map<key, std::vector<uint64_t>> sums;
    bool                                 dirty = false;

    explicit sums_file(const std::string & model) : model(model) {
        size  = fs::file_size(fs_path(model));
        mtime = (int64_t) fs::last_write_time(fs_path(model)).time_since_epoch().count();
        for (const auto & p : places()) {
            if (load(p)) {
                return;
            }
        }
    }

    // next to the model, or in the temp directory when that cannot be written
    std::vector<fs::path> places() const {
        std::vector<fs::path> res = { fs_path(model + ".sums") };
        std::error_code ec;
        const fs::path tmp = fs::temp_directory_path(ec);
        if (!ec) {
            uint64_t h = 1469598103934665603ull;
            for (const char c : model) {
                h = (h ^ (uint8_t) c) * 1099511628211ull;
            }
            res.push_back(tmp / "llama-weights-check" / format("%016llx.sums", (unsigned long long) h));
        }
        return res;
    }

    // magic, size and mtime of the model, block, then (offset, size, sums...) per tensor; last the sum of all before it
    bool load(const fs::path & p) {
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            return false;
        }
        const std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (raw.size() < 5 * 8 || raw.size() % 8 != 0) {
            return false;
        }
        std::vector<uint64_t> v(raw.size() / 8);
        memcpy(v.data(), raw.data(), raw.size());
        if (v[0] != MAGIC || v[1] != size || v[2] != (uint64_t) mtime || v[3] != BLOCK ||
                v.back() != sum_block((const uint8_t *) v.data(), raw.size() - 8)) {
            return false;
        }
        for (size_t i = 4; i + 2 < v.size();) {
            const size_t n = n_blocks(v[i + 1]);
            if (i + 2 + n >= v.size()) {
                sums.clear();
                return false;
            }
            sums[{ v[i], v[i + 1] }] = { v.begin() + i + 2, v.begin() + i + 2 + n };
            i += 2 + n;
        }
        return true;
    }

    void save() {
        std::vector<uint64_t> v = { MAGIC, size, (uint64_t) mtime, BLOCK };
        for (const auto & [k, s] : sums) {
            v.push_back(k.first);
            v.push_back(k.second);
            v.insert(v.end(), s.begin(), s.end());
        }
        v.push_back(sum_block((const uint8_t *) v.data(), v.size() * 8));
        for (const auto & p : places()) {
            std::error_code ec;
            fs::create_directories(p.parent_path(), ec);
            fs::path tmp = p;
            tmp += ".tmp";
            {
                std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                if (!f || !f.write((const char *) v.data(), (std::streamsize) (v.size() * 8)) || !f.flush()) {
                    continue;
                }
            }
            fs::rename(tmp, p, ec);
            if (!ec) {
                dirty = false;
                return;
            }
            fs::remove(tmp, ec);
        }
        LLAMA_LOG_WARN("weights check: cannot store the checksums of '%s', they are made again at the next start\n", model.c_str());
    }
};

// a loaded tensor
struct loaded {
    const llama_weights_check_item * item;
    const uint8_t *                  host = nullptr;  // where the CPU reads it
    weights_sums_t                   sums = nullptr;  // or the backend sums it; neither: it is copied back
    std::vector<uint64_t> *          ref  = nullptr;
    sums_file *                      file = nullptr;
    std::vector<uint64_t>            got;

    size_t block_size(size_t b) const { return std::min(BLOCK, item->size - b * BLOCK); }

    // the bytes of [off, off + n), in tmp if they have to be copied
    const uint8_t * bytes(size_t off, size_t n, std::vector<uint8_t> & tmp) const {
        if (host != nullptr) {
            return host + off;
        }
        tmp.resize(n);
        ggml_backend_tensor_get(item->tensor, tmp.data(), off, n);
        return tmp.data();
    }

    uint64_t sum(size_t b, std::vector<uint8_t> & tmp) const {
        uint64_t s = 0;
        if (sums != nullptr && sums(item->tensor, b * BLOCK, block_size(b), BLOCK, &s)) {
            return s;
        }
        return sum_block(bytes(b * BLOCK, block_size(b), tmp), block_size(b));
    }

    // writes n bytes at off
    void write(size_t off, const uint8_t * data, size_t n) const {
#if defined(_WIN32)
        MEMORY_BASIC_INFORMATION info = {};
        if (host != nullptr && VirtualQuery(host + off, &info, sizeof(info)) != 0 && info.Type == MEM_MAPPED) {
            // a page of the file cache: this process gets a copy of the page, the file stays as it is
            for (size_t i = 0; i < n;) {
                const size_t    m = std::min(n - i, PAGE - (uintptr_t) (host + off + i) % PAGE);
                uint8_t * const p = const_cast<uint8_t *>(host + off + i);
                if (memcmp(p, data + i, m) != 0) {
                    DWORD old = 0;
                    if (!VirtualProtect(p, m, PAGE_WRITECOPY, &old)) {
                        throw std::runtime_error(format("weights check: tensor '%s': a damaged page of the file cache cannot be replaced (error %lu)",
                                ggml_get_name(item->tensor), GetLastError()));
                    }
                    memcpy(p, data + i, m);
                    VirtualProtect(p, m, PAGE_READONLY, &old);
                }
                i += m;
            }
            return;
        }
#endif
        ggml_backend_tensor_set(item->tensor, data, off, n);
    }
};

// what differs between a damaged block and the drive
static std::string describe(const uint8_t * bad, const uint8_t * good, size_t n) {
    size_t bits = 0, bytes = 0, first = 0;
    for (size_t i = 0; i < n; i++) {
        if (bad[i] != good[i]) {
            first = bytes++ == 0 ? i : first;
            for (uint8_t d = bad[i] ^ good[i]; d != 0; d &= (uint8_t) (d - 1)) {
                bits++;
            }
        }
    }
    return format("%zu wrong bit(s) in %zu byte(s), the first at +%zu: 0x%02x instead of 0x%02x", bits, bytes, first, bad[first], good[first]);
}

// true if the block had to be written again
static bool repair(loaded & l, size_t b) {
    const size_t         off = b * BLOCK;
    const size_t         n   = l.block_size(b);
    const char *         name = ggml_get_name(l.item->tensor);
    std::vector<uint8_t> tmp, good;
    drive_file           drive(l.item->path);
    for (int t = 0; t < MAX_TRY; t++) {
        const uint64_t now = l.sum(b, tmp);
        if (now == (*l.ref)[b]) {
            if (t == 0) {
                LLAMA_LOG_WARN("weights check: tensor '%s', MiB %zu: wrong sum once, right the second time\n", name, b);
            }
            return t > 0;
        }
        const uint8_t * p = drive.read(*l.item, off, n);
        good.assign(p, p + n);
        const uint64_t s = sum_block(good.data(), n);
        if (s != (*l.ref)[b]) {
            // this read or the reference: another read decides
            if (s == now && sum_block(drive.read(*l.item, off, n), n) == s) {
                LLAMA_LOG_WARN("weights check: tensor '%s', MiB %zu: the stored checksum was wrong, corrected\n", name, b);
                (*l.ref)[b]   = s;
                l.file->dirty = true;
                return false;
            }
            continue;
        }
        const uint8_t * bad = l.bytes(off, n, tmp);
        LLAMA_LOG_WARN("weights check: tensor '%s' (%s), MiB %zu: %s; read from the drive again\n", name,
                l.item->tensor->buffer ? ggml_backend_buffer_name(l.item->tensor->buffer) : "", b, describe(bad, good.data(), n).c_str());
        l.write(off, good.data(), n);
    }
    std::vector<uint8_t> last;
    if (l.sum(b, last) == (*l.ref)[b]) {
        return true;
    }
    throw std::runtime_error(format("weights check: tensor '%s', MiB %zu is still damaged after %d attempts; test the RAM and the model file "
                "(LLAMA_WEIGHTS_CHECK=0 loads it anyway)", name, b, MAX_TRY));
}

// LLAMA_WEIGHTS_CHECK_FAULT=N: one flipped bit in N blocks, to test the check
static void damage(std::vector<loaded> & all, int n) {
    std::mt19937_64 rng((uint64_t) ggml_time_us());
    std::vector<uint8_t> tmp;
    for (int i = 0; i < n; i++) {
        // any byte of the model, or a byte of any tensor: most tensors are small
        size_t k = rng() % all.size(), off = rng() % all[k].item->size;
        if (i % 2 == 0) {
            uint64_t total = 0;
            for (const auto & l : all) {
                total += l.item->size;
            }
            uint64_t at = rng() % total;
            for (k = 0; at >= all[k].item->size; k++) {
                at -= all[k].item->size;
            }
            off = (size_t) at;
        }
        const loaded & l = all[k];
        uint8_t        v   = l.bytes(off, 1, tmp)[0] ^ (uint8_t) (1u << (rng() % 8));
        if (l.host == nullptr) {  // whole blocks of 64 KiB, a backend may store small pieces in another way
            const size_t a = off / 65536 * 65536;
            const size_t m = std::min<size_t>(65536, l.item->size - a);
            l.bytes(a, m, tmp);
            tmp[off - a] = v;
            l.write(a, tmp.data(), m);
        } else {
            l.write(off, &v, 1);
        }
        LLAMA_LOG_WARN("weights check: test fault in '%s' (%s), MiB %zu\n", ggml_get_name(l.item->tensor),
                l.item->tensor->buffer ? ggml_backend_buffer_name(l.item->tensor->buffer) : "", off / BLOCK);
    }
}

static uint64_t ram_free() {
#if defined(_WIN32)
    MEMORYSTATUSEX m = {};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
#else
    return UINT64_MAX;
#endif
}

void llama_weights_check(const std::vector<llama_weights_check_item> & items) {
    const char * env  = std::getenv("LLAMA_WEIGHTS_CHECK");
    const int    mode = env != nullptr ? atoi(env) : -1;
    if (mode == 0 || items.empty()) {
        return;
    }
    ggml_time_init();
    const int64_t t0        = ggml_time_us();
    const int     n_threads = std::max(1, std::min(8, (int) std::thread::hardware_concurrency() / 2));

    std::vector<loaded>                               all;
    std::map<std::string, std::unique_ptr<sums_file>> files;
    bool     offered  = false;
    uint64_t n_mapped = 0;
    for (const auto & it : items) {
        if (it.path.empty() || it.size == 0 || it.tensor->data == nullptr || it.tensor->buffer == nullptr) {
            continue;
        }
        loaded l;
        l.item = &it;
        const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(it.tensor->buffer));
        const ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        const auto host_ptr = reg ? (weights_host_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_weights_host_ptr") : nullptr;
        const auto sums     = reg ? (weights_sums_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_weights_sums")     : nullptr;
        offered = offered || sums != nullptr;
        l.host  = host_ptr != nullptr ? (const uint8_t *) host_ptr(it.tensor) : nullptr;
        if (l.host == nullptr && ggml_backend_buffer_is_host(it.tensor->buffer) && sums == nullptr) {
            l.host = (const uint8_t *) it.tensor->data;
        }
        l.sums = l.host == nullptr ? sums : nullptr;
#if defined(_WIN32)
        MEMORY_BASIC_INFORMATION info = {};
        if (l.host != nullptr && VirtualQuery(l.host, &info, sizeof(info)) != 0 && info.Type == MEM_MAPPED) {
            n_mapped += it.size;
        }
#endif
        all.push_back(std::move(l));
    }
    if (all.empty() || (!offered && mode != 1)) {
        return;
    }
#if defined(_WIN32)
    if (n_mapped > ram_free() / 4 * 3) {
        // these parts stay in the file and are read as needed; to go through them would push each other out of the RAM
        LLAMA_LOG_INFO("weights check: %.1f GiB stay in the model file and are not checked, too much for %.1f GiB of free RAM\n",
                n_mapped / 1073741824.0, ram_free() / 1073741824.0);
        all.erase(std::remove_if(all.begin(), all.end(), [](const loaded & l) {
            MEMORY_BASIC_INFORMATION info = {};
            return l.host != nullptr && VirtualQuery(l.host, &info, sizeof(info)) != 0 && info.Type == MEM_MAPPED;
        }), all.end());
    }
#endif

    // the reference
    struct piece { loaded * l; size_t b, n; };  // blocks b .. b + n - 1
    const auto cut = [](std::vector<piece> & v, loaded & l) {
        constexpr size_t STEP = drive_file::MAX / BLOCK;
        for (size_t b = 0; b < n_blocks(l.item->size); b += STEP) {
            v.push_back({ &l, b, std::min(STEP, n_blocks(l.item->size) - b) });
        }
    };
    std::vector<piece> todo;
    uint64_t n_bytes = 0, n_new = 0;
    for (auto & l : all) {
        auto & f = files[l.item->path];
        if (!f) {
            f = std::make_unique<sums_file>(l.item->path);
        }
        l.file = f.get();
        auto & ref = f->sums[{ l.item->offs | (uint64_t) l.item->stride << 40, l.item->size }];
        l.ref = &ref;
        n_bytes += l.item->size;
        if (ref.empty()) {
            ref.resize(n_blocks(l.item->size));
            cut(todo, l);
            f->dirty = true;
            n_new   += l.item->size;
        }
    }
    if (!todo.empty()) {
        LLAMA_LOG_INFO("weights check: reading %.1f GiB of the model from the drive once to make its checksums\n", n_new / 1073741824.0);
        std::unique_ptr<drive_file> drives[4];
        parallel(todo.size(), 4, [&](size_t i, int thread) {
            const piece & p     = todo[i];
            auto &        drive = drives[thread];
            if (!drive || drive->path != p.l->item->path) {
                drive = std::make_unique<drive_file>(p.l->item->path);
            }
            const size_t    off = p.b * BLOCK;
            const size_t    n   = std::min(p.n * BLOCK, p.l->item->size - off);
            const uint8_t * d   = drive->read(*p.l->item, off, n);
            for (size_t k = 0; k < p.n; k++) {
                (*p.l->ref)[p.b + k] = sum_block(d + k * BLOCK, p.l->block_size(p.b + k));
            }
        });
    }
    const int64_t t1 = ggml_time_us();

    const char * fault = std::getenv("LLAMA_WEIGHTS_CHECK_FAULT");
    if (fault != nullptr && atoi(fault) > 0) {
        damage(all, atoi(fault));
    }

    // the loaded weights
    std::vector<piece> host;
    for (auto & l : all) {
        l.got.resize(l.ref->size());
        if (l.host != nullptr) {
            cut(host, l);
        } else if (l.sums == nullptr || !l.sums(l.item->tensor, 0, l.item->size, BLOCK, l.got.data())) {
            l.sums = nullptr;
            std::vector<uint8_t> tmp;
            for (size_t b = 0; b < l.got.size(); b++) {
                l.got[b] = l.sum(b, tmp);
            }
        }
    }
    parallel(host.size(), n_threads, [&](size_t i, int) {
        const piece & p   = host[i];
        const size_t  off = p.b * BLOCK;
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY range = { const_cast<uint8_t *>(p.l->host + off), std::min(p.n * BLOCK, p.l->item->size - off) };
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);  // a page fault at a time would be slow
#endif
        for (size_t k = 0; k < p.n; k++) {
            p.l->got[p.b + k] = sum_block(p.l->host + off + k * BLOCK, p.l->block_size(p.b + k));
        }
    });

    int n_bad = 0;
    for (auto & l : all) {
        for (size_t b = 0; b < l.got.size(); b++) {
            if (l.got[b] != (*l.ref)[b]) {
                n_bad += repair(l, b);
            }
        }
    }
    for (auto & [path, f] : files) {
        if (f->dirty) {
            f->save();
        }
    }
    const int64_t t2 = ggml_time_us();
    if (n_new > 0) {
        LLAMA_LOG_INFO("weights check: checksums made in %.1f s\n", (t1 - t0) / 1e6);
    }
    if (n_bad > 0) {
        LLAMA_LOG_WARN("weights check: %.1f GiB in %.1f s, %d damaged block(s) loaded again\n", n_bytes / 1073741824.0, (t2 - t1) / 1e6, n_bad);
    } else {
        LLAMA_LOG_INFO("weights check: %.1f GiB in %.1f s, no damage\n", n_bytes / 1073741824.0, (t2 - t1) / 1e6);
    }
}
