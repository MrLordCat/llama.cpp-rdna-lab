#include "llama-weights-upload.h"

#include "llama-impl.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

// a file that several threads read at once, each at its own place
struct shared_file {
    explicit shared_file(const std::string & path) {
#if defined(_WIN32)
        const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring w(std::max(n, 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), n);
        h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
#else
        fd = open(path.c_str(), O_RDONLY);
#endif
    }

    ~shared_file() {
#if defined(_WIN32)
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
#else
        if (fd >= 0) {
            close(fd);
        }
#endif
    }

    shared_file(const shared_file &) = delete;
    shared_file & operator=(const shared_file &) = delete;

    bool ok() const {
#if defined(_WIN32)
        return h != INVALID_HANDLE_VALUE;
#else
        return fd >= 0;
#endif
    }

    bool read(void * dst, size_t offs, size_t size) const {
        uint8_t * p = (uint8_t *) dst;
        while (size > 0) {
#if defined(_WIN32)
            OVERLAPPED at = {};
            at.Offset     = (DWORD) (offs & 0xffffffffu);
            at.OffsetHigh = (DWORD) ((uint64_t) offs >> 32);
            DWORD got = 0;
            if (!ReadFile(h, p, (DWORD) std::min<size_t>(size, 1u << 30), &got, &at) || got == 0) {
                return false;
            }
#else
            const ssize_t got = pread(fd, p, size, (off_t) offs);
            if (got <= 0) {
                return false;
            }
#endif
            p    += got;
            offs += (size_t) got;
            size -= (size_t) got;
        }
        return true;
    }

#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
};

struct llama_weights_upload::impl {
    static constexpr size_t STAGE     = 8u << 20;
    static constexpr int    N_STAGES  = 8;
    static constexpr int    N_READERS = 2;

    struct piece {
        ggml_tensor *       tensor;
        const shared_file * file;
        size_t              offs;    // in the file
        size_t              at;      // in the tensor
        size_t              size;
        size_t              staged;  // in the staging buffer
        size_t              row;     // with a stride: bytes that lie together in the file
        size_t              stride;

        bool read(uint8_t * dst, std::vector<uint8_t> & rows) const {
            if (stride == 0) {
                return file->read(dst, offs, size);
            }
            const size_t n = size / row;
            rows.resize((n - 1) * stride + row);
            if (!file->read(rows.data(), offs, rows.size())) {
                return false;
            }
            for (size_t i = 0; i < n; ++i) {
                memcpy(dst + i * row, rows.data() + i * stride, row);
            }
            return true;
        }
    };

    struct stage {
        ggml_backend_buffer_t buffer = nullptr;
        ggml_backend_event_t  event  = nullptr;
        uint8_t *             data   = nullptr;
    };

    struct filled {
        stage * st;
        size_t  job;
    };

    ggml_backend_buffer_type_t buft    = nullptr;  // of the tensors
    bool                       host    = false;    // read into its place, without staging buffers
    ggml_backend_t             backend = nullptr;
    std::vector<stage>         stages;
    std::map<std::string, std::unique_ptr<shared_file>> files;
    std::vector<std::vector<piece>> jobs;  // one staging buffer each
    size_t                          used = STAGE;  // of the last job

    ~impl() {
        for (auto & s : stages) {
            if (s.event) {
                ggml_backend_event_free(s.event);
            }
            if (s.buffer) {
                ggml_backend_buffer_free(s.buffer);
            }
        }
        if (backend) {
            ggml_backend_free(backend);
        }
    }
};

llama_weights_upload::llama_weights_upload(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}
llama_weights_upload::~llama_weights_upload() = default;

bool llama_weights_upload::enabled() {
    const char * env = std::getenv("LLAMA_PARALLEL_LOAD");
    return env == nullptr || std::atoi(env) != 0;
}

std::unique_ptr<llama_weights_upload> llama_weights_upload::create(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr || !enabled()) {
        return nullptr;
    }
    const auto buft = ggml_backend_buffer_get_type(buffer);
    if (ggml_backend_buffer_is_host(buffer)) {
        auto p = std::make_unique<impl>();
        p->buft = buft;
        p->host = true;
        return std::unique_ptr<llama_weights_upload>(new llama_weights_upload(std::move(p)));
    }
    const auto dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || buft != ggml_backend_dev_buffer_type(dev)) {
        return nullptr;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    const auto host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (!props.caps.async || !props.caps.host_buffer || !props.caps.events || host_buft == nullptr) {
        return nullptr;
    }

    auto p = std::make_unique<impl>();
    p->buft    = buft;
    p->backend = ggml_backend_dev_init(dev, nullptr);
    if (p->backend == nullptr) {
        return nullptr;
    }
    p->stages.resize(impl::N_STAGES);
    for (auto & s : p->stages) {
        s.buffer = ggml_backend_buft_alloc_buffer(host_buft, impl::STAGE);
        s.event  = ggml_backend_event_new(dev);
        if (s.buffer == nullptr || s.event == nullptr) {
            return nullptr;
        }
        s.data = (uint8_t *) ggml_backend_buffer_get_base(s.buffer);
    }
    return std::unique_ptr<llama_weights_upload>(new llama_weights_upload(std::move(p)));
}

bool llama_weights_upload::add(ggml_tensor * tensor, const std::string & path, size_t offs, size_t piece, size_t stride) {
    auto & p = *pimpl;
    if (tensor->buffer == nullptr || tensor->data == nullptr || ggml_backend_buffer_get_type(tensor->buffer) != p.buft || path.empty()) {
        return false;
    }
    auto & file = p.files[path];
    if (!file) {
        file = std::make_unique<shared_file>(path);
    }
    if (!file->ok()) {
        return false;
    }

    // whole rows: a type that the card stores in another layout is converted piece by piece
    const size_t size = ggml_nbytes(tensor);
    const size_t row  = stride != 0 ? piece : ggml_row_size(tensor->type, tensor->ne[0]);
    if (row == 0 || row > impl::STAGE || (stride != 0 && size % row != 0)) {
        return false;
    }
    size_t n_rows = impl::STAGE / row;
    if (stride != 0) {
        n_rows = std::max<size_t>(1, std::min(n_rows, 2 * impl::STAGE / stride));
    }
    const size_t most = n_rows * row;
    for (size_t at = 0; at < size; ) {
        const size_t n = std::min(most, size - at);
        // 64: the copies start at a cache line
        size_t staged = GGML_PAD(p.used, (size_t) 64);
        if (staged + n > impl::STAGE) {
            p.jobs.emplace_back();
            staged = 0;
        }
        p.jobs.back().push_back({ tensor, file.get(), stride != 0 ? offs + at / row * stride : offs + at, at, n, staged, row, stride });
        p.used = staged + n;
        at += n;
    }
    return true;
}

bool llama_weights_upload::run(const std::function<bool(size_t)> & progress) {
    auto & p = *pimpl;

    std::mutex              mutex;
    std::condition_variable cv_free, cv_filled;
    std::vector<impl::stage *> idle;
    std::deque<impl::filled>   filled;
    size_t next   = 0;
    bool   failed = false;
    bool   stop   = false;
    for (auto & s : p.stages) {
        idle.push_back(&s);
    }

    const auto reader = [&] {
        std::vector<uint8_t> rows;
        while (true) {
            impl::stage * st = nullptr;
            size_t job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv_free.wait(lock, [&] { return stop || next >= p.jobs.size() || p.host || !idle.empty(); });
                if (stop || next >= p.jobs.size()) {
                    return;
                }
                job = next++;
                if (!p.host) {
                    st = idle.back();
                    idle.pop_back();
                }
            }
            bool ok = true;
            for (const auto & pc : p.jobs[job]) {
                ok = ok && pc.read(p.host ? (uint8_t *) pc.tensor->data + pc.at : st->data + pc.staged, rows);
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                failed = failed || !ok;
                filled.push_back({ st, job });
            }
            cv_filled.notify_one();
        }
    };

    std::vector<std::thread> readers;
    for (int i = 0; i < (int) std::min<size_t>(impl::N_READERS, p.jobs.size()); ++i) {
        readers.emplace_back(reader);
    }

    // this thread hands the filled buffers to the card; one that is still being copied is waited for when no other is filled
    std::deque<impl::stage *> copying;
    const auto recycle = [&] {
        ggml_backend_event_synchronize(copying.front()->event);
        {
            std::lock_guard<std::mutex> lock(mutex);
            idle.push_back(copying.front());
        }
        copying.pop_front();
        cv_free.notify_one();
    };
    bool go_on = true;
    for (size_t done = 0; done < p.jobs.size() && go_on; ) {
        impl::filled f = { nullptr, 0 };
        bool got = false;
        {
            std::unique_lock<std::mutex> lock(mutex);
            if (filled.empty() && copying.empty()) {
                cv_filled.wait(lock, [&] { return !filled.empty(); });
            }
            if (failed) {
                break;
            }
            if (!filled.empty()) {
                f = filled.front();
                filled.pop_front();
                got = true;
            }
        }
        if (!got) {
            recycle();
            continue;
        }
        size_t bytes = 0;
        for (const auto & pc : p.jobs[f.job]) {
            if (f.st != nullptr) {
                ggml_backend_tensor_set_async(p.backend, pc.tensor, f.st->data + pc.staged, pc.at, pc.size);
            }
            bytes += pc.size;
        }
        if (f.st != nullptr) {
            ggml_backend_event_record(f.st->event, p.backend);
            copying.push_back(f.st);
        }
        while (copying.size() > impl::N_STAGES / 2) {
            recycle();
        }
        ++done;
        go_on = progress(bytes);
    }

    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv_free.notify_all();
    for (auto & t : readers) {
        t.join();
    }
    if (p.backend) {
        ggml_backend_synchronize(p.backend);
    }
    p.jobs.clear();
    p.used = impl::STAGE;

    if (failed) {
        throw std::runtime_error("failed to read the model file");
    }
    return go_on;
}
