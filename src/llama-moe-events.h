#pragma once

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>

namespace llama_moe_events {

constexpr size_t capacity = 32768;
using clock = std::chrono::steady_clock;

enum class kind { begin, end, host_plan, input_side, device_interval, pool_sample, cached_copy };

struct counts {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t cpu = 0;
    uint64_t bytes = 0;
};

struct record {
    kind type = kind::begin;
    uint64_t submission = 0;
    std::array<int64_t, 6> dimensions{};
    std::array<uint64_t, 6> timestamps{};
    counts totals{};
    uint64_t routed = 0;
    uint64_t interval = 0;
    bool small = false;
    bool host = false;
    bool reader = false;
};

static_assert(sizeof(record) * capacity <= 8 * 1024 * 1024);

inline const char * name(kind type) {
    switch (type) {
        case kind::begin:           return "submission_begin";
        case kind::end:             return "submission_end";
        case kind::host_plan:       return "host_plan";
        case kind::input_side:      return "input_side";
        case kind::device_interval: return "device_interval";
        case kind::pool_sample:     return "pool_sample";
        case kind::cached_copy:     return "cached_copy";
    }
    return "invalid";
}

class recorder {
public:
    using now_fn = clock::time_point (*)() noexcept;
    using open_fn = std::FILE * (*)(const std::filesystem::path &);

    static std::unique_ptr<recorder> open(const char * directory, now_fn now = clock::now,
                                          open_fn create = create_exclusive) {
        auto result = std::unique_ptr<recorder>(new recorder(now));
        const std::filesystem::path dir = std::filesystem::u8path(directory);
        if (!std::filesystem::is_directory(dir)) {
            return nullptr;
        }
        for (int attempt = 0; attempt < 32; ++attempt) {
            result->id = next_id.fetch_add(1, std::memory_order_relaxed);
            const auto path = dir / ("moe-cache-" + std::to_string(result->id) + ".jsonl");
            result->file = create(path);
            if (result->file) {
                return result;
            }
            if (errno != EEXIST) {
                break;
            }
        }
        return nullptr;
    }

    ~recorder() noexcept {
        finish({}, {}, {});
    }

    uint64_t stamp() noexcept {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now() - origin).count();
        if (ns < 0) {
            valid = false;
            return 0;
        }
        return static_cast<uint64_t>(ns);
    }

    void invalidate() noexcept { valid = false; }

    uint64_t begin(int64_t graph, int64_t width, int64_t sequences) noexcept {
        if (current || serial == std::numeric_limits<uint64_t>::max() || graph < 0 ||
                width <= 0 || sequences <= 0 || sequences > width) {
            invalidate();
            return 0;
        }
        current = ++serial;
        record event{kind::begin};
        event.dimensions = { graph, width, sequences };
        append(event);
        return current;
    }

    void end(uint64_t id, int64_t status) noexcept {
        if (!id) {
            return;
        }
        if (id != current) {
            invalidate();
            return;
        }
        record event{kind::end};
        event.dimensions[0] = status;
        append(event);
        current = 0;
    }

    void append(record event) noexcept {
        if (attempted == std::numeric_limits<uint64_t>::max()) {
            invalidate();
            return;
        }
        ++attempted;
        if (event.type != kind::device_interval && event.type != kind::pool_sample) {
            event.submission = current;
        }
        if (!event.submission) {
            ++unscoped;
        }
        if (retained < capacity) {
            rows[retained++] = event;
        }
    }

    bool finish(counts small, counts large, counts copied) noexcept {
        if (!file) {
            return true;
        }
        write("{\"schema\":1,\"kind\":\"header\",\"cache_id\":%" PRIu64 "}\n", id);
        for (size_t i = 0; i < retained && io_ok; ++i) {
            emit(rows[i], i + 1);
        }
        if (io_ok) {
            write("{\"kind\":\"summary\",\"cache_id\":%" PRIu64
                  ",\"retained\":%zu,\"attempted\":%" PRIu64 ",\"dropped\":%" PRIu64
                  ",\"unscoped\":%" PRIu64 ",\"complete\":%s,\"small\":",
                  id, retained, attempted, attempted - retained, unscoped,
                  valid && !current && attempted == retained ? "true" : "false");
            emit_counts(small);
            write(",\"large\":");
            emit_counts(large);
            write(",\"copy\":");
            emit_counts(copied);
            write("}\n");
        }
        const bool flushed = std::fflush(file) == 0;
        const bool closed = std::fclose(file) == 0;
        file = nullptr;
        return io_ok && flushed && closed;
    }

private:
    static std::FILE * create_exclusive(const std::filesystem::path & path) {
#ifdef _WIN32
        return _wfopen(path.c_str(), L"wbx");
#else
        return std::fopen(path.c_str(), "wbx");
#endif
    }

    explicit recorder(now_fn read_clock) : now(read_clock), origin(now()), rows(new record[capacity]) {}

    template<typename... Args>
    void write(const char * format, Args... args) noexcept {
        if (io_ok && std::fprintf(file, format, args...) < 0) {
            io_ok = false;
        }
    }

    void emit_counts(const counts & c) noexcept {
        write("{\"hits\":%" PRIu64 ",\"misses\":%" PRIu64 ",\"cpu\":%" PRIu64 ",\"bytes\":%" PRIu64 "}",
              c.hits, c.misses, c.cpu, c.bytes);
    }

    void emit(const record & r, size_t ordinal) noexcept {
        const auto & d = r.dimensions;
        write("{\"kind\":\"%s\",\"cache_id\":%" PRIu64 ",\"ordinal\":%zu,\"submission_id\":",
              name(r.type), id, ordinal);
        if (r.submission) {
            write("%" PRIu64, r.submission);
        } else {
            write("null");
        }
        write(",\"request_id\":null,\"verifier_window_id\":null");
        switch (r.type) {
            case kind::begin:
                write(",\"graph_kind\":%" PRId64 ",\"width\":%" PRId64 ",\"sequences\":%" PRId64, d[0], d[1], d[2]);
                break;
            case kind::end:
                write(",\"status\":%" PRId64, d[0]);
                break;
            case kind::host_plan:
                write(",\"logical_layer\":%" PRId64 ",\"physical_layer\":%" PRId64 ",\"group\":%" PRId64
                      ",\"device\":%" PRId64 ",\"width\":%" PRId64 ",\"n_used\":%" PRId64 ",\"routed\":%" PRIu64
                      ",\"unique_selected\":%" PRIu64 ",\"small\":%s,\"host_memory\":%s,\"reader\":%s,\"counts\":",
                      d[0], d[1], d[2], d[3], d[4], d[5], r.routed, r.totals.hits + r.totals.misses,
                      r.small ? "true" : "false", r.host ? "true" : "false", r.reader ? "true" : "false");
                emit_counts(r.totals);
                write(",\"before_readback_ns\":%" PRIu64 ",\"after_sync_ns\":%" PRIu64
                      ",\"before_plan_ns\":%" PRIu64 ",\"after_plan_ns\":%" PRIu64
                      ",\"before_upload_ns\":%" PRIu64 ",\"after_upload_ns\":%" PRIu64
                      ",\"after_map_enqueue_ns\":%" PRIu64, r.timestamps[0], r.timestamps[1], r.timestamps[2],
                      r.timestamps[3], r.timestamps[4], r.timestamps[5], r.interval);
                break;
            case kind::input_side:
                write(",\"logical_layer\":%" PRId64 ",\"physical_layer\":%" PRId64 ",\"group\":%" PRId64 ",\"in_graph\":%s",
                      d[0], d[1], d[2], r.small ? "true" : "false");
                break;
            case kind::device_interval:
                write(",\"group\":%" PRId64 ",\"interval\":%" PRIu64 ",\"counts\":", d[0], r.interval);
                emit_counts(r.totals);
                break;
            case kind::pool_sample:
                write(",\"cpu\":%" PRIu64, r.totals.cpu);
                break;
            case kind::cached_copy:
                write(",\"experts\":%" PRIu64 ",\"bytes\":%" PRIu64, r.totals.hits, r.totals.bytes);
                break;
        }
        write("}\n");
    }

    inline static std::atomic<uint64_t> next_id{1};
    now_fn now;
    clock::time_point origin;
    std::unique_ptr<record[]> rows;
    std::FILE * file = nullptr;
    uint64_t id = 0;
    uint64_t serial = 0;
    uint64_t current = 0;
    uint64_t attempted = 0;
    uint64_t unscoped = 0;
    size_t retained = 0;
    bool valid = true;
    bool io_ok = true;
};

} // namespace llama_moe_events
