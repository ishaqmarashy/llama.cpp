#include "../src/llama-moe-events.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace llama_moe_events;

static clock::time_point fake_now() noexcept {
    static int ticks = 0;
    return clock::time_point(std::chrono::nanoseconds(++ticks));
}

static void check(bool ok) {
    if (!ok) {
        throw std::runtime_error("MoE cache event fixture failed");
    }
}

static std::string read(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("llama-moe-event-test-" + std::to_string(clock::now().time_since_epoch().count()));
    check(std::filesystem::create_directory(dir));
    struct cleanup {
        std::filesystem::path path;
        ~cleanup() { std::error_code error; std::filesystem::remove_all(path, error); }
    } remove{dir};

    const auto path = dir.u8string();
    check(!recorder::open((dir / "missing").u8string().c_str()));
    std::ofstream(dir / "moe-cache-1.jsonl") << "untouched";
    auto first = recorder::open(path.c_str(), fake_now);
    auto second = recorder::open(path.c_str(), fake_now);
    check(first && second);
    const auto submission = first->begin(0, 4, 2);
    check(submission == 1 && first->stamp() > 0);
    record host{kind::host_plan};
    host.dimensions = {7, 3, 1, 0, 2, 2};
    host.totals = {1, 2, 1, 32};
    host.routed = 4;
    for (auto & tick : host.timestamps) {
        tick = first->stamp();
    }
    host.interval = first->stamp();
    first->append(host);
    first->end(submission, 0);
    first->end(first->begin(0, 1, 1), -1);
    first->append(record{kind::cached_copy});
    check(first->finish({1, 2, 1, 32}, {}, {}));
    for (size_t i = 0; i <= capacity; ++i) {
        second->append(record{kind::pool_sample});
    }
    check(second->finish({}, {}, {}));

    check(read(dir / "moe-cache-1.jsonl") == "untouched");
    const auto complete = read(dir / "moe-cache-2.jsonl");
    check(complete.find("\"complete\":true") != std::string::npos);
    check(complete.find("\"physical_layer\":3") != std::string::npos);
    check(complete.find("\"unique_selected\":3") != std::string::npos);
    check(complete.find("\"sequences\":2") != std::string::npos);
    check(complete.find("\"submission_id\":2") != std::string::npos);
    check(complete.find("\"status\":-1") != std::string::npos);
    check(complete.find("\"submission_id\":null") != std::string::npos);
    const auto truncated = read(dir / "moe-cache-3.jsonl");
    check(truncated.find("\"dropped\":1") != std::string::npos);
    check(truncated.find("\"complete\":false") != std::string::npos);

    auto nested = recorder::open(path.c_str(), fake_now);
    check(bool(nested));
    const auto outer = nested->begin(0, 1, 1);
    check(nested->begin(0, 1, 1) == 0);
    nested->end(outer, 0);
    check(nested->finish({}, {}, {}));
    check(read(dir / "moe-cache-4.jsonl").find("\"complete\":false") != std::string::npos);
    std::ofstream(dir / "moe-cache-5.jsonl") << "read only fixture";
    auto read_only = recorder::open(path.c_str(), fake_now, [](const std::filesystem::path & file) {
#ifdef _WIN32
        return _wfopen(file.c_str(), L"rb");
#else
        return std::fopen(file.c_str(), "rb");
#endif
    });
    check(read_only && !read_only->finish({}, {}, {}));
    check(read(dir / "moe-cache-5.jsonl") == "read only fixture");
#ifndef _WIN32
    if (std::filesystem::exists("/dev/full")) {
        std::filesystem::create_symlink("/dev/full", dir / "moe-cache-6.jsonl");
        auto exclusive = recorder::open(path.c_str());
        check(exclusive && exclusive->finish({}, {}, {}));
        check(std::filesystem::is_symlink(dir / "moe-cache-6.jsonl"));
    }
#endif
}
