#pragma once
#include <cstdio>
#include <string>

namespace trellis::post_log {
// Only the outer mesh worker redirects its progress. Never redirect process stdout.
inline thread_local std::string* sink = nullptr;
struct Capture {
    explicit Capture(std::string& log) { sink = &log; }
    ~Capture() { sink = nullptr; }
};

inline void print(const char* line) {
    if (sink) *sink += line;
    else std::fputs(line, stdout);
}

template<class... Args>
void print(const char* fmt, Args... args) {
    if (!sink) {
        std::printf(fmt, args...);
        return;
    }
    char line[512];
    const int n = std::snprintf(line, sizeof line, fmt, args...);
    if (n > 0) sink->append(line);
}

inline void flush() {
    if (!sink) std::fflush(stdout);
}
} // namespace trellis::post_log
