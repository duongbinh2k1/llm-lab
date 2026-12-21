// Test harness: each case runs in a forked child, so a crash, a sanitizer report or a hang fails that case only.
#pragma once

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace check {

struct Failure {
    std::string why;
};

inline void expect(bool ok, const std::string& why) {
    if (!ok) throw Failure{why};
}

inline constexpr unsigned kCaseSeconds = 5;  // a few cases stuck in a loop still fit in the run's timeout

// The first line of a sanitizer report, or of whatever the case wrote to stderr.
// A sanitizer report wins over the alarm: a race found before a hang is the bug to fix, not the hang.
inline std::string reason(int status, const std::string& err) {
    std::size_t at = std::string::npos;  // the earliest report of any sanitizer
    for (const char* marker :
         {"ERROR: AddressSanitizer: ", "ERROR: LeakSanitizer: ", "WARNING: ThreadSanitizer: ", "runtime error: "}) {
        at = std::min(at, err.find(marker));
    }
    if (at != std::string::npos) {
        std::string line = err.substr(at, err.find('\n', at) - at);
        // ASan names the address ("... on address 0x...", "double-free on 0x..."), which changes every run
        if (const auto noise = line.find(" on 0x"); noise != std::string::npos) line.resize(noise);
        if (const auto noise = line.find(" on address"); noise != std::string::npos) line.resize(noise);
        if (const auto noise = line.find(" (pid="); noise != std::string::npos) line.resize(noise);  // TSan
        return line;
    }
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) {
        return "still running after " + std::to_string(kCaseSeconds) + " s";
    }
    std::string first = err.substr(0, err.find('\n'));
    if (!first.empty()) return first;
    if (WIFSIGNALED(status)) return "crashed with signal " + std::to_string(WTERMSIG(status));
    return "exited with code " + std::to_string(WEXITSTATUS(status));
}

template <class F>
void run(const char* name, F&& body) {
    std::fflush(stdout);
    int fds[2];
    if (pipe(fds) != 0) {
        std::printf("[FAIL] %s: could not create a pipe\n", name);
        return;
    }
    const pid_t pid = fork();
    if (pid < 0) {
        std::printf("[FAIL] %s: could not fork\n", name);
        return;
    }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        alarm(kCaseSeconds);
        int code = 0;
        try {
            body();
        } catch (const Failure& failure) {
            std::fputs(failure.why.c_str(), stderr);
            code = 1;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "unexpected exception: %s", error.what());
            code = 1;
        }
        std::fflush(stderr);
        std::exit(code);  // exit, not _exit: atexit handlers such as LeakSanitizer must run
    }
    close(fds[1]);
    std::string err;
    char buffer[4096];
    for (ssize_t n; (n = read(fds[0], buffer, sizeof buffer)) > 0;) err.append(buffer, static_cast<std::size_t>(n));
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s: %s\n", name, reason(status, err).c_str());
    }
}

}  // namespace check
