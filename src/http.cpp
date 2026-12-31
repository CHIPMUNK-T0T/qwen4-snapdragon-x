#include "http.hpp"
#include "refused.hpp"
#include <algorithm>
#include <charconv>

namespace qwen4 {
static constexpr size_t MAX_HEAD = 65536, MAX_BODY = 64 << 20;

[[noreturn]] static void bad(const char * m) { throw Refused{ 400, m }; }
static bool blank(char c) { return c == ' ' || c == '\t'; }
static std::string_view trim(std::string_view s) {
    while (!s.empty() && blank(s.front())) s.remove_prefix(1);
    while (!s.empty() && blank(s.back())) s.remove_suffix(1);
    return s;
}
static size_t length(std::string_view s, int base) {
    s = trim(s);
    size_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v, base);
    if (s.empty() || r.ec != std::errc() || r.ptr != s.data() + s.size()) bad("malformed length");
    return v;
}
std::string lower(std::string_view s) {
    std::string o(s);
    for (char & c : o)
        if (c >= 'A' && c <= 'Z') c += 32;
    return o;
}

Connection::Connection(SOCKET s, const std::atomic<bool> & stopping) : s_(s), stopping_(stopping) {
    const int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof one);
    const DWORD ms = 30000;
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *) &ms, sizeof ms);
}
Connection::~Connection() {
    shutdown(s_, SD_SEND);
    // 届いた分を残して閉じると、Windows は接続を打ち切り、相手は断った理由を読めない。5秒まで読み捨てる
    char b[65536];
    for (const ULONGLONG end = GetTickCount64() + 5000; unread_ && !stopping_ && GetTickCount64() < end;) {
        const int w = wait(100);
        if (w < 0 || (w && recv(s_, b, sizeof b, 0) <= 0)) break;
    }
    closesocket(s_);
}
bool Connection::send(std::string_view b) {
    while (!b.empty()) {
        const int k = ::send(s_, b.data(), (int) std::min<size_t>(b.size(), 1 << 20), 0);
        if (k <= 0) return false;
        b.remove_prefix((size_t) k);
    }
    return true;
}
bool Connection::closed() {
    char c;
    return wait(0) > 0 && recv(s_, &c, 1, MSG_PEEK) <= 0;
}
int Connection::wait(int ms) {
    fd_set f;
    FD_ZERO(&f);
    FD_SET(s_, &f);
    const timeval t{ ms / 1000, ms % 1000 * 1000 };
    return select(0, &f, nullptr, nullptr, &t);
}
bool Connection::more(int seconds) {
    for (int i = 0; i < seconds * 2 && !stopping_; i++) {
        const int w = wait(500);
        if (w < 0) break;
        if (!w) continue;
        char b[65536];
        const int k = recv(s_, b, sizeof b, 0);
        if (k <= 0) break;
        in_.append(b, (size_t) k);
        return true;
    }
    if (!stopping_) gone_ = gone_ || closed();
    return false;
}
void Connection::too_large(int status, const char * what) {
    unread_ = true;
    throw Refused{ status, what };
}
void Connection::need(size_t n) {
    while (in_.size() < n)
        if (!more(30)) throw Refused{ 408, "request timed out" };
}
size_t Connection::line_end(size_t limit, const char * error) {
    for (;;) {
        if (const size_t p = in_.find("\r\n"); p != std::string::npos) return p;
        if (in_.size() > limit) bad(error);
        need(in_.size() + 1);
    }
}

bool Connection::read(Request & r) {
    r = {};
    while (in_.find("\r\n\r\n") == std::string::npos) {
        if (in_.size() > MAX_HEAD) too_large(431, "request headers are too large");
        if (more(in_.empty() ? 60 : 30)) continue;
        if (in_.empty() || stopping_ || gone_) return false;
        throw Refused{ 408, "request timed out" };
    }
    read_head(r);
    const bool chunked = r.has("transfer-encoding");
    if (chunked && (r.has("content-length") || lower(r.value("transfer-encoding")) != "chunked")) bad("unsupported transfer encoding");
    if (r.has("expect")) send("HTTP/1.1 100 Continue\r\n\r\n");
    if (chunked) read_chunks(r.body);
    else if (r.has("content-length")) {
        const size_t n = length(r.value("content-length"), 10);
        if (n > MAX_BODY) too_large(413, "the request is too large");
        need(n);
        r.body = in_.substr(0, n);
        in_.erase(0, n);
    }
    return true;
}
void Connection::read_head(Request & r) {
    const size_t end = in_.find("\r\n\r\n") + 2;
    std::string_view v(in_.data(), end);
    auto line = [&] {
        const size_t p = v.find("\r\n");
        const std::string_view l = v.substr(0, p);
        v.remove_prefix(p + 2);
        return l;
    };
    const std::string_view first = line();
    const size_t a = first.find(' '), b = first.rfind(' ');
    if (a == first.npos || a == b || first.compare(b + 1, 7, "HTTP/1.")) bad("malformed request line");
    r.method = first.substr(0, a);
    r.path = first.substr(a + 1, b - a - 1);
    r.path.resize(std::min(r.path.find('?'), r.path.size()));
    r.old = first.back() == '0';
    while (!v.empty()) {
        const std::string_view l = line();
        const size_t c = l.find(':');
        if (c == l.npos || !c) bad("malformed header");
        const std::string name = lower(l.substr(0, c));
        const bool once = name == "content-length" || name == "host" || name == "transfer-encoding";
        if (name.find_first_of(" \t") != name.npos || (once && r.head.count(name))) bad("malformed header");
        r.head[name] = trim(l.substr(c + 1));
    }
    r.keep = !r.old && lower(r.value("connection")).find("close") == std::string::npos;
    in_.erase(0, end + 2);
}
void Connection::read_chunks(std::string & body) {
    for (;;) {
        size_t p = line_end(1024, "malformed chunk");
        const size_t n = length(std::string_view(in_).substr(0, std::min(p, in_.find(';'))), 16);
        if (n > MAX_BODY || body.size() + n > MAX_BODY) too_large(413, "the request is too large");
        in_.erase(0, p + 2);
        if (!n) {   // 終わり。後ろに付く見出しは読み捨てる
            do {
                p = line_end(MAX_HEAD, "malformed trailer");
                in_.erase(0, p + 2);
            } while (p);
            return;
        }
        need(n + 2);
        if (in_.compare(n, 2, "\r\n")) bad("malformed chunk");
        body.append(in_, 0, n);
        in_.erase(0, n + 2);
    }
}
}
