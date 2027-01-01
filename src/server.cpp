// OpenAI 互換の API。接続ごとのスレッドは要求の解釈と送信だけを受け持つので、遅い相手がいても計算は止まらない。
// 計算は o.slots 本の worker が、待っている要求を1つずつ Conversations::run に渡して進める。
#include "http.hpp"
#include "server.hpp"
#include "conversations.hpp"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <random>
#include <system_error>

namespace qwen4 {
namespace {
constexpr const char * MODEL = "qwen4-35b-a3b";
constexpr int MAX_WAITING = 64, MAX_CONNECTIONS = 64;

std::atomic<bool> stopping{ false };
std::atomic<SOCKET> listener{ INVALID_SOCKET };
BOOL WINAPI on_break(DWORD) {
    stopping = true;
    if (const SOCKET s = listener.exchange(INVALID_SOCKET); s != INVALID_SOCKET) closesocket(s);
    return TRUE;
}

// ---- 要求の解釈 ----
struct Ask {
    std::shared_ptr<Job> job;
    bool stream = false, usage = false;
};

class AskReader {
public:
    AskReader(const Json & r, const Tokenizer & t, const ServeOptions & o, const Replies & replies) : r_(r), t_(t), o_(o), replies_(replies) {}
    Ask read() {
        refuse_unsupported();
        a_.job = std::make_shared<Job>();
        Job & j = *a_.job;
        a_.stream = j.live = flag(r_, "stream");
        if (const Json * x = r_.find("stream_options")) a_.usage = flag(*x, "include_usage");
        j.tools = read_tools(r_.find("tools"));
        j.one_call = r_.find("parallel_tool_calls") && !flag(r_, "parallel_tool_calls");
        read_tool_choice(j);
        read_sampling(j);
        read_format(j);
        read_messages(j);
        return std::move(a_);
    }

private:
    static Refused bad(const std::string & message, const std::string & param) { return { 400, message, param }; }
    double number(const char * k, double lo, double hi, double otherwise, bool whole = false) const {
        const Json * x = r_.find(k);
        if (!x) return otherwise;
        if (x->kind != Json::NUM || x->n < lo || x->n > hi || (whole && x->n != std::floor(x->n))) throw bad(std::string(k) + " is out of range", k);
        return x->n;
    }
    static bool flag(const Json & j, const char * k) {
        const Json * x = j.find(k);
        if (x && x->kind != Json::BOOL) throw bad(std::string(k) + " must be true or false", k);
        return x && x->b;
    }
    // 対応していない指定は、無視して違う結果を返すのではなく、断る。何も変えない値 (0 や空) は、いつも付けて送るアプリがあるので受け入れる。
    // 知らない名前は断らない (user や metadata のように、結果に関わらないものが多いため)
    void refuse_unsupported() const {
        auto refuse = [](const char * k, const char * instead) { return bad(std::string(k) + " is not supported" + instead, k); };
        for (const char * k : { "functions", "function_call" })
            if (r_.find(k)) throw refuse(k, ", use tools");
        for (const char * k : { "enable_thinking", "thinking_budget" })
            if (r_.find(k)) throw refuse(k, ", use reasoning_effort");
        struct Off {
            const char * name;
            double value;   // 指定なしと同じ値
        };
        for (const auto & [k, off] : { Off{ "n", 1 }, Off{ "presence_penalty", 0 }, Off{ "frequency_penalty", 0 }, Off{ "repetition_penalty", 1 },
                 Off{ "repeat_penalty", 1 }, Off{ "min_p", 0 }, Off{ "typical_p", 1 }, Off{ "min_tokens", 0 }, Off{ "top_logprobs", 0 } })
            if (const Json * x = r_.find(k); x && (x->kind != Json::NUM || x->n != off)) throw refuse(k, "");
        for (const char * k : { "logit_bias", "audio", "web_search_options", "chat_template_kwargs", "structured_outputs", "guided_json", "guided_regex",
                 "guided_choice", "guided_grammar", "grammar", "json_schema" })
            if (const Json * x = r_.find(k); x && (x->kind == Json::NUM || x->kind == Json::BOOL || !x->s.empty() || !x->a.empty() || !x->o.empty()))
                throw refuse(k, "");
        if (flag(r_, "logprobs")) throw refuse("logprobs", "");
        if (const Json * x = r_.find("verbosity"); x && x->s != "medium") throw refuse("verbosity", "");
        if (const Json * x = r_.find("modalities");
            x && (x->kind != Json::ARR || std::any_of(x->a.begin(), x->a.end(), [](const Json & y) { return y.s != "text"; })))
            throw bad("only the text modality is supported", "modalities");
    }
    void read_tool_choice(Job & j) const {
        const Json * x = r_.find("tool_choice");
        if (!x) return;
        const Json *type = x->find("type"), *fn = x->find("function"), *name = fn ? fn->find("name") : nullptr;
        const std::string way = x->kind == Json::STR ? x->s : type && type->s == "function" && name ? "function" : "";
        if ((way != "none" && way != "auto" && way != "required" && way != "function") || (way == "function" && !name))
            throw bad("tool_choice must be none, auto, required or a function", "tool_choice");
        if (j.tools.empty() && way != "none" && way != "auto") throw bad("tool_choice needs tools", "tool_choice");
        j.no_call = way == "none" && !j.tools.empty();   // 定義は残す。消すと、保持した会話を先頭から読み直すことになる
        if (way == "required") t_.encode_format("<tool_call>", j.force);
        if (way == "function") {
            if (std::none_of(j.tools.begin(), j.tools.end(), [&](const Json & t) { return t.find("function")->find("name")->s == name->s; }))
                throw bad("tool_choice names an unknown function", "tool_choice");
            t_.encode_format("<tool_call>\n", j.force);
            t_.encode("<function=" + name->s + ">\n", j.force);
            j.one_call = true;
        }
    }
    void read_format(Job & j) const {
        bool json = false;
        const Json * schema = nullptr;
        if (const Json * x = r_.find("response_format")) {
            const Json * type = x->find("type");
            const std::string way = type ? type->s : "";
            if (way != "text" && way != "json_object" && way != "json_schema")
                throw bad("response_format must be of type text, json_object or json_schema", "response_format");
            json = way != "text";
            if (json && !j.stop.empty()) throw bad("stop cannot be used with json_object or json_schema", "stop");
            if (way == "json_schema") {   // strict の指定によらず、必ず守らせる
                const Json * w = x->find("json_schema");
                schema = w ? w->find("schema") : nullptr;
                if (!schema) throw bad("response_format needs json_schema.schema", "response_format");
            }
        }
        j.grammar = Grammar::make(json, schema, j.tools, !j.no_call);
    }
    std::string effort() const {
        const Json * x = r_.find("reasoning_effort");
        if (!x) return o_.effort;
        const std::string & e = x->s;
        if (e == "none" || e == "minimal" || e == "off") return "off";
        if (e == "low") return "low";
        if (e == "medium" || e == "high") return "high";
        if (e == "xhigh" || e == "max") return "xhigh";
        throw bad("unknown reasoning_effort", "reasoning_effort");
    }
    void read_messages(Job & j) const {
        const std::string e = effort();
        const ChatFormat f(t_, e);
        j.thinking = e != "off";
        j.shared = write_messages(f, t_, r_.find("messages"), j.tools, &replies_, j.tok,
            [&](const Json & part, const std::string & at, int pos) { return take_image(part, at, pos, j); });
        j.keep = (int) j.tok.size();
        f.reply(j.tok);
        const int room = o_.ctx - (int) j.tok.size() - SPEC_MAX;
        if (room < 1) throw too_long(std::to_string(j.tok.size()));
        const char * k = r_.find("max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
        j.max_new = (int) std::min<double>(room, number(k, 1, 1e9, o_.max_new ? o_.max_new : room, true));
    }
    Refused too_long(const std::string & n) const {
        return { 400, "the conversation has " + n + " tokens, more than the context of " + std::to_string(o_.ctx), "messages", "context_length_exceeded" };
    }
    // data: の画像を復号し、縮小する。http の画像は取りに行かない (この PC の中の他のサーバーを読ませる手段にもなるため)
    int take_image(const Json & part, const std::string & at, int pos, Job & j) const {
        auto wrong = [&](const std::string & m) { return bad(at + ": " + m, at); };
        if (o_.mmproj.empty()) throw wrong("images need the vision model (--mmproj)");
        if (pos >= o_.ctx) throw too_long("at least " + std::to_string(pos));   // 入らないと分かっている画像は復号しない
        const Json *u = part.find("image_url"), *url = u ? u->find("url") : nullptr, *d = u ? u->find("detail") : nullptr;
        if (!url || url->kind != Json::STR) throw wrong("image_url needs a url");
        const std::string detail = d && d->kind != Json::NUL ? d->s : "auto";
        if (detail != "auto" && detail != "low" && detail != "high") throw wrong("detail must be auto, low or high");
        const std::string_view s = url->s;
        const size_t comma = s.find(',');
        if (!s.starts_with("data:") || comma == s.npos || !s.substr(0, comma).ends_with(";base64"))
            throw wrong("only base64 data: URLs are supported, this server does not fetch images");
        try {
            const std::vector<uint8_t> file = decode_base64(s.substr(comma + 1));
            j.pixels.push_back(fit_image(decode_image(file.data(), file.size()), detail == "low" ? std::min(256, o_.image_max) : o_.image_max));
        } catch (const std::exception & e) { throw wrong(e.what()); }
        const Bitmap & b = j.pixels.back();
        j.images.push_back({ pos, b.h / 32, b.w / 32, image_key(b), nullptr });
        return j.images.back().count();
    }
    static std::vector<uint8_t> decode_base64(std::string_view s) {
        while (!s.empty() && s.back() == '=') s.remove_suffix(1);
        std::vector<uint8_t> out;
        out.reserve(s.size() / 4 * 3 + 3);
        uint32_t v = 0;
        int bits = 0;
        for (const char x : s) {
            const int k = x >= 'A' && x <= 'Z' ? x - 'A'
                : x >= 'a' && x <= 'z'         ? x - 'a' + 26
                : x >= '0' && x <= '9'         ? x - '0' + 52
                : x == '+'                     ? 62
                : x == '/'                     ? 63
                                               : -1;
            if (k < 0) throw std::runtime_error("the image is not valid base64");
            v = v << 6 | (uint32_t) k;
            if ((bits += 6) >= 8) out.push_back((uint8_t) (v >> (bits -= 8)));
        }
        return out;
    }
    void read_sampling(Job & j) const {   // 指定が無いときは、モデルの公式の推奨値
        j.sampler.temperature = (float) number("temperature", 0, 2, 1);
        j.sampler.top_p = (float) number("top_p", 0, 1, 0.95);
        j.sampler.top_k = (int) number("top_k", 0, 1000, 20, true);
        j.greedy = j.sampler.temperature < 1e-4f || j.sampler.top_k == 1 || j.sampler.top_p <= 0;
        std::random_device d;
        j.sampler.seed = r_.find("seed") ? (uint64_t) (int64_t) number("seed", -9.2e18, 9.2e18, 0) : (uint64_t) d() << 32 | d();
        if (const Json * x = r_.find("stop")) {
            const std::vector<Json> v = x->kind == Json::ARR ? x->a : std::vector<Json>{ *x };
            if (v.size() > 4) throw bad("at most 4 stop strings are supported", "stop");
            for (const Json & s : v) {
                if (s.kind != Json::STR || s.s.empty()) throw bad("stop must be text", "stop");
                j.stop.push_back(s.s);
            }
        }
    }
    const Json & r_;
    const Tokenizer & t_;
    const ServeOptions & o_;
    const Replies & replies_;
    Ask a_;
};

// ---- 応答 ----
const char * reason(int status) {
    switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Content Too Large";
    case 431: return "Request Header Fields Too Large";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
    }
}
std::string error_json(const Refused & r) {
    return "{\"error\":{\"message\":" + Json::quote(r.message) + ",\"type\":\"" + (r.status < 500 ? "invalid_request_error" : "server_error")
        + "\",\"param\":" + Json::quote_or_null(r.param) + ",\"code\":" + Json::quote_or_null(r.code) + "}}";
}
// 返り値: この接続を使い続けるか
bool answer(Connection & c, int status, const std::string & body, bool keep) {
    return c.send("HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\nContent-Type: application/json\r\nContent-Length: "
               + std::to_string(body.size()) + (keep ? "" : "\r\nConnection: close") + "\r\n\r\n" + body)
        && keep;
}

// chat.completions の応答1つ。逐次出力なら SSE、そうでなければ最後に1つの JSON を送る
class Completion {
public:
    Completion(Connection & c, const Request & q, const Ask & a) : c_(c), q_(q), a_(a), j_(*a.job), created_(std::to_string(std::time(nullptr))) {
        static std::atomic<unsigned> serial{ 0 };
        char id[64];
        snprintf(id, sizeof id, "chatcmpl-%llx-%u", (unsigned long long) std::time(nullptr), ++serial);
        id_ = id;
    }
    // 返り値: この接続を使い続けるか
    bool run() {
        if (a_.stream && !open()) return false;
        for (auto last = Clock::now();;) {
            const std::deque<Event> events = j_.take(std::chrono::milliseconds(200));
            if (stopping) j_.cancel = true;
            if (c_.closed()) return false;
            if (events.empty()) {   // 長い入力を読む間に、接続が時間切れにならないようにする
                if (!a_.stream || Clock::now() - last < std::chrono::seconds(5)) continue;
                if (!chunk(": read " + std::to_string(j_.read.load()) + " of " + std::to_string(j_.tok.size()) + " tokens\n\n")) return false;
            } else {
                if (!(a_.stream ? send(events) : collect(events))) return false;
                const Event & end = events.back();   // DONE と FAIL は必ず最後に来る
                if (end.kind == Event::FAIL) return fail(end.text);
                if (end.kind == Event::DONE) return a_.stream ? close(end.text) : answer(c_, 200, whole(end.text), q_.keep);
            }
            last = Clock::now();
        }
    }

private:
    // まとめて返すとき
    bool collect(const std::deque<Event> & events) {
        for (const Event & e : events) switch (e.kind) {
            case Event::TEXT: text_ += e.text; break;
            case Event::REASON: thought_ += e.text; break;
            case Event::CALL: calls_ += (n_calls_++ ? "," : "") + e.text; break;
            case Event::FAULT: add_fault(e.text); break;
            default: break;
            }
        return true;
    }
    std::string whole(const std::string & finish) const {
        std::string m = "\"role\":\"assistant\",\"content\":" + (text_.empty() && n_calls_ ? "null" : Json::quote(text_));
        if (n_calls_) m += ",\"tool_calls\":[" + calls_ + "]";
        if (!thought_.empty()) m += ",\"reasoning_content\":" + Json::quote(thought_);
        return head("chat.completion") + "\"choices\":[{\"index\":0,\"message\":{" + m + "},\"logprobs\":null,\"finish_reason\":\"" + finish + "\"" + faults()
            + "}],\"usage\":" + usage() + "}";
    }
    // 逐次出力。同じ種類が続く分は、1つにまとめて送る
    bool open() {
        const char * way = q_.old ? "Connection: close\r\n"
            : q_.keep             ? "Transfer-Encoding: chunked\r\n"
                                  : "Transfer-Encoding: chunked\r\nConnection: close\r\n";
        return c_.send(std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n") + way + "\r\n")
            && delta("\"role\":\"assistant\",\"content\":\"\"");
    }
    bool send(const std::deque<Event> & events) {
        for (size_t i = 0; i < events.size();) {
            const Event::Kind kind = events[i].kind;
            if (kind == Event::CALL) {
                if (!delta("\"tool_calls\":[{\"index\":" + std::to_string(n_calls_++) + "," + events[i++].text.substr(1) + "]")) return false;
                continue;
            }
            if (kind == Event::FAULT) {
                add_fault(events[i++].text);
                continue;
            }
            std::string s;
            for (; i < events.size() && events[i].kind == kind; i++) s += events[i].text;
            bool ok = true;
            if (kind == Event::TEXT) ok = delta("\"content\":" + Json::quote(s));
            if (kind == Event::REASON) ok = delta("\"reasoning_content\":" + Json::quote(s));
            if (kind == Event::ARGS && !s.empty())
                ok = delta("\"tool_calls\":[{\"index\":" + std::to_string(n_calls_ - 1) + ",\"function\":{\"arguments\":" + Json::quote(s) + "}}]");
            if (!ok) return false;
        }
        return true;
    }
    bool close(const std::string & finish) {
        if (!delta("", finish)) return false;
        if (a_.usage && !chunk("data: " + head("chat.completion.chunk") + "\"choices\":[],\"usage\":" + usage() + "}\n\n")) return false;
        return chunk("data: [DONE]\n\n") && !q_.old && c_.send("0\r\n\r\n") && q_.keep;
    }
    bool fail(const std::string & why) {
        const Refused e{ j_.error, why };
        if (!a_.stream) throw e;
        if (chunk("data: " + error_json(e) + "\n\n") && !q_.old) c_.send("0\r\n\r\n");   // 本文の終わり。無いと、通信の失敗に見える
        return false;
    }
    bool delta(const std::string & d, const std::string & finish = "") {
        return chunk("data: " + head("chat.completion.chunk") + "\"choices\":[{\"index\":0,\"delta\":{" + d
            + "},\"finish_reason\":" + Json::quote_or_null(finish) + (finish.empty() ? "" : faults()) + "}]" + (a_.usage ? ",\"usage\":null" : "") + "}\n\n");
    }
    bool chunk(const std::string & s) {
        if (q_.old) return c_.send(s);
        char n[24];
        snprintf(n, sizeof n, "%zx\r\n", s.size());
        return c_.send(n + s + "\r\n");
    }

    std::string head(const char * kind) const {
        return "{\"id\":\"" + id_ + "\",\"object\":\"" + kind + "\",\"created\":" + created_ + ",\"model\":\"" + MODEL + "\",";
    }
    std::string usage() const {
        const int in = (int) j_.tok.size();
        return "{\"prompt_tokens\":" + std::to_string(in) + ",\"completion_tokens\":" + std::to_string(j_.made)
            + ",\"total_tokens\":" + std::to_string(in + j_.made) + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(j_.cached) + "}}";
    }
    // 独自の項目。message や delta に置くと、アプリが履歴に入れて送り返したり、断片の組み立てに失敗したりする
    std::string faults() const { return faults_.empty() ? "" : ",\"tool_call_errors\":[" + faults_ + "]"; }
    void add_fault(const std::string & s) { faults_ += (faults_.empty() ? "" : ",") + s; }

    Connection & c_;
    const Request & q_;
    const Ask & a_;
    Job & j_;
    const std::string created_;
    std::string id_, text_, thought_, calls_, faults_;
    int n_calls_ = 0;
};

// ---- サーバー ----
class Server {
public:
    Server(Model & m, Npu * npu, const Tokenizer & t, const ServeOptions & o)
        : t_(t), o_(o), conversations_(m, npu, t, o, replies_), started_(std::time(nullptr)) {}
    int run() {
        if (listener == INVALID_SOCKET) take_port(o_.port);
        const SOCKET l = listener;
        if (listen(l, 64)) throw std::runtime_error("cannot listen on port " + std::to_string(o_.port));
        SetConsoleCtrlHandler(on_break, TRUE);
        std::vector<std::thread> workers;
        for (int i = 0; i < o_.slots; i++) workers.emplace_back([&] { work(); });
        fprintf(stderr, "ready: http://127.0.0.1:%d/v1 (Ctrl+C to stop)\n", o_.port);
        fflush(stderr);
        while (!stopping) {
            const SOCKET s = accept(l, nullptr, nullptr);
            if (s == INVALID_SOCKET) {
                if (!stopping) Sleep(50);
                continue;
            }
            if (open_ >= MAX_CONNECTIONS) {
                closesocket(s);
                continue;
            }
            open_++;
            try {
                std::thread([this, s] {
                    try {
                        talk(s);
                    } catch (...) {}
                    open_--;
                }).detach();
            } catch (const std::system_error &) {   // スレッドを作れない。この接続だけをあきらめる
                closesocket(s);
                open_--;
            }
        }
        fprintf(stderr, "stopping\n");
        { std::lock_guard g(mu_); }
        cv_.notify_all();
        for (auto & t : workers) t.join();
        while (open_) Sleep(20);
        WSACleanup();
        return 0;
    }

private:
    void work() {
        for (;;) {
            std::shared_ptr<Job> j;
            {
                std::unique_lock l(mu_);
                cv_.wait(l, [&] { return stopping || !queue_.empty(); });
                if (stopping) {
                    for (auto & x : queue_) x->push(Event::FAIL, "the server is stopping");
                    queue_.clear();
                    return;
                }
                j = queue_.front();
                queue_.pop_front();
            }
            if (j->cancel) {   // 終了のときは接続がまだ待っているので、必ず返事をする
                j->push(Event::FAIL, "cancelled");
                continue;
            }
            try {
                const std::string end = conversations_.run(*j);
                j->push(Event::DONE, end);
            } catch (const Cancelled &) {
                fprintf(stderr, "cancelled after reading %d of %zu tokens and generating %d\n", j->read.load(), j->tok.size(), j->made);
                j->push(Event::FAIL, "cancelled");
            } catch (const std::exception & e) {
                if (dynamic_cast<const NoMemory *>(&e)) j->error = 503;
                fprintf(stderr, "request failed: %s\n", e.what());
                j->push(Event::FAIL, e.what());
            }
        }
    }
    void talk(SOCKET s) {
        Connection c(s, stopping);
        Request q;
        for (bool go = true; go && !stopping;) {
            try {
                if (!c.read(q)) return;
            } catch (const Refused & r) {
                answer(c, r.status, error_json(r), false);
                return;
            }
            try {
                go = route(c, q);
            } catch (const Refused & r) { go = answer(c, r.status, error_json(r), q.keep); } catch (const std::exception & e) {
                go = answer(c, 500, error_json({ 500, e.what() }), false);
            }
        }
    }
    // ブラウザーで開いた他のサイトから、この API を使われないようにする
    static bool from_here(const Request & q) {
        auto local = [](std::string s) {
            s = lower(s);
            if (const size_t p = s.find("://"); p != s.npos) s.erase(0, p + 3);
            if (const size_t p = s.rfind(':'); p != s.npos && s.find(']', p) == s.npos) s.resize(p);
            return s == "localhost" || s == "127.0.0.1" || s == "[::1]";
        };
        return (q.has("host") ? local(q.value("host")) : q.old) && (!q.has("origin") || local(q.value("origin")));
    }
    bool route(Connection & c, const Request & q) {
        if (!from_here(q)) throw Refused{ 403, "only requests from this PC are allowed" };
        auto need = [&](const char * method) {
            if (q.method != method) throw Refused{ 405, std::string("use ") + method };
        };
        if (q.path == "/v1/chat/completions") {
            need("POST");
            return complete(c, q);
        }
        const std::string model = std::string("{\"id\":\"") + MODEL + "\",\"object\":\"model\",\"created\":" + std::to_string(started_)
            + ",\"owned_by\":\"local\",\"context_length\":" + std::to_string(o_.ctx) + "}";
        std::string body;
        if (q.path == "/health") body = "{\"status\":\"ok\"}";
        else if (q.path == "/v1/models") body = "{\"object\":\"list\",\"data\":[" + model + "]}";
        else if (q.path == std::string("/v1/models/") + MODEL) body = model;
        else throw Refused{ 404, "unknown path " + q.path };
        need("GET");
        return answer(c, 200, body, q.keep);
    }
    bool complete(Connection & c, const Request & q) {
        Json r;
        try {
            r = Json::parse(q.body);
        } catch (const std::exception & e) { throw Refused{ 400, e.what() }; }
        if (r.kind != Json::OBJ) throw Refused{ 400, "the request must be a JSON object" };
        const Ask a = AskReader(r, t_, o_, replies_).read();
        {
            std::lock_guard l(mu_);
            if (stopping || queue_.size() >= MAX_WAITING) throw Refused{ 503, "too many requests are waiting" };
            queue_.push_back(a.job);
        }
        cv_.notify_all();
        struct Leave {
            Server & server;
            const std::shared_ptr<Job> & job;
            ~Leave() {
                job->cancel = true;
                // 全 worker が使用中でも、切断した要求が待ち枠を占め続けないようにする。
                std::lock_guard lock(server.mu_);
                std::erase(server.queue_, job);
            }
        } leave{ *this, a.job };
        return Completion(c, q, a).run();
    }

    const Tokenizer & t_;
    const ServeOptions & o_;
    Replies replies_;
    Conversations conversations_;
    const std::time_t started_;
    std::mutex mu_;   // queue_ を守る
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::atomic<int> open_{ 0 };
};
}
void take_port(int port) {
    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w)) throw std::runtime_error("cannot start Winsock");
    const SOCKET l = socket(AF_INET, SOCK_STREAM, 0);
    const int one = 1;
    setsockopt(l, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *) &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short) port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(l, (sockaddr *) &a, sizeof a)) {
        closesocket(l);
        throw std::runtime_error("port " + std::to_string(port) + " is already in use (is the server already running?)");
    }
    listener = l;
}

int serve(Model & m, Npu * npu, const Tokenizer & t, const ServeOptions & o) { return Server(m, npu, t, o).run(); }
}
