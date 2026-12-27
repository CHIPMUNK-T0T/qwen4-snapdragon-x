// サーバーの試験用 (モデルの計算をしない)。計算の代わりに、最後の質問の文章をそのまま返答として、1トークンずつ返す。<tool_call> などの印は制御トークンになるので、壊れた呼び出しも好きに作れる
// fake_server <model.gguf (トークナイザーだけ使う)> <ポート> [1トークンの時間 ms] [空きメモリ MB]。試験は tools/api/test_api.py calls <ポート>
// 空きメモリを指定すると、会話の長さに応じて本物と同じ量を確保し、その分だけ空きが減ったことにする (test_api.py memory <ポート>)
#include "memory.hpp"
#include "server.hpp"
#include <psapi.h>
#include <cstring>
namespace qwen4 {
static const Tokenizer * tk;
static int wait_ms;
static int64_t budget, at_start;
static int64_t used() {
    PROCESS_MEMORY_COUNTERS_EX p{};
    p.cb = sizeof p;
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &p, sizeof p);
    return (int64_t) p.PrivateUsage;
}
FreeMemory free_memory() {
    const int64_t n = budget ? budget - (used() - at_start) : (int64_t) 1 << 40;
    return { n, n };
}
void drop_file_pages() {}
constexpr size_t FIXED = (35 << 20) / 4;
static void grow(State & st) {   // 4,096 トークンごとに増やす
    if (!budget) return;
    const size_t n = ((size_t) st.pos + 4095) / 4096 * 4096 * (State::token_bytes(8) / 4);
    if (n <= st.ik[3].size()) return;
    st.ik[3].reserve(n);
    st.ik[3].resize(n);
}
State::State(int n, int) : n_ctx(n) {
    if (budget) ik[7].resize(FIXED);
}
void State::room(int) {}
Mark::Mark(const State & c) : pos(c.pos), mtp_pos(0), mtp_from(0), h_ok(false) {
    if (budget) h.resize(FIXED);
}
void Mark::restore(State & st) const {
    st.pos = pos;
    st.tokens.resize((size_t) pos);
}
Prefix::Prefix(const State & st) : mark(st), tokens(st.tokens.begin(), st.tokens.begin() + st.pos) { ip[3].assign(st.ik[3].begin(), st.ik[3].end()); }
void Prefix::load(State & st) const {
    st.tokens = tokens;
    st.pos = mark.pos;
    grow(st);
}
size_t Prefix::bytes() const { return tokens.size() * 4 + ip[3].size() * 4 + mark.h.size() * 4; }
Model::Model(const std::string & path, int, const Shared &, const std::string &, int) : g_(path), pool_(1) { logits_.assign(N_VOCAB, 0.0f); }
const float * Model::prefill(State & st, const int32_t * t, int n, int, bool) {
    st.tokens.resize((size_t) st.pos);
    st.tokens.insert(st.tokens.end(), t, t + n);
    st.pos += n;
    grow(st);
    return logits_.data();
}
void Model::commit(State &) {}
int Model::argmax(const float *, int) { return 0; }
void Model::warm_mtp(State &, const float *, int, const std::function<void()> &) {}
void Model::read_npu(
    State &, Npu &, const int32_t *, int, std::vector<float> *, const std::function<void(int)> &, const std::function<void(const std::function<void()> &)> &) {
    throw std::runtime_error("no NPU");
}
Model::Gen Model::start(State & st, const float *, int n, int, std::function<bool(int)> emit, std::function<int(const float *)>) {
    std::string s;
    for (const int x : st.tokens) s += tk->bytes(x);
    std::vector<int> v;
    tk->encode_format("<|im_start|><|im_end|>", v);
    size_t a = 0, b = 0;
    for (size_t i = 0; i < st.tokens.size(); i++)
        if (st.tokens[i] == v[0] && i + 2 < st.tokens.size() && tk->bytes(st.tokens[i + 1]) == "user") a = i + 3;
        else if (st.tokens[i] == v[1] && b < a) b = i;   // 最後の <|im_start|>user\n から <|im_end|> まで
    s.clear();
    for (size_t i = a; i < b; i++) s += tk->bytes(st.tokens[i]);
    v.clear();
    tk->encode_format(s, v);
    Gen g;
    g.st = &st;
    g.left = n;
    g.emit = std::move(emit);
    g.ft.assign(v.begin(), v.end());
    return g;
}
void Model::round(Gen * const * g, int n) {
    if (wait_ms) Sleep((DWORD) wait_ms);
    for (int i = 0; i < n; i++) {
        Gen & x = *g[i];
        const int t = x.next < (int) x.ft.size() ? x.ft[(size_t) x.next] : 248046;
        x.next++;
        if (!x.emit(t) || !--x.left) {
            x.done = true;
            continue;
        }
        x.st->tokens.resize((size_t) x.st->pos);
        x.st->tokens.push_back(t);
        x.st->pos++;
    }
}
}
int main(int argc, char ** argv) try {
    if (argc < 3) return 1;
    const qwen4::Tokenizer t(argv[1]);
    qwen4::tk = &t;
    qwen4::wait_ms = argc > 3 ? atoi(argv[3]) : 0;
    qwen4::Model m(argv[1], 1);
    qwen4::ServeOptions o;
    o.port = atoi(argv[2]);
    o.ctx = 65536;
    o.keep_free = 256;
    qwen4::at_start = qwen4::used();
    if (argc > 4) qwen4::budget = (int64_t) (atoi(argv[4]) + o.keep_free) << 20;
    return qwen4::serve(m, nullptr, t, o);
} catch (const std::exception & e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
