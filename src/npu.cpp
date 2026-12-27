#include "npu.hpp"
#include "memory.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#pragma clang diagnostic ignored "-Wdeprecated-declarations"   // llama_decode。この版に固定して使う
#include "llama.h"
#include "ggml-backend.h"

namespace qwen4 {
namespace {
constexpr int UBATCH = 512;   // 2048 は NPU のメモリ上限で落ちる
double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
constexpr int FEED = 2048;   // CPU の状態を NPU に渡すときに、一度に作る行数 (約50MB)
// 読み込みの間、定期的にページを手放して PC の空きメモリを保つ
struct Trimmer {
    std::atomic<bool> stop{ false };
    std::thread t{ [this] {
        while (!stop) {
            drop_file_pages();
            Sleep(300);
        }
    } };
    ~Trimmer() {
        stop = true;
        t.join();
        drop_file_pages();
    }
};
void log_errors(ggml_log_level level, const char * text, void *) {
    static const bool all = getenv("NPU_LOG");
    if (all || level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}
}
// clang-format off
#define LLAMA_FNS(X) \
    X(llama_log_set) X(llama_backend_init) X(llama_model_default_params) X(llama_context_default_params) X(llama_model_load_from_file) \
    X(llama_model_free) X(llama_init_from_model) X(llama_free) X(llama_decode) X(llama_synchronize) X(llama_get_memory) \
    X(llama_memory_clear) X(llama_state_seq_get_size) X(llama_state_seq_get_data) X(llama_state_seq_set_data) \
    X(llama_state_seq_get_size_ext) X(llama_state_seq_get_data_ext) X(llama_state_seq_set_data_ext) X(llama_memory_seq_cp) \
    X(llama_memory_seq_rm) X(llama_set_embeddings_nextn) X(llama_get_embeddings_nextn) X(llama_model_n_embd_nextn) \
    X(ggml_backend_load_all_from_path) X(ggml_backend_dev_count) X(ggml_backend_dev_get) X(ggml_backend_dev_name) \
    X(ggml_backend_cpu_buffer_type)
// clang-format on
struct Npu::Impl {
    using Feed = Npu::Feed;
    using Take = Npu::Take;
#define DECLARE(f) decltype(&::f) f = nullptr;
    LLAMA_FNS(DECLARE)
#undef DECLARE
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    std::unordered_map<std::string, const uint8_t *> weights;
    ~Impl() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    void load_dlls(const std::string & dir) {
        // 環境変数は DLL を読み込む前に決める。MM_SELECT=3: 行列積の重みと入力を 8bit にする (2 の fp16 より約9%速い。CPU 版との差は少し大きい)
        // OPLOWER=0: 途中の結果を fp16 で書かせない (fp16 の行列積の書き出しでは、まれに64列分が1つ前の64列と同じ値になる。tools/npu/npu_moe.cpp で再現できる)
        // OPFILTER=IM2COL: N-gram の畳み込みの前半を CPU に回す (後半の行列積は、下の keep_off で重みを CPU 側に置くことで回す)。NPU では HMX が使われず、この1か所で全体の約3割の時間がかかっていた
        for (auto [name, value] :
            { std::pair{ "GGML_HEXAGON_MM_SELECT", "3" }, std::pair{ "GGML_HEXAGON_OPLOWER", "0" }, std::pair{ "GGML_HEXAGON_OPFILTER", "IM2COL" } })
            if (!getenv(name)) {
                _putenv_s(name, value);
                SetEnvironmentVariableA(name, value);
            }
        const std::filesystem::path d = std::filesystem::absolute(dir);
        const wchar_t * old = _wgetenv(L"PATH");
        _wputenv_s(L"PATH", (d.wstring() + L";" + (old ? old : L"")).c_str());
        HMODULE h[3];
        const wchar_t * names[3] = { L"ggml-base.dll", L"ggml.dll", L"llama.dll" };
        for (int i = 0; i < 3; i++)
            if (!(h[i] = LoadLibraryExW((d / names[i]).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)))
                throw std::runtime_error("cannot load " + (d / names[i]).string() + " (error " + std::to_string(GetLastError()) + ")");
#define RESOLVE(f)                                                          \
    for (HMODULE m : h)                                                     \
        if (auto q = GetProcAddress(m, #f)) {                               \
            f = reinterpret_cast<decltype(f)>(reinterpret_cast<void *>(q)); \
            break;                                                          \
        }                                                                   \
    if (!f) throw std::runtime_error("missing function " #f);
        LLAMA_FNS(RESOLVE)
#undef RESOLVE
        llama_log_set(log_errors, nullptr);
        ggml_backend_load_all_from_path(d.string().c_str());
        llama_backend_init();
    }
    // 計算グラフに出てくる重みと KV の場所を控える。計算そのものには口を出さない
    bool find_weights = false;
    KvRows kv;
    int kv_found = 0;
    static bool collect(ggml_tensor * t, bool ask, void * self) {
        Impl & p = *static_cast<Impl *>(self);
        if (!ask || (!p.find_weights && p.kv_found == 30)) return !ask;
        for (ggml_tensor * s : t->src)
            if (s) {
                if (p.find_weights && s->op == GGML_OP_NONE && (s->type == GGML_TYPE_Q4_K || s->type == GGML_TYPE_Q8_0) && s->data)
                    p.weights[s->name] = (const uint8_t *) s->data;
                const ggml_tensor * c = s->view_src ? s->view_src : s;
                if (strncmp(c->name, "cache_", 6) || c->type != GGML_TYPE_F16 || !c->data) continue;
                struct {
                    const char * head;
                    const uint8_t ** to;
                } const kinds[] = { { "cache_k_l", p.kv.k }, { "cache_v_l", p.kv.v }, { "cache_idx_k_l", p.kv.ik } };
                for (auto & k : kinds)
                    if (const size_t m = strlen(k.head); !strncmp(c->name, k.head, m)) {
                        const int il = atoi(c->name + m);
                        if (il % 4 != 3 || il >= 40) continue;
                        auto & at = k.to[il / 4];
                        if (!at) p.kv_found++;
                        at = (const uint8_t *) c->data;
                    }
            }
        return false;
    }
    void open(int n_ctx, int n_seq = 1) {   // 最後の行の次が空いていることを確かめるため、1行以上余らせる
        auto cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) (n_ctx + 256) / 256 * 256;
        cp.n_batch = cp.n_ubatch = UBATCH;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.n_seq_max = (uint32_t) n_seq;
        cp.kv_unified = true;
        cp.cb_eval = collect;
        cp.cb_eval_user_data = this;
        kv = {};
        kv_found = 0;
        if (ctx) llama_free(ctx);
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("NPU context creation failed");
    }
    std::vector<uint8_t> state(uint32_t flags) {
        std::vector<uint8_t> s(llama_state_seq_get_size_ext(ctx, 0, flags));
        if (s.empty() || llama_state_seq_get_data_ext(ctx, s.data(), s.size(), 0, flags) != s.size()) throw std::runtime_error("cannot read NPU state");
        return s;
    }
    // 直接読む KV の並びが想定どおりか、正規の書き出しと比べる (この版の llama.cpp の内部の並びに頼っているため)
    void check_rows(int n) {
        const auto s = state(0);
        const uint8_t *p = s.data() + 16 + (size_t) n * 24, *q = s.data() + s.size() - 10 * (12 + (size_t) n * 512);
        bool ok = kv_found == 30 && s.size() > (size_t) n * 25600 + 10000;
        uint32_t v_trans = 1;
        if (ok) memcpy(&v_trans, p, 4);
        ok = ok && !v_trans;
        p += 16;
        for (auto * a : { kv.k, kv.v })
            for (int i = 0; i < 10 && ok; i++, p += 12 + (size_t) n * 1024) ok = !memcmp(p + 12, a[i], (size_t) n * 1024);
        for (int i = 0; i < 10 && ok; i++, q += 12 + (size_t) n * 512) ok = !memcmp(q + 12, kv.ik[i], (size_t) n * 512);
        if (!ok) throw std::runtime_error("the KV layout of this llama.dll is not the expected one");
    }
    // 位置と行の番号が一致しているか: 使った最後の行は 0 でなく、その次の行は 0 のまま
    void check_end(int n) const {
        auto used = [&](const uint8_t * p, size_t row) {
            for (size_t i = 0; i < row; i++)
                if (p[i]) return true;
            return false;
        };
        for (int i = 0; i < 10; i++)
            for (auto [p, row] : { std::pair{ kv.k[i], (size_t) 1024 }, std::pair{ kv.v[i], (size_t) 1024 }, std::pair{ kv.ik[i], (size_t) 512 } })
                if (!p || !used(p + row * (n - 1), row) || used(p + row * n, row)) throw std::runtime_error("NPU KV rows are not where they should be");
    }
    // 前半の状態を小分けに渡す。一度に渡せるのは1つの会話の全体だけなので、番号1の会話として入れ、番号0 (本体) に付け替えることを繰り返す
    void put(int from, const Feed & feed) {
        auto mem = llama_get_memory(ctx);
        auto set = [&](const std::vector<uint8_t> & s, int seq, uint32_t flags) {
            if (llama_state_seq_set_data_ext(ctx, s.data(), s.size(), seq, flags) != s.size()) throw std::runtime_error("NPU rejected the CPU state");
        };
        for (int a = 0; a < from; a += FEED) {
            set(feed(a, std::min(from, a + FEED)), 1, 0);
            llama_memory_seq_cp(mem, 1, 0, -1, -1);
            if (!llama_memory_seq_rm(mem, 1, -1, -1)) throw std::runtime_error("NPU rejected the CPU state");
        }
        set(feed(from, from), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }
    void close() {
        if (ctx) llama_free(ctx);
        ctx = nullptr;
    }
    std::vector<double> steps;
    void run(const int32_t * tok, int n, std::vector<float> * hidden = nullptr, int from = 0, const Take & take = {},
        const int32_t * place = nullptr) {   // from より前は、状態を戻してあること
        const int width = hidden ? llama_model_n_embd_nextn(model) : 0, skip = std::max(from, n - HIDDEN_MAX);
        if (hidden) {
            if (width != 8192) throw std::runtime_error("unexpected hidden size");
            hidden->resize((size_t) (n - skip) * width);
        }
        llama_set_embeddings_nextn(ctx, hidden != nullptr, false);
        if (!from) llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> t(tok, tok + n);
        std::vector<llama_pos> pos(n);
        std::vector<int32_t> one(n, 1);
        llama_seq_id zero = 0;
        std::vector<llama_seq_id *> seq(n, &zero);
        std::vector<int8_t> out(n, 0);
        for (int i = 0; i < n; i++) pos[i] = place ? place[i] : i;
        // 毎回終わるのを待つ。待たないと、計算中に次の分の入力 (KV の書き込み先など) が上書きされ、KV がずれた位置に入る
        for (int at = from; at < n; at += UBATCH) {
            llama_batch b{};
            b.n_tokens = std::min(UBATCH, n - at);
            b.token = &t[at];
            b.pos = &pos[at];
            b.n_seq_id = &one[at];
            b.seq_id = &seq[at];
            b.logits = &out[at];
            const auto t0 = std::chrono::steady_clock::now();
            if (int e = llama_decode(ctx, b)) throw std::runtime_error("NPU prefill failed (" + std::to_string(e) + ")");
            llama_synchronize(ctx);
            steps.push_back(since(t0));
            if (hidden) {
                const float * h = llama_get_embeddings_nextn(ctx);
                if (!h) throw std::runtime_error("NPU returned no hidden states");
                const int a = std::max(at, skip), e = at + b.n_tokens;
                if (a < e) memcpy(hidden->data() + (size_t) (a - skip) * width, h + (size_t) (a - at) * width, (size_t) (e - a) * width * 4);
            }
            if (take) {
                kv.from = at;
                kv.to = at + b.n_tokens;
                check_end(kv.to);
                take(kv);
            }
        }
    }
};

Npu::Npu(const std::string & dir, const std::string & path) : p_(new Impl) {
    Impl & p = *p_;
    p.load_dlls(dir);
    std::vector<ggml_backend_dev_t> dev;
    for (size_t i = 0; i < p.ggml_backend_dev_count(); i++) {
        auto d = p.ggml_backend_dev_get(i);
        if (!strncmp(p.ggml_backend_dev_name(d), "HTP", 3)) dev.push_back(d);
    }
    if (dev.empty()) throw std::runtime_error("NPU not found");
    dev.push_back(nullptr);
    Trimmer trim;
    auto mp = p.llama_model_default_params();
    mp.devices = dev.data();
    mp.n_gpu_layers = 999;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    // 出力層は CPU だけが使うので、NPU 用のメモリに置かせない (マップしたファイルのまま、読まれもしない)
    const llama_model_tensor_buft_override keep_off[] = { { "^(output|blk\\.1\\.ple_conv1d)\\.weight$", p.ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr } };
    mp.tensor_buft_overrides = keep_off;
    mp.use_extra_bufts = false;   // 準備は約28秒。NONE や DIRECT_IO、手放す間隔の変更では速くならなかった
    p.model = p.llama_model_load_from_file(path.c_str(), mp);
    if (!p.model) throw std::runtime_error("NPU model load failed");
    std::vector<int32_t> warm(32);
    for (int i = 0; i < 32; i++) warm[i] = 1000 + i;
    p.find_weights = true;
    p.open(256);
    p.run(warm.data(), 32);
    p.check_rows(32);
    p.find_weights = false;
    p.close();
}
Npu::~Npu() = default;
const uint8_t * Npu::weight(const std::string & name) const {
    auto it = p_->weights.find(name);
    if (it == p_->weights.end()) throw std::runtime_error("NPU weight not found: " + name);
    return it->second;
}
std::vector<uint8_t> Npu::prefill(
    const int32_t * tok, int n, std::vector<float> * hidden, int from, const Feed & feed, const Take & take, const int32_t * pos) {
    // KV と計算用のメモリは、この間だけ確保する
    using clk = std::chrono::steady_clock;
    auto t = clk::now();
    feed_s = take_s = 0;
    p_->open(n, from ? 2 : 1);
    open_s = since(t);
    struct Close {
        Impl & p;
        ~Close() { p.close(); }
    } c{ *p_ };
    if (from) {
        t = clk::now();
        p_->put(from, feed);
        feed_s = since(t);
    }
    const Take timed = [&](const KvRows & r) {
        const auto t0 = clk::now();
        take(r);
        take_s += since(t0);
    };
    p_->steps.clear();
    p_->run(tok, n, hidden, from, take ? timed : Take(), pos);
    step_s = p_->steps;
    return p_->state(take ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : 0);
}
}
