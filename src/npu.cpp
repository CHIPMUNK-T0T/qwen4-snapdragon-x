#include "npu.hpp"
#include "htp_weights.hpp"
#include "memory.hpp"
#include "q4npu.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

static_assert(LAY_SEG == KV_SEG && LAY_ROW == kv_row_bytes(8));
static HMODULE driver;   // libcdsprpc.dll。ドライバーと一緒に入っている
template <class F> static F entry(const char * name, F) { return (F) (void *) GetProcAddress(driver, name); }
extern "C" {   // qaic の作った q4npu_stub.c が呼ぶ
int remote_handle64_open(const char * n, remote_handle64 * h) { return entry("remote_handle64_open", remote_handle64_open)(n, h); }
int remote_handle64_invoke(remote_handle64 h, uint32_t s, remote_arg * a) {
    static const auto f = entry("remote_handle64_invoke", remote_handle64_invoke);
    return f(h, s, a);
}
int remote_handle64_close(remote_handle64 h) { return entry("remote_handle64_close", remote_handle64_close)(h); }
}

namespace qwen4 {
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static void check(int r, const char * what) {
    if (!r) return;
    char s[100];
    snprintf(s, sizeof s, "%s failed on the NPU (0x%x)", what, (unsigned) r);
    throw std::runtime_error(s);
}
static HMODULE load_driver() {
    namespace fs = std::filesystem;
    wchar_t win[MAX_PATH];
    GetWindowsDirectoryW(win, MAX_PATH);
    const fs::path store = fs::path(win) / "System32/DriverStore/FileRepository";
    WIN32_FIND_DATAW d;
    HMODULE m = nullptr;
    if (const HANDLE h = FindFirstFileW((store / "qcnspmcdm8380.inf_arm64_*").c_str(), &d); h != INVALID_HANDLE_VALUE) {
        do m = LoadLibraryW((store / d.cFileName / "libcdsprpc.dll").c_str());
        while (!m && FindNextFileW(h, &d));
        FindClose(h);
    }
    if (!m) throw std::runtime_error("the NPU driver was not found");
    return m;
}

struct Npu::Impl {
    static constexpr int DOMAIN_CDSP = 3;
    decltype(&fastrpc_mmap) map = nullptr;
    decltype(&fastrpc_munmap) unmap = nullptr;
    void * (*alloc)(int, uint32_t, int) = nullptr;
    void (*release)(void *) = nullptr;
    int (*to_fd)(void *) = nullptr;
    remote_handle64 h = 0;
    struct Block {
        int fd;
        size_t size;
        bool shared;
    };
    std::mutex mu;   // blocks を守る
    std::map<uint8_t *, Block> blocks;
    std::map<std::string, const uint8_t *> names;
    uint8_t * state = nullptr;
    NpuInput in[2] = {};
    float16_t * res = nullptr;

    // share: NPU の番地に張れるようにする。張らないものは、呼び出しの引数に使う
    uint8_t * get(size_t n, bool share) {
        n = (n + 4095) / 4096 * 4096;
        auto * p = (uint8_t *) alloc(25, 1, (int) n);
        if (!p) throw std::bad_alloc();
        Block b{ to_fd(p), n, false };
        if (share) {
            if (b.fd < 0 || map(DOMAIN_CDSP, b.fd, p, 0, n, FASTRPC_MAP_FD_DELAYED)) {
                release(p);
                throw std::bad_alloc();
            }
            b.shared = true;
        }
        std::lock_guard l(mu);
        blocks[p] = b;
        return p;
    }
    int fd(uint8_t * p) {
        std::lock_guard l(mu);
        return blocks.at(p).fd;
    }
    void put(uint8_t * p) {
        Block b;
        {
            std::lock_guard l(mu);
            const auto i = blocks.find(p);
            if (i == blocks.end()) return;
            b = i->second;
            blocks.erase(i);
        }
        if (b.shared) unmap(DOMAIN_CDSP, b.fd, p, b.size);
        release(p);
    }
    ~Impl() {
        if (h) q4npu_close(h);
        while (!blocks.empty()) put(blocks.begin()->first);
    }
    void open(const std::string & dir);
    void weights(const std::string & model, std::vector<int> & fds);
};
void Npu::Impl::open(const std::string & dir) {
    if (!std::filesystem::exists(std::filesystem::path(dir) / "libq4npu_skel.so")) throw std::runtime_error("no NPU program in " + dir);
    const std::string native = std::filesystem::absolute(dir).make_preferred().string();
    SetEnvironmentVariableA("ADSP_LIBRARY_PATH", native.c_str());
    _putenv_s("ADSP_LIBRARY_PATH", native.c_str());   // ドライバーがどちらを見ても同じになるようにする
    if (!driver) driver = load_driver();
    map = entry("fastrpc_mmap", fastrpc_mmap), unmap = entry("fastrpc_munmap", fastrpc_munmap);
    alloc = (decltype(alloc)) (void *) GetProcAddress(driver, "rpcmem_alloc");
    release = (decltype(release)) (void *) GetProcAddress(driver, "rpcmem_free");
    to_fd = (decltype(to_fd)) (void *) GetProcAddress(driver, "rpcmem_to_fd");
    const auto control = entry("remote_session_control", remote_session_control);
    if (!map || !unmap || !alloc || !release || !to_fd || !control) throw std::runtime_error("the NPU driver is too old");
    remote_rpc_control_unsigned_module u{ DOMAIN_CDSP, 1 };
    check(control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u), "unsigned mode");
    check(q4npu_open("file:///libq4npu_skel.so?q4npu_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h), "open");
}
// 層ごとに並べ替える。元のファイルのページは、溜まる前に手放す
void Npu::Impl::weights(const std::string & model, std::vector<int> & fds) {
    const Gguf g(model);
    std::vector<Strip> strips;
    HtpWeights w(g, strips);
    auto run = [&] {
        std::atomic<size_t> next{ 0 };
        std::vector<std::jthread> team;
        for (int i = 0; i < 8; i++)
            team.emplace_back([&] {
                for (size_t a; (a = next.fetch_add(64)) < strips.size();)
                    for (size_t k = a; k < std::min(a + 64, strips.size()); k++) strips[k].run();
            });
        team.clear();
        strips.clear();
    };
    for (int il = 0; il < LAY_LAYERS; il++) {
        uint8_t * p = get((size_t) lay_layer_size(il), true);
        fds.push_back(fd(p));
        w.layer(il, p);
        run();
        if (il % 8 == 7) drop_file_pages();
        const std::string b = "blk." + std::to_string(il) + ".";
        auto name = [&](const char * n, size_t at) { names[b + n + ".weight"] = p + at; };
        name("ffn_gate_exps", 0), name("ffn_up_exps", LAY_PART), name("ffn_down_exps", 2 * LAY_PART);
        name("ffn_gate_shexp", LAY_SHARED), name("ffn_up_shexp", LAY_SHARED + LAY_SHARED_PART), name("ffn_down_shexp", LAY_SHARED + 2 * LAY_SHARED_PART);
        name("hc_attn_down_inject", LAY_HC + LAY_HC_DOWN), name("hc_attn_up", LAY_HC + LAY_HC_UP);
        name("hc_ffn_down_inject", LAY_HC + LAY_HC_SIZE + LAY_HC_DOWN), name("hc_ffn_up", LAY_HC + LAY_HC_SIZE + LAY_HC_UP);
        if (lay_is_qsa(il)) name("attn_q", LAY_MIX), name("attn_output", LAY_Q_O), name("attn_k", LAY_Q_K), name("attn_v", LAY_Q_V);
        else name("attn_qkv_gate", LAY_MIX), name("ssm_out", LAY_D_OUT);
    }
    uint8_t * p = get(LAY_N_END, true);
    fds.push_back(fd(p));
    w.ngram(p);
    run();
    names["blk.1.ple_key.weight"] = p, names["blk.1.ple_value.weight"] = p + LAY_N_VALUE;
}

Npu::Npu(const std::string & dir, const std::string & model) : p_(std::make_unique<Impl>()) {
    Impl & p = *p_;
    p.open(dir);
    std::vector<int> fds;
    p.weights(model, fds);
    p.state = p.get(LAY_S_END, true);
    fds.push_back(p.fd(p.state));
    for (NpuInput & x : p.in)
        x = { (float16_t *) p.get((size_t) STEP * 2048 * 2, false), (float16_t *) p.get((size_t) STEP * 2048 * 2, false),
            (float *) p.get((size_t) (3 + STEP) * 64 * 4, false) };
    p.res = (float16_t *) p.get((size_t) STEP * 4 * 2048 * 2, false);
    check(q4npu_start(p.h, fds.data(), (int) fds.size()), "start");
    kv_memory = this;
}
Npu::~Npu() { kv_memory = &plain_memory; }
const uint8_t * Npu::weight(const std::string & name) const {
    const auto i = p_->names.find(name);
    if (i == p_->names.end()) throw std::runtime_error("not shared with the NPU: " + name);
    return i->second;
}
uint8_t * Npu::get(size_t n) { return p_->get(n, true); }
void Npu::put(uint8_t * p) { p_->put(p); }
uint8_t * Npu::state() const { return p_->state; }
const NpuInput & Npu::input(int i) const { return p_->in[i]; }
void Npu::begin(const KvSegments & kv, int n) {
    const auto t = Clock::now();
    pass_s = 0;
    std::fill(std::begin(part_s), std::end(part_s), 0.0);
    std::vector<int> fds;
    for (int k = 0; k < LAY_LAYERS / 4; k++)
        for (int i = 0; i * KV_SEG < n; i++) fds.push_back(p_->fd(kv.layer(k)[i]));
    check(q4npu_begin(p_->h, fds.data(), (int) fds.size()), "begin");
    begin_s = seconds(t);
}
const float16_t * Npu::pass(int i, int P, int T, bool want) {
    constexpr int THREADS = 4;
    const auto t = Clock::now();
    const NpuInput & x = p_->in[i];
    uint64 us[7] = {};
    check(q4npu_pass(p_->h, P, T, LAY_LAYERS, THREADS, 0, (const uint8_t *) x.emb, T * 2048 * 2, (const uint8_t *) x.words, T * 2048 * 2,
              (const uint8_t *) x.rot, (3 + T) * 64 * 4, (uint8_t *) p_->res, want ? T * 4 * 2048 * 2 : 0, us, 7),
        "pass");
    check(us[6] != (uint64) (P + T), "pass");   // 失敗しても、戻り値が 0 で届くことがある。最後まで計算したら P + T が入る
    pass_s += seconds(t);
    for (int k = 0; k < 6; k++) part_s[k] += (double) us[k] * 1e-6;
    return want ? p_->res : nullptr;
}
void Npu::end() noexcept { q4npu_end(p_->h); }
}
