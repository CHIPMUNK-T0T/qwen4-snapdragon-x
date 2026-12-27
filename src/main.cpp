// 文章で使う: qwen4 <model.gguf> -p "質問" | -f 質問.txt | --chat 1
//   [-n 最大生成数] [--think off|low|high|xhigh (既定 off)] [--system "指示"] [--npu off (NPU を使わない)] [--ctx 対話の最大トークン数]
//   [--image a.png,b.jpg] [--image-max 1枚の最大トークン数] [--mmproj mmproj.gguf]
// API として使う: qwen4 <model.gguf> --serve 8080 [--ctx 1会話の最大トークン数 (既定 262144)] [-n 返答の上限] [--think 既定の強さ] [--keep-free 空けておくメモリ MB (既定 2048)]。src/server.cpp
// 番号の列で使う: qwen4 <model.gguf> <tokens.txt> [-n 生成数]。<|image_pad|> 1個が、--image の画像1枚になる
//   共通: [-t スレッド数] [-tp 長い Prefill のスレッド数] [-b まとめるトークン数 (0 で1トークンずつ)] [--kv 16|8|4]
//         [--mtp 先読み数 (生成時の既定は2、0で使わない)] [--mtp-model MTPのGGUF] [--npu llama.dllのフォルダー] [--npu-min N]
//   照合: [--dump 途中結果.bin] [--dump-from 開始位置] (1トークンずつ計算する) [--state-out 状態.own] [--state-in NPUの状態]
//         [--image-dump 番号の列と画像の埋め込み] (tools/ref/vision_ref.cpp 用)
// 調査用の機能 (--check、--bench、--multi など) は src/probe.cpp
#include "cli.hpp"
#include "memory.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include "meter.hpp"
#include <psapi.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>

namespace fs = std::filesystem;
namespace qwen4 {
static void print_memory(const char * what) {
    const FreeMemory f = free_memory();
    PROCESS_MEMORY_COUNTERS_EX p{};
    p.cb = sizeof p;
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &p, sizeof p);
    fprintf(stderr, "%s: PC free %.1f GB (%.1f GB can be allocated), private %.1f GB\n", what, f.physical / 1073741824.0, f.commit / 1073741824.0,
        p.PrivateUsage / 1073741824.0);
}

State Session::state(int more) const {
    State s((int) tok.size() + more, o.kv);
    s.images = images;
    return s;
}
void Session::read_npu(State & s, const int * add, int count) {
    auto t = Clock::now();
    std::vector<float> hidden;
    const int from = s.pos;
    m.read_npu(s, *npu, add, count, o.draft ? &hidden : nullptr);
    fprintf(stderr, "NPU prefill %d tokens after %d, %.1f tok/s (to NPU %.3f s, from NPU %.3f s, setup %.3f s)\n", count, from, count / seconds(t), npu->feed_s,
        npu->take_s, npu->open_s);
    if (!o.draft) return;
    t = Clock::now();
    m.warm_mtp(s, hidden.data(), (int) (hidden.size() / HCD));
    fprintf(stderr, "mtp cache %.3f s\n", seconds(t));
    m.prof.reset();
}

void Session::read(State & s, const int * add, int count) {
    const int from = s.pos, end = from + count;
    while (s.pos < end) {
        const Run r = next_run(s.images, s.pos, end);
        const int n = r.to - s.pos;
        const int * t = add + (s.pos - from);
        if (npu && !r.image && n >= o.npu_min) read_npu(s, t, n);
        else m.prefill(s, t, n, 128, false);
    }
}

// 画像の埋め込みを計算し、tok の <|image_pad|> 1個を、その画像のトークン数だけ並べる
static std::vector<Image> load_images(const Options & o, std::vector<int> & tok) {
    std::vector<Image> images;
    if (o.images.empty()) return images;
    const Vision vision(o.mmproj);
    Pool pool(o.threads, std::max(0, o.wide - o.threads));
    size_t at = 0;
    for (const std::string & name : o.images) {
        FILE * f = _wfopen(fs::path(std::u8string(name.begin(), name.end())).c_str(), L"rb");
        if (!f) throw std::runtime_error("cannot open " + name);
        std::vector<uint8_t> file;
        char x[65536];
        for (size_t k; (k = fread(x, 1, sizeof x, f)) > 0;) file.insert(file.end(), x, x + k);
        fclose(f);
        const Bitmap b = fit_image(decode_image(file.data(), file.size()), o.image_max);
        at = (size_t) (std::find(tok.begin() + (ptrdiff_t) at, tok.end(), IMAGE_PAD) - tok.begin());
        if (at == tok.size()) throw std::runtime_error("more images than <|image_pad|>");
        const auto t = Clock::now();
        Image m{ (int) at, b.h / 32, b.w / 32, image_key(b), std::make_shared<const std::vector<float>>(vision.encode(b, pool)) };
        fprintf(stderr, "%s: %dx%d, %d tokens, %.2f s\n", name.c_str(), b.w, b.h, m.count(), seconds(t));
        tok.insert(tok.begin() + (ptrdiff_t) at, (size_t) m.count() - 1, IMAGE_PAD);
        at += (size_t) m.count();
        images.push_back(std::move(m));
    }
    return images;
}
// 形式: i32 トークン数, 画像の数, トークン列, 画像ごとに { i32 列, 行数, 列数, 埋め込み }
static void dump_images(const std::string & path, const std::vector<int> & tok, const std::vector<Image> & images) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot open image dump");
    const int head[2] = { (int) tok.size(), (int) images.size() };
    fwrite(head, 4, 2, f);
    fwrite(tok.data(), 4, tok.size(), f);
    for (const Image & m : images) {
        const int g[3] = { m.at, m.rows, m.cols };
        fwrite(g, 4, 3, f);
        fwrite(m.x->data(), 4, m.x->size(), f);
    }
    fclose(f);
}

// 指定が無いファイルの場所と先読み数を決める。long_input: 1回の質問でも、NPU の準備 (約28秒、約750 J) の元が取れる長さか
static void fill_defaults(Options & o, bool long_input) {
    const fs::path models = fs::path(o.model).parent_path() / "..";
    if (o.mmproj.empty()) o.mmproj = (models / "qwen4-mmproj" / "mmproj-Qwen4-35B-A3B-Q8_0.gguf").string();
    if (o.mtp_path.empty()) o.mtp_path = (models / "qwen4-mtp" / "mtp-Qwen4-35B-A3B-Q4_0.gguf").string();
    if (o.npu_dir.empty() && o.files.empty() && (o.chat || o.port || long_input)) {   // 長い入力は NPU で読む (電力量が CPU の半分以下)
        wchar_t exe[1024];
        GetModuleFileNameW(nullptr, exe, 1024);
        const fs::path d = fs::path(exe).parent_path() / "../../third_party/geniex-v0.14.0/sdk/sdk-windows-arm64/lib/llama_cpp";
        std::error_code ec;
        if (fs::exists(d / "llama.dll", ec)) {
            o.npu_dir = fs::weakly_canonical(d).string();
            fprintf(stderr, "preparing the NPU (about 28 s, --npu off to skip)\n");
        } else fprintf(stderr, "NPU library not found, reading on the CPU\n");
    }
    if (o.npu_dir == "off") o.npu_dir.clear();
    if (!o.mtp_bench.empty() || !o.multi.empty()) o.draft = 1;   // 先読み数は一覧で指定する。ここでは重みを載せるだけ
    if (o.draft < 0) {
        o.draft = o.n_gen && o.dump.empty() && !o.check && !o.kv_from && o.bench.empty() ? 2 : 0;
        if (o.draft && !fs::exists(o.mtp_path)) {
            fprintf(stderr, "no MTP weights at %s, generating without drafts\n", o.mtp_path.c_str());
            o.draft = 0;
        }
    }
}

static int serve(Session & s, const Tokenizer & t) {
    ServeOptions p;
    p.port = s.o.port;
    p.ctx = s.o.ctx;
    p.kv = s.o.kv;
    p.draft = s.o.draft;
    p.npu_min = s.o.npu_min;
    p.max_new = s.o.max_new;
    p.effort = s.o.effort;
    p.image_max = s.o.image_max;
    p.keep_free = s.o.keep_free;
    if (fs::exists(s.o.mmproj)) p.mmproj = s.o.mmproj;
    else fprintf(stderr, "no vision weights at %s, images are refused\n", s.o.mmproj.c_str());
    return serve(s.m, s.npu, t, p);
}

static bool read_line(std::string & line) {
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    if (DWORD mode; GetConsoleMode(h, &mode)) {
        wchar_t b[8192];
        DWORD k = 0;
        if (!ReadConsoleW(h, b, 8192, &k, nullptr)) return false;
        line = utf8(b, (int) k);
    } else if (!std::getline(std::cin, line)) return false;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    return !line.empty();
}
static int chat(Session & s, const Tokenizer & t, const ChatFormat & f) {
    const Options & o = s.o;
    State st(o.ctx, o.kv);
    st.images = s.images;
    std::vector<int> in = s.tok;
    if (!o.have_ask) printf("質問を入力してください (空行で終了)\n");
    for (bool first = true;; first = false) {
        if (!first || !o.have_ask) {
            printf("\n> ");
            fflush(stdout);
            std::string line;
            if (!read_line(line)) break;
            // 前の返答の終わりの印は、まだ状態に入っていない
            if (!first) {
                in.clear();
                t.encode_format("<|im_end|>\n", in);
            }
            f.turn("user", line, in);
            f.reply(in);
        }
        const int n = (int) in.size(), room = o.ctx - st.pos - n - SPEC_MAX;
        if (room < 1) {
            fprintf(stderr, "context is full\n");
            break;
        }
        auto t0 = Clock::now();
        int done = 0;
        if (s.npu && n > o.npu_min) s.read(st, in.data(), done = n - 1);
        const float * logits = s.m.prefill(st, in.data() + done, n - done, o.batch);
        const double read_s = seconds(t0);
        t0 = Clock::now();
        Model::SpecStats ss;
        Utf8Stream u;
        int k = 0;
        s.m.generate(
            st, logits, std::min(o.n_gen, room), o.draft,
            [&](int x) {
                if (is_end(x)) return false;
                k++;
                const std::string b = u.push(t.bytes(x));
                fwrite(b.data(), 1, b.size(), stdout);
                fflush(stdout);
                return true;
            },
            ss);
        const double gen_s = seconds(t0);
        printf("%s\n", u.rest().c_str());
        fflush(stdout);
        fprintf(stderr, "[%d + %d tokens, first %.2f s, %.1f tok/s, drafts accepted %d/%d, context %d/%d]\n", n, k, read_s, k / gen_s,
            std::accumulate(ss.hit, ss.hit + SPEC_MAX, 0), ss.drafted, st.pos, o.ctx);
    }
    fflush(stdout);
    return 0;
}

// 層ごとの途中結果を dump_ref と同じ形式で書く
static void write_layer(FILE * f, const char * name, int il, const float * x, int c) {
    std::string s = name;
    if (il >= 0) s += "-" + std::to_string(il);
    const uint32_t len = (uint32_t) s.size(), type = 0;
    const int64_t ne[4] = { c, 1, 1, 1 };
    fwrite(&len, 4, 1, f);
    fwrite(s.data(), 1, len, f);
    fwrite(&type, 4, 1, f);
    fwrite(ne, 8, 4, f);
    fwrite(x, 4, (size_t) c, f);
}
// 入力を読み終えた時点の状態 (tools/npu/state.py で読む)
static void write_state(const std::string & path, const State & st) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot open state file");
    const int n = st.pos;
    fwrite(&n, 4, 1, f);
    auto ring = [&](const std::vector<float> & v, int keep, int size, int width) {   // 環状に持つ畳み込みの履歴の、最後の keep 個
        for (int p = 0; p < keep; p++) {
            const int at = n - keep + (p + keep - n % keep) % keep;
            fwrite(&v[(size_t) ((at + size) % size) * width], 4, (size_t) width, f);
        }
    };
    for (int il = 0; il < N_LAYER; il++) {
        if (is_attn(il)) {
            for (const KvCache * c : { &st.k[il], &st.v[il] })
                for (int p = 0; p < n; p++)
                    for (int h = 0; h < 2; h++) {
                        float x[KV_DIM];
                        kv_get(c->bits, c->at(h, p), x);
                        fwrite(x, 4, KV_DIM, f);
                    }
            fwrite(st.ip[il].data(), 4, (size_t) (n / POOL) * IDX_DIM, f);
        } else {
            ring(st.conv[il], 3, CONV_RING, GDN_CH);
            const std::vector<float> x(st.s[il].begin(), st.s[il].end());
            fwrite(x.data(), 4, x.size(), f);
        }
    }
    ring(st.ple, 9, PLE_RING, HCD);
    fclose(f);
}

// 入力を1回読み、続きを生成する。tk が無ければ番号で出す
static int run(Session & s, const Tokenizer * tk) {
    const Options & o = s.o;
    const std::vector<int> & tok = s.tok;
    const int n = (int) tok.size();
    State st = s.state(o.n_gen + 1 + SPEC_MAX);
    FILE * dump = nullptr;
    if (!o.dump.empty()) {
        dump = fopen(o.dump.c_str(), "wb");
        if (!dump) throw std::runtime_error("cannot open dump file");
        s.m.tap = [&](const char * name, int il, const float * x, int c) {
            if (st.pos >= o.dump_from) write_layer(dump, name, il, x, c);
        };
    }
    const int on_npu = dump ? std::min(o.dump_from, n - 1) : n - 1;   // 最後の1トークン (照合時は書き出す範囲) は CPU で計算し、logits を得る
    if (s.npu && on_npu >= o.npu_min) {
        s.read(st, tok.data(), on_npu);
        print_memory("after NPU prefill");
    }
    if (!o.state_in.empty()) {   // NPU が先頭を処理した状態から続ける
        const auto b = read_file(o.state_in);
        const auto t = Clock::now();
        s.m.import_llama(st, b.data(), b.size(), tok.data(), n);
        fprintf(stderr, "imported %d tokens in %.3f s\n", st.pos, seconds(t));
        if (st.pos == n && o.state_out.empty()) throw std::runtime_error("the prompt needs at least one token after the imported state");
    }
    const int from = st.pos, rest = n - from;
    const bool one_by_one = dump || !o.batch;
    const float * logits = nullptr;
    auto t = Clock::now();
    if (rest && !one_by_one) logits = s.m.prefill(st, &tok[(size_t) from], rest, o.batch);
    else
        for (int i = from; i < n; i++) logits = s.m.step(st, tok[(size_t) i], (dump && i >= o.dump_from) || i + 1 == n);
    fprintf(stderr, "prompt %d tokens, %.2f tok/s\n", rest, rest / seconds(t));
    if (!one_by_one) s.m.prof.print(rest);
    s.m.prof.reset();
    if (!o.state_out.empty()) {
        s.m.commit(st);
        write_state(o.state_out, st);
    }

    t = Clock::now();
    int shown = 0;
    Utf8Stream u;
    Model::SpecStats ss;
    s.m.generate(
        st, logits, o.n_gen, o.draft,
        [&](int x) {
            if (tk && is_end(x)) return false;   // 番号の列で使うときは、終了の印でも止めない
            shown++;
            if (tk) {
                const std::string b = u.push(tk->bytes(x));
                fwrite(b.data(), 1, b.size(), stdout);
            } else printf("%d\n", x);
            fflush(stdout);
            return true;
        },
        ss);
    if (o.draft && o.n_gen) {
        fprintf(stderr, "drafts accepted per round %.2f of %d, position hit rates", ss.rounds ? std::accumulate(ss.hit, ss.hit + SPEC_MAX, 0.0) / ss.rounds : 0,
            o.draft);
        for (int i = 0; i < o.draft; i++) fprintf(stderr, " %.0f%%", 100.0 * ss.hit[i] / std::max(1, i ? ss.hit[i - 1] : ss.rounds));
        fprintf(stderr, "\n");
    }
    if (tk) printf("%s\n", u.rest().c_str());
    if (o.n_gen) {
        fprintf(stderr, "generated %d tokens, %.2f tok/s\n", shown, shown / seconds(t));
        s.m.prof.print(std::max(1, shown));
    }
    if (dump) {
        s.m.tap = {};
        fclose(dump);
    }
    return 0;
}

static int start(Options o) {
    if (o.port) take_port(o.port);
    std::unique_ptr<Tokenizer> tk;
    std::unique_ptr<ChatFormat> format;
    std::vector<int> tok;
    if (o.files.empty()) {
        SetConsoleOutputCP(CP_UTF8);
        tk = std::make_unique<Tokenizer>(o.model);
        format = std::make_unique<ChatFormat>(*tk, o.effort);
        format->begin(tok);
        if (!o.system.empty()) format->turn("system", o.system, tok);
        if (o.have_ask) {
            format->open("user", tok);
            for (size_t i = 0; i < o.images.size(); i++) tk->encode_format("<|vision_start|><|image_pad|><|vision_end|>", tok);
            tk->encode(o.ask, tok);
            format->close(tok);
            format->reply(tok);
        }
    } else tok = read_tokens(o.files[0]);
    if (tok.empty()) throw std::runtime_error("no tokens");
    fill_defaults(o, tok.size() >= 4096);
    std::vector<Image> images = load_images(o, tok);
    if (!o.image_dump.empty()) dump_images(o.image_dump, tok, images);

    std::unique_ptr<Npu> npu;
    if (!o.npu_dir.empty()) {
        print_memory("start");
        const auto t = Clock::now();
        std::unique_ptr<Meter> meter;
        if (getenv("QWEN4_PROF")) {
            meter = std::make_unique<Meter>();
            meter->start();
        }
        npu = std::make_unique<Npu>(o.npu_dir, o.model);
        if (meter) meter->stop("NPU load", 0);
        fprintf(stderr, "NPU ready in %.1f s\n", seconds(t));
        print_memory("NPU loaded");
    }
    Model m(
        o.model, o.threads, npu ? Model::Shared([&](const std::string & n) { return npu->weight(n); }) : Model::Shared(), o.draft ? o.mtp_path : "", o.wide);
    if (npu) print_memory("model loaded");
    Session s{ o, m, npu.get(), std::move(tok), std::move(images) };
    if (o.port) return serve(s, *tk);
    if (o.chat) return chat(s, *tk, *format);
    if (const int r = probe(s); r >= 0) return r;
    return run(s, tk.get());
}
}

int main(int argc, char ** argv) try {
    if (argc < 3) {
        fprintf(stderr,
            "usage: qwen4 model.gguf (-p \"text\" | -f text.txt | --chat 1 | --serve 8080 | tokens.txt) [-n N] [-t threads] [--think off|low|high|xhigh]\n");
        return 1;
    }
    const int r = qwen4::start(qwen4::parse_options(argc, argv));
    fflush(stdout);   // NPU の DLL を使うと、終了時に書き残しが捨てられる
    return r;
} catch (const std::exception & e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
