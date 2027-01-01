// 引数の解釈と、入力ファイルの読み込み
#include "cli.hpp"
#include "htp/layout.h"
#include <windows.h>
#include <shellapi.h>
#include <algorithm>
#include <charconv>
#include <map>
#include <stdexcept>
#include <variant>

namespace qwen4 {
std::string utf8(const wchar_t * w, int n) {
    std::string s((size_t) WideCharToMultiByte(CP_UTF8, 0, w, n, nullptr, 0, nullptr, nullptr), 0);
    WideCharToMultiByte(CP_UTF8, 0, w, n, s.data(), (int) s.size(), nullptr, nullptr);
    if (n < 0 && !s.empty()) s.pop_back();
    return s;
}
std::vector<int> read_tokens(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("cannot open tokens " + path);
    std::vector<int> t;
    for (int v; fscanf(f, "%d", &v) == 1;) t.push_back(v);
    fclose(f);
    return t;
}
std::vector<uint8_t> read_file(const std::filesystem::path & path) {
    FILE * f = _wfopen(path.c_str(), L"rb");
    if (!f) throw std::runtime_error("cannot open " + utf8(path.c_str()));
    std::vector<uint8_t> b;
    char x[65536];
    for (size_t k; (k = fread(x, 1, sizeof x, f)) > 0;) b.insert(b.end(), x, x + k);
    fclose(f);
    return b;
}
static std::vector<std::string> split(const std::string & s) {
    std::vector<std::string> v;
    for (size_t p = 0; p < s.size();) {
        const size_t e = std::min(s.find(',', p), s.size());
        v.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    return v;
}

Options parse_options(int argc, char ** argv) {
    Options o;
    std::string ask_file, images;
    // 日本語が入る値。argv では化けることがあるので、元のコマンドラインから取る
    struct Text {
        std::string * s;
    };
    struct Int {
        int *to, lo, hi;   // 受け入れる範囲
    };
    constexpr int CTX = 1 << 20, ANY = 1 << 30;
    const std::map<std::string, std::variant<Int, std::string *, Text>> known = {
        { "-p", Text{ &o.ask } },
        { "-f", &ask_file },
        { "--system", Text{ &o.system } },
        { "--think", &o.effort },
        { "--chat", Int{ &o.chat, 0, 1 } },
        { "--serve", Int{ &o.port, 1, 65535 } },
        { "--image", Text{ &images } },
        { "--image-max", Int{ &o.image_max, IMAGE_MIN * 4, IMAGE_LIMIT } },
        { "--keep-free", Int{ &o.keep_free, 0, 1 << 16 } },
        { "--mmproj", &o.mmproj },
        { "-n", Int{ &o.max_new, 0, CTX } },
        { "--ctx", Int{ &o.ctx, 1024, LAY_CTX } },
        { "-t", Int{ &o.threads, 1, 64 } },
        { "-tp", Int{ &o.wide, 0, 64 } },
        { "-b", Int{ &o.batch, 0, 4096 } },
        { "--kv", Int{ &o.kv, 4, 16 } },
        { "--mtp", Int{ &o.draft, 0, SPEC_MAX - 1 } },
        { "--mtp-model", &o.mtp_path },
        { "--npu", &o.npu_dir },
        { "--npu-min", Int{ &o.npu_min, 0, ANY } },
        { "--dump", &o.dump },
        { "--dump-from", Int{ &o.dump_from, 0, CTX } },
        { "--image-dump", &o.image_dump },
        { "--check", Int{ &o.check, 0, 1 } },
        { "--npu-logits", &o.npu_logits },
        { "--npu-check", Int{ &o.npu_check, 0, CTX } },
        { "--npu-repeat", Int{ &o.npu_repeat, 0, ANY } },
        { "--both", Int{ &o.both, 0, CTX } },
        { "--deep", &o.deep },
        { "--multi", &o.multi },
        { "--mtp-bench", &o.mtp_bench },
        { "--mtp-dump", &o.mtp_dump },
        { "--kv-compare", Int{ &o.kv_from, 0, CTX } },
        { "--bench", &o.bench },
    };
    int wide_count = 0;
    wchar_t ** wide = CommandLineToArgvW(GetCommandLineW(), &wide_count);
    const bool tokens = argv[2][0] != '-';
    o.model = argv[1];
    if (tokens) o.files = split(argv[2]);
    for (int i = tokens ? 3 : 2; i < argc; i += 2) {
        const std::string name = argv[i];
        const auto k = known.find(name);
        if (k == known.end()) throw std::runtime_error("unknown option " + name);
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + name);
        if (auto * n = std::get_if<Int>(&k->second)) {
            const std::string_view v = argv[i + 1];
            const auto r = std::from_chars(v.data(), v.data() + v.size(), *n->to);
            if (r.ec != std::errc() || r.ptr != v.data() + v.size() || *n->to < n->lo || *n->to > n->hi)
                throw std::runtime_error(name + " must be a number from " + std::to_string(n->lo) + " to " + std::to_string(n->hi));
        } else if (auto * s = std::get_if<std::string *>(&k->second)) **s = argv[i + 1];
        else *std::get<Text>(k->second).s = i + 1 < wide_count ? utf8(wide[i + 1]) : argv[i + 1];
        if (name == "-n" && !tokens && !o.max_new) throw std::runtime_error("-n must be 1 or more");   // 番号の列では、0 で生成しない
        o.have_ask |= name == "-p" || name == "-f";
    }
    LocalFree(wide);
    if (!ask_file.empty()) {
        const auto b = read_file(ask_file);
        o.ask.append(b.begin(), b.end());
    }
    o.images = split(images);

    if (!tokens && !o.have_ask && !o.chat && !o.port) throw std::runtime_error("give -p, -f, --chat 1, --serve 8080 or a token file");
    if (!o.ctx) o.ctx = o.chat ? 16384 : LAY_CTX;
    if (o.port && (tokens || o.have_ask || o.chat)) throw std::runtime_error("--serve takes no -p, -f, --chat or token file");
    if (tokens && (o.have_ask || o.chat)) throw std::runtime_error("a token file takes no -p, -f or --chat");
    if (!o.batch && (o.chat || o.check)) throw std::runtime_error("-b 0 cannot be used with --chat or --check");
    if (o.kv != 16 && o.kv != 8 && o.kv != 4) throw std::runtime_error("--kv must be 16, 8 or 4");
    if (o.files.size() > 1 && o.mtp_bench.empty() && o.multi.empty()) throw std::runtime_error("several prompts need --mtp-bench or --multi");
    o.n_gen = !tokens && !o.max_new ? 4096 : o.max_new;
    return o;
}
}
