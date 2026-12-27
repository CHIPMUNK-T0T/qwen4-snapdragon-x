// トークナイザーの照合用 (tools/tokenizer/check.py から使う)。標準入力: { u8 種類, u32 長さ, 本文 } の繰り返し。標準出力: { u32 個数, i32 番号... } の繰り返し
// 種類 0: 普通の文章、1: 書式 (制御トークンを認識)、2: 会話 (強さ \0 追加の system \0 user)、3: 番号の列 (i32) を文字に戻して長さとバイト列を返す、4: 何回も続く会話、5: 要求の JSON (messages、tools、reasoning_effort)、6: tools の JSON \0 ツール呼び出しの中身を読み、{name, arguments} の JSON を返す
#include "chat.hpp"
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
int main(int argc, char ** argv) try {
    if (argc != 2) return 1;
    _setmode(0, _O_BINARY);
    _setmode(1, _O_BINARY);
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    const qwen4::Tokenizer t(argv[1]);
    fprintf(stderr, "loaded in %.0f ms\n", std::chrono::duration<double>(clk::now() - t0).count() * 1e3);
    uint8_t k;
    uint32_t n;
    std::string s;
    double sec = 0;
    size_t bytes = 0;
    while (fread(&k, 1, 1, stdin) == 1 && fread(&n, 4, 1, stdin) == 1) {
        s.resize(n);
        if (fread(s.data(), 1, n, stdin) != n) return 2;
        std::vector<int> v;
        t0 = clk::now();
        if (k == 0) t.encode(s, v);
        else if (k == 1) t.encode_format(s, v);
        else if (k == 2) {
            const size_t a = s.find('\0'), b = s.find('\0', a + 1);
            const qwen4::ChatFormat c(t, s.substr(0, a));
            c.begin(v);
            if (b > a + 1) c.turn("system", s.substr(a + 1, b - a - 1), v);
            c.turn("user", s.substr(b + 1), v);
            c.reply(v);
        } else if (k == 4) {   // 何回も続く会話: 強さ \0 { 役 s|u|a, 思考 \1 本文 \0 }...
            std::vector<std::string> f;
            for (size_t p = 0; p < s.size();) {
                const size_t e = s.find('\0', p);
                f.push_back(s.substr(p, e - p));
                p = e + 1;
            }
            const qwen4::ChatFormat c(t, f[0]);
            c.begin(v);
            for (size_t i = 1; i < f.size(); i++) {
                const std::string x = f[i].substr(1);
                const size_t a = x.find('\1');
                if (f[i][0] == 'a') c.past(x.substr(0, a), { x.substr(a + 1) }, {}, v);
                else c.turn(f[i][0] == 's' ? "system" : "user", x.substr(a + 1), v);
            }
            c.reply(v);
        } else if (k == 5) {
            const auto r = qwen4::Json::parse(s);
            const qwen4::ChatFormat c(t, r.find("reasoning_effort")->s);
            // 画像の url には、そのトークン数が書いてある
            const auto image = [](const qwen4::Json & p, const std::string &, int) { return atoi(p.find("image_url")->find("url")->s.c_str()); };
            qwen4::write_messages(c, t, r.find("messages"), qwen4::read_tools(r.find("tools")), nullptr, v, image);
            c.reply(v);
        } else if (k == 6) {
            const size_t a = s.find('\0');
            const auto r = qwen4::Json::parse(s.substr(0, a));
            qwen4::Call c;
            std::string o = "null";
            if (qwen4::read_call(std::string_view(s).substr(a + 1), qwen4::read_tools(&r), c))
                o = "{\"name\": " + qwen4::Json::quote(c.name) + ", \"arguments\": " + c.args.dump() + "}";
            const uint32_t n = (uint32_t) o.size();
            fwrite(&n, 4, 1, stdout);
            fwrite(o.data(), 1, n, stdout);
            continue;
        } else {
            qwen4::Utf8Stream u;
            std::string o;
            for (uint32_t i = 0; i < n / 4; i++) {
                int id;
                memcpy(&id, &s[i * 4], 4);
                o += u.push(t.bytes(id));
            }
            o += u.rest();
            const uint32_t c = (uint32_t) o.size();
            fwrite(&c, 4, 1, stdout);
            fwrite(o.data(), 1, c, stdout);
            continue;
        }
        sec += std::chrono::duration<double>(clk::now() - t0).count();
        bytes += n;
        const uint32_t c = (uint32_t) v.size();
        fwrite(&c, 4, 1, stdout);
        fwrite(v.data(), 4, c, stdout);
    }
    fprintf(stderr, "%.1f MB/s\n", bytes / sec * 1e-6);
    return 0;
} catch (const qwen4::Refused & e) {
    fprintf(stderr, "refused: %s\n", e.message.c_str());
    return 1;
} catch (const std::exception & e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
