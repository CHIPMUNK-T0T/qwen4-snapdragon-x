// ツール呼び出しの読み取りと、引数の逐次送信の試験 (モデル不要)。call_test [回数] [種]
// 乱数で作った呼び出し (壊れたものも) を好きな所で切って CallStream に渡し、つなげた断片が、一括の結果 (read_call の args.dump()) と同じかを見る
#include "chat.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
using namespace qwen4;
static int bad = 0;
static void check(bool ok, const char * what, const std::string & s = "") {
    if (ok) return;
    if (++bad <= 10) printf("FAIL %s: %s\n", what, Json::quote(s).c_str());
}
static bool utf8(const std::string & s) { return Json::quote(s).find("\xEF\xBF\xBD") == std::string::npos || s.find("\xEF\xBF\xBD") != std::string::npos; }
static bool parses(const std::string & s) {
    try {
        Json::parse(s);
        return true;
    } catch (const std::exception &) { return false; }
}
// 足りない括弧を補う読み方 (LangChain の parse_partial_json など) でも読めないか。最後の1文字で初めて括弧が食い違えばよい
static bool spoiled(const std::string & s) {
    std::string open;
    bool in = false, esc = false;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (in) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in = false;
        } else if (c == '"') in = true;
        else if (c == '{' || c == '[') open += c == '{' ? '}' : ']';
        else if (c == '}' || c == ']') {
            if (open.empty() || open.back() != c) return i + 1 == s.size();
            open.pop_back();
        }
    }
    return false;
}
int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 100000;
    std::mt19937 r(argc > 2 ? (unsigned) atoi(argv[2]) : 1);
    auto roll = [&](int k) { return (int) (r() % (unsigned) k); };
    auto any = [&](const std::vector<std::string> & v) { return v[(size_t) roll((int) v.size())]; };
    const Json list = Json::parse(
        R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"},"path":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"},"a":{"type":"array"},"o":{"type":"object"},"sn":{"type":["string","null"]},"e":{"enum":["x","1"]},"r":{"$ref":"#/$defs/s"},"any":{}},"$defs":{"s":{"type":"string"}}}}},{"type":"function","function":{"name":"bare"}}])");
    const auto tools = read_tools(&list);
    const std::vector<std::string> bits = { "a", " ", "\n", "\n", "\r", "\r\n", "\t", "\"", "\\", "/", "{", "}", ">", "<", "日本語", "が", "é", "👍🏽", "𠮷",
        "\x01", "\x7f", "\b", std::string(1, '\0'), "</parameter>", "</parameter>\n", "</parameter>\n</function>", "</parameter>\n<parameter", "</param",
        "<parameter=", "</function>", "</function>\n", "\xEF\xBF\xBD", "null", "12", "code();\n" },
                                   broken = { "\xE3", "\xE3\x81", "\xF0\x9F\x91", "\xFF", "\x80", "\xC0\x80", "\xED\xA0\x80" };
    const std::vector<std::string> json = { "1", "-0", "1.0", "1e5", "12345678901234567890", "true", "True", "False", "null", "None", "\"s\"", "[]",
        "[1, {\"a\": [\"日\\n\", null]}]", "{\"k\":{\"x\":[1,2]},\"k\":3}", " [1]\n", "[1, 2", "{\"a\": }", "{\"a\": \"</parameter>\"}", "abc", "" },
                                   keys = { "text", "text", "text", "path", "n", "b", "a", "o", "sn", "e", "r", "any", "数", "un known", "" };
    std::map<std::string, int> codes;
    long whole = 0, twice = 0, early = 0, pieces = 0;
    for (int it = 0; it < n; it++) {
        const std::string nl = roll(12) ? "\n" : any({ "", "\r\n", " \n ", "\n\n" });
        std::string s = any({ "\n", "\n", "\n", "", " \r\n" })
            + "<function=" + (roll(20) ? "write" : any({ "bare", "other", " write ", "", "wr\nite", "書く" })) + ">" + nl;
        const bool dirty = !roll(5);
        for (int k = roll(5); k--;) {
            std::string v;
            if (roll(3))
                for (int q = roll(9); q--;) v += dirty && !roll(4) ? any(broken) : any(bits);
            else v = any(json);
            const std::string in = roll(10) ? "\n" : any({ "", "\r\n", "\r", "\n\n" });
            s += "<parameter=" + any(keys) + ">" + in + v + in + "</parameter>" + nl;
        }
        s += "</function>" + any({ "\n", "\n", "", " \n" });
        if (!roll(3))
            for (int k = 1 + roll(2); k--;) {
                const size_t at = (size_t) roll((int) s.size() + 1);
                if (roll(2)) s.insert(at, any(bits));
                else s.erase(at, (size_t) (1 + roll(roll(2) ? 3 : 30)));
            }
        Call c;
        Fault f;
        const bool ok = read_call(s, tools, c, &f);
        if (!ok || !f.code.empty()) {
            codes[f.code]++;
            check(!f.code.empty() && f.at <= s.size() && !f.what.empty() && parses(f.json(0)), "fault", s);
            check(ok == (f.code == "invalid_json"), "fault code", s);
        }
        std::string one;
        for (int way = 0; way < 3; way++) {   // 1バイトずつ、数バイトずつ、長短まぜて
            std::string t, all, left;
            CallStream x(t, tools);
            x.begin();
            for (size_t p = 0; p < s.size();) {
                const size_t k = way == 0 ? 1 : (size_t) (1 + roll(way == 1 ? 6 : 60));
                t += s.substr(p, k);
                p += k;
                const std::string o = x.push();
                check(o.empty() || x.open(), "sent before it is open", s);
                check(utf8(o), "cut inside a character", s);
                check(o.empty() || !parses(all + o), "looks finished too early", s);
                all += o;
                pieces += !o.empty();
                if (x.open()) check(spoiled(all + x.spoil()), "a cut call could still be repaired", s);
            }
            check(all == x.sent(), "sent", s);
            if (way == 0) one = all;
            else check(all == one, "depends on where the text was cut", s);
            if (!ok) continue;
            if (!x.rest(c.args, left)) {
                check(false, "does not match the whole result", s);
                continue;
            }
            all += left;
            early += way == 0 && !one.empty();
            whole += way == 0;
            if (all == c.args.dump()) continue;
            const auto items = c.args.items();
            check(items.size() < c.args.o.size() && parses(all) && Json::parse(all).dump() == c.args.dump(), "differs without a repeated name", s);
            twice += way == 0;
        }
    }
    // 長い文字列は、書いている途中で送る。遅れは、閉じる印かもしれない末尾の分だけ
    {
        std::string t;
        CallStream x(t, tools);
        x.begin();
        size_t got = 0;
        auto add = [&](const std::string & s) {
            t += s;
            got += x.push().size();
        };
        add("\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n<parameter=text>\n");
        size_t base = got;
        std::string v;
        bool fine = x.open() && base;
        for (int i = 0; i < 2000; i++) {
            v += "行 " + std::to_string(i) + "\n";
            add("行 " + std::to_string(i) + "\n");
            fine = fine && got + 1 >= base + Json::quote(v).size() - 2 - 1;
        }
        check(fine, "a long text is not sent while it is written");
    }
    // null を許す引数だけ、None を null と読む
    {
        Call c;
        read_call(
            "<function=write>\n<parameter=sn>\nNone\n</parameter>\n<parameter=text>\nNone\n</parameter>\n<parameter=any>\nNone\n</parameter>\n</function>",
            tools, c);
        check(c.args.dump() == "{\"sn\": null, \"text\": \"None\", \"any\": \"None\"}", "None", c.args.dump());
    }
    // $ref の先が配列の中や、/ を含む名前でも、型が分かる
    {
        const Json refs = Json::parse(
            R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]},"b":{"$ref":"#/properties/a/anyOf/0"},"c":{"$ref":"#/properties/a/anyOf/1"},"d":{"$ref":"#/$defs/x~1y~0z"},"e":{"$ref":"#/properties/a/anyOf/2"}},"$defs":{"x/y~z":{"type":"string"}}}}}])");
        Call c;
        std::string s = "<function=f>\n";
        for (const char * k : { "b", "c", "d", "e" }) s += std::string("<parameter=") + k + ">\n12345\n</parameter>\n";
        read_call(s + "</function>", read_tools(&refs), c);
        check(c.args.dump() == "{\"b\": \"12345\", \"c\": 12345, \"d\": \"12345\", \"e\": 12345}", "$ref", c.args.dump());
    }
    // 壊れた UTF-8 が混ざっても、どこで切って渡しても、まとめて直した結果と同じ
    for (int it = 0; it < 20000; it++) {
        std::string s, o;
        for (int q = roll(12); q--;) s += roll(3) ? any(bits) : any(broken);
        Utf8Stream u;
        auto add = [&](const std::string & x) {
            const std::string y = Json::quote(x);
            o += y.substr(1, y.size() - 2);
        };
        for (size_t p = 0; p < s.size();) {
            const size_t k = (size_t) (1 + roll(4));
            add(u.push(s.substr(p, k)));
            p += k;
        }
        add(u.rest());
        check("\"" + o + "\"" == Json::quote(s), "a broken character spoils its neighbours", s);
    }
    // 履歴の返答の照合: 数の書き方は区別しないが、double では同じ値になる大きな整数は区別する
    {
        Replies replies;
        auto reply = [](const char * args) {
            Reply r;
            r.calls.push_back({ "get", Json::parse(args), "" });
            return r;
        };
        std::vector<int> body;
        replies.add(reply(R"({"id": 9007199254740993})"), { 1 });
        replies.add(reply(R"({"id": 9007199254740992})"), { 2 });
        replies.add(reply(R"({"id": 1})"), { 3 });
        check(replies.get(reply(R"({"id": 9007199254740993})"), body) && body == std::vector<int>{ 1 }, "large integers are told apart");
        check(replies.get(reply(R"({"id": 1.0})"), body) && body == std::vector<int>{ 3 }, "1.0 and 1 are the same");
    }
    // 理由の中身
    struct {
        const char *s, *code, *name, *key;
        size_t at;
    } cases[] = {
        { "\nhello\n", "missing_function", "", "", 1 },
        { "\n<function=write>\n<parameter=text>\nあい", "missing_function_end", "write", "", 37 },
        { "<function=write</function>", "bad_function_name", "", "", 10 },
        { "<function=>\n</function>", "bad_function_name", "", "", 10 },
        { "<function=write>\njunk</function>", "unexpected_text", "write", "", 17 },
        { "<function=write>\n<parameter=text\n</function>", "bad_parameter_name", "write", "", 28 },
        { "<function=write>\n<parameter=text>\nあい\n</function>", "missing_parameter_end", "write", "text", 37 },
        { "<function=write>\n<parameter=text>\nあい\n</parameter>\nxyz</function>", "text_after_parameter", "write", "text", 50 },
        { "<function=write>\n<parameter=text>\nあ\n</parameter>\n<parameter=o>\n{\"a\": ]}\n</parameter>\n</function>", "invalid_json", "write", "o", 69 },
    };
    for (const auto & x : cases) {
        Call c;
        Fault f;
        read_call(x.s, tools, c, &f);
        if (f.code != x.code || f.name != x.name || f.key != x.key || f.at != x.at) {
            bad++;
            printf("FAIL reason %s: %s\n", x.code, f.json(0).c_str());
        }
    }
    printf("%s: %d calls, %ld readable (%ld sent early, %ld with a repeated name), %ld pieces, %d errors\n", bad ? "FAIL" : "ok", n, whole, early, twice,
        pieces, bad);
    for (const auto & [k, v] : codes) printf("  %s %d\n", k.c_str(), v);
    return bad != 0;
}
