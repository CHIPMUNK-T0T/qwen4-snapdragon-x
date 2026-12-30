// 文法で縛った生成の試験 (重みは読まない。語彙のために GGUF の見出しだけを使う): grammar_test <model.gguf> [生成した値の書き出し先]
// 書き出し先を付けると、{"schema": ..., "value": ...} を1行ずつ書く。tests/grammar_check.py が、別の実装 (Python の jsonschema) で確かめる
#include "grammar.hpp"
#include "sampler.hpp"
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
using namespace qwen4;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count() * 1e3; }
static int failed = 0;
static std::mt19937_64 rng(7);
static int rnd(int n) { return (int) (rng() % (uint64_t) n); }
static bool maybe(double p) { return (double) (rng() >> 11) * 0x1p-53 < p; }
static void check(const char * name, bool ok, const std::string & info = "") {
    printf("%s %s %s\n", ok ? "ok  " : "FAIL", name, info.c_str());
    fflush(stdout);
    failed += !ok;
}

// ---- Schema の範囲だけの、素直な検査
static const Json * get(const Json & s, std::string_view k) {
    for (const auto & x : s.o)
        if (x.first == k) return &x.second;
    return nullptr;
}
static size_t chars(const std::string & s) {
    return (size_t) std::count_if(s.begin(), s.end(), [](char c) { return ((uint8_t) c & 0xC0) != 0x80; });
}
static bool valid(const Json & v, const Json & s, const Json & root) {
    if (s.kind == Json::BOOL) return s.b;
    if (const Json * r = get(s, "$ref")) {
        const Json * at = &root;
        for (size_t p = 2; p <= r->s.size();) {
            const size_t e = std::min(r->s.find('/', p), r->s.size());
            at = get(*at, std::string_view(r->s).substr(p, e - p));
            p = e + 1;
        }
        return valid(v, *at, root);
    }
    if (const Json * a = get(s, "anyOf")) return std::any_of(a->a.begin(), a->a.end(), [&](const Json & x) { return valid(v, x, root); });
    if (const Json * a = get(s, "allOf")) return valid(v, a->a[0], root);
    if (const Json * c = get(s, "const"))
        if (c->dump(true) != v.dump(true)) return false;
    if (const Json * e = get(s, "enum"))
        if (std::none_of(e->a.begin(), e->a.end(), [&](const Json & x) { return x.dump(true) == v.dump(true); })) return false;
    if (const Json * t = get(s, "type")) {
        auto is = [&](const std::string & n) {
            return v.kind == Json::NUL ? n == "null"
                : v.kind == Json::BOOL ? n == "boolean"
                : v.kind == Json::NUM  ? n == "number" || (n == "integer" && v.n == std::floor(v.n))
                : v.kind == Json::STR  ? n == "string"
                : v.kind == Json::ARR  ? n == "array"
                                       : n == "object";
        };
        if (t->kind == Json::STR ? !is(t->s) : std::none_of(t->a.begin(), t->a.end(), [&](const Json & x) { return is(x.s); })) return false;
    }
    auto num = [&](const char * k, double d) {
        const Json * x = get(s, k);
        return x ? x->n : d;
    };
    if (v.kind == Json::STR) {
        const double n = (double) chars(v.s);
        if (n < num("minLength", 0) || n > num("maxLength", 1e18)) return false;
    }
    if (v.kind == Json::NUM
        && (v.n < num("minimum", -1e300) || v.n > num("maximum", 1e300) || v.n <= num("exclusiveMinimum", -1e300) || v.n >= num("exclusiveMaximum", 1e300)))
        return false;
    if (v.kind == Json::ARR) {
        if ((double) v.a.size() < num("minItems", 0) || (double) v.a.size() > num("maxItems", 1e18)) return false;
        if (const Json * i = get(s, "items"))
            for (const Json & x : v.a)
                if (!valid(x, *i, root)) return false;
    }
    if (v.kind == Json::OBJ) {
        const Json *p = get(s, "properties"), *more = get(s, "additionalProperties");
        if (const Json * r = get(s, "required"))
            for (const Json & x : r->a)
                if (!get(v, x.s)) return false;
        for (const auto & [k, x] : v.items()) {
            const Json * q = p ? get(*p, *k) : nullptr;
            if (q ? !valid(*x, *q, root) : more && !valid(*x, *more, root)) return false;
        }
    }
    return true;
}

// ---- 乱数の Schema と、それに合う値
static const char * NAMES[] = { "name", "id", "値", "a b", "x", "na", "items", "quote\\\"d", "タグ", "very_long_property_name" };
static std::string words(int n) {
    static const char * W[] = { "a", "Z", "9", " ", "こ", "日本", "é", "😀", "\n", "\"", "\\", "/", "\t", "<", "</", "{", "}", ",", ": ", "</parameter>",
        "<parameter=x>", "</function>", "\r", "None", "true", "12" };
    std::string s;
    while ((int) chars(s) < n) s += W[rnd(26)];
    return s;
}
static std::string cut(std::string s, size_t n) {
    size_t p = 0;
    while (p < s.size() && n) {
        p++;
        while (p < s.size() && ((uint8_t) s[p] & 0xC0) == 0x80) p++;
        n--;
    }
    return s.substr(0, p);
}
static std::string leaf(bool tool) {
    switch (rnd(tool ? 9 : 11)) {
    case 0: return R"({"type":"string"})";
    case 1: {
        const int a = rnd(4);
        return "{\"type\":\"string\",\"minLength\":" + std::to_string(a) + ",\"maxLength\":" + std::to_string(a + rnd(9)) + "}";
    }
    case 2: return R"({"type":"integer"})";
    case 3: return R"({"type":"number","description":"数"})";
    case 4: return R"({"type":"boolean"})";
    case 5: {
        const int a = rnd(300) - 150;
        return "{\"type\":\"integer\",\"minimum\":" + std::to_string(a) + ",\"exclusiveMaximum\":" + std::to_string(a + 1 + rnd(1000)) + "}";
    }
    case 6: {
        const int a = rnd(300) - 150;
        return "{\"type\":\"number\",\"exclusiveMinimum\":" + std::to_string(a) + "." + std::to_string(rnd(100))
            + ",\"maximum\":" + std::to_string(a + 1 + rnd(20)) + ".5}";
    }
    case 7: return R"({"enum":["赤","blue","blue green",""]})";
    case 8: return R"({"type":["string","null"]})";
    case 9: return R"({"const":{"k":[1,"x"]}})";
    default: return R"({"enum":["a",1,null,true,12,2.5]})";
    }
}
static std::string object(int depth, bool tool);
static std::string schema(int depth, bool tool = false) {
    if (depth <= 0 || maybe(0.35)) return leaf(tool);
    switch (rnd(6)) {
    case 0: return "{\"type\":\"array\",\"items\":" + schema(depth - 1) + "}";
    case 1: {
        const int a = rnd(3);
        return "{\"type\":\"array\",\"items\":" + schema(depth - 1) + ",\"minItems\":" + std::to_string(a) + ",\"maxItems\":" + std::to_string(a + rnd(3))
            + "}";
    }
    case 2: return tool ? object(depth, false) : "{\"anyOf\":[" + schema(depth - 1) + "," + schema(depth - 1) + "]}";
    case 3: return R"({"$ref":"#/$defs/node"})";
    case 4: return "{\"type\":\"object\",\"additionalProperties\":" + schema(depth - 1) + "}";
    default: return object(depth, false);
    }
}
static std::string object(int depth, bool tool) {
    std::string p, r;
    const int from = rnd(10), n = rnd(5);
    for (int i = 0; i < n; i++) {
        const std::string k = std::string("\"") + (tool ? NAMES[(from + i) % 7] : NAMES[(from + i) % 10]) + "\"";
        p += (p.empty() ? "" : ",") + k + ":" + schema(depth - 1, tool);
        if (maybe(0.6)) r += (r.empty() ? "" : ",") + k;
    }
    return "{\"type\":\"object\",\"properties\":{" + p + "},\"required\":[" + r + "],\"additionalProperties\":false"
        + (tool ? R"(,"$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["v","next"],"additionalProperties":false}})"
                : "")
        + "}";
}
static std::string whole(int depth) {
    std::string s = object(depth, false);
    s.pop_back();
    return s + R"(,"$defs":{"node":{"type":"object","properties":{"v":)" + leaf(false)
        + R"(,"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]},"kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["v","next"],"additionalProperties":false}}})";
}
static std::string gap() {
    switch (rnd(6)) {
    case 0: return " ";
    case 1: return "\n" + std::string((size_t) rnd(12), ' ');
    case 2: return "\n\t";
    default: return "";
    }
}
static std::string text(const std::string & s) {   // JSON の文字列。ときどき別の書き方にする
    const std::string q = Json::quote(s);
    std::string o;
    for (size_t i = 0; i < q.size(); i++) {
        if (q[i] == '\\') {
            o += q[i++];
            o += q[i];
        } else if (q[i] == '/' && maybe(0.3)) o += "\\/";
        else if (q.compare(i, 4, "😀") == 0 && maybe(0.5)) {
            o += "\\ud83D\\uDE00";
            i += 3;
        } else if (q[i] == 'a' && maybe(0.2)) o += "\\u0061";
        else o += q[i];
    }
    return o;
}
static std::string any(int d) {
    switch (rnd(d > 0 ? 7 : 5)) {
    case 0: return text(words(rnd(6)));
    case 1: return std::to_string(rnd(2000) - 1000);
    case 2: return "-0.5e+10";
    case 3: return "null";
    case 4: return "true";
    case 5: return "[" + gap() + any(d - 1) + "," + any(d - 1) + gap() + "]";
    default: return "{" + gap() + text(words(3)) + ":" + any(d - 1) + "}";
    }
}
static std::string sample(const Json & s, const Json & root, int depth) {
    if (s.kind == Json::BOOL) return any(2);
    if (const Json * r = get(s, "$ref")) return sample(*get(*get(root, "$defs"), r->s.substr(8)), root, depth - 1);
    if (const Json * a = get(s, "anyOf")) return sample(a->a[depth <= 0 ? a->a.size() - 1 : (size_t) rnd((int) a->a.size())], root, depth - 1);
    if (const Json * a = get(s, "allOf")) return sample(a->a[0], root, depth);
    if (const Json * c = get(s, "const")) return c->dump();
    if (const Json * e = get(s, "enum")) return e->a[(size_t) rnd((int) e->a.size())].dump();
    const Json * ty = get(s, "type");
    if (!ty) return any(2);
    const std::string t = ty->kind == Json::STR ? ty->s : ty->a[(size_t) rnd((int) ty->a.size())].s;
    auto num = [&](const char * k, double d) {
        const Json * x = get(s, k);
        return x ? x->n : d;
    };
    if (t == "null") return "null";
    if (t == "boolean") return maybe(0.5) ? "true" : "false";
    if (t == "string") {
        const int lo = (int) num("minLength", 0), hi = (int) std::min(num("maxLength", 30), 30.0), n = lo + rnd(hi - lo + 1);
        return text(cut(words(n), (size_t) n));
    }
    if (t == "integer" || t == "number")
        for (;;) {
            const double lo = std::max(num("minimum", -1e6), num("exclusiveMinimum", -1e6)), hi = std::min(num("maximum", 1e6), num("exclusiveMaximum", 1e6)),
                         x = lo + (hi - lo) * rnd(1001) / 1000;
            char b[64];
            snprintf(b, sizeof b, "%.*f", t == "integer" ? 0 : rnd(4), x);
            const Json v = Json::parse(b);
            if (std::string(b) != "-0" && !(b[0] == '-' && v.n == 0) && valid(v, s, root)) return b;
        }
    if (t == "array") {
        const int lo = (int) num("minItems", 0), hi = (int) std::min(num("maxItems", lo + 3), lo + 3.0), n = depth <= 0 ? lo : lo + rnd(hi - lo + 1);
        std::string o = "[";
        for (int i = 0; i < n; i++) o += (i ? "," : "") + gap() + sample(*get(s, "items"), root, depth - 1);
        return o + gap() + "]";
    }
    const Json *p = get(s, "properties"), *r = get(s, "required"), *more = get(s, "additionalProperties");
    std::string o;
    bool first = true;
    auto put = [&](const std::string & k, const Json & v) {
        o += (first ? "" : ",") + gap() + Json::quote(k) + (maybe(0.5) ? ": " : ":") + sample(v, root, depth - 1);
        first = false;
    };
    if (p) {
        for (const auto & [k, v] : p->items())
            if ((r && std::any_of(r->a.begin(), r->a.end(), [&](const Json & x) { return x.s == *k; })) || (depth > 0 && maybe(0.6))) put(*k, *v);
    } else if (more)
        for (int i = depth > 0 ? rnd(3) : 0; i--;) {
            o += (first ? "" : ",") + gap() + text(words(3)) + ":" + sample(*more, root, depth - 1);
            first = false;
        }
    return "{" + o + gap() + "}";
}

int main(int argc, char ** argv) try {
    if (argc < 2) return 1;
    const auto begin = clk::now();
    const Tokenizer t(argv[1]);
    auto t0 = clk::now();
    const Vocab vocab(t);
    printf("vocabulary tree: %zu nodes in %.0f ms\n", vocab.node.size(), ms(t0));
    FILE * out = argc > 2 ? fopen(argv[2], "wb") : nullptr;
    int calls_seen = 0;
    std::unordered_map<std::string_view, int> ids;
    for (int i = 0; i < Vocab::SIZE; i++)
        if (vocab.usable(i)) ids[t.bytes(i)] = i;
    const int CALL = vocab.call, CALL_END = vocab.call_end, END = 248046;
    // 構文の境目と関係なく切る
    auto split = [&](const std::string & s) {
        std::vector<int> v;
        for (size_t p = 0; p < s.size();) {
            size_t n = 1 + (size_t) rnd(8);
            while (n > 1 && (p + n > s.size() || !ids.count(std::string_view(s).substr(p, n)))) n--;
            v.push_back(ids.at(std::string_view(s).substr(p, n)));
            p += n;
        }
        return v;
    };
    auto feed = [&](Matcher & m, const std::vector<int> & v) {
        for (int x : v) {
            if (!m.allow(x)) return false;
            m.advance(x);
        }
        return true;
    };
    auto accepts = [&](const std::shared_ptr<const Grammar> & g, const std::string & s, bool cuts) {
        Matcher m(g, vocab);
        return feed(m, cuts ? split(s) : t.encode(s)) && m.allow(END);
    };
    auto of = [&](const std::string & s) {
        const Json j = Json::parse(s);
        return Grammar::make(true, &j, {}, false);
    };

    {   // 決まった例
        const auto g = Grammar::make(true, nullptr, {}, false);
        auto yes = [&](const char * s) { return accepts(g, s, false) && accepts(g, s, true); };
        bool ok = true;
        for (const char * s : { "{}", "{ }", "{\n}", R"({"a":1})",
                 "{\n  \"a\": [1, 2.5e-3, -0, null, true, false, \"x\\n\\u00e9\\ud83d\\ude00日本\"],\n  \"b\": {\"c\": {}}\n}" })
            if (!yes(s)) {
                ok = false;
                printf("  refused %s\n", s);
            }
        for (const char * s :
            { "", "[]", "1", "{", "{}}", "{} ", " {}", "{\"a\"}", "{\"a\":}", "{\"a\":1,}", "{,}", "{a:1}", "{\"a\":01}", "{\"a\":1.}", "{\"a\":.5}",
                "{\"a\":+1}", "{\"a\":tru}", "{\"a\":\"\\x\"}", "{\"a\":\"\n\"}", "{\"a\":\"\\ud800\"}", "{\"a\":\"\\udc00\"}", "{\"a\":\"\\ud83dx\"}",
                "{\"a\":1  }", "{\"a\":\"\xff\"}", "{\"a\":\"\xc0\x80\"}", "{\"a\":\"\xed\xa0\x80\"}", "{\"a\":[1,]}", "{\"a\":1e999}" }) {
            Matcher m(g, vocab);
            std::vector<int> v;
            for (const char * c = s; *c; c++) v.push_back(ids.at(std::string_view(c, 1)));
            if (feed(m, v) && m.allow(END)) {
                ok = false;
                printf("  accepted %s\n", s);
            }
        }
        std::string deep = "{\"a\":";
        for (int i = 0; i < 100; i++) deep += "[";
        ok = ok && !accepts(g, deep, false);
        check("free JSON object", ok);
    }
    {   // 断るもの
        int n = 0, bad = 0;
        for (const char * s : { R"({"type":"string","pattern":"a+"})", R"({"type":"string","format":"date"})", R"({"type":"number","multipleOf":2})",
                 R"({"oneOf":[{"type":"string"}]})", R"({"not":{}})", R"({"type":"array","uniqueItems":true})", R"({"type":"array","prefixItems":[]})",
                 R"({"type":"object","patternProperties":{}})", R"({"type":"object","properties":{"a":{"type":"strin"}}})", R"({"$ref":"#/$defs/x"})",
                 R"({"$ref":"http://a/b"})", R"({"$ref":"#"})", R"({"anyOf":[{"$ref":"#"},{"type":"null"}]})",
                 R"({"type":"object","properties":{"a":{"$ref":"#"}},"required":["a"]})", R"({"type":"object","properties":{},"required":["a"]})",
                 R"({"type":"string","minLength":3,"maxLength":2})", R"({"type":"integer","minimum":5,"maximum":4})",
                 R"({"type":"integer","exclusiveMinimum":4,"exclusiveMaximum":5})", R"({"type":"number","exclusiveMinimum":4,"exclusiveMaximum":4})",
                 R"({"enum":[]})", R"({"type":"string","enum":[1]})",
                 R"({"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":{"type":"string"}})", R"({"type":"array","items":false})",
                 R"({"allOf":[{},{}]})", R"({"type":"string","anyOf":[{"minLength":1}]})", R"([1])", R"({"type":"integer","minimum":1e200})" }) {
            n++;
            try {
                of(s);
                bad++;
                printf("  not refused: %s\n", s);
            } catch (const Refused & r) {
                if (n % 6 == 1) printf("  %s\n", r.message.c_str());
            }
        }
        check("refuses what it cannot enforce", !bad, std::to_string(n) + " schemas");
    }
    {   // 数の範囲
        long bad = 0, n = 0;
        for (int i = 0; i < 60; i++) {
            const int a = rnd(700) - 350, b = a + rnd(400);
            const bool x = maybe(0.5), y = maybe(0.5);
            if (b - a < 2) continue;
            const auto g = of("{\"type\":\"integer\",\"" + std::string(x ? "exclusiveMinimum" : "minimum") + "\":" + std::to_string(a) + ",\""
                + (y ? "exclusiveMaximum" : "maximum") + "\":" + std::to_string(b) + "}");
            for (int k = -800; k <= 800; k += 1 + rnd(3)) {
                n++;
                bad += accepts(g, std::to_string(k), false) != (k >= a + x && k <= b - y);
            }
        }
        auto dec = [](int k) {
            char s[32];
            snprintf(s, sizeof s, "%s%d.%02d", k < 0 ? "-" : "", std::abs(k) / 100, std::abs(k) % 100);
            std::string r = s;
            if (maybe(0.7)) {
                while (r.back() == '0') r.pop_back();
                if (r.back() == '.') r.pop_back();
            } else r += std::string((size_t) rnd(3), '0');
            return r;
        };
        for (int i = 0; i < 100; i++) {
            const int a = rnd(5000) - 2500, b = a + 1 + rnd(3000);
            const bool x = maybe(0.5), y = maybe(0.5);
            const auto g = of("{\"type\":\"number\",\"" + std::string(x ? "exclusiveMinimum" : "minimum") + "\":" + dec(a) + ",\""
                + (y ? "exclusiveMaximum" : "maximum") + "\":" + dec(b) + "}");
            for (int j = 0; j < 200; j++) {
                const int k = maybe(0.3) ? a + rnd(5) - 2 : maybe(0.3) ? b + rnd(5) - 2 : rnd(9000) - 4500;
                if (!k) continue;
                n++;
                bad += accepts(g, dec(k), false) != (x ? k > a : k >= a) * (y ? k < b : k <= b);
            }
        }
        const auto g = of(R"({"type":"integer","minimum":-9007199254740991,"maximum":9007199254740991})"), h = of(R"({"type":"number","minimum":2.5e-3})");
        bad += !accepts(g, "9007199254740991", false) + accepts(g, "9007199254740992", false) + !accepts(g, "-9007199254740991", false)
            + !accepts(g, "0", false) + accepts(g, "-0", false) + !accepts(h, "0.0025", false) + accepts(h, "0.0024", false) + !accepts(h, "12345", false);
        check("number ranges", !bad, std::to_string(n) + " numbers, wrong: " + std::to_string(bad));
    }
    {   // 乱数の Schema: 正しい値は通り、壊した値が通るのは、それも正しいときだけ
        int n = 0, bad = 0, broken = 0, passed = 0, refused = 0;
        for (int i = 0; i < 250; i++) {
            const std::string s = whole(3);
            const Json j = Json::parse(s);
            std::shared_ptr<const Grammar> g;
            try {
                g = Grammar::make(true, &j, {}, false);
            } catch (const Refused & r) {
                printf("  refused: %s\n", r.message.c_str());
                refused++;
                continue;
            }
            for (int k = 0; k < 3; k++) {
                const std::string v = sample(j, j, 4);
                if (!valid(Json::parse(v), j, j)) {
                    bad++;
                    printf("  bad sample %s for %s\n", v.c_str(), s.c_str());
                    continue;
                }
                n++;
                if (!accepts(g, v, false) || !accepts(g, v, true)) {
                    bad++;
                    if (bad < 5) printf("  refused %s\n  for %s\n", v.c_str(), s.c_str());
                }
                for (int q = 0; q < 10; q++) {
                    std::string w = v;
                    for (int c = 1 + rnd(2); c--;) {
                        const size_t p = (size_t) rnd((int) w.size()), l = 1 + (size_t) rnd(4);
                        switch (rnd(4)) {
                        case 0: w.erase(p, l); break;
                        case 1: w.insert(p, w.substr((size_t) rnd((int) w.size()), l)); break;
                        case 2: w[p] = "{}[]\",:0a \\-"[rnd(12)]; break;
                        default: w.insert(p, 1, "{}[]\",:0a \\-"[rnd(12)]);
                        }
                        if (w.empty()) w = " ";
                    }
                    broken++;
                    if (!accepts(g, w, true)) continue;
                    passed++;
                    bool ok = false;
                    try {
                        ok = valid(Json::parse(w), j, j);
                    } catch (const std::exception &) {}
                    if (!ok) {
                        bad++;
                        if (bad < 5) printf("  accepted %s\n  for %s\n", w.c_str(), s.c_str());
                    }
                }
            }
        }
        check("random schemas", !bad && !refused,
            std::to_string(n) + " values, " + std::to_string(broken) + " broken ones (" + std::to_string(passed)
                + " still valid and accepted), wrong: " + std::to_string(bad));
    }
    auto tool = [&](const std::string & par, bool strict = true) {
        return Json::parse("{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":" + par + (strict ? ",\"strict\":true}}" : "}}"));
    };
    {   // ツール: 読み戻した引数が、書いた引数と同じになるものだけが通る
        // 読み戻せるが、終わりと紛らわしいので書かせない
        auto early = [](const std::string & b) {
            for (size_t p = 0; (p = b.find("</parameter>", p)) != std::string::npos;)
                if (const size_t q = b.find_first_not_of(" \n\r\t", p += 12); q != std::string::npos && b.compare(q, 11, "</function>") == 0) return true;
            return false;
        };
        int n = 0, bad = 0, unsafe = 0;
        for (int i = 0; i < 300; i++) {
            const std::string s = object(2, true);
            const std::vector<Json> tools{ tool(s) };
            const Json & par = *tools[0].find("function")->find("parameters");
            std::shared_ptr<const Grammar> g;
            try {
                g = Grammar::make(false, nullptr, tools, true);
            } catch (const Refused & r) {
                bad++;
                printf("  refused: %s\n", r.message.c_str());
                continue;
            }
            for (int k = 0; k < 4; k++) {
                const Json v = Json::parse(sample(par, par, 3));
                std::string x = "\n<function=f>\n";
                bool safe = true;
                for (const auto & [key, a] : v.items()) {
                    const std::string b = a->kind == Json::STR ? a->s : a->dump();
                    x += "<parameter=" + *key + ">\n" + b + "\n</parameter>\n";
                    const std::string c = "\n" + b + "\n";
                    if (a->kind == Json::STR ? c.find("\n</parameter>\n") != std::string::npos || early(b) || (!b.empty() && b.back() == '\r')
                                             : b.find("</parameter>") != std::string::npos)
                        safe = false;
                }
                x += "</function>\n";
                Call c;
                const bool same = read_call(x, tools, c) && c.args.dump(true) == v.dump(true);
                Matcher m(g, vocab);
                m.advance(ids.at("a"));
                m.advance(CALL);
                const bool ok = feed(m, maybe(0.5) ? split(x) : t.encode(x)) && m.allow(CALL_END);
                n++;
                unsafe += !same;
                if (ok ? !same : same && safe) {
                    bad++;
                    if (bad < 5) printf("  %s: %s\n  for %s\n", ok ? "accepted but read differently" : "refused", x.c_str(), s.c_str());
                }
                if (ok) {
                    m.advance(CALL_END);
                    if (!m.free()) bad++;
                }
            }
        }
        check("tool calls are read back as written", !bad,
            std::to_string(n) + " calls (" + std::to_string(unsafe) + " cannot be read back and are refused), wrong: " + std::to_string(bad));
        calls_seen = n;
        int no = 0;
        for (const char * s :
            { R"({"type":"object","properties":{"a":{"type":["string","integer"]}}})", R"({"type":"object","properties":{"a":{"enum":["1",1]}}})",
                R"({"type":"object","properties":{"a":{"type":"string","pattern":"x"}}})", R"({"type":"object","properties":{},"additionalProperties":true})",
                R"({"type":"object","properties":{"a>b":{"type":"string"}}})", R"({"$ref":"#/$defs/a"})" })
            try {
                Grammar::make(false, nullptr, { tool(s) }, true);
                printf("  not refused: %s\n", s);
            } catch (const Refused & r) { no++; }
        check("refuses unclear tool parameters", no == 6);
        const std::vector<Json> refs{ tool(
            R"({"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"null"}]},"b":{"$ref":"#/properties/a/anyOf/0"}},"required":["b"]})") };
        const std::string x = "\n<function=f>\n<parameter=b>\n12345\n</parameter>\n</function>\n";
        Matcher m(Grammar::make(false, nullptr, refs, true), vocab);
        m.advance(CALL);
        Call c;
        check("a $ref into an array", feed(m, t.encode(x)) && m.allow(CALL_END) && read_call(x, refs, c) && c.args.dump() == "{\"b\": \"12345\"}");
    }
    {   // tool_choice で書き出しを決めるときは、名前を番号にしてから文法で確かめる。壊れた UTF-8 の名前でも食い違わないか
        const std::vector<Json> tools{ Json::parse(
            "{\"type\":\"function\",\"function\":{\"name\":\"f\xFF\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":{}}}}") };
        Matcher m(Grammar::make(false, nullptr, tools, true), vocab);
        m.advance(CALL);
        check("a function name with broken UTF-8", feed(m, t.encode("\n<function=f\xFF>\n")));
    }
    {   // 会話の流れ: 呼び出しと JSON の順、strict でないツール
        const Json s = Json::parse(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})");
        const std::vector<Json> loose{ tool("{\"type\":\"object\"}", false) },
            both{
                loose[0],
                Json::parse(
                    R"({"type":"function","function":{"name":"g","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}})")
            };
        bool ok = !Grammar::make(false, nullptr, loose, true) && !Grammar::make(false, nullptr, both, false) && !Grammar::make(false, nullptr, {}, true);
        {
            Matcher m(Grammar::make(true, &s, loose, true), vocab);
            ok = ok && m.allow(CALL) && !m.allow(END) && !m.allow(CALL_END);
            m.advance(CALL);
            ok = ok && m.free();
            feed(m, t.encode("anything"));
            m.advance(CALL_END);
            ok = ok && !m.free() && m.allow(CALL) && m.allow(END) && !m.allow(ids.at("{"));
        }
        {
            Matcher m(Grammar::make(true, &s, loose, true), vocab);
            ok = ok && feed(m, t.encode("{\"a\": 5}")) && !m.allow(CALL) && m.allow(END) && !m.allow(248045);
        }
        {
            Matcher m(Grammar::make(true, &s, loose, false), vocab);
            ok = ok && !m.allow(CALL);
        }
        {
            Matcher m(Grammar::make(false, nullptr, both, true), vocab);
            ok = ok && m.free() && feed(m, t.encode("text"));
            m.advance(CALL);
            ok = ok && !m.free() && !m.allow(END) && feed(m, t.encode("\n<function=")) && !m.allow(ids.at("x")) && feed(m, t.encode("g>\n")) && !m.free()
                && !m.allow(ids.at("a")) && feed(m, t.encode("<parameter=x>\n")) && !m.allow(ids.at("a"))
                && feed(m, t.encode("12\n</parameter>\n</function>\n")) && !m.allow(END) && m.allow(CALL_END);
            m.advance(CALL_END);
            ok = ok && m.free();
            m.advance(CALL);
            ok = ok && feed(m, t.encode("\n<function=f>\n")) && m.free();
        }
        check("order of text, calls and JSON", ok);
    }
    {   // 一覧と1語ずつの答えが同じか。選び方が、許可されない語を -∞ にした場合と同じか。縛った乱数の生成が必ず正しい値で終わるか
        std::normal_distribution<float> normal(0, 3);
        std::vector<float> x(Vocab::SIZE), y(Vocab::SIZE);
        int bad = 0, states = 0, picks = 0, runs = 0;
        double worst = 0, total = 0, pick_worst = 0, pick_total = 0;
        long pick_n = 0;
        std::vector<double> times;
        std::vector<float> pool((size_t) 1 << 20);
        for (float & v : pool) v = normal(rng);
        auto close = [&](Matcher & m, bool call) -> std::string {   // できるだけ早く終わるように進め、書いた文字を返す。進めなければ空
            if (call) {
                Matcher c = m;
                const std::string end = "\n</parameter>\n";
                if (feed(c, split(end))) {
                    feed(m, split(end));
                    return end;
                }
            }
            std::string all = m.allow(ids.at("z")) ? "\"" : "";
            all += "}]\"nft0123456789,:abcdeghijklmopqrsuvwxyz<>=/[{ ";
            for (int b = 1; b < 256; b++) all += (char) b;
            for (const char c : all) {
                const std::string one(1, c);
                if (const int id = ids.at(one); m.allow(id)) {
                    m.advance(id);
                    return one;
                }
            }
            return "";
        };
        for (int i = 0; i < 240; i++) {
            const bool call = i % 3 == 2;
            const std::string s = i == 0 ? ""
                : i == 1
                ? R"({"type":"object","properties":{"s":{"type":"string","minLength":40,"maxLength":60},"n":{"type":"array","items":{"type":"number"},"minItems":5}},"required":["s","n"],"additionalProperties":false})"
                : call ? object(2, true)
                       : whole(3);
            std::vector<Json> tools;
            Json j;
            if (call) tools.push_back(tool(s));
            else if (i) j = Json::parse(s);
            Matcher m(call ? Grammar::make(false, nullptr, tools, true) : Grammar::make(true, i ? &j : nullptr, {}, false), vocab);
            if (call) m.advance(CALL);
            std::string text;
            Sampler a, b;
            a.seed = b.seed = (uint64_t) i;
            a.top_k = b.top_k = i % 4 == 3 ? 0 : 20;
            a.top_p = b.top_p = i % 8 == 7 ? 1.0f : 0.95f;
            const bool greedy = i % 5 == 4;
            bool stuck = false;
            const int steps = rnd(60);
            for (int k = 0; k < 4000; k++) {
                if (m.allow(call ? CALL_END : END) && (k >= steps || maybe(0.05))) break;
                if (k < steps) {
                    const size_t at = (size_t) rnd((int) (pool.size() - x.size()));
                    std::copy_n(pool.begin() + (std::ptrdiff_t) at, x.size(), x.begin());
                    const bool deep = i < 80 && k % 4 == 0;
                    if (deep) {
                        const bool fresh = !m.known();
                        t0 = clk::now();
                        const auto bits = m.mask();
                        const double d = ms(t0);
                        if (fresh) {
                            worst = std::max(worst, d);
                            total += d;
                            states++;
                            times.push_back(d);
                        }
                        if (states % 4 == 0)
                            for (int q = 0; q < Vocab::SIZE; q++)
                                if ((bits[(size_t) q / 64] >> q % 64 & 1) != m.allow(q)) {
                                    bad++;
                                    if (bad < 5) printf("  mask differs at token %d\n", q);
                                }
                    }
                    Allowed ok(m);
                    t0 = clk::now();
                    const int id = greedy ? a.best(x.data(), Vocab::SIZE, ok) : a(x.data(), Vocab::SIZE, ok);
                    const double d = ms(t0);
                    if (a.top_k) {
                        pick_worst = std::max(pick_worst, d);
                        pick_total += d;
                        pick_n++;
                    }
                    if (k % 3 == 0) {
                        const auto bits = m.mask();
                        for (size_t q = 0; q < y.size(); q++) y[q] = bits[q / 64] >> q % 64 & 1 ? x[q] : -INFINITY;
                        const int want = greedy ? (int) (std::max_element(y.begin(), y.end()) - y.begin()) : b(y.data(), Vocab::SIZE);
                        picks++;
                        if (want != id) {
                            bad++;
                            printf("  picked %d, wanted %d\n", id, want);
                        }
                    } else b.seed = a.seed;
                    if (!m.allow(id)) {
                        bad++;
                        break;
                    }
                    if (Vocab::ends(id) || id == CALL_END) break;
                    m.advance(id);
                    text += t.bytes(id);
                    continue;
                }
                const std::string more = close(m, call);
                if (more.empty()) {
                    stuck = true;
                    break;
                }
                text += more;
            }
            runs++;
            bool ok = !stuck && m.allow(call ? CALL_END : END);
            Json v;
            if (ok) try {
                    if (call) {
                        Call c;
                        ok = read_call(text, tools, c);
                        v = c.args;
                    } else v = Json::parse(text);
                    if (ok && i) {
                        const Json & r = call ? *tools[0].find("function")->find("parameters") : j;
                        ok = valid(v, r, r);
                    }
                } catch (const std::exception &) { ok = false; }
            if (!ok) {
                bad++;
                if (bad < 5) printf("  wrong result %.300s\n  for %.600s\n", text.c_str(), s.c_str());
            } else if (out)
                fprintf(out, "{\"schema\":%s,\"value\":%s,\"text\":%s}\n", i ? s.c_str() : "{\"type\":\"object\"}", v.dump().c_str(),
                    call ? "null" : Json::quote(text).c_str());
        }
        std::sort(times.begin(), times.end());
        char info[400];
        snprintf(info, sizeof info,
            "%d results, %d picks compared; %d masks: mean %.2f, median %.3f, max %.2f ms; %ld picks (top_k 20, no mask made beforehand): mean %.3f, max %.2f "
            "ms",
            runs, picks, states, total / states, times[times.size() / 2], worst, pick_n, pick_total / (double) pick_n, pick_worst);
        check("masks, picks and generated values", !bad, info);
    }
    {   // 長い文字列: 状態が増え続けても、作り直して続けられるか
        Matcher m(of(R"({"type":"object","properties":{"s":{"type":"string","maxLength":100000}},"required":["s"]})"), vocab);
        bool ok = feed(m, t.encode("{\"s\": \""));
        t0 = clk::now();
        size_t most = 0;
        for (int i = 0; i < 50000 && ok; i++) {
            const int id = ids.at(i % 2 ? "a" : "\xe3\x81\x82");
            ok = m.allow(id) && !m.allow(END);
            m.advance(id);
            most = std::max(most, m.states());
        }
        const double d = ms(t0) / 50000;
        t0 = clk::now();
        m.mask();
        const double e = ms(t0);
        ok = ok && feed(m, t.encode("\"}")) && m.allow(END);
        char info[200];
        snprintf(info, sizeof info, "%.4f ms per token, at most %zu states, a mask here takes %.2f ms", d, most, e);
        check("a very long counted string", ok, info);
    }
    {   // 入り組んだ schema で止まらないか
        t0 = clk::now();
        Matcher m(of(R"({"anyOf":[{"type":"array","items":{"$ref":"#"}},{"type":"array","items":{"$ref":"#"}},{"type":"string"}]})"), vocab);
        bool ok = true;
        for (int i = 0; i < 16; i++) ok = ok && feed(m, t.encode("["));
        m.mask();
        ok = ok && feed(m, t.encode("\"a\"")) && !m.allow(END);
        for (int i = 0; i < 16; i++) ok = ok && feed(m, t.encode("]"));
        const double a = ms(t0);
        t0 = clk::now();
        const std::string word(300000, 'x');
        Matcher w(of("{\"const\":\"" + word + "\"}"), vocab);
        ok = ok && feed(w, t.encode("\"" + word + "\"")) && w.allow(END);
        const double b = ms(t0);
        t0 = clk::now();
        std::string wide = "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"x\":{\"$ref\":\"#/$defs/a0\"}},\"$defs\":{";
        for (int i = 0; i < 5; i++) {
            wide += "\"a" + std::to_string(i) + "\":{\"anyOf\":[";
            for (int k = 0; k < 40; k++)
                wide += std::string(k ? "," : "") + (i < 4 ? "{\"$ref\":\"#/$defs/a" + std::to_string(i + 1) + "\"}" : "{\"type\":\"integer\"}");
            wide += "]},";
        }
        wide += "\"z\":{}}}";
        const Json par = Json::parse(wide);
        const bool vague = schema_kinds(par.find("properties")->find("x"), par) == 0;
        bool refused = false;
        try {
            const Json f = Json::parse("[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"strict\":true,\"parameters\":" + wide + "}}]");
            Grammar::make(false, nullptr, read_tools(&f), true);
        } catch (const Refused & e) { refused = e.status == 400; }
        const double c = ms(t0);
        char info[200];
        snprintf(info, sizeof info, "ambiguous recursion %.0f ms, a const of 300,000 characters %.0f ms, nested choices %.0f ms", a, b, c);
        check("schemas that could run forever", ok && m.allow(END) && vague && refused && a < 3000 && b < 3000 && c < 3000, info);
    }
    if (out) fclose(out);
    printf("%s (%.1f s, %d calls)\n", failed ? "FAILED" : "all passed", ms(begin) * 1e-3, calls_seen);
    return failed > 0;
} catch (const Refused & e) {
    printf("refused: %s\n", e.message.c_str());
    return 1;
} catch (const std::exception & e) {
    printf("error: %s\n", e.what());
    return 1;
}
