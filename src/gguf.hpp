// GGUF をメモリマップし、必要なテンソルとメタデータだけを取り出す。
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Q4_T / Q8_T: Q4_K / Q8_0 を NPU 用に並べ替えたもの (ファイルには無い)。Q4_0 は MTP の重みだけで、読み込み時に Q4_T か Q8_0 に変える
enum Type : uint32_t { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, Q4_K = 12, IQ4_NL = 20, BF16 = 30, Q4_T = 1000, Q8_T = 1001 };
inline size_t row_bytes(Type t, int64_t n) {
    switch (t) {
    case F32: return n * 4;
    case BF16:
    case F16: return n * 2;
    case Q8_0: return n / 32 * 34;
    case Q4_K: return n / 256 * 144;
    case Q4_0:
    case IQ4_NL: return n / 32 * 18;
    case Q4_T:
    case Q8_T: break;
    }
    throw std::runtime_error("unsupported tensor type " + std::to_string((int) t));
}
struct Tensor {
    Type type;
    int64_t ne[4];
    const uint8_t * data;
};

class Gguf {
public:
    explicit Gguf(const std::string & path) {
        HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
        LARGE_INTEGER sz;
        GetFileSizeEx(f, &sz);
        size_ = (uint64_t) sz.QuadPart;
        HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(f);
        if (!m) throw std::runtime_error("cannot map " + path);
        base_ = (const uint8_t *) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(m);
        if (!base_) throw std::runtime_error("cannot view " + path);
        if (memcmp(take(4), "GGUF", 4)) throw std::runtime_error("not a GGUF file");
        if (u<uint32_t>() != 3) throw std::runtime_error("unsupported GGUF version");
        uint64_t nt = u<uint64_t>(), nk = u<uint64_t>();
        uint64_t align = 32;
        for (uint64_t i = 0; i < nk; i++) {
            std::string k = str();
            uint32_t t = u<uint32_t>();
            value(k, t);
        }
        if (ints_.count("general.alignment")) align = (uint64_t) ints_["general.alignment"][0];
        struct Info {
            std::string n;
            Tensor t;
            uint64_t off;
        };
        std::vector<Info> v;
        for (uint64_t i = 0; i < nt; i++) {
            Info x;
            x.n = str();
            uint32_t nd = u<uint32_t>();
            if (nd > 4) throw std::runtime_error("bad tensor rank");
            for (int d = 0; d < 4; d++) x.t.ne[d] = d < (int) nd ? (int64_t) u<uint64_t>() : 1;
            x.t.type = (Type) u<uint32_t>();
            x.off = u<uint64_t>();
            v.push_back(x);
        }
        uint64_t start = (pos_ + align - 1) / align * align;
        for (auto & x : v) {
            uint64_t bytes = row_bytes(x.t.type, x.t.ne[0]) * x.t.ne[1] * x.t.ne[2] * x.t.ne[3];
            if (start + x.off + bytes > size_) throw std::runtime_error("tensor out of file: " + x.n);
            x.t.data = base_ + start + x.off;
            t_[x.n] = x.t;
        }
    }
    ~Gguf() { UnmapViewOfFile(base_); }
    Gguf(const Gguf &) = delete;
    // 指定した名前のテンソルがない場合や、形が違う場合は例外。型は呼び出し側で確認する。
    const Tensor & get(const std::string & n, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) const {
        auto it = t_.find(n);
        if (it == t_.end()) throw std::runtime_error("missing tensor " + n);
        const Tensor & t = it->second;
        if (t.ne[0] != a || t.ne[1] != b || t.ne[2] != c || t.ne[3] != d) throw std::runtime_error("unexpected shape: " + n);
        return t;
    }
    const std::vector<int64_t> & ints(const std::string & k) const {
        auto it = ints_.find(k);
        if (it == ints_.end()) throw std::runtime_error("missing key " + k);
        return it->second;
    }
    // 文字列の配列。中身はファイルのマップを直接指すので、Gguf より長く使わないこと
    std::vector<std::string_view> strings(const std::string & k) const {
        auto it = strs_.find(k);
        if (it == strs_.end()) throw std::runtime_error("missing key " + k);
        std::vector<std::string_view> v;
        v.reserve(it->second.second);
        const uint8_t * p = base_ + it->second.first;
        for (uint64_t i = 0; i < it->second.second; i++) {
            uint64_t n;
            memcpy(&n, p, 8);
            v.emplace_back((const char *) p + 8, n);
            p += 8 + n;
        }
        return v;
    }

private:
    const uint8_t * take(uint64_t n) {
        if (pos_ + n > size_) throw std::runtime_error("truncated GGUF");
        auto p = base_ + pos_;
        pos_ += n;
        return p;
    }
    template <class T> T u() {
        T v;
        memcpy(&v, take(sizeof(T)), sizeof(T));
        return v;
    }
    std::string str() {
        uint64_t n = u<uint64_t>();
        auto p = take(n);
        return std::string((const char *) p, n);
    }
    void value(const std::string & k, uint32_t t) {
        switch (t) {
        case 0: ints_[k] = { u<uint8_t>() }; break;
        case 1: ints_[k] = { u<int8_t>() }; break;
        case 2: ints_[k] = { u<uint16_t>() }; break;
        case 3: ints_[k] = { u<int16_t>() }; break;
        case 4: ints_[k] = { u<uint32_t>() }; break;
        case 5: ints_[k] = { u<int32_t>() }; break;
        case 6: u<float>(); break;
        case 7: ints_[k] = { u<uint8_t>() }; break;
        case 8: str(); break;
        case 9: {
            uint32_t et = u<uint32_t>();
            uint64_t n = u<uint64_t>();
            std::vector<int64_t> all;
            if (et == 8) {
                strs_[k] = { pos_, n };
                for (uint64_t i = 0; i < n; i++) take(u<uint64_t>());
                break;
            }
            for (uint64_t i = 0; i < n; i++) {
                value("", et);
                auto it = ints_.find("");
                if (it != ints_.end()) {
                    all.push_back(it->second[0]);
                    ints_.erase(it);
                }
            }
            if (!all.empty()) ints_[k] = all;
            break;
        }
        case 10:
        case 11: ints_[k] = { (int64_t) u<uint64_t>() }; break;
        case 12: u<double>(); break;
        default: throw std::runtime_error("bad metadata type");
        }
    }
    const uint8_t * base_ = nullptr;
    uint64_t size_ = 0, pos_ = 0;
    std::map<std::string, Tensor> t_;
    std::map<std::string, std::vector<int64_t>> ints_;
    std::map<std::string, std::pair<uint64_t, uint64_t>> strs_;
};
