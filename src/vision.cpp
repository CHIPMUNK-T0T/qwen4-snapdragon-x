#include "vision.hpp"
#include <wincodec.h>
#include <propidl.h>
#include <bcrypt.h>
#include <atomic>
#include <cfloat>

namespace qwen4 {
// ---- 復号 (Windows の WIC) ----
template <class T> struct Com {
    T * p = nullptr;
    ~Com() {
        if (p) p->Release();
    }
    T ** operator&() { return &p; }
    T * operator->() const { return p; }
};
static void ok(HRESULT r, const char * what) {
    if (FAILED(r)) {
        char b[96];
        snprintf(b, sizeof(b), "%s (0x%08lx)", what, (unsigned long) r);
        throw std::runtime_error(b);
    }
}

// JPEG の画素データが EOI で終わっているか。区間をたどるので、縮小版 (EXIF の中) や、後ろに付いた別のデータの印には惑わされない
static bool jpeg_ends(const uint8_t * d, size_t size) {
    bool pixels = false;
    for (size_t p = 2; p + 1 < size;) {
        const uint8_t m = d[p + 1];
        if (d[p] != 0xFF || !m || m == 0xFF || m == 0x01 || (m >= 0xD0 && m <= 0xD8)) {   // 画素データの中と、長さを持たない印
            p++;
            continue;
        }
        if (m == 0xD9) return pixels;
        if (p + 3 >= size) return false;
        pixels = pixels || m == 0xDA;
        p += 2 + ((size_t) d[p + 2] << 8 | d[p + 3]);
    }
    return false;
}
Bitmap decode_image(const uint8_t * d, size_t size) {
    constexpr uint64_t MAX_PIXELS = 50000000;
    const bool png = size > 8 && !memcmp(d, "\x89PNG\r\n\x1a\n", 8), jpg = size > 3 && !memcmp(d, "\xff\xd8\xff", 3),
               webp = size > 12 && !memcmp(d, "RIFF", 4) && !memcmp(d + 8, "WEBP", 4);
    if (!png && !jpg && !webp) throw std::runtime_error("unsupported image format (use PNG, JPEG or WebP)");   // 他の形式は、PC に入っている復号器に渡さない
    // WIC は途中で切れた画像も、残りを埋めて受け入れる。終わりの印が無ければ断る
    uint32_t riff = 0;
    if (webp) memcpy(&riff, d + 4, 4);
    if (png ? std::string_view((const char *) d, size).rfind("IEND") == std::string_view::npos : jpg ? !jpeg_ends(d, size) : (uint64_t) riff + 8 > size)
        throw std::runtime_error("the image is cut off");
    struct Init {
        HRESULT r = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Init() {
            if (SUCCEEDED(r)) CoUninitialize();
        }
    } init;
    Com<IWICImagingFactory> f;
    Com<IWICStream> s;
    Com<IWICBitmapDecoder> dec;
    Com<IWICBitmapFrameDecode> fr;
    Com<IWICFormatConverter> cv;
    Com<IWICMetadataQueryReader> meta;
    ok(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f)), "cannot start the image decoder");
    ok(f->CreateStream(&s), "cannot read the image");
    ok(s->InitializeFromMemory(const_cast<BYTE *>(d), (DWORD) size), "cannot read the image");
    ok(f->CreateDecoderFromStream(s.p, nullptr, WICDecodeMetadataCacheOnDemand, &dec),
        webp ? "cannot decode the image (WebP needs the Windows WebP extension)" : "cannot decode the image");
    ok(dec->GetFrame(0, &fr), "cannot decode the image");
    UINT w = 0, h = 0;
    ok(fr->GetSize(&w, &h), "cannot decode the image");
    if (!w || !h || (uint64_t) w * h > MAX_PIXELS)
        throw std::runtime_error("image is too large: " + std::to_string(w) + "x" + std::to_string(h) + " (limit 50 megapixels)");
    if (std::max(w, h) > 200ull * std::min(w, h)) throw std::runtime_error("image aspect ratio must be smaller than 200");
    int turn = 1;   // EXIF の向き 1〜8
    if (SUCCEEDED(fr->GetMetadataQueryReader(&meta))) {
        PROPVARIANT v;
        PropVariantInit(&v);
        if (SUCCEEDED(meta->GetMetadataByName(L"System.Photo.Orientation", &v)) && v.vt == VT_UI2) turn = v.uiVal;
        PropVariantClear(&v);
    }
    ok(f->CreateFormatConverter(&cv), "cannot convert the image");
    ok(cv->Initialize(fr.p, GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom), "cannot convert the image");
    const bool swap = turn >= 5 && turn <= 8, flip_x = turn == 2 || turn == 3 || turn == 7 || turn == 8,
               flip_y = turn == 3 || turn == 4 || turn == 6 || turn == 7;   // 元の画像を左右、上下に裏返してから、縦と横を入れ替える
    Bitmap b;
    b.w = (int) (swap ? h : w);
    b.h = (int) (swap ? w : h);
    b.px.resize((size_t) w * h * 3);
    const UINT step = std::min<UINT>(h, std::max<UINT>(1, (4u << 20) / (w * 4)));
    std::vector<uint8_t> rows((size_t) w * 4 * step);
    for (UINT y0 = 0; y0 < h; y0 += step) {
        const UINT n = std::min(step, h - y0);
        const WICRect r = { 0, (INT) y0, (INT) w, (INT) n };
        ok(cv->CopyPixels(&r, w * 4, w * 4 * n, rows.data()), "broken image data");
        for (UINT y = y0; y < y0 + n; y++)
            for (UINT x = 0; x < w; x++) {
                const uint8_t * p = &rows[((size_t) (y - y0) * w + x) * 4];
                const UINT mx = flip_x ? w - 1 - x : x, my = flip_y ? h - 1 - y : y, X = swap ? my : mx, Y = swap ? mx : my;
                uint8_t * o = &b.px[((size_t) Y * b.w + X) * 3];
                const int a = p[3];
                for (int c = 0; c < 3; c++) o[c] = a == 255 ? p[2 - c] : (uint8_t) ((p[2 - c] * a + 255 * (255 - a) + 127) / 255);
            }
    }
    return b;
}

// ---- 縮小 ----
// torch の uint8 の bicubic (a = -0.5, antialias)。重みは int16 に丸め、横、縦の順に計算し、間も uint8 にする
struct Taps {
    int k = 0, shift = 0;
    std::vector<int> at, n;
    std::vector<int16_t> w;
};
static Taps taps(int in, int out) {
    const double scale = (double) in / out, fs = std::max(scale, 1.0), sup = 2 * fs;
    Taps t;
    t.k = (int) std::ceil(sup) * 2 + 1;
    t.at.resize(out);
    t.n.resize(out);
    std::vector<double> w((size_t) out * t.k);
    double top = 0;
    auto cubic = [](double x) {
        x = std::fabs(x);
        constexpr double a = -0.5;
        return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0.0;
    };
    for (int o = 0; o < out; o++) {
        const double c = (o + 0.5) * scale;
        const int a = std::max(0, (int) (c - sup + 0.5)), b = std::min(in, (int) (c + sup + 0.5));
        double sum = 0;
        double * p = &w[(size_t) o * t.k];
        for (int i = a; i < b; i++) sum += p[i - a] = cubic((i - c + 0.5) / fs);
        for (int i = 0; i < b - a; i++) {
            if (sum != 0) p[i] /= sum;
            top = std::max(top, p[i]);
        }
        t.at[o] = a;
        t.n[o] = b - a;
    }
    while (t.shift < 22 && (int) (0.5 + top * (1 << (t.shift + 1))) < (1 << 15)) t.shift++;
    t.w.resize(w.size());
    for (size_t i = 0; i < w.size(); i++) t.w[i] = (int16_t) (w[i] * (1 << t.shift) + (w[i] < 0 ? -0.5 : 0.5));
    return t;
}
static uint8_t clip8(int v, int shift) { return (uint8_t) std::clamp(v >> shift, 0, 255); }
static Bitmap resize(const Bitmap & in, int w, int h) {
    Bitmap m = in;
    if (w != in.w) {
        const Taps t = taps(in.w, w);
        m.w = w;
        m.px.assign((size_t) w * in.h * 3, 0);
        for (int y = 0; y < in.h; y++)
            for (int x = 0; x < w; x++) {
                const uint8_t * p = &in.px[((size_t) y * in.w + t.at[x]) * 3];
                const int16_t * k = &t.w[(size_t) x * t.k];
                int s[3];
                for (int & v : s) v = 1 << (t.shift - 1);
                for (int i = 0; i < t.n[x]; i++)
                    for (int c = 0; c < 3; c++) s[c] += p[i * 3 + c] * k[i];
                for (int c = 0; c < 3; c++) m.px[((size_t) y * w + x) * 3 + c] = clip8(s[c], t.shift);
            }
    }
    if (h == in.h) return m;
    const Taps t = taps(in.h, h);
    Bitmap o;
    o.w = w;
    o.h = h;
    o.px.resize((size_t) w * h * 3);
    std::vector<int> s((size_t) w * 3);
    for (int y = 0; y < h; y++) {
        std::fill(s.begin(), s.end(), 1 << (t.shift - 1));
        for (int i = 0; i < t.n[y]; i++) {
            const uint8_t * p = &m.px[(size_t) (t.at[y] + i) * w * 3];
            const int k = t.w[(size_t) y * t.k + i];
            for (int c = 0; c < w * 3; c++) s[c] += p[c] * k;
        }
        for (int c = 0; c < w * 3; c++) o.px[(size_t) y * w * 3 + c] = clip8(s[c], t.shift);
    }
    return o;
}
Bitmap fit_image(const Bitmap & in, int max_tokens) {
    constexpr int F = 32;
    const double lo = IMAGE_MIN * F * F, hi = (double) std::clamp(max_tokens, IMAGE_MIN * 4, IMAGE_LIMIT) * F * F, area = (double) in.w * in.h;
    int h = (int) std::nearbyint((double) in.h / F) * F, w = (int) std::nearbyint((double) in.w / F) * F;   // Python の round と同じ (0.5 は偶数へ)
    if ((double) h * w > hi) {
        const double b = std::sqrt(area / hi);
        h = std::max(F, (int) std::floor(in.h / b / F) * F);
        w = std::max(F, (int) std::floor(in.w / b / F) * F);
    } else if ((double) h * w < lo) {
        const double b = std::sqrt(lo / area);
        h = (int) std::ceil(in.h * b / F) * F;
        w = (int) std::ceil(in.w * b / F) * F;
    }
    return resize(in, w, h);
}
std::array<uint8_t, 32> image_key(const Bitmap & b) {
    std::array<uint8_t, 32> k;
    BCRYPT_HASH_HANDLE h = nullptr;
    int32_t d[2] = { b.w, b.h };
    if (BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &h, nullptr, 0, nullptr, 0, 0) || BCryptHashData(h, (PUCHAR) d, sizeof(d), 0)
        || BCryptHashData(h, (PUCHAR) b.px.data(), (ULONG) b.px.size(), 0) || BCryptFinishHash(h, k.data(), 32, 0))
        throw std::runtime_error("cannot hash the image");
    BCryptDestroyHash(h);
    return k;
}

// ---- ViT ----
constexpr int VD = 1152, VFF = 4304, VFP = 4352, VH = 16, VHD = VD / VH, VL = 27, PATCH = 16, PIX = PATCH * PATCH * 3, GRID = 48, MD = VD * 4,
              VOUT = 2048;   // VFP: VFF を 256 の倍数に広げた幅 (広げた所は 0)
constexpr int QB = 32, VW = 64;   // 一度に計算する問い合わせの数、V を掛けるときの区切り

// out[4][16] += a[4][n] * b[n][16]
static void gemm4x16(int n, const float * const * a, const float * b, float * out, size_t ld) {
    float32x4_t s[4][4];
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) s[r][c] = vld1q_f32(out + r * ld + c * 4);
    for (int i = 0; i < n; i += 4, b += 64) {
        const float32x4_t x[4] = { vld1q_f32(a[0] + i), vld1q_f32(a[1] + i), vld1q_f32(a[2] + i), vld1q_f32(a[3] + i) };
#define LANE(j)                                                                     \
    for (int c = 0; c < 4; c++) {                                                   \
        const float32x4_t y = vld1q_f32(b + j * 16 + c * 4);                        \
        for (int r = 0; r < 4; r++) s[r][c] = vfmaq_laneq_f32(s[r][c], y, x[r], j); \
    }
        LANE(0) LANE(1) LANE(2) LANE(3)
#undef LANE
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) vst1q_f32(out + r * ld + c * 4, s[r][c]);
}
// 注意の点数。問い合わせ8本と鍵8本の内積。q, k: [VHD/4][4組][2本][4] の BF16。bfmmla は 1 命令で 2本×2本 (16 回の積和) で、このCPUでは fp32 の fmla の2倍速い
static void dots8x8(const bfloat16_t * q, const bfloat16_t * k, float * out, size_t ld) {
    float32x4_t s[4][4];
    for (auto & r : s)
        for (auto & v : r) v = vdupq_n_f32(0);
    for (int d = 0; d < VHD / 4; d++, q += 32, k += 32) {
        const bfloat16x8_t y[4] = { vld1q_bf16(k), vld1q_bf16(k + 8), vld1q_bf16(k + 16), vld1q_bf16(k + 24) };
        for (int r = 0; r < 4; r++) {
            const bfloat16x8_t x = vld1q_bf16(q + r * 8);
            for (int c = 0; c < 4; c++) s[r][c] = vbfmmlaq_f32(s[r][c], x, y[c]);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            vst1_f32(out + r * 2 * ld + c * 2, vget_low_f32(s[r][c]));
            vst1_f32(out + (r * 2 + 1) * ld + c * 2, vget_high_f32(s[r][c]));
        }
}
// out[2][VHD] += w[2][n] * v[n][VHD]。n が短いうちは fp16 で足し、最後に fp32 へ足し込む
static void mix2(int n, const float16_t * w0, const float16_t * w1, const float16_t * v, float * out, size_t ld) {
    constexpr int C = VHD / 8;
    float16x8_t a[C], b[C];
    for (int c = 0; c < C; c++) a[c] = b[c] = vdupq_n_f16(0);
    for (int i = 0; i < n; i++, v += VHD) {
        const float16x8_t x = vld1q_dup_f16(w0 + i), y = vld1q_dup_f16(w1 + i);
        for (int c = 0; c < C; c++) {
            const float16x8_t z = vld1q_f16(v + c * 8);
            a[c] = vfmaq_f16(a[c], z, x);
            b[c] = vfmaq_f16(b[c], z, y);
        }
    }
    for (int c = 0; c < C; c++)
        for (auto [s, o] : { std::pair{ a[c], out + c * 8 }, std::pair{ b[c], out + ld + c * 8 } }) {
            vst1q_f32(o, vaddq_f32(vld1q_f32(o), vcvt_f32_f16(vget_low_f16(s))));
            vst1q_f32(o + 4, vaddq_f32(vld1q_f32(o + 4), vcvt_high_f32_f16(s)));
        }
}
static void to_f16(const float * x, float16_t * o, int n) {
    for (int i = 0; i < n; i += 4) vst1_f16(o + i, vcvt_f16_f32(vld1q_f32(x + i)));
}
static void layer_norm(const float * x, const std::vector<float> & w, const std::vector<float> & b, float * y) {
    float32x4_t m = vdupq_n_f32(0), v = m;
    for (int i = 0; i < VD; i += 4) m = vaddq_f32(m, vld1q_f32(x + i));
    const float32x4_t mean = vdupq_n_f32(hsum(m) / VD);
    for (int i = 0; i < VD; i += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(x + i), mean);
        v = vfmaq_f32(v, d, d);
    }
    const float k = 1.0f / std::sqrt(hsum(v) / VD + 1e-6f);
    for (int i = 0; i < VD; i += 4) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(&b[i]), vmulq_n_f32(vsubq_f32(vld1q_f32(x + i), mean), k), vld1q_f32(&w[i])));
}
// 0.5 x (1 + tanh(u)) = x * sigmoid(2u)、u = sqrt(2/pi) (x + 0.044715 x^3)
static float32x4_t gelu_tanh(float32x4_t x) {
    return vmulq_f32(x, vsigmoid(vmulq_n_f32(vmulq_f32(x, vfmaq_n_f32(vdupq_n_f32(1), vmulq_f32(x, x), 0.044715f)), 1.5957691216f)));
}

Vision::Vision(const std::string & path) {
    const Gguf g(path);
    const std::string v = "clip.vision.";
    auto one = [&](const std::string & k) { return g.ints(v + k).at(0); };
    if (one("embedding_length") != VD || one("feed_forward_length") != VFF || one("block_count") != VL || one("attention.head_count") != VH
        || one("patch_size") != PATCH || one("projection_dim") != VOUT || one("spatial_merge_size") != 2)
        throw std::runtime_error("not the mmproj of Qwen4-35B-A3B: " + path);
    auto bytes = [](int n, int m) { return (pack_stride(Q8_0, n) * (m / 4) + 63) / 64 * 64; };
    const size_t total = VL * (bytes(VD, VD * 3) + bytes(VD, VD) + bytes(VD, VFF) + bytes(VFP, VD)) + bytes(MD, MD) + bytes(MD, VOUT);
    uint8_t * p = (uint8_t *) VirtualAlloc(nullptr, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) throw std::runtime_error("cannot allocate the vision model");
    arena_ = { p, [](uint8_t * q) { VirtualFree(q, 0, MEM_RELEASE); } };
    auto floats = [&](const std::string & n, int64_t a, int64_t b = 1) {
        const Tensor & t = g.get(n, a, b);
        if (t.type != F32) throw std::runtime_error("unexpected type: " + n);
        const float * f = (const float *) t.data;
        return std::vector<float>(f, f + a * b);
    };
    auto dense = [&](const std::string & n, int in, int out) {
        const Tensor & t = g.get(n + ".weight", in, out);
        const int wide = (in + 255) / 256 * 256 == VFP ? VFP : in;
        Dense d;
        d.b = floats(n + ".bias", out);
        d.w = { Q8_0, wide, out, p, pack_stride(Q8_0, wide) };
        if (t.type != Q8_0 && t.type != F16) throw std::runtime_error("unexpected type: " + n);
        const size_t rb = row_bytes(Q8_0, wide);
        std::vector<uint8_t> q(rb * 4);
        std::vector<float> x(wide);
        Input u;
        for (int r = 0; r < out; r += 4) {
            const uint8_t * src = t.data + row_bytes(t.type, in) * r;
            if (t.type == F16) {
                for (int i = 0; i < 4; i++) {
                    const float16_t * h = (const float16_t *) (src + (size_t) i * in * 2);
                    for (int j = 0; j < in; j++) x[j] = h[j];
                    u.set(x.data(), wide);
                    u.prepare(Q8_0);   // 幅が 32 の倍数でないため F16 で入っている。0 で埋めて Q8_0 にそろえる
                    for (int b = 0; b < wide / 32; b++) {
                        uint8_t * o = &q[rb * i + (size_t) b * 34];
                        const float16_t s = (float16_t) u.d8[b];
                        memcpy(o, &s, 2);
                        memcpy(o + 2, &u.q8[b * 32], 32);
                    }
                }
                src = q.data();
            }
            pack4(Q8_0, wide, src, p + d.w.stride * (r / 4));
        }
        p += bytes(wide, out);
        return d;
    };
    auto norm = [&](const std::string & n) { return Norm{ floats(n + ".weight", VD), floats(n + ".bias", VD) }; };
    for (int i = 0; i < VL; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        l_.push_back({ norm(b + "ln1"), norm(b + "ln2"), dense(b + "attn_qkv", VD, VD * 3), dense(b + "attn_out", VD, VD), dense(b + "ffn_up", VD, VFF),
            dense(b + "ffn_down", VFF, VD) });
    }
    post_ = norm("v.post_ln");
    m0_ = dense("mm.0", MD, MD);
    m2_ = dense("mm.2", MD, VOUT);
    pbias_ = floats("v.patch_embd.bias", VD);
    pos_ = floats("v.position_embd.weight", VD, GRID * GRID);
    const Tensor &a = g.get("v.patch_embd.weight", PATCH, PATCH, 3, VD), &c = g.get("v.patch_embd.weight.1", PATCH, PATCH, 3, VD);
    if (a.type != F32 || c.type != F32) throw std::runtime_error("unexpected type: v.patch_embd");
    patch_.resize((size_t) VD * PIX);
    for (int o = 0; o < VD; o++)
        for (int i = 0; i < PIX; i++)
            patch_[((size_t) (o / 16) * PIX + i) * 16 + o % 16] = ((const float *) a.data)[(size_t) o * PIX + i]
                + ((const float *) c.data)[(size_t) o * PIX + i];   // 静止画は同じ絵が2枚続くとみなすので、2枚分の重みを足しておく。[16列の組][PIX][16]
}

// 画像1枚の計算。層の間の値は x [T][VD]。1つのスレッドがいくつかのパッチ [a, b) を受け持ち、重みを通して読む
struct Vision::Encoder {
    struct Work {   // スレッドごとの作業領域
        BatchInput in;
        std::vector<float> a, b, s, o;
        std::vector<float16_t> w;
    };
    const Vision & v;
    const Bitmap & img;
    const int gh = img.h / PATCH, gw = img.w / PATCH, T = gh * gw, P = (T + 7) / 8;
    std::vector<int> row, col;   // パッチの位置。2×2 のまとまり順
    std::vector<float> cs;   // 位置ごとの cos と sin
    std::vector<float> x, att;
    std::vector<bfloat16_t> q, key;   // [頭][8個の組][dots8x8 の並び]
    std::vector<float16_t> val;   // [頭][T][72]

    Encoder(const Vision & vision, const Bitmap & image)
        : v(vision),
          img(image),
          row(T),
          col(T),
          cs((size_t) std::max(gh, gw) * VHD / 2),
          x((size_t) T * VD),
          att(x.size()),
          q((size_t) P * 8 * VD),
          key(q.size()),
          val((size_t) T * VD) {
        int t = 0;
        for (int y = 0; y < gh; y += 2)
            for (int xx = 0; xx < gw; xx += 2)
                for (int i = 0; i < 4; i++, t++) {
                    row[t] = y + i / 2;
                    col[t] = xx + i % 2;
                }
        for (int p = 0; p < std::max(gh, gw); p++)
            for (int i = 0; i < VHD / 4; i++) {
                const float a = p * std::pow(10000.0f, -4.0f * i / VHD);
                cs[(size_t) p * VHD / 2 + i] = std::cos(a);
                cs[(size_t) p * VHD / 2 + VHD / 4 + i] = std::sin(a);
            }
    }
    // 4パッチ分の、画素と位置の埋め込み
    void embed(int a) {
        alignas(64) float px[4][PIX], o[4][16];
        const float * in[4] = { px[0], px[1], px[2], px[3] };
        for (int t = 0; t < 4; t++)
            for (int y = 0; y < PATCH; y++) {
                const uint8_t * s = &img.px[(((size_t) row[a + t] * PATCH + y) * img.w + (size_t) col[a + t] * PATCH) * 3];
                for (int i = 0; i < PATCH; i++)
                    for (int c = 0; c < 3; c++) px[t][(c * PATCH + y) * PATCH + i] = (s[i * 3 + c] - 127.5f) / 127.5f;
            }
        for (int c = 0; c < VD; c += 16) {
            memset(o, 0, sizeof(o));
            gemm4x16(PIX, in, &v.patch_[(size_t) c * PIX], o[0], 16);
            for (int t = 0; t < 4; t++)
                for (int i = 0; i < 16; i++) x[(size_t) (a + t) * VD + c + i] = o[t][i] + v.pbias_[c + i];
        }
        for (int t = a; t < a + 4; t++) {   // 48×48 の表を、端をそろえて線形に伸縮する
            const float fy = gh > 1 ? (float) row[t] * (GRID - 1) / (gh - 1) : 0, fx = gw > 1 ? (float) col[t] * (GRID - 1) / (gw - 1) : 0;
            const int y0 = (int) fy, x0 = (int) fx, y1 = std::min(y0 + 1, GRID - 1), x1 = std::min(x0 + 1, GRID - 1);
            const float dy = fy - y0, dx = fx - x0;
            const float *p[4] = { &v.pos_[(size_t) (y0 * GRID + x0) * VD], &v.pos_[(size_t) (y0 * GRID + x1) * VD], &v.pos_[(size_t) (y1 * GRID + x0) * VD],
                &v.pos_[(size_t) (y1 * GRID + x1) * VD] },
                        w[4] = { (1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx };
            float * o2 = &x[(size_t) t * VD];
            for (int i = 0; i < VD; i++) o2[i] += p[0][i] * w[0] + p[1][i] * w[1] + p[2][i] * w[2] + p[3][i] * w[3];
        }
    }
    // y[t] = d * f[t] + 偏り
    static void mul(Work & k, const Dense & d, const float * f, size_t ld, int n, float * y, size_t yld) {
        k.in.size(d.w.n, n);
        for (int t = 0; t < n; t++) {
            k.in.in[t].set(f + t * ld, d.w.n);
            k.in.in[t].prepare(Q8_0);
        }
        for (int t = 0; t < n; t += 2) k.in.pair(t, Q8_0);
        mul_groups(d.w, 0, d.w.groups(), k.in.view(), y, yld);
        for (int t = 0; t < n; t++)
            for (int i = 0; i < d.w.m; i++) y[t * yld + i] += d.b[i];
    }
    // q, k, v を作り、位置で回す
    void project(const Block & l, Work & k, int a, int b) {
        const int n = b - a;
        k.a.resize((size_t) n * VD);
        k.b.resize((size_t) n * VD * 3);
        for (int t = 0; t < n; t++) layer_norm(&x[(size_t) (a + t) * VD], l.n1.w, l.n1.b, &k.a[(size_t) t * VD]);
        mul(k, l.qkv, k.a.data(), VD, n, k.b.data(), VD * 3);
        constexpr int H = VHD / 2, Q = VHD / 4;
        for (int t = 0; t < n; t++) {
            const int g = a + t;
            const float *r = &cs[(size_t) row[g] * H], *c = &cs[(size_t) col[g] * H];
            for (int h = 0; h < VH; h++) {
                float * qk[2] = { &k.b[(size_t) t * VD * 3 + h * VHD], &k.b[(size_t) t * VD * 3 + VD + h * VHD] };
                for (float * o : qk)
                    for (int i = 0; i < Q; i++)
                        for (int ax = 0; ax < 2; ax++) {
                            const float *u = ax ? c : r, co = u[i], si = u[Q + i], p0 = o[ax * Q + i], p1 = o[H + ax * Q + i];
                            o[ax * Q + i] = p0 * co - p1 * si;
                            o[H + ax * Q + i] = p0 * si + p1 * co;
                        }
                for (int s = 0; s < 2; s++) {
                    bfloat16_t * o = &(s ? key : q)[((size_t) h * P + g / 8) * VHD * 8 + g % 8 * 4];
                    for (int i = 0; i < VHD; i += 4) vst1_bf16(o + i * 8, vcvt_bf16_f32(vld1q_f32(qk[s] + i)));
                }
                to_f16(&k.b[(size_t) t * VD * 3 + VD * 2 + h * VHD], &val[((size_t) h * T + g) * VHD], VHD);
            }
        }
    }
    // 頭 h の、全パッチ同士の注意
    void attend(Work & k, int h, int a, int b) {
        const int n = b - a;
        const size_t W = (size_t) P * 8;
        k.s.resize(QB * W);
        k.w.resize(QB * W);
        k.o.assign((size_t) QB * VHD, 0);
        float * s = k.s.data();
        float16_t * w = k.w.data();
        for (int p = 0; p < P; p++)
            for (int r = 0; r < n; r += 8) dots8x8(&q[((size_t) h * P + (a + r) / 8) * VHD * 8], &key[((size_t) h * P + p) * VHD * 8], s + r * W + p * 8, W);
        float sum[QB];
        const float scale = 1.0f / std::sqrt((float) VHD);
        for (int r = 0; r < n; r++) {
            float * z = s + r * W;
            float32x4_t m = vdupq_n_f32(-FLT_MAX);
            for (int i = 0; i < T; i += 4) m = vmaxq_f32(m, vld1q_f32(z + i));
            m = vdupq_n_f32(vmaxvq_f32(m));   // T は4の倍数
            float32x4_t t = vdupq_n_f32(0);
            for (int i = 0; i < T; i += 4) {
                const float32x4_t e = vexp(vmulq_n_f32(vsubq_f32(vld1q_f32(z + i), m), scale));
                vst1_f16(w + r * W + i, vcvt_f16_f32(e));
                t = vaddq_f32(t, e);
            }
            sum[r] = hsum(t);
        }
        for (int j = 0; j < T; j += VW)
            for (int r = 0; r < n; r += 2)
                mix2(std::min(VW, T - j), w + r * W + j, w + (r + 1) * W + j, &val[((size_t) h * T + j) * VHD], &k.o[(size_t) r * VHD], VHD);
        for (int r = 0; r < n; r++)
            for (int i = 0; i < VHD; i++) att[(size_t) (a + r) * VD + h * VHD + i] = k.o[(size_t) r * VHD + i] / sum[r];
    }
    // 注意の出力を足し、MLP に通す
    void feed(const Block & l, Work & k, int a, int b) {
        const int n = b - a;
        k.a.resize((size_t) n * VD);
        k.b.resize((size_t) n * VFP);
        mul(k, l.out, &att[(size_t) a * VD], VD, n, k.a.data(), VD);
        for (int t = 0; t < n; t++) {
            float * o = &x[(size_t) (a + t) * VD];
            for (int i = 0; i < VD; i++) o[i] += k.a[(size_t) t * VD + i];
            layer_norm(o, l.n2.w, l.n2.b, &k.a[(size_t) t * VD]);
        }
        mul(k, l.up, k.a.data(), VD, n, k.b.data(), VFP);
        for (int t = 0; t < n; t++) {
            float * o = &k.b[(size_t) t * VFP];
            for (int i = 0; i < VFF; i += 4) vst1q_f32(o + i, gelu_tanh(vld1q_f32(o + i)));
            std::fill(o + VFF, o + VFP, 0.0f);
        }
        mul(k, l.down, k.b.data(), VFP, n, k.a.data(), VD);
        for (int t = 0; t < n; t++)
            for (int i = 0; i < VD; i++) x[(size_t) (a + t) * VD + i] += k.a[(size_t) t * VD + i];
    }
    // 2×2 のパッチを1トークンにまとめる。y: [T / 4][VOUT]
    void merge(Work & k, int a, int b, std::vector<float> & y) const {
        const int n = b - a;
        k.a.resize((size_t) n * MD);
        k.b.resize((size_t) n * MD);
        for (int t = 0; t < n * 4; t++) layer_norm(&x[(size_t) (a * 4 + t) * VD], v.post_.w, v.post_.b, &k.a[(size_t) t * VD]);
        mul(k, v.m0_, k.a.data(), MD, n, k.b.data(), MD);
        for (float & u : k.b) u = 0.5f * u * std::erfc(-u * 0.70710678f);   // ここだけ厳密な GELU (公式と同じ)
        mul(k, v.m2_, k.b.data(), MD, n, &y[(size_t) a * VOUT], VOUT);
    }
};

std::vector<float> Vision::encode(const Bitmap & img, Pool & pool, const std::function<void()> & pause) const {
    if (img.w % 32 || img.h % 32 || !img.w || !img.h) throw std::runtime_error("bad image size");
    auto wide = std::make_unique<Pool::Wide>(pool);   // 全部のスレッドを使う。pause の間は戻す
    Encoder e(*this, img);
    const int T = e.T, B = std::clamp(T / (pool.size() * 4) / 16 * 16, 16, 64);   // B: 1回に受け持つパッチの数
    std::vector<Encoder::Work> work(pool.size());
    std::atomic<int> next;
    auto each = [&](int n, int step, auto && f) {
        next = 0;
        pool.run([&](int id) {
            for (int a; (a = next.fetch_add(step)) < n;) f(work[id], a, std::min(n, a + step));
        });
    };
    pool.chunks(T, 4, [&](int a, int) { e.embed(a); });
    if (tap) tap("inp_pos_emb", -1, e.x.data(), (int) e.x.size());
    each(T, B, [&](Encoder::Work & k, int a, int b) { e.project(l_[0], k, a, b); });
    for (int il = 0; il < VL; il++) {
        const int qs = (T + QB - 1) / QB;
        each(VH * qs, 1, [&](Encoder::Work & k, int i, int) { e.attend(k, i / qs, i % qs * QB, std::min(T, (i % qs + 1) * QB)); });
        each(T, B, [&](Encoder::Work & k, int a, int b) {
            e.feed(l_[il], k, a, b);
            if (il + 1 < VL) e.project(l_[il + 1], k, a, b);
        });
        if (tap) tap("layer_out", il, e.x.data(), (int) e.x.size());
        if (pause) {
            wide.reset();
            pause();
            wide = std::make_unique<Pool::Wide>(pool);
        }
    }
    std::vector<float> y((size_t) T / 4 * VOUT);
    each(T / 4, 16, [&](Encoder::Work & k, int a, int b) { e.merge(k, a, b, y); });
    if (tap) tap("embeddings", -1, y.data(), (int) y.size());
    return y;
}
}
