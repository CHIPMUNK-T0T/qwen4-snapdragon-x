#include "ops.hpp"
#include <algorithm>

namespace qwen4 {
State::State(int n, int kv_bits) : n_ctx(n), ple(PLE_RING * HCD, 0.0f), h(HCD, 0.0f) {
    for (int il = 0; il <= N_LAYER; il++) {
        if (is_attn(il)) {
            k[il].init(kv_bits, KV_HEADS, n);
            v[il].init(kv_bits, KV_HEADS, n);
            ik[il].resize((size_t) IK_RING * IDX_DIM);
            ip[il].resize((size_t) (n / POOL + 1) * IDX_DIM);
        } else {
            s[il].assign(GDN_V * GDN_DIM * GDN_DIM, 0.0f);
            conv[il].assign(CONV_RING * GDN_CH, 0.0f);
        }
    }
}

// 環状の履歴のうち、位置 pos の直前の n 行だけを写す
static void ring_rows(std::vector<float> & ring, std::vector<float> & rows, int pos, int n, int rows_in_ring, int width, bool save) {
    if (save) rows.resize((size_t) n * width);
    for (int i = 0; i < n; i++) {
        float *r = &ring[(size_t) ((pos - n + i + rows_in_ring) % rows_in_ring) * width], *x = &rows[(size_t) i * width];
        if (save) memcpy(x, r, (size_t) width * 4);
        else memcpy(r, x, (size_t) width * 4);
    }
}
Mark::Mark(const State & c) : pos(c.pos), mtp_pos(c.mtp_pos), mtp_from(c.mtp_from), h_ok(c.h_ok), h(c.h) {
    if (c.pending) throw std::runtime_error("commit before saving");
    State & st = const_cast<State &>(c);   // save のときは読むだけ
    for (int il = 0; il <= N_LAYER; il++)
        if (is_attn(il)) ik[il] = st.ik[il];
        else {
            s[il] = st.s[il];
            ring_rows(st.conv[il], conv[il], pos, GDN_CONV - 1, CONV_RING, GDN_CH, true);
        }
    ring_rows(st.ple, ple, pos, PLE_HIST, PLE_RING, HCD, true);
}
void Mark::restore(State & st) const {
    if (st.pos < pos) throw std::runtime_error("cannot go forward");
    std::vector<float> * w = const_cast<std::vector<float> *>(conv);
    for (int il = 0; il <= N_LAYER; il++)
        if (is_attn(il)) st.ik[il] = ik[il];
        else {
            st.s[il] = s[il];
            ring_rows(st.conv[il], w[il], pos, GDN_CONV - 1, CONV_RING, GDN_CH, false);
        }
    ring_rows(st.ple, const_cast<std::vector<float> &>(ple), pos, PLE_HIST, PLE_RING, HCD, false);
    st.pos = pos;
    st.tokens.resize((size_t) pos);
    std::erase_if(st.images, [&](const Image & m) { return m.at >= pos; });
    st.pending = 0;
    st.h = h;
    st.h_ok = h_ok;
    st.mtp_pos = mtp_pos;
    st.mtp_from = mtp_from;
}

Prefix::Prefix(const State & st) : mark(st), tokens(st.tokens.begin(), st.tokens.begin() + st.pos) {
    for (Image m : st.images)
        if (m.at < st.pos) {
            m.x.reset();
            images.push_back(m);
        }
    for (int il = 0; il <= N_LAYER; il++)
        if (is_attn(il)) {
            const size_t n = st.k[il].row * (size_t) st.pos;
            k[il].resize(n * KV_HEADS);
            v[il].resize(n * KV_HEADS);
            for (int h = 0; h < KV_HEADS; h++) {
                memcpy(&k[il][n * h], st.k[il].at(h, 0), n);
                memcpy(&v[il][n * h], st.v[il].at(h, 0), n);
            }
            ip[il].assign(st.ip[il].begin(), st.ip[il].begin() + (size_t) (st.pos / POOL + 1) * IDX_DIM);
        }
}
void Prefix::load(State & st) const {
    if (st.pos || (int) tokens.size() >= st.n_ctx) throw std::runtime_error("the prefix needs a fresh state");
    for (int il = 0; il <= N_LAYER; il++)
        if (is_attn(il)) {
            const size_t n = st.k[il].row * tokens.size();
            if (n * KV_HEADS != k[il].size()) throw std::runtime_error("the prefix has another KV format");
            for (int h = 0; h < KV_HEADS; h++) {
                memcpy(st.k[il].at(h, 0), &k[il][n * h], n);
                memcpy(st.v[il].at(h, 0), &v[il][n * h], n);
            }
            std::copy(ip[il].begin(), ip[il].end(), st.ip[il].begin());
        }
    st.tokens = tokens;
    st.images = images;
    st.pos = (int) tokens.size();
    mark.restore(st);
}
size_t Prefix::bytes() const {
    size_t n = 0;
    for (int il = 0; il <= N_LAYER; il++) {
        n += k[il].size() + v[il].size() + (ip[il].size() + mark.conv[il].size() + mark.ik[il].size()) * 4;
        if (il < N_LAYER) n += mark.s[il].size() * 2;
    }
    return n;
}

Model::Model(const std::string & path, int threads, const Shared & shared, const std::string & mtp, int wide)
    : g_(path),
      pool_(threads, std::max(0, wide - threads)),
      res_(HCD),
      logits_(N_VOCAB),
      xn_(HCD),
      lo_(HC_RANK + HC),
      qkvz_(GDN_CH + GDN_VAL),
      core_(GDN_VAL),
      ex_((N_USED + 1) * (2 * FF + D)) {
    load(path, shared, mtp);
}

// 重みを計算用の並びに変換して専用のメモリに置く。元ファイルのマップは、変換が終わったら閉じる
void Model::load(const std::string & path, const Shared & shared, const std::string & mtp) {
    Gguf g(path);
    std::unique_ptr<Gguf> gm;
    if (!mtp.empty()) {
        gm = std::make_unique<Gguf>(mtp);
        mtp_on_ = true;
    }
    std::vector<std::vector<uint8_t>> wide;
    struct Copy {
        Mat * m;
        const uint8_t * src;
        size_t off;
        bool hc = false;
        const int32_t * rows = nullptr;
    };
    std::vector<Copy> todo;
    size_t size = 0;
    std::vector<Mat> experts;
    experts.reserve((N_LAYER + 1) * N_EXPERT * 3);
    Gguf * src = &g;
    auto place_ = [&](Mat & m, const Tensor & t, int e = 0) {
        m.type = t.type;
        m.n = (int) t.ne[0];
        m.m = (int) t.ne[1];
        m.stride = pack_stride(t.type, m.n);
        if (m.m % 4) throw std::runtime_error("row count must be a multiple of 4");
        todo.push_back({ &m, t.data + row_bytes(t.type, m.n) * m.m * e, size });
        size += (m.stride * m.groups() + 63) / 64 * 64;
    };
    auto place = [&](Mat & m, const Tensor & t, int e = 0) {
        if (t.type == Q4_0 && t.ne[2] == N_EXPERT) {   // MTP の Expert
            m = { Q4_T, (int) t.ne[0], (int) t.ne[1], nullptr, (size_t) t.ne[0] / 32 * TILE_BYTES };
            todo.push_back({ &m, t.data + row_bytes(Q4_0, m.n) * m.m * e, size });
            size += (m.stride * m.groups() + 63) / 64 * 64;
            return;
        }
        if (t.type == Q4_0) {   // MTP のその他の行列。Q8_0 でも値は同じ
            Tensor w = t;
            const size_t a = row_bytes(Q4_0, t.ne[0]), b = row_bytes(Q8_0, t.ne[0]);
            wide.emplace_back(b * t.ne[1]);
            for (int64_t r = 0; r < t.ne[1]; r++) q40_to_q8((int) t.ne[0], t.data + a * r, wide.back().data() + b * r);
            w.type = Q8_0;
            w.data = wide.back().data();
            place_(m, w);
            return;
        }
        place_(m, t, e);
    };
    auto keep = [&](const std::string & n, int a, int b = 1) {
        const Tensor & t = src->get(n, a, b);
        if (t.type != F32) throw std::runtime_error("expected F32: " + n);
        small_.emplace_back((const float *) t.data, (const float *) t.data + (size_t) a * b);
        return (const float *) small_.back().data();
    };
    // NPU 用のメモリにある重みをそのまま使う。並びが想定どおりかを、元のファイルと数行だけ比べる
    auto borrow = [&](Mat & m, const std::string & name, const Tensor & t) {
        const Type y = t.type == Q4_K ? Q4_T : Q8_T;
        if (t.type != Q4_K && t.type != Q8_0) throw std::runtime_error("cannot share " + name);
        m = { y, (int) t.ne[0], (int) t.ne[1], shared(name), tile_stride(y, (int) t.ne[0]) };
        const size_t one = m.stride * ((m.m + 31) / 32);
        const int es = (int) t.ne[2];
        for (int e : { 0, es * 137 / 256, es - 1 })
            for (int r : { 0, m.m / 2 + 5, m.m - 1 })
                if (!(y == Q4_T ? same_q4t_row : same_q8t_row)(
                        m.p + one * e + m.stride * (r / 32), r % 32, t.data + row_bytes(t.type, m.n) * ((size_t) m.m * e + r), m.n))
                    throw std::runtime_error("unexpected NPU weight layout: " + name);
    };
    std::vector<std::vector<uint16_t>> routers;
    routers.reserve(N_LAYER + 1);
    small_.reserve(1024);
    for (int il = 0; il < N_LAYER + (gm ? 1 : 0); il++) {
        src = il == MTP_LAYER ? gm.get() : &g;
        Gguf & g = *src;
        const std::string p = "blk." + std::to_string(il) + ".";
        Layer & l = l_[il];
        const bool share = shared && il != MTP_LAYER;
        auto w = [&](Mat & m, const char * n, int a, int b) {
            const Tensor & t = g.get(p + n + ".weight", a, b);
            if (share && (t.type == Q4_K || t.type == Q8_0)) borrow(m, p + n + ".weight", t);
            else place(m, t);
        };
        auto down = [&](Hc & h, const char * n) {
            w(h.down, n, HCD, HC_RANK + HC);
            if (h.down.tiled()) {
                Tensor t = g.get(p + n + ".weight", HCD, HC_RANK + HC);
                t.data += row_bytes(t.type, HCD) * HC_RANK;
                t.ne[1] = HC;
                h.down.m = HC_RANK;
                place(h.inj, t);
            }
        };
        l.hc_attn.norm = keep(p + "hc_attn_norm.weight", HCD);
        down(l.hc_attn, "hc_attn_down_inject");
        w(l.hc_attn.up, "hc_attn_up", HC_RANK, HCD);
        if (is_attn(il)) {
            w(l.q, "attn_q", D, HEADS * HEAD_DIM * 2);
            w(l.k, "attn_k", D, KV_HEADS * HEAD_DIM);
            w(l.v, "attn_v", D, KV_HEADS * HEAD_DIM);
            w(l.ik, "indexer.k_proj", D, IDX_DIM);
            w(l.iq, "indexer.q_proj", D, IDX_HEADS * IDX_DIM);
            w(l.o, "attn_output", HEADS * HEAD_DIM, D);
            l.qn = keep(p + "attn_q_norm.weight", HEAD_DIM);
            l.kn = keep(p + "attn_k_norm.weight", HEAD_DIM);
            l.iqn = keep(p + "indexer.q_norm.weight", IDX_DIM);
            l.ikn = keep(p + "indexer.k_norm.weight", IDX_DIM);
        } else {
            w(l.qkvz, "attn_qkv_gate", D, GDN_CH + GDN_VAL);
            w(l.ba, "ssm_beta_alpha", D, 2 * GDN_V);
            w(l.out, "ssm_out", GDN_VAL, D);
            l.conv = keep(p + "ssm_conv1d.weight", GDN_CONV, GDN_CH);
            l.dt = keep(p + "ssm_dt.bias", GDN_V);
            l.a = keep(p + "ssm_a", GDN_V);
            l.gnorm = keep(p + "ssm_norm.weight", GDN_DIM);
        }
        l.hc_ffn.norm = keep(p + "hc_ffn_norm.weight", HCD);
        down(l.hc_ffn, "hc_ffn_down_inject");
        w(l.hc_ffn.up, "hc_ffn_up", HC_RANK, HCD);
        // 振り分け用の行列は BF16 を F32 に広げて保存されている。下位16bitが全部0なら BF16 に戻しても値は変わらず、読む量が半分になる
        Tensor rt = g.get(p + "ffn_gate_inp.weight", D, N_EXPERT);
        const uint32_t * f = (const uint32_t *) rt.data;
        uint32_t low = 0;
        for (int i = 0; i < D * N_EXPERT; i++) low |= f[i] & 0xffff;
        if (rt.type == F32 && !low) {
            routers.emplace_back(D * N_EXPERT);
            for (int i = 0; i < D * N_EXPERT; i++) routers.back()[i] = (uint16_t) (f[i] >> 16);
            rt.type = BF16;
            rt.data = (const uint8_t *) routers.back().data();
        }
        place(l.router, rt);
        l.srouter = keep(p + "ffn_gate_inp_shexp.weight", D);
        w(l.sgate, "ffn_gate_shexp", D, FF);
        w(l.sup, "ffn_up_shexp", D, FF);
        w(l.sdown, "ffn_down_shexp", FF, D);
        const Tensor &eg = g.get(p + "ffn_gate_exps.weight", D, FF, N_EXPERT), &eu = g.get(p + "ffn_up_exps.weight", D, FF, N_EXPERT),
                     &ed = g.get(p + "ffn_down_exps.weight", FF, D, N_EXPERT);
        if (share) {
            borrow(l.gate, p + "ffn_gate_exps.weight", eg);
            borrow(l.up, p + "ffn_up_exps.weight", eu);
            borrow(l.down, p + "ffn_down_exps.weight", ed);
            l.expert_stride = l.gate.stride * l.gate.groups();
            continue;
        }
        const size_t base = size;
        place(l.gate, eg);
        place(l.up, eu);
        place(l.down, ed);
        l.expert_stride = size - base;
        for (int e = 1; e < N_EXPERT; e++)
            for (const Tensor * t : { &eg, &eu, &ed }) {
                experts.emplace_back();
                place(experts.back(), *t, e);
            }
    }
    if (gm) {
        const std::string p = "blk.40.nextn.";
        Gguf & g = *gm;
        src = &g;
        enorm_ = keep(p + "enorm.weight", D);
        hnorm_ = keep(p + "hnorm.weight", HCD);
        mhead_.norm = keep(p + "hc_head_norm.weight", HCD);
        place(eh_, g.get(p + "eh_proj.weight", 2 * D, D));
        place(mhead_.down, g.get(p + "hc_head_down.weight", HCD, HC_RANK));
        place(mhead_.up, g.get(p + "hc_head_up.weight", HC_RANK, HCD));
    }
    src = &g;
    head_.norm = keep("output_hc_norm.weight", HCD);
    place(head_.down, g.get("output_hc_down.weight", HCD, HC_RANK));
    place(head_.up, g.get("output_hc_up.weight", HC_RANK, HCD));
    place(output_, g.get("output.weight", D, N_VOCAB));
    if (mtp_on_) {
        sort_vocab(path);
        todo.back().rows = perm_.data();
    }
    {
        const Tensor &k = g.get("blk.1.ple_key.weight", PLE_HEADS * PLE_DIM, HCD), &v = g.get("blk.1.ple_value.weight", PLE_HEADS * PLE_DIM, D);
        if (shared) {
            borrow(ple_key_, "blk.1.ple_key.weight", k);
            borrow(ple_val_, "blk.1.ple_value.weight", v);
        } else {
            place(ple_key_, k);
            place(ple_val_, v);
        }
    }
    ple_nk_ = keep("blk.1.ple_norm_key.weight", HCD);
    ple_nq_ = keep("blk.1.ple_norm_query.weight", HCD);
    ple_nc_ = keep("blk.1.ple_norm_conv.weight", HCD);
    const Tensor & c = g.get("blk.1.ple_conv1d.weight", PLE_CONV, HCD);
    if (c.type != BF16) throw std::runtime_error("expected BF16: ple_conv1d");
    ple_w_.resize(PLE_CONV * HCD);
    for (size_t i = 0; i < ple_w_.size(); i++) {
        uint32_t b = (uint32_t) ((const uint16_t *) c.data)[i] << 16;
        memcpy(&ple_w_[i], &b, 4);
    }
    mult_ = g.ints("qwen4exp.ple.layer_multipliers");
    off_ = g.ints("qwen4exp.ple.head_offsets");
    size_ = g.ints("qwen4exp.ple.head_vocab_sizes");
    eos_ = g.ints("qwen4exp.ple.eos_token_id")[0];
    if (mult_.size() != PLE_NGRAM || off_.size() != PLE_HEADS || size_.size() != PLE_HEADS) throw std::runtime_error("unexpected n-gram table layout");
    embd_ = g_.get("token_embd.weight", D, N_VOCAB);
    table_ = g_.get("per_layer_token_embd.weight", PLE_DIM, 160003584);
    for (int h = 0; h < PLE_HEADS; h++)
        if (off_[h] + size_[h] > table_.ne[1]) throw std::runtime_error("n-gram table is too small");

    // 64KB ページで確保する。4KB より読み出しが 1〜3% 速く、特別な権限も要らない (使えない環境では普通に確保する)
    size = (size + 65535) / 65536 * 65536;
    using Alloc2 = void *(WINAPI *) (HANDLE, void *, SIZE_T, ULONG, ULONG, void *, ULONG);
    auto alloc2 = reinterpret_cast<Alloc2>(reinterpret_cast<void *>(GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "VirtualAlloc2")));
    auto * mem =
        alloc2 ? (uint8_t *) alloc2(nullptr, nullptr, size, MEM_RESERVE | MEM_COMMIT | 0x20400000 /* MEM_64K_PAGES */, PAGE_READWRITE, nullptr, 0) : nullptr;
    if (!mem) mem = (uint8_t *) VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!mem) throw std::runtime_error("out of memory");
    arena_ = { mem, [](uint8_t * p) { VirtualFree(p, 0, MEM_RELEASE); } };
    // HC の up は、同じ i の4本分が連続するように行の組を並べ替える
    for (Copy & x : todo) {
        x.m->p = mem + x.off;
        x.hc = x.m->n == HC_RANK && x.m->m == HCD;
    }
    struct Part {
        int i, g0, g1;
    };
    std::vector<Part> parts;
    for (int i = 0; i < (int) todo.size(); i++)
        for (int a = 0, n = todo[i].m->groups(); a < n; a += 256) parts.push_back({ i, a, std::min(n, a + 256) });
    pool_.chunks((int) parts.size(), 4, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const Copy & x = todo[parts[i].i];
            const Mat & m = *x.m;
            for (int k = parts[i].g0; k < parts[i].g1; k++)
                if (m.type == Q4_T) q40_to_q4t(m.n, x.src + row_bytes(Q4_0, m.n) * 32 * k, mem + x.off + m.stride * k);
                else if (x.rows) {
                    const size_t rb = row_bytes(m.type, m.n);
                    std::vector<uint8_t> four(rb * 4);
                    for (int r = 0; r < 4; r++) memcpy(&four[rb * r], x.src + rb * x.rows[k * 4 + r], rb);
                    pack4(m.type, m.n, four.data(), mem + x.off + m.stride * k);
                } else pack4(m.type, m.n, x.src + row_bytes(m.type, m.n) * 4 * (x.hc ? k % HC * (D / 4) + k / HC : k), mem + x.off + m.stride * k);
        }
    });
}

void Model::mul(const Job * jobs, int n) {
    constexpr int CHUNK = 128 << 10;   // 1回に受け持つ重みのバイト数。実測では 64KB や 256KB より速い
    tasks_.clear();
    for (int j = 0; j < n; j++) {
        const int gs = jobs[j].a.groups(), step = std::max(1, (int) (CHUNK / jobs[j].a.stride));
        for (int g = 0; g < gs; g += step) tasks_.push_back({ j, g, std::min(gs, g + step) });
    }
    pool_.chunks((int) tasks_.size(), 1, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const Task & t = tasks_[i];
            const Job & j = jobs[t.job];
            for (int g = t.g0; g < t.g1; g++) mul_group(j.a, g, *j.x, j.y + g * j.a.rows());
        }
    });
}

// 1組が 278KB と大きいので、残差ごと (2048列ずつ) に分けて計算し、最後に足す
void Model::hc_down(const Hc & h, int T, const View & v, float * lo) {
    constexpr int G = HC_RANK / 32;
    const size_t L = h.outs();
    part_.resize((size_t) T * HC * HC_RANK);
    float * part = part_.data();
    pool_.chunks(G * HC + 1, 1, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            if (i == G * HC) {
                if (T == 1) mul4(h.inj, 0, *v.in[0], lo + HC_RANK);
                else mul_tile(h.inj, 0, 1, v, lo + HC_RANK, L);
                continue;
            }
            const int g = i / HC, s = i % HC;
            mul_strip(h.down.type, h.down.p + h.down.stride * g + tile_stride(h.down.type, D) * s, v, s * D, D, part + s * HC_RANK + g * 32, HC * HC_RANK);
        }
    });
    for (int t = 0; t < T; t++) {
        const float * p = part + (size_t) t * HC * HC_RANK;
        float * o = lo + t * L;
        for (int i = 0; i < HC_RANK; i += 4)
            vst1q_f32(o + i,
                vaddq_f32(vaddq_f32(vld1q_f32(p + i), vld1q_f32(p + HC_RANK + i)), vaddq_f32(vld1q_f32(p + 2 * HC_RANK + i), vld1q_f32(p + 3 * HC_RANK + i))));
    }
}

// 4本の残差を1本に混ぜる。inject があれば書き戻しの強さ4個も返す
void Model::hc_mix(const Hc & h, const float * res, float * out, float * inject) {
    in_.begin(xn_.data(), HCD, h.down.type);
    pool_.chunks(HC, 1, [&](int a, int b) {
        for (int s = a; s < b; s++) {
            rms_norm(res + s * D, h.norm + s * D, &xn_[s * D], D);
            in_.part(h.down.type, s * D, (s + 1) * D);
        }
    });
    if (h.down.tiled()) {
        const Input * one = &in_;
        hc_down(h, 1, { HCD, 1, &one, nullptr, nullptr }, lo_.data());
    } else mul({ { h.down, &in_, lo_.data() } });
    for (int i = 0; i < h.outs(); i++) lo_[i] *= 1.0f / HC;
    if (inject)
        for (int s = 0; s < HC; s++) inject[s] = 2.0f * sigmoid(lo_[HC_RANK + s]);
    for (int i = 0; i < HC_RANK; i += 4) vst1q_f32(&lo_[i], vsilu(vld1q_f32(&lo_[i])));
    in2_.set(lo_.data(), HC_RANK);
    in2_.prepare(h.up.type);
    if (h.up.tiled()) {
        pool_.chunks(D / 32, 2, [&](int a, int b) {
            for (int c = a; c < b; c++) {
                float gate[HC][32];
                for (int s = 0; s < HC; s++) mul_group(h.up, s * (D / 32) + c, in2_, gate[s]);
                for (int i = 0; i < 32; i += 4) {
                    float32x4_t sum = vdupq_n_f32(0);
                    for (int s = 0; s < HC; s++) sum = vfmaq_f32(sum, vld1q_f32(&xn_[s * D + c * 32 + i]), vsigmoid(vld1q_f32(gate[s] + i)));
                    vst1q_f32(out + c * 32 + i, vmulq_n_f32(sum, 1.0f / HC));
                }
            }
        });
        return;
    }
    pool_.chunks(D, 64, [&](int a, int b) {
        for (int i = a; i < b; i += 4) {
            float32x4_t sum = vdupq_n_f32(0);
            for (int s = 0; s < HC; s++) {
                float gate[4];
                mul4(h.up, i + s, in2_, gate);
                sum = vfmaq_f32(sum, vld1q_f32(&xn_[s * D + i]), vsigmoid(vld1q_f32(gate)));
            }
            vst1q_f32(out + i, vmulq_n_f32(sum, 1.0f / HC));
        }
    });
}

// 直前2トークンまでの並びで表を引き、残差に足す
void Model::ple(State & st, int32_t token) {
    int64_t ctx[PLE_NGRAM] = { token };
    bool cut = false;
    for (int s = 1; s < PLE_NGRAM; s++) {
        int64_t t = st.pos - s >= 0 ? st.tokens[st.pos - s] : -1;
        cut = cut || t < 0 || t == eos_;
        ctx[s] = cut ? eos_ : t;
    }
    std::vector<float> emb(PLE_HEADS * PLE_DIM), key(HCD), val(D), gated(HCD), add(HCD), now(HCD), q(D);
    for (int n = 2, h = 0; n <= PLE_NGRAM; n++) {
        uint64_t mixed = 0;
        for (int j = 0; j < n; j++) mixed ^= (uint64_t) ctx[j] * (uint64_t) mult_[j];
        for (int g = 0; g < PLE_HEADS / (PLE_NGRAM - 1); g++, h++)
            decode_row(table_.type, table_.data + row_bytes(table_.type, PLE_DIM) * (mixed % (uint64_t) size_[h] + off_[h]), &emb[h * PLE_DIM], PLE_DIM);
    }
    if (tap) tap("ple_embd", -1, emb.data(), (int) emb.size());
    in_.set(emb.data(), PLE_HEADS * PLE_DIM);
    in_.prepare(ple_key_.type);
    in_.prepare(ple_val_.type);
    mul({ { ple_key_, &in_, key.data() }, { ple_val_, &in_, val.data() } });
    auto hist = [&](int back) { return &st.ple[(size_t) ((st.pos - back + PLE_RING) % PLE_RING) * HCD]; };
    float * cur = hist(0);
    for (int s = 0; s < HC; s++) {
        rms_norm(&key[s * D], ple_nk_ + s * D, &key[s * D], D);
        rms_norm(&res_[s * D], ple_nq_ + s * D, q.data(), D);
        float dot = dot_f32(&key[s * D], q.data(), D) / std::sqrt((float) D), m = std::sqrt(std::max(std::fabs(dot), 1e-6f)),
              g = sigmoid(dot > 0 ? m
                      : dot < 0   ? -m
                                  : 0);
        for (int i = 0; i < D; i++) gated[s * D + i] = val[i] * g;
        rms_norm(&gated[s * D], ple_nc_ + s * D, &now[s * D], D);
    }
    // 3トークンおきの畳み込み: out = Σ w[k]・x[t-(3-k)*3]
    const float *h9 = hist(9), *h6 = hist(6), *h3 = hist(3);
    for (int i = 0; i < HCD; i += 4) {
        const float32x4x4_t w = vld4q_f32(&ple_w_[i * PLE_CONV]);
        vst1q_f32(&add[i],
            vsilu(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(w.val[0], vld1q_f32(h9 + i)), w.val[1], vld1q_f32(h6 + i)), w.val[2], vld1q_f32(h3 + i)), w.val[3],
                vld1q_f32(&now[i]))));
    }
    if (tap) tap("ple_conv_out", PLE_LAYER, add.data(), HCD);
    memcpy(cur, now.data(), HCD * 4);
    for (int i = 0; i < HCD; i++) res_[i] += gated[i] + add[i];
}

void Model::delta_net(State & st, int il, const float * x, float * y) {
    const Layer & l = l_[il];
    float ba[2 * GDN_V];
    in_.set(x, D);
    in_.prepare(l.qkvz.type);
    in_.prepare(l.ba.type);
    mul({ { l.qkvz, &in_, qkvz_.data() }, { l.ba, &in_, ba } });
    prof.mark(Prof::GDN_IN);
    auto hist = [&](int back) { return &st.conv[il][(size_t) ((st.pos - back + CONV_RING) % CONV_RING) * GDN_CH]; };
    float * h0 = hist(0);
    const float *h3 = hist(3), *h2 = hist(2), *h1 = hist(1);
    pool_.chunks(GDN_K, 1, [&](int a, int b) {
        float x[GDN_DIM], val[GDN_DIM];
        float16_t q[GDN_DIM], k[GDN_DIM];
        auto conv = [&](int ch, float * o) {
            for (int i = 0; i < GDN_DIM; i += 4, ch += 4) {
                const float32x4x4_t w = vld4q_f32(l.conv + ch * GDN_CONV);
                const float32x4_t now = vld1q_f32(&qkvz_[ch]);
                vst1q_f32(o + i,
                    vsilu(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(w.val[0], vld1q_f32(h3 + ch)), w.val[1], vld1q_f32(h2 + ch)), w.val[2], vld1q_f32(h1 + ch)),
                        w.val[3], now)));
                vst1q_f32(h0 + ch, now);
            }
        };
        for (int h = a; h < b; h++) {
            conv(h * GDN_DIM, x);
            gdn_unit(x, q);
            conv(GDN_QK + h * GDN_DIM, x);
            gdn_unit(x, k);
            for (int v = h; v < GDN_V; v += GDN_K) {   // q と k の1組を value 側の2つのヘッドで共有する
                conv(2 * GDN_QK + v * GDN_DIM, val);
                const float beta = sigmoid(ba[v]), dm = gdn_decay(ba[GDN_V + v] + l.dt[v], l.a[v]);
                float16_t * s = &st.s[il][(size_t) v * GDN_DIM * GDN_DIM];
                float * out = &core_[v * GDN_DIM];
                const float * z = &qkvz_[GDN_CH + v * GDN_DIM];
                for (int j = 0; j < GDN_DIM; j += 4) {   // 4行だけで完結する: 予測 → 減衰と誤差の書き込み → 読み出し
                    float16_t * r = s + j * GDN_DIM;
                    float32x4_t dot = gdn_begin(r, r, 0, nullptr, nullptr, nullptr, k);
                    const float16x4_t e = vcvt_f16_f32(gdn_error(val + j, dot, dm, beta));
                    vst1q_f32(out + j, vdivq_f32(gdn_step<false>(r, k, q, nullptr, e, (float16_t) dm, dot), vdupq_n_f32(std::sqrt((float) GDN_DIM))));
                }
                rms_norm(out, l.gnorm, out, GDN_DIM);
                for (int j = 0; j < GDN_DIM; j += 4) vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), vsigmoid(vld1q_f32(z + j))));
            }
        }
    });
    prof.mark(Prof::GDN_CORE);
    in_.set(core_.data(), GDN_VAL);
    in_.prepare(l.out.type);
    mul({ { l.out, &in_, y } });
    prof.mark(Prof::GDN_OUT);
}

void Model::attention(State & st, int il, const float * x, float * y) {
    const Layer & l = l_[il];
    constexpr int KVD = KV_HEADS * HEAD_DIM;
    const int pos = st.pos, n_block = (pos + 1) / POOL;
    const Pos at3 = st.place(pos);
    float qg[HEADS * HEAD_DIM * 2], q[HEADS * HEAD_DIM], iq[IDX_HEADS * IDX_DIM], o[HEADS * HEAD_DIM] = {};
    float k[KVD], v[KVD];
    auto raw = [&](int p) { return &st.ik[il][(size_t) (p % IK_RING) * IDX_DIM]; };
    const bool select = n_block > TOP_BLOCKS, scored = select || (tap && n_block > 0);   // 照合時は、選別が要らない長さでも点数を書き出す
    in_.set(x, D);
    for (const Mat * m : { &l.q, &l.k, &l.v, &l.ik }) in_.prepare(m->type);
    const Job jobs[] = { { l.q, &in_, qg }, { l.k, &in_, k }, { l.v, &in_, v }, { l.ik, &in_, raw(pos) }, { l.iq, &in_, iq } };
    mul(jobs, scored ? 5 : 4);
    // 参照する位置を選ぶ: 4トークンの塊を上位512個 + まだ4個に満たない末尾
    if ((pos + 1) % POOL == 0) {
        float mean[IDX_DIM] = {}, *dst = &st.ip[il][(size_t) (n_block - 1) * IDX_DIM];
        for (int t = 0; t < POOL; t++)
            for (int i = 0; i < IDX_DIM; i++) mean[i] += raw(pos - t)[i] / POOL;
        rms_norm(mean, l.ikn, dst, IDX_DIM);
        rope(dst, st.place(pos - POOL + 1));   // 塊は列の順に作り、先頭の列の位置で回す
    }
    thread_local std::vector<int> cells;
    cells.clear();   // 参照する位置 (昇順)
    if (scored) {
        for (int h = 0; h < IDX_HEADS; h++) {
            rms_norm(&iq[h * IDX_DIM], l.iqn, &iq[h * IDX_DIM], IDX_DIM);
            rope(&iq[h * IDX_DIM], at3);
        }
        thread_local std::vector<float> score;
        score.resize(n_block);
        pool_.chunks(n_block, 128, [&, s = score.data()](int a, int b) { score_blocks(iq, &st.ip[il][(size_t) a * IDX_DIM], b - a, s + a); });
        if (tap) tap("indexer_score", il, score.data(), n_block);
        if (select) top_blocks(score.data(), n_block, 0, cells);
    }
    for (int t = select ? n_block * POOL : 0; t <= pos; t++) cells.push_back(t);
    for (int h = 0; h < KV_HEADS; h++) {
        float * kh = k + h * HEAD_DIM;
        rms_norm(kh, l.kn, kh, HEAD_DIM);
        rope(kh, at3);
        kv_put(st.k[il].bits, kh, st.k[il].at(h, pos));
        kv_put(st.v[il].bits, v + h * HEAD_DIM, st.v[il].at(h, pos));
    }
    pool_.chunks(HEADS, 1, [&, at = cells.data(), n = (int) cells.size()](int a, int b) {
        thread_local std::vector<float> w;
        for (int h = a; h < b; h++) {
            float *qh = &q[h * HEAD_DIM], *out = &o[h * HEAD_DIM];
            rms_norm(&qg[h * 2 * HEAD_DIM], l.qn, qh, HEAD_DIM);
            rope(qh, at3);
            attend(st.k[il], st.v[il], h / (HEADS / KV_HEADS), at, n, qh, out, w);
            for (int j = 0; j < HEAD_DIM; j += 4) vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), vsigmoid(vld1q_f32(&qg[(h * 2 + 1) * HEAD_DIM + j]))));
        }
    });
    in_.set(o, HEADS * HEAD_DIM);
    in_.prepare(l.o.type);
    mul({ { l.o, &in_, y } });
}

void Model::moe(int il, const float * x, float * y) {
    static_assert(HEAD_DIM == 256);
    constexpr int N = N_USED + 1;   // 最後の1つは共有 Expert
    const Layer & l = l_[il];
    float p[N_EXPERT], mx = -INFINITY, sum = 0, w[N];
    int id[N_EXPERT];
    float *g = ex_.data(), *u = g + N * FF, *o = u + N * FF;
    in_.set(x, D);
    for (const Mat * m : { &l.router, &l.sgate, &l.gate }) in_.prepare(m->type);
    mul({ { l.sgate, &in_, g + N_USED * FF }, { l.sup, &in_, u + N_USED * FF },
        { l.router, &in_, p } });   // 共有 Expert の前半は振り分け結果を待たずに計算できる
    for (int e = 0; e < N_EXPERT; e++) {
        mx = std::max(mx, p[e]);
        id[e] = e;
    }
    std::partial_sort(id, id + N_USED, id + N_EXPERT, [&](int a, int b) { return p[a] > p[b]; });
    for (int i = 0; i < N_USED; i++) sum += w[i] = std::exp(p[id[i]] - mx);   // 上位8個で割り直すので、全体の softmax は要らない
    for (int i = 0; i < N_USED; i++) w[i] /= sum;
    w[N_USED] = sigmoid(dot_f32(l.srouter, x, D));
    if (tap) {
        float f[N_USED];
        for (int i = 0; i < N_USED; i++) f[i] = (float) id[i];
        tap("ffn_moe_topk", il, f, N_USED);
    }
    prof.mark(Prof::ROUTER);
    auto at = [&](Mat m, int e) {
        m.p += l.expert_stride * e;
        return m;
    };
    Job jobs[2 * N_USED];
    for (int i = 0; i < N_USED; i++) {
        jobs[2 * i] = { at(l.gate, id[i]), &in_, g + i * FF };
        jobs[2 * i + 1] = { at(l.up, id[i]), &in_, u + i * FF };
    }
    mul(jobs, 2 * N_USED);
    for (int i = 0; i < N; i++) jobs[i] = { i < N_USED ? at(l.down, id[i]) : l.sdown, &ein_[i], o + i * D };
    pool_.chunks(N, 1, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            float *s = g + i * FF, *t = u + i * FF;
            for (int j = 0; j < FF; j += 4) vst1q_f32(s + j, vmulq_f32(vsilu(vld1q_f32(s + j)), vld1q_f32(t + j)));
            ein_[i].set(s, FF);
            ein_[i].prepare(jobs[i].a.type);
        }
    });
    mul(jobs, N);
    std::fill(y, y + D, 0.0f);
    for (int i = 0; i < N; i++) {
        if (tap && i == N_USED) tap("ffn_moe_out", il, y, D);
        const float * s = o + i * D;
        for (int j = 0; j < D; j++) y[j] += w[i] * s[j];
    }
}

void Model::embed(const State & st, int i, int32_t token, float * x) const {
    for (const Image & m : st.images)
        if (i >= m.at && i < m.end()) {
            memcpy(x, m.x->data() + (size_t) (i - m.at) * D, D * 4);
            return;
        }
    embedding(token, x);
}
const float * Model::step(State & st, int32_t token, bool want_logits) {
    if (token < 0 || token >= N_VOCAB) throw std::runtime_error("token id out of range");
    if (st.pos >= st.n_ctx) throw std::runtime_error("context is full");
    st.ready(st.pos, 1);
    prof.start();
    commit(st);
    st.tokens.resize(st.pos);
    st.tokens.push_back(token);
    embed(st, st.pos, token, res_.data());
    for (int s = 1; s < HC; s++) memcpy(&res_[s * D], res_.data(), D * 4);
    float x[D], y[D], inj[HC];
    auto add = [&] {
        for (int s = 0; s < HC; s++)
            for (int i = 0; i < D; i++) res_[s * D + i] += y[i] * inj[s];
    };
    for (int il = 0; il < N_LAYER; il++) {
        if (il == PLE_LAYER) {
            prof.mark(Prof::OTHER);
            ple(st, token);
            prof.mark(Prof::PLE);
        }
        hc_mix(l_[il].hc_attn, res_.data(), x, inj);
        prof.mark(Prof::HC);
        if (tap) tap("hc_mixed", il, x, D);
        if (is_attn(il)) {
            attention(st, il, x, y);
            prof.mark(Prof::QSA);
        } else delta_net(st, il, x, y);
        if (tap) tap(is_attn(il) ? "attn_output" : "linear_attn_out", il, y, D);
        add();
        prof.mark(Prof::OTHER);
        hc_mix(l_[il].hc_ffn, res_.data(), x, inj);
        prof.mark(Prof::HC);
        moe(il, x, y);
        prof.mark(Prof::EXPERTS);
        if (tap) tap("ffn_out", il, y, D);
        add();
        if (tap) tap("l_last", il, res_.data(), HCD);
    }
    st.pos++;
    memcpy(st.h.data(), res_.data(), HCD * 4);
    st.h_ok = true;
    prof.mark(Prof::OTHER);
    if (!want_logits) return nullptr;
    hc_mix(head_, res_.data(), x, nullptr);
    if (tap) tap("result_norm", -1, x, D);
    unembed(x, logits_.data());
    if (tap) tap("result_output", -1, logits_.data(), N_VOCAB);
    prof.mark(Prof::HEAD);
    return logits_.data();
}
}
