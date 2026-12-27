// MTP による先読み。本体で次のトークンを確かめながら進めるので、出力は1トークンずつの greedy と同じになる。
//   1. MTP 層に「確定したトークン」と「その1つ前までを読んだ本体の残差」を入れ、次の次のトークンを予想する。2個目以降は MTP 層自身の残差を使う
//   2. 確定した1個と予想した draft 個を本体でまとめて計算し (verify)、先頭から一致した分だけ受理する (accept)
//   3. 受理した分の MTP 層のキャッシュを、本体の残差で計算し直す (次の回の1の計算に混ぜる)
#include "ops.hpp"
#include "tokenizer.hpp"

namespace qwen4 {
int Model::argmax(const float * x, int n) {
    constexpr int C = 4096;
    const int P = (n + C - 1) / C;
    int at[N_VOCAB / C + 1];
    pool_.chunks(P, 4, [&](int a, int b) {
        for (int p = a; p < b; p++) {
            const float * y = x + p * C;
            const int c = std::min(C, n - p * C);
            float32x4_t m = vld1q_f32(y);
            for (int i = 4; i < c; i += 4) m = vmaxq_f32(m, vld1q_f32(y + i));
            const float best = vmaxvq_f32(m);
            int i = 0;
            while (i < c - 1 && y[i] != best) i++;
            at[p] = p * C + i;
        }
    });
    int r = at[0];
    for (int p = 1; p < P; p++)
        if (x[at[p]] > x[r]) r = at[p];
    return r;   // 同点は番号の小さいほう (std::max_element と同じ)
}

// 語を種類で分け、出力層の行をその順に並べる。0: よく使う英数字と記号、1: 日本語と漢字、2: やや珍しい英数字、3: まれな英数字、4: その他の文字 (番号の小さい語ほどよく使われる)
void Model::sort_vocab(const std::string & path) {
    const Tokenizer t(path);
    kind_.resize(N_VOCAB);
    perm_.clear();
    for (int id = 0; id < N_VOCAB; id++) {
        const std::string & s = t.bytes(id);
        bool cjk = false, other = false;
        for (size_t i = 0; i < s.size(); i++) {
            const uint8_t c = (uint8_t) s[i];
            const uint32_t v = c >= 0xE0 && c < 0xF0 && i + 2 < s.size() ? (c & 15u) << 12 | (s[i + 1] & 63u) << 6 | (s[i + 2] & 63u)
                : c >= 0xC4 && c < 0xE0 && i + 1 < s.size()              ? 0x100u
                                                                         : 0;
            if ((v >= 0x3000 && v < 0x3100) || (v >= 0x31F0 && v < 0x3200) || (v >= 0x3400 && v < 0xA000) || (v >= 0xF900 && v < 0xFB00)
                || (v >= 0xFF00 && v < 0xFFF0))
                cjk = true;
            else if (v && !(v >= 0x2000 && v < 0x2C00)) other = true;
        }
        kind_[id] = other                                                                         ? 4
            : cjk                                                                                 ? 1
            : id < 65536 || s.empty() || (s.size() < 4 && (uint8_t) s[0] >= 0x80) || id >= 248044 ? 0
            : id < 98304                                                                          ? 2
                                                                                                  : 3;   // 文字の途中で切れた語と制御トークンは 0
    }
    for (int k = 0; k < KINDS; k++) {
        sect_[k] = (int) (perm_.size() + 3) / 4 * 4;
        for (int id = 0; id < N_VOCAB; id++)
            if (kind_[id] == k) perm_.push_back(id);
    }
    sect_[KINDS] = N_VOCAB;   // 境目は4行の組に合わせる
}
void Model::unembed(std::initializer_list<BJob> jobs, int T) {
    if (perm_.empty()) {
        bmul(jobs);
        return;
    }
    const BJob & j = *jobs.begin();
    raw_.resize(std::max(raw_.size(), (size_t) T * N_VOCAB));
    bmul({ { j.a, j.x, raw_.data(), N_VOCAB } });
    pool_.chunks(T * 32, 1, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const float * r = &raw_[(size_t) (i / 32) * N_VOCAB];
            float * o = j.y + (size_t) (i / 32) * j.ld;
            for (int k = i % 32 * (N_VOCAB / 32), e = k + N_VOCAB / 32; k < e; k++) o[perm_[k]] = r[k];
        }
    });
}
void Model::unembed(const float * x, float * lg) {
    in_.set(x, D);
    in_.prepare(output_.type);
    if (perm_.empty()) {
        mul({ { output_, &in_, lg } });
        return;
    }
    raw_.resize(std::max(raw_.size(), (size_t) N_VOCAB));
    mul({ { output_, &in_, raw_.data() } });
    pool_.chunks(32, 1, [&](int a, int b) {
        for (int k = a * (N_VOCAB / 32); k < b * (N_VOCAB / 32); k++) lg[perm_[k]] = raw_[k];
    });
}
// 直前の mtp の残差 (会話ごとに1本) から、次の語を1つずつ予想する
void Model::guess(const State * const * st, int n, int * out) {
    // 直前 128 トークンに出てきた種類の語だけを候補にする。候補から漏れても先読みが1個外れるだけで、出力は変わらない
    std::vector<std::array<bool, KINDS>> use((size_t) n);
    bool any[KINDS] = {};
    for (int j = 0; j < n; j++) {
        const auto & t = st[j]->tokens;
        int seen[KINDS] = {};
        int left = 128;
        for (size_t i = t.size(); i-- > 0 && left;)
            if (t[i] != IMAGE_PAD) {
                seen[kind_[t[i]]]++;
                left--;
            }
        use[j] = { true, seen[1] > 0, seen[2] > 0, seen[3] > 3, seen[4] > 0 };
        for (int k = 0; k < KINDS; k++) any[k] |= use[j][k];
    }
    prof.draft = true;
    gx_.resize((size_t) n * D);
    raw_.resize(std::max(raw_.size(), (size_t) n * N_VOCAB));
    BJob jobs[KINDS];
    int m = 0;
    if (n == 1) {
        hc_mix(mhead_, mh_.data(), gx_.data(), nullptr);
        in_.set(gx_.data(), D);
        in_.prepare(output_.type);
        Job one[KINDS];
        for (int k = 0; k < KINDS; k++)
            if (any[k]) {
                Mat a = output_;
                a.p += a.stride * (sect_[k] / 4);
                a.m = sect_[k + 1] - sect_[k];
                one[m++] = { a, &in_, &raw_[sect_[k]] };
            }
        mul(one, m);
    } else {
        bsize(n);
        bhc(mhead_, n, mh_.data(), gx_.data(), nullptr);
        bprep(bi_, gx_.data(), D, D, n, { output_.type }, [](int) {});
        for (int k = 0; k < KINDS; k++)
            if (any[k]) {
                Mat a = output_;
                a.p += a.stride * (sect_[k] / 4);
                a.m = sect_[k + 1] - sect_[k];
                jobs[m++] = { a, &bi_, &raw_[sect_[k]], N_VOCAB };
            }
        bmul(jobs, m);
    }
    for (int j = 0; j < n; j++) {
        const float * lg = &raw_[(size_t) j * N_VOCAB];
        int best = -1;
        for (int k = 0; k < KINDS; k++)
            if (use[j][k]) {
                const int x = sect_[k] + argmax(lg + sect_[k], sect_[k + 1] - sect_[k]);
                if (best < 0 || lg[x] > lg[best]) best = x;
            }
        out[j] = perm_[best];
    }
    prof.mark(Prof::HEAD);
    prof.draft = false;
}

// 残差 T 本から logits を求める
const float * Model::bhead(const Hc & h, const float * res, int T) {
    lgs_.resize(std::max(lgs_.size(), (size_t) T * N_VOCAB));
    float * x = b_.x.data();
    bhc(h, T, res, x, nullptr);
    bprep(bi_, x, D, D, T, { output_.type }, [](int) {});
    unembed({ { output_, &bi_, lgs_.data(), N_VOCAB } }, T);
    prof.mark(Prof::HEAD);
    return lgs_.data();
}

const float * Model::mtp(State & st, const int32_t * tok, const float * h, int T, int logits) {
    Span s{ &st, tok, T };
    mtp(&s, 1, h);
    if (!logits) return nullptr;
    prof.draft = true;
    const float * lg = bhead(mhead_, &b_.res[(size_t) (T - logits) * HCD], logits);
    prof.draft = false;
    return lg;
}
// h: 全部の会話の入力の残差を、続けて並べたもの
void Model::mtp(Span * sp, int ns, const float * h) {
    if (!mtp_on_) throw std::runtime_error("no MTP weights loaded");
    const int T = rows(sp, ns);
    for (int i = 0; i < ns; i++) {
        const State & st = *sp[i].st;
        if (st.mtp_pos + sp[i].T > st.n_ctx) throw std::runtime_error("context is full");
        sp[i].p0 = st.mtp_pos;
        sp[i].from = st.mtp_from;
        st.ready(sp[i].p0, sp[i].T);
    }
    const Layer & l = l_[MTP_LAYER];
    constexpr int EH = 2 * D;
    bsize(T);
    b_.a.resize((size_t) T * HC * EH);
    float *in = b_.a.data(), *x = b_.x.data(), *y = b_.y.data(), *inj = b_.inj.data();
    prof.draft = true;
    pool_.chunks(T, 1, [&](int a, int b) {
        for (int t = a; t < b; t++) {   // 各残差の入力は [正規化した埋め込み | 正規化した残差]
            float e[D], n[HCD];
            const Span & q = sp[own_[t]];
            embed(*q.st, q.p0 + t - q.at, q.tok[t - q.at], e);
            rms_norm(e, enorm_, e, D);
            rms_norm(h + (size_t) t * HCD, hnorm_, n, HCD);
            for (int s = 0; s < HC; s++) {
                float * o = in + ((size_t) t * HC + s) * EH;
                memcpy(o, e, D * 4);
                memcpy(o + D, n + s * D, D * 4);
            }
        }
    });
    bprep(bi_, in, EH, EH, T * HC, { eh_.type }, [](int) {});
    bmul({ { eh_, &bi_, b_.res.data(), D } });
    bhc(l.hc_attn, T, b_.res.data(), x, inj);
    battn(sp, ns, MTP_LAYER, T, x, y);
    badd(T);
    bhc(l.hc_ffn, T, b_.res.data(), x, inj);
    bmoe(MTP_LAYER, T, x, y);
    badd(T);
    mh_.resize((size_t) ns * HCD);
    for (int i = 0; i < ns; i++) {
        sp[i].st->mtp_pos += sp[i].T;
        memcpy(&mh_[(size_t) i * HCD], &b_.res[(size_t) (sp[i].at + sp[i].T - 1) * HCD], HCD * 4);
    }
    prof.mark(Prof::OTHER);
    prof.draft = false;
}

// tok は直前の blayers に渡したもの (位置 st.pos から)。各トークンに1つ前の残差を組にして MTP 層へ入れる
void Model::feed(State & st, const int32_t * tok, int T) {
    const float * res = b_.res.data();
    hin_.resize((size_t) T * HCD);
    memcpy(hin_.data(), st.h.data(), HCD * 4);
    memcpy(hin_.data() + HCD, res, (size_t) (T - 1) * HCD * 4);
    memcpy(st.h.data(), res + (size_t) (T - 1) * HCD, HCD * 4);
    const int skip = st.h_ok || st.pos == 0 ? 0 : 1;
    if (st.mtp_pos != st.pos || skip) st.mtp_pos = st.mtp_from = st.pos + skip;   // 途中から始めるときは、それより前を参照しない
    st.h_ok = true;
    if (T > skip) mtp(st, tok + skip, hin_.data() + (size_t) skip * HCD, T - skip, 0);
}

void Model::warm_mtp(State & st, const float * h, int m, const std::function<void()> & pause) {
    if (m < 1 || m > st.pos) throw std::runtime_error("bad hidden state count");
    const int s = st.pos - m;
    const bool go_on = s && st.h_ok && st.mtp_pos == s;
    if (!go_on) st.mtp_pos = st.mtp_from = s ? s + 1 : 0;   // 位置 p の入力には p-1 の残差が要る。位置 0 は 0 とする
    while (st.mtp_pos < st.pos) {
        if (pause) pause();
        Pool::Wide wide(pool_);
        hin_.resize((size_t) 128 * HCD);
        const int p = st.mtp_pos, T = std::min(128, st.pos - p);
        for (int t = 0; t < T; t++) {
            float * o = &hin_[(size_t) t * HCD];
            if (go_on && p + t == s) memcpy(o, st.h.data(), HCD * 4);
            else if (p + t) memcpy(o, h + (size_t) (p + t - 1 - s) * HCD, HCD * 4);
            else std::fill(o, o + HCD, 0.0f);
        }
        mtp(st, &st.tokens[p], hin_.data(), T, 0);
    }
    memcpy(st.h.data(), h + (size_t) (m - 1) * HCD, HCD * 4);
    st.h_ok = true;
}

const float * Model::verify(State & st, const int32_t * tok, int T) {
    Span s{ &st, tok, T };
    return verify(&s, 1);
}
const float * Model::verify(Span * sp, int ns) {
    for (int i = 0; i < ns; i++) {
        State & st = *sp[i].st;
        const int T = sp[i].T;
        if (T < 1 || T > SPEC_MAX) throw std::runtime_error("bad verify size");
        if (st.pos + T > st.n_ctx) throw std::runtime_error("context is full");
    }
    for (int i = 0; i < ns; i++) {
        State & st = *sp[i].st;
        st.tokens.resize(st.pos);
        st.tokens.insert(st.tokens.end(), sp[i].tok, sp[i].tok + sp[i].T);
    }
    blayers(sp, ns, true);
    const size_t T = own_.size();
    h_.assign(b_.res.begin(), b_.res.begin() + T * HCD);
    return bhead(head_, b_.res.data(), (int) T);
}
void Model::accept(State & st, int n, int at) {
    st.pending = n;
    st.pos += n;
    st.tokens.resize(st.pos);
    memcpy(st.h.data(), &h_[(size_t) (at + n - 1) * HCD], HCD * 4);
    st.h_ok = true;
}

void Model::commit(State & st) {
    if (!st.pending) return;
    pool_.chunks(N_LAYER * GDN_V, 1, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const int il = i / GDN_V, v = i % GDN_V;
            if (is_attn(il)) continue;
            const State::Update & u = st.upd[st.cur][il];
            for (int j = 0; j < GDN_DIM / 4; j++)
                gdn_apply(&st.s[il][((size_t) v * GDN_DIM + j * 4) * GDN_DIM], st.pending, &u.k[(size_t) (v % GDN_K) * SPEC_MAX * GDN_DIM],
                    &u.e[((size_t) v * (GDN_DIM / 4) + j) * SPEC_MAX * 4], &u.dm[(size_t) v * SPEC_MAX]);
        }
    });
    st.pending = 0;
}

Model::Gen Model::start(State & st, const float * lg, int n, int draft, std::function<bool(int)> emit, std::function<int(const float *)> pick) {
    if (draft < 0 || draft >= SPEC_MAX) throw std::runtime_error("draft must be 0 to " + std::to_string(SPEC_MAX - 1));
    if (draft && !st.h_ok) throw std::runtime_error("no hidden state to draft from");
    Gen g;
    g.st = &st;
    g.left = n;
    g.draft = draft;
    g.emit = std::move(emit);
    g.pick = std::move(pick);
    g.next = choose(g, lg);
    if (draft) {
        g.ft = { g.next };
        g.fh = st.h;
        if (st.mtp_pos != st.pos) st.mtp_pos = st.mtp_from = st.pos;
    }
    return g;
}
int Model::choose(Gen & g, const float * x) { return g.pick ? g.pick(x) : argmax(x, N_VOCAB); }
// 受理済みの分までキャッシュを進め、会話の続きでも先読みが当たるようにする
void Model::finish(Gen & g) {
    g.done = true;
    if (g.ft.size() > 1) mtp(*g.st, g.ft.data(), g.fh.data(), (int) g.ft.size() - 1, 0);
}
void Model::round(Gen * const * all, int n) {
    std::vector<Gen *> g;
    for (int i = 0; i < n; i++) {
        Gen & x = *all[i];
        if (x.done) continue;
        if (x.left > 0 && x.emit(x.next)) g.push_back(&x);
        else finish(x);
    }
    if (g.empty()) return;
    const int m = (int) g.size();
    if (m == 1 && !g[0]->draft) {
        Gen & x = *g[0];
        x.next = choose(x, step(*x.st, x.next));
        x.left--;
        return;
    }
    struct Try {
        int32_t t[SPEC_MAX];
        int d, keep;
    };
    std::vector<Try> tr((size_t) m);
    std::vector<Span> sp;
    std::vector<int> who;
    std::vector<float> h;
    std::vector<const State *> sts;
    std::vector<int> got;
    int deep = 0;
    prof.start();
    for (int i = 0; i < m; i++) {
        Gen & x = *g[i];
        tr[i].t[0] = x.next;
        tr[i].d = std::min(x.draft, --x.left);
        deep = std::max(deep, tr[i].d);
        if (x.draft) {
            sp.push_back({ x.st, x.ft.data(), (int) x.ft.size() });
            h.insert(h.end(), x.fh.begin(), x.fh.end());
            who.push_back(i);
        }
    }
    // 先読み: 1個目は確定した分のキャッシュの更新を兼ねる。2個目からは MTP 層自身の残差を使う
    for (int k = 0; !sp.empty(); k++) {
        mtp(sp.data(), (int) sp.size(), h.data());
        if (!k)
            for (int i : who) tr[i].keep = g[i]->st->mtp_pos;
        if (k >= deep) break;
        std::vector<int> next;
        h.clear();
        for (size_t j = 0; j < who.size(); j++)
            if (tr[who[j]].d > k) {
                next.push_back(who[j]);
                h.insert(h.end(), &mh_[j * HCD], &mh_[j * HCD] + HCD);
            }
        mh_ = h;
        sts.clear();
        for (int i : next) sts.push_back(g[i]->st);
        got.resize(next.size());
        guess(sts.data(), (int) sts.size(), got.data());
        sp.clear();
        who.clear();
        size_t at = 0;
        std::vector<float> h2;
        for (size_t j = 0; j < next.size(); j++, at += HCD) {
            Try & x = tr[next[j]];
            x.t[k + 1] = got[j];
            if (x.d > k + 1) {
                who.push_back(next[j]);
                sp.push_back({ g[next[j]]->st, &x.t[k + 1], 1 });
                h2.insert(h2.end(), &h[at], &h[at] + HCD);
            }
        }
        h = std::move(h2);
    }
    sp.clear();
    for (int i = 0; i < m; i++) {
        if (g[i]->draft) g[i]->st->mtp_pos = tr[i].keep;
        sp.push_back({ g[i]->st, tr[i].t, tr[i].d + 1 });
    }
    const float * v = verify(sp.data(), m);
    for (int i = 0; i < m; i++) {
        Gen & x = *g[i];
        const Try & y = tr[i];
        const float * lg = v + (size_t) sp[i].at * N_VOCAB;
        int k = 0;
        bool go = true;
        x.next = choose(x, lg);
        while (k < y.d && x.next == y.t[k + 1]) {
            if (!(go = x.emit(x.next))) break;
            x.stats.hit[k++]++;
            x.left--;
            x.next = choose(x, lg + (size_t) k * N_VOCAB);
        }
        x.stats.rounds++;
        x.stats.drafted += y.d;
        accept(*x.st, k + 1, sp[i].at);
        if (x.draft) {
            x.ft.assign(y.t + 1, y.t + 1 + k);
            x.ft.push_back(x.next);
            x.fh.assign(&h_[(size_t) sp[i].at * HCD], &h_[(size_t) sp[i].at * HCD] + (size_t) (k + 1) * HCD);
        }
        x.stop = !go;
    }
    for (Gen * x : g)
        if (x->stop) finish(*x);
}
void Model::generate(State & st, const float * lg, int n, int draft, const std::function<bool(int)> & emit, SpecStats & stats,
    const std::function<int(const float *)> & pick, const std::function<void()> & pause) {
    Gen g = start(st, lg, n, draft, emit, pick), *p = &g;
    g.stats = stats;
    while (!g.done) {
        round(&p, 1);
        if (pause && !g.done) pause();
    }
    stats = g.stats;
}
}
