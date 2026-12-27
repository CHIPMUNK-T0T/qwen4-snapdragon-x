// 入力文をまとめて計算する。各式と足す順序は step と同じで、結果もビット単位で一致する (main の --check で確かめる)。
#include "ops.hpp"

namespace qwen4 {
void Model::bmul(const BJob * js, int n) {
    // 1回に受け持つ重みのバイト数。入力が少ない検証では 128KB が約3%速く、128トークンずつの読み込みでは 64KB がわずかに速い
    tasks_.clear();
    for (int j = 0; j < n; j++) {
        const int gs = js[j].a.groups(), step = std::max(1, (int) ((js[j].x->T < 32 ? 128 << 10 : 64 << 10) / js[j].a.stride));
        for (int g = 0; g < gs; g += step) tasks_.push_back({ j, g, std::min(gs, g + step) });
    }
    pool_.chunks((int) tasks_.size(), 1, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const Task & t = tasks_[i];
            const BJob & j = js[t.job];
            mul_tile(j.a, t.g0, t.g1, j.x->view(), j.y + t.g0 * j.a.rows(), j.ld);
        }
    });
}

void Model::bhc(const Hc & h, int T, const float * res, float * x, float * inject) {
    const int L = h.outs();
    float *xn = b_.xn.data(), *lo = b_.lo.data();
    // 正規化と量子化を (2トークンの組, 残差の番号) に分ける。検証 (3トークン) でも全スレッドが働く
    bi_.size(HCD, T);
    for (int t = 0; t < T; t++) bi_.in[t].begin(xn + (size_t) t * HCD, HCD, h.down.type);
    pool_.chunks((T + 1) / 2 * HC, T < 32 ? 1 : HC, [&](int a, int b) {
        for (int k = a; k < b; k++) {
            const int p = k / HC * 2, s = k % HC;
            for (int t = p; t < std::min(T, p + 2); t++) {
                rms_norm(res + ((size_t) t * HC + s) * D, h.norm + s * D, xn + ((size_t) t * HC + s) * D, D);
                bi_.in[t].part(h.down.type, s * D, (s + 1) * D);
            }
            bi_.pair(p, h.inj.m ? h.inj.type : h.down.type, s * D, (s + 1) * D);
        }
    });
    if (h.down.tiled()) hc_down(h, T, bi_.view(), lo);
    else bmul({ { h.down, &bi_, lo, (size_t) L } });
    bprep(bi2_, lo, HC_RANK, L, T, { h.up.type }, [&](int t) {
        float * l = lo + (size_t) t * L;
        for (int i = 0; i < L; i++) l[i] *= 1.0f / HC;
        if (inject)
            for (int s = 0; s < HC; s++) inject[t * HC + s] = 2.0f * sigmoid(l[HC_RANK + s]);
        for (int i = 0; i < HC_RANK; i += 4) vst1q_f32(l + i, vsilu(vld1q_f32(l + i)));
    });
    pool_.chunks(D / 64, 1, [&](int a, int b) {
        thread_local std::vector<float> gate;
        gate.resize((size_t) T * 64 * HC);
        if (h.up.tiled()) {
            for (int c = a; c < b; c++) {
                for (int s = 0; s < HC; s++) mul_tile(h.up, s * (D / 32) + c * 2, s * (D / 32) + c * 2 + 2, bi2_.view(), &gate[s * 64], 64 * HC);
                for (int t = 0; t < T; t++)
                    for (int i = 0; i < 64; i += 4) {
                        float32x4_t sum = vdupq_n_f32(0);
                        const float *n = xn + (size_t) t * HCD + c * 64 + i, *g = &gate[(size_t) t * 64 * HC + i];
                        for (int s = 0; s < HC; s++) sum = vfmaq_f32(sum, vld1q_f32(n + s * D), vsigmoid(vld1q_f32(g + s * 64)));
                        vst1q_f32(x + (size_t) t * D + c * 64 + i, vmulq_n_f32(sum, 1.0f / HC));
                    }
            }
            return;
        }
        for (int c = a; c < b; c++) {
            mul_tile(h.up, c * 64, c * 64 + 64, bi2_.view(), gate.data(), 64 * HC);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < 64; i += 4) {
                    float32x4_t sum = vdupq_n_f32(0);
                    const float *n = xn + (size_t) t * HCD + c * 64 + i, *g = &gate[((size_t) t * 64 + i) * HC];
                    for (int s = 0; s < HC; s++) sum = vfmaq_f32(sum, vld1q_f32(n + s * D), vsigmoid(vld1q_f32(g + s * 4)));
                    vst1q_f32(x + (size_t) t * D + c * 64 + i, vmulq_n_f32(sum, 1.0f / HC));
                }
        }
    });
}

void Model::bple(const Span * sp, int ns, int T) {
    constexpr int N = PLE_HEADS * PLE_DIM;
    b_.a.resize((size_t) T * N);
    b_.b.resize((size_t) T * HCD);
    b_.c.resize((size_t) T * D);
    b_.d.resize((size_t) T * HCD);
    float *emb = b_.a.data(), *key = b_.b.data(), *val = b_.c.data(), *now = b_.d.data();
    bprep(bi_, emb, N, N, T, { ple_key_.type, ple_val_.type }, [&](int t) {
        const Span & q = sp[own_[t]];
        const State & st = *q.st;
        int64_t ctx[PLE_NGRAM] = { q.tok[t - q.at] };
        bool cut = false;
        const int pos = st.pos + t - q.at;
        for (int s = 1; s < PLE_NGRAM; s++) {
            int64_t u = pos - s >= 0 ? st.tokens[pos - s] : -1;
            cut = cut || u < 0 || u == eos_;
            ctx[s] = cut ? eos_ : u;
        }
        for (int n = 2, h = 0; n <= PLE_NGRAM; n++) {
            uint64_t mixed = 0;
            for (int j = 0; j < n; j++) mixed ^= (uint64_t) ctx[j] * (uint64_t) mult_[j];
            for (int g = 0; g < PLE_HEADS / (PLE_NGRAM - 1); g++, h++)
                decode_row(table_.type, table_.data + row_bytes(table_.type, PLE_DIM) * (mixed % (uint64_t) size_[h] + off_[h]),
                    emb + (size_t) t * N + h * PLE_DIM, PLE_DIM);
        }
    });
    bmul({ { ple_key_, &bi_, key, HCD }, { ple_val_, &bi_, val, D } });
    pool_.chunks(T, 1, [&](int a, int b) {
        for (int t = a; t < b; t++)
            for (int s = 0; s < HC; s++) {   // key の置き場所に gated を上書きする
                float q[D], *k = key + ((size_t) t * HC + s) * D;
                rms_norm(k, ple_nk_ + s * D, k, D);
                rms_norm(&b_.res[((size_t) t * HC + s) * D], ple_nq_ + s * D, q, D);
                const float dot = dot_f32(k, q, D) / std::sqrt((float) D), m = std::sqrt(std::max(std::fabs(dot), 1e-6f)),
                            g = sigmoid(dot > 0 ? m
                                    : dot < 0   ? -m
                                                : 0);
                for (int i = 0; i < D; i++) k[i] = val[(size_t) t * D + i] * g;
                rms_norm(k, ple_nc_ + s * D, now + ((size_t) t * HC + s) * D, D);
            }
    });
    auto hist = [&](const Span & q, int t) -> const float * {
        return t >= 0 ? now + (size_t) (q.at + t) * HCD : &q.st->ple[(size_t) ((q.st->pos + t + PLE_RING) % PLE_RING) * HCD];
    };
    pool_.chunks(T, 1, [&](int a, int b) {
        for (int t = a; t < b; t++) {
            const Span & q = sp[own_[t]];
            const int i0 = t - q.at;
            const float *h9 = hist(q, i0 - 9), *h6 = hist(q, i0 - 6), *h3 = hist(q, i0 - 3), *h0 = hist(q, i0), *g = key + (size_t) t * HCD;
            float *r = &b_.res[(size_t) t * HCD], add[4];
            for (int i = 0; i < HCD; i += 4) {
                const float32x4x4_t w = vld4q_f32(&ple_w_[i * PLE_CONV]);
                vst1q_f32(add,
                    vsilu(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(w.val[0], vld1q_f32(h9 + i)), w.val[1], vld1q_f32(h6 + i)), w.val[2], vld1q_f32(h3 + i)),
                        w.val[3], vld1q_f32(h0 + i))));
                for (int j = 0; j < 4; j++) r[i + j] += g[i + j] + add[j];
            }
        }
    });
    for (int k = 0; k < ns; k++) {
        const Span & q = sp[k];
        for (int t = std::max(0, q.T - PLE_RING); t < q.T; t++)
            memcpy(&q.st->ple[(size_t) ((q.st->pos + t) % PLE_RING) * HCD], now + (size_t) (q.at + t) * HCD, HCD * 4);
    }
}

void Model::bdelta(const Span * sp, int ns, int il, int T, const float * x, float * y, bool spec) {
    if (spec)
        for (int i = 0; i < ns; i++) {
            State & st = *sp[i].st;
            State::Update & neu = st.upd[!st.cur][il];
            neu.k.resize((size_t) GDN_K * SPEC_MAX * GDN_DIM);
            neu.e.resize((size_t) GDN_V * GDN_DIM * SPEC_MAX);
            neu.dm.resize((size_t) GDN_V * SPEC_MAX);
        }
    const Layer & l = l_[il];
    constexpr size_t W = GDN_CH + GDN_VAL;
    b_.a.resize(T * W);
    b_.b.resize((size_t) T * 2 * GDN_V);
    b_.c.resize((size_t) T * GDN_VAL);
    float *qkvz_ = b_.a.data(), *ba_ = b_.b.data(), *core_ = b_.c.data();
    bprep(bi_, x, D, D, T, { l.qkvz.type, l.ba.type }, [](int) {});
    bmul({ { l.qkvz, &bi_, qkvz_, W }, { l.ba, &bi_, ba_, 2 * GDN_V } });
    prof.mark(Prof::GDN_IN);
    pool_.chunks(GDN_K * ns, 1, [&](int from, int to) {
        for (int item = from; item < to; item++) {   // (会話, ヘッドの組) に分ける。以下は1つの会話の T トークン分
            const Span & span = sp[item / GDN_K];
            State & st = *span.st;
            const int T = span.T, a = item % GDN_K, b = a + 1, P = st.pending;
            State::Update &old = st.upd[st.cur][il], &neu = st.upd[!st.cur][il];
            float *qkvz = qkvz_ + span.at * W, *ba = ba_ + (size_t) span.at * 2 * GDN_V, *core = core_ + (size_t) span.at * GDN_VAL;
            auto hist = [&](int t) -> const float * { return t >= 0 ? qkvz + t * W : &st.conv[il][(size_t) ((st.pos + t + CONV_RING) % CONV_RING) * GDN_CH]; };
            thread_local std::vector<float> buf;
            thread_local std::vector<float16_t> qk;
            buf.resize((size_t) T * GDN_DIM);
            qk.resize((size_t) T * 2 * GDN_DIM);
            float * val = buf.data();
            float16_t *q = qk.data(), *k = q + (size_t) T * GDN_DIM;
            auto conv = [&](int ch, float * o) {
                for (int t = 0; t < T; t++, o += GDN_DIM) {
                    const float *h3 = hist(t - 3) + ch, *h2 = hist(t - 2) + ch, *h1 = hist(t - 1) + ch, *h0 = hist(t) + ch;
                    for (int i = 0; i < GDN_DIM; i += 4) {
                        const float32x4x4_t w = vld4q_f32(l.conv + (ch + i) * GDN_CONV);
                        vst1q_f32(o + i,
                            vsilu(vfmaq_f32(
                                vfmaq_f32(vfmaq_f32(vmulq_f32(w.val[0], vld1q_f32(h3 + i)), w.val[1], vld1q_f32(h2 + i)), w.val[2], vld1q_f32(h1 + i)),
                                w.val[3], vld1q_f32(h0 + i))));
                    }
                }
            };
            auto unit = [&](float16_t * o) {
                for (int t = 0; t < T; t++) gdn_unit(val + (size_t) t * GDN_DIM, o + (size_t) t * GDN_DIM);
            };
            std::vector<float> beta(T), dm(T);
            for (int h = a; h < b; h++) {
                conv(h * GDN_DIM, val);
                unit(q);
                conv(GDN_QK + h * GDN_DIM, val);
                unit(k);
                if (spec) memcpy(&neu.k[(size_t) h * SPEC_MAX * GDN_DIM], k, (size_t) T * GDN_DIM * 2);
                for (int v = h; v < GDN_V; v += GDN_K) {
                    conv(2 * GDN_QK + v * GDN_DIM, val);
                    float16_t * s = &st.s[il][(size_t) v * GDN_DIM * GDN_DIM];
                    float * o = core + v * GDN_DIM;
                    for (int t = 0; t < T; t++) {
                        const float * u = ba + (size_t) t * 2 * GDN_V;
                        beta[t] = sigmoid(u[v]);
                        dm[t] = gdn_decay(u[GDN_V + v] + l.dt[v], l.a[v]);
                        if (spec) neu.dm[(size_t) v * SPEC_MAX + t] = (float16_t) dm[t];
                    }
                    for (int j = 0; j < GDN_DIM; j += 4) {
                        float16_t *r = s + j * GDN_DIM, tmp[4 * GDN_DIM], *w = spec ? tmp : r;   // 4行ずつ全トークン分を進めるので、状態の読み書きは1回で済む
                        const size_t at = ((size_t) v * GDN_DIM + j) * SPEC_MAX;
                        float32x4_t dot = P ? gdn_begin(r, w, P, &old.k[(size_t) h * SPEC_MAX * GDN_DIM], &old.e[at], &old.dm[(size_t) v * SPEC_MAX], k)
                                            : gdn_begin(r, w, 0, nullptr, nullptr, nullptr, k);
                        for (int t = 0; t < T; t++) {
                            const float16_t *kt = k + (size_t) t * GDN_DIM, *qt = q + (size_t) t * GDN_DIM;
                            const float16x4_t e = vcvt_f16_f32(gdn_error(val + (size_t) t * GDN_DIM + j, dot, dm[t], beta[t]));
                            if (spec) vst1_f16(&neu.e[at + t * 4], e);
                            const float32x4_t sum = t + 1 < T ? gdn_step<true>(w, kt, qt, kt + GDN_DIM, e, (float16_t) dm[t], dot)
                                                              : gdn_step<false>(w, kt, qt, nullptr, e, (float16_t) dm[t], dot);
                            vst1q_f32(o + (size_t) t * GDN_VAL + j, vdivq_f32(sum, vdupq_n_f32(std::sqrt((float) GDN_DIM))));
                        }
                    }
                    for (int t = 0; t < T; t++) {
                        float * p = o + (size_t) t * GDN_VAL;
                        const float * z = qkvz + t * W + GDN_CH + v * GDN_DIM;
                        rms_norm(p, l.gnorm, p, GDN_DIM);
                        for (int j = 0; j < GDN_DIM; j += 4) vst1q_f32(p + j, vmulq_f32(vld1q_f32(p + j), vsigmoid(vld1q_f32(z + j))));
                    }
                }
            }
        }
    });
    for (int i = 0; i < ns; i++) {
        const Span & q = sp[i];
        for (int t = std::max(0, q.T - CONV_RING); t < q.T; t++)
            memcpy(&q.st->conv[il][(size_t) ((q.st->pos + t) % CONV_RING) * GDN_CH], qkvz_ + (q.at + t) * W, GDN_CH * 4);
    }
    prof.mark(Prof::GDN_CORE);
    bprep(bi_, core_, GDN_VAL, GDN_VAL, T, { l.out.type }, [](int) {});
    bmul({ { l.out, &bi_, y, D } });
    prof.mark(Prof::GDN_OUT);
}

void Model::battn(const Span * sp, int ns, int il, int T, const float * x, float * y) {
    const Layer & l = l_[il];
    constexpr int KVD = KV_HEADS * HEAD_DIM, QG = HEADS * HEAD_DIM * 2, IQ = IDX_HEADS * IDX_DIM,
                  O = HEADS * HEAD_DIM;   // Span の from より前の位置は参照しない (MTP 層のキャッシュが途中から始まるとき)
    b_.a.resize((size_t) T * QG);
    b_.b.resize((size_t) T * IQ);
    b_.c.resize((size_t) T * O);
    b_.d.resize((size_t) T * (2 * KVD + IDX_DIM));
    float *qg = b_.a.data(), *iqs = b_.b.data(), *os = b_.c.data();
    float *K = b_.d.data(), *V = K + (size_t) T * KVD, *IK = V + (size_t) T * KVD;   // この回の分だけ。K と V は量子化してから st に入れる
    auto raw = [&](const Span & q, int p) -> const float * {
        return p >= q.p0 ? IK + (size_t) (q.at + p - q.p0) * IDX_DIM : &q.st->ik[il][(size_t) (p % IK_RING) * IDX_DIM];
    };
    auto first = [&](const Span & q) { return (q.from + POOL - 1) / POOL; };   // 参照できる最初の塊
    auto blocks = [&](int t) {   // トークン t が選ぶ相手の塊の数。0 なら選別せず、全部の位置を参照する
        const Span & q = sp[own_[t]];
        const int n = (q.p0 + t - q.at + 1) / POOL - first(q);
        return n > TOP_BLOCKS ? n : 0;
    };
    bool scored = false;
    for (int i = 0; i < ns; i++) scored |= blocks(sp[i].at + sp[i].T - 1) > 0;
    bprep(bi_, x, D, D, T, { l.q.type, l.k.type, l.v.type, l.ik.type, l.iq.type }, [](int) {});
    BJob iq{ l.iq, &bi_, iqs, IQ };
    if (!scored) iq.a.m = 0;
    bmul({ { l.q, &bi_, qg, QG }, { l.k, &bi_, K, KVD }, { l.v, &bi_, V, KVD }, { l.ik, &bi_, IK, IDX_DIM }, iq });
    pool_.chunks(T, 4, [&](int a, int b) {
        for (int t = a; t < b; t++) {
            const Span & q = sp[own_[t]];
            State & st = *q.st;
            const int pos = q.p0 + t - q.at;
            const Pos at3 = st.place(pos);
            float *IP = st.ip[il].data(), *k = K + (size_t) t * KVD;
            for (int h = 0; h < KV_HEADS; h++) {
                rms_norm(k + h * HEAD_DIM, l.kn, k + h * HEAD_DIM, HEAD_DIM);
                rope(k + h * HEAD_DIM, at3);
                kv_put(st.k[il].bits, k + h * HEAD_DIM, st.k[il].at(h, pos));
                kv_put(st.v[il].bits, V + (size_t) t * KVD + h * HEAD_DIM, st.v[il].at(h, pos));
            }
            if ((pos + 1) % POOL == 0) {
                float mean[IDX_DIM] = {}, *dst = IP + (size_t) (pos / POOL) * IDX_DIM;
                for (int u = 0; u < POOL; u++)
                    for (int i = 0; i < IDX_DIM; i++) mean[i] += raw(q, pos - u)[i] / POOL;
                rms_norm(mean, l.ikn, dst, IDX_DIM);
                rope(dst, st.place(pos - POOL + 1));
            }
            if (blocks(t))
                for (int h = 0; h < IDX_HEADS; h++) {
                    float * iq = iqs + (size_t) t * IQ + h * IDX_DIM;
                    rms_norm(iq, l.iqn, iq, IDX_DIM);
                    rope(iq, at3);
                }
        }
    });
    // 検索キーの採点は塊の範囲で分け、同じ範囲に会話の全トークンの点数を付ける。キーを読むのは1回で済み、1トークンでも全スレッドが働く
    if ((int) cells_.size() < T) {
        cells_.resize(T);   // 各トークンが参照する位置 (昇順)
        score_.resize(T);
    }
    tasks_.clear();
    for (int i = 0; i < ns; i++) {
        const Span & q = sp[i];
        const int n = blocks(q.at + q.T - 1), step = T < 32 ? 128 : 32;
        for (int t = q.at; t < q.at + q.T; t++) score_[t].resize(blocks(t));
        for (int a = 0; a < n; a += step) tasks_.push_back({ i, a, std::min(n, a + step) });
    }
    pool_.chunks((int) tasks_.size(), 1, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const Task & k = tasks_[i];
            const Span & q = sp[k.job];
            const float * key = &q.st->ip[il][(size_t) (first(q) + k.g0) * IDX_DIM];
            for (int t = q.at; t < q.at + q.T; t++)
                if (const int n = std::min(k.g1, (int) score_[t].size()) - k.g0; n > 0) score_blocks(iqs + (size_t) t * IQ, key, n, &score_[t][k.g0]);
        }
    });
    pool_.chunks(T, 1, [&](int a, int b) {
        for (int t = a; t < b; t++) {
            const Span & q = sp[own_[t]];
            const int n = blocks(t), pos = q.p0 + t - q.at;
            std::vector<int> & cells = cells_[t];
            cells.clear();
            if (n) top_blocks(score_[t].data(), n, first(q), cells);
            for (int u = n ? (first(q) + n) * POOL : q.from; u <= pos; u++) cells.push_back(u);
        }
    });
    // トークンとヘッドの組で分ける。検証 (数トークン) や1トークンでも全スレッドが働く。トークンが多いときは1トークンずつ受け持つ
    pool_.chunks(T * HEADS, T < 32 ? 1 : HEADS, [&](int a, int b) {
        thread_local std::vector<float> w;
        for (int i = a; i < b; i++) {
            const int t = i / HEADS, h = i % HEADS;
            const Span & sq = sp[own_[t]];
            const State & st = *sq.st;
            const int pos = sq.p0 + t - sq.at;
            const std::vector<int> & cells = cells_[t];
            const float * g = qg + (size_t) t * QG + h * 2 * HEAD_DIM;
            float q[HEAD_DIM], *out = os + (size_t) t * O + h * HEAD_DIM;
            rms_norm(g, l.qn, q, HEAD_DIM);
            rope(q, st.place(pos));
            attend(st.k[il], st.v[il], h / (HEADS / KV_HEADS), cells.data(), (int) cells.size(), q, out, w);
            for (int j = 0; j < HEAD_DIM; j += 4) vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), vsigmoid(vld1q_f32(g + HEAD_DIM + j))));
        }
    });
    for (int i = 0; i < ns; i++) {
        const Span & q = sp[i];
        for (int p = std::max(q.p0, q.p0 + q.T - IK_RING); p < q.p0 + q.T; p++) memcpy(&q.st->ik[il][(size_t) (p % IK_RING) * IDX_DIM], raw(q, p), IDX_DIM * 4);
    }
    bprep(bi_, os, O, O, T, { l.o.type }, [](int) {});
    bmul({ { l.o, &bi_, y, D } });
}

void Model::bmoe(int il, int T, const float * x, float * y) {
    constexpr int N = N_USED + 1, SPLIT = 32;
    const Layer & l = l_[il];
    b_.w.resize((size_t) T * N);
    b_.id.resize((size_t) T * N);
    b_.a.resize((size_t) T * N * D);
    float *w = b_.w.data(), *o = b_.a.data();
    int * id = b_.id.data();
    bprep(bi_, x, D, D, T, { l.gate.type, l.up.type, l.sgate.type, l.sup.type }, [](int) {});
    b_.b.resize((size_t) T * N_EXPERT);
    bmul({ { l.router, &bi_, b_.b.data(), N_EXPERT } });
    pool_.chunks(T, 4, [&](int a, int b) {
        for (int t = a; t < b; t++) {
            const float *xt = x + (size_t) t * D, *p = &b_.b[(size_t) t * N_EXPERT];
            float mx = -INFINITY, sum = 0, *wt = w + (size_t) t * N;
            int e[N_EXPERT];
            for (int i = 0; i < N_EXPERT; i++) {
                mx = std::max(mx, p[i]);
                e[i] = i;
            }
            std::partial_sort(e, e + N_USED, e + N_EXPERT, [&](int i, int j) { return p[i] > p[j]; });
            for (int i = 0; i < N_USED; i++) {
                sum += wt[i] = std::exp(p[e[i]] - mx);
                id[t * N + i] = e[i];
            }
            for (int i = 0; i < N_USED; i++) wt[i] /= sum;
            wt[N_USED] = sigmoid(dot_f32(l.srouter, xt, D));
            id[t * N + N_USED] = N_EXPERT;   // 最後は共有 Expert
        }
    });
    prof.mark(Prof::ROUTER);
    // 同じ Expert を使うトークンを集め、最大 SPLIT 個ずつを1つの仕事にする。大きい仕事から配る
    std::vector<std::vector<int>> use(N_EXPERT + 1);
    for (int i = 0; i < T * N; i++) use[id[i]].push_back(i);
    struct Work {
        int e, a, n;
    };
    std::vector<Work> work;
    for (int e = 0; e <= N_EXPERT; e++)
        for (int a = 0, n = (int) use[e].size(); a < n; a += SPLIT) work.push_back({ e, a, std::min(SPLIT, n - a) });
    std::stable_sort(work.begin(), work.end(), [](const Work & a, const Work & b) { return a.n > b.n; });
    pool_.chunks((int) work.size(), 1, [&](int a, int b) {
        thread_local BatchInput in, mid;
        thread_local std::vector<float> g, u, out;
        for (int c = a; c < b; c++) {
            const Work & k = work[c];
            const int * at = &use[k.e][k.a];
            const bool sh = k.e == N_EXPERT;
            auto mat = [&](Mat m) {
                m.p += l.expert_stride * k.e;
                return m;
            };
            const Mat mg = sh ? l.sgate : mat(l.gate), mu = sh ? l.sup : mat(l.up), md = sh ? l.sdown : mat(l.down);
            g.resize((size_t) k.n * FF);
            u.resize(g.size());
            out.resize((size_t) k.n * D);
            in.size(D, k.n);
            for (int i = 0; i < k.n; i++) in.ptr[i] = &bi_.in[at[i] / N];
            for (int i = 0; i < k.n; i += 2) {
                in.pair(i, mg.type);
                if (mu.type != mg.type) in.pair(i, mu.type);
            }
            mul_tile(mg, 0, mg.groups(), in.view(), g.data(), FF);
            mul_tile(mu, 0, mu.groups(), in.view(), u.data(), FF);
            mid.size(FF, k.n);
            for (int i = 0; i < k.n; i++) {
                float *s = &g[(size_t) i * FF], *r = &u[(size_t) i * FF];
                for (int j = 0; j < FF; j += 4) vst1q_f32(s + j, vmulq_f32(vsilu(vld1q_f32(s + j)), vld1q_f32(r + j)));
                mid.in[i].set(s, FF);
                mid.in[i].prepare(md.type);
            }
            for (int i = 0; i < k.n; i += 2) mid.pair(i, md.type);
            mul_tile(md, 0, md.groups(), mid.view(), out.data(), D);
            for (int i = 0; i < k.n; i++) memcpy(o + (size_t) at[i] * D, &out[(size_t) i * D], D * 4);
        }
    });
    pool_.chunks(T, 2, [&](int a, int b) {
        for (int t = a; t < b; t++) {
            float * r = y + (size_t) t * D;
            std::fill(r, r + D, 0.0f);
            for (int i = 0; i < N; i++) {
                const float *s = o + ((size_t) t * N + i) * D, c = w[t * N + i];
                for (int j = 0; j < D; j++) r[j] += c * s[j];
            }
        }
    });
    prof.mark(Prof::EXPERTS);
}

void Model::bsize(int T) {
    const size_t t = T;
    b_.res.resize(t * HCD);
    b_.xn.resize(t * HCD);
    b_.lo.resize(t * (HC_RANK + HC));
    b_.x.resize(t * D);
    b_.y.resize(t * D);
    b_.inj.resize(t * HC);
}
void Model::badd(int T) {   // 残差に、強さ inj を掛けた出力 y を足す
    const float *y = b_.y.data(), *inj = b_.inj.data();
    pool_.chunks(T * HC, T < 8 ? 2 : 16, [&](int a, int b) {
        for (int k = a; k < b; k++) {
            float * r = &b_.res[(size_t) k * D];
            const float *v = y + (size_t) (k / HC) * D, c = inj[k];
            for (int i = 0; i < D; i++) r[i] += v[i] * c;
        }
    });
}
int Model::rows(Span * s, int n) {
    own_.clear();
    for (int i = 0; i < n; i++) {
        s[i].at = (int) own_.size();
        own_.insert(own_.end(), (size_t) s[i].T, i);
    }
    return (int) own_.size();
}
void Model::blayers(State & st, const int32_t * tok, int T, bool spec) {
    Span s{ &st, tok, T };
    blayers(&s, 1, spec);
}
void Model::blayers(Span * sp, int ns, bool spec) {
    const int T = rows(sp, ns);
    for (int i = 0; i < ns; i++) {
        sp[i].p0 = sp[i].st->pos;
        sp[i].from = 0;
        sp[i].st->ready(sp[i].p0, sp[i].T);
    }
    bsize(T);
    float *x = b_.x.data(), *y = b_.y.data(), *inj = b_.inj.data();
    const float * res = b_.res.data();
    pool_.chunks(T, 4, [&](int a, int b) {
        for (int t = a; t < b; t++) {
            float * r = &b_.res[(size_t) t * HCD];
            const Span & q = sp[own_[t]];
            embed(*q.st, q.p0 + t - q.at, q.tok[t - q.at], r);
            for (int s = 1; s < HC; s++) memcpy(r + s * D, r, D * 4);
        }
    });
    for (int il = 0; il < N_LAYER; il++) {
        prof.mark(Prof::OTHER);
        if (il == PLE_LAYER) {
            bple(sp, ns, T);
            prof.mark(Prof::PLE);
        }
        bhc(l_[il].hc_attn, T, res, x, inj);
        prof.mark(Prof::HC);
        if (is_attn(il)) {
            battn(sp, ns, il, T, x, y);
            prof.mark(Prof::QSA);
        } else bdelta(sp, ns, il, T, x, y, spec);
        badd(T);
        prof.mark(Prof::OTHER);
        bhc(l_[il].hc_ffn, T, res, x, inj);
        prof.mark(Prof::HC);
        bmoe(il, T, x, y);
        badd(T);
    }
    for (int i = 0; i < ns; i++) {
        State & st = *sp[i].st;
        st.pending = 0;
        if (spec) st.cur = !st.cur;
    }
    prof.mark(Prof::OTHER);   // 反映待ちは bdelta の中で s に入った。spec の分は accept が個数を決める
}

const float * Model::prefill(State & st, const int32_t * tok, int n, int batch, bool want_logits) {
    if (n <= 0 || batch <= 0) throw std::runtime_error("empty prefill");
    if (st.pos + n > st.n_ctx) throw std::runtime_error("context is full");
    for (int i = 0; i < n; i++)
        if (tok[i] < 0 || tok[i] >= N_VOCAB) throw std::runtime_error("token id out of range");
    std::unique_ptr<Pool::Wide> wide;
    if (n >= 32) wide = std::make_unique<Pool::Wide>(pool_);
    prof.start();
    st.tokens.resize(st.pos);
    st.tokens.insert(st.tokens.end(), tok, tok + n);
    const float * lg = nullptr;
    for (int at = 0, T; at < n; at += T, st.pos += T) {
        T = std::min(batch, n - at);
        blayers(st, tok + at, T, false);
        if (want_logits && at + T == n) {
            float x[D];
            hc_mix(head_, &b_.res[(size_t) (T - 1) * HCD], x, nullptr);
            unembed(x, logits_.data());
            prof.mark(Prof::HEAD);
            lg = logits_.data();
        }
        if (mtp_on_) feed(st, tok + at, T);
        else {
            memcpy(st.h.data(), &b_.res[(size_t) (T - 1) * HCD], HCD * 4);
            st.h_ok = true;
        }
    }
    return lg;
}
}
