// 会話の続きを NPU で読む。KV は NPU が会話のメモリに直接書き、長さによらない状態 (33MB) だけを写して渡す
#include "htp/layout.h"
#include "npu.hpp"
#include "ops.hpp"
#include "qwen4.hpp"
#include <cstring>
#include <future>
#include <stdexcept>

namespace qwen4 {
static_assert(LAY_S_HIST == GDN_V * GDN_DIM * GDN_DIM * 2 && LAY_S_SIZE - LAY_S_HIST == (GDN_CONV - 1) * GDN_CH * 2 && LAY_S_RING == IK_RING * IDX_DIM * 4
    && LAY_S_END - LAY_S_PLE == PLE_RING * HCD * 4);
static_assert(LAY_LAYERS == N_LAYER && LAY_T == Npu::STEP && LAY_TOP == TOP_BLOCKS && LAY_SEG % POOL == 0);
// 位置 pos の直前までの状態を写す。畳み込みの履歴は、NPU では直前の3行を古い順に fp16 で持つ
static void copy_state(State & st, uint8_t * w, int pos, bool to_npu) {
    auto copy = [&](void * mine, uint8_t * its, size_t n) { to_npu ? memcpy(its, mine, n) : memcpy(mine, its, n); };
    for (int il = 0; il < N_LAYER; il++) {
        uint8_t * p = w + lay_state(il);
        if (is_attn(il)) {
            copy(st.ik[il].data(), p, LAY_S_RING);
            continue;
        }
        copy(st.s[il].data(), p, LAY_S_HIST);
        float16_t * h = (float16_t *) (p + LAY_S_HIST);
        for (int i = 0; i < GDN_CONV - 1; i++, h += GDN_CH) {
            const int at = pos - (GDN_CONV - 1) + i;
            float * x = &st.conv[il][(size_t) ((at + CONV_RING) % CONV_RING) * GDN_CH];
            if (!to_npu)
                for (int j = 0; j < GDN_CH; j++) x[j] = h[j];
            else if (at < 0) memset(h, 0, GDN_CH * 2);
            else
                for (int j = 0; j < GDN_CH; j++) h[j] = (float16_t) x[j];
        }
    }
    copy(st.ple.data(), w + LAY_S_PLE, LAY_S_END - LAY_S_PLE);
}
// tok [位置] の P から T トークン分の入力を作る。N-gram の表はファイルのままなので、全部の行を先に読み始めておく
void Model::npu_input(const State & st, const int32_t * tok, int P, int T, const NpuInput & in) const {
    std::vector<const uint8_t *> rows((size_t) T * PLE_HEADS);
    std::vector<WIN32_MEMORY_RANGE_ENTRY> pages(rows.size());
    const size_t row = row_bytes(table_.type, PLE_DIM);
    for (int t = 0; t < T; t++) ngram_rows(tok, P + t, &rows[(size_t) t * PLE_HEADS]);
    for (size_t i = 0; i < rows.size(); i++) pages[i] = { const_cast<uint8_t *>(rows[i]), row };
    PrefetchVirtualMemory(GetCurrentProcess(), pages.size(), pages.data(), 0);
    float x[D];
    auto half = [&](float16_t * y) {
        for (int i = 0; i < D; i++) y[i] = (float16_t) x[i];
    };
    for (int t = 0; t < T; t++) {
        embed(st, P + t, tok[P + t], x);
        half(in.emb + (size_t) t * D);
        for (int h = 0; h < PLE_HEADS; h++) decode_row(table_.type, rows[(size_t) t * PLE_HEADS + h], x + h * PLE_DIM, PLE_DIM);
        half(in.words + (size_t) t * D);
    }
    for (int i = 0; i < 3 + T; i++) {   // 1 と 0 を回して、cos と sin を取り出す
        float one[HEAD_DIM] = {};
        std::fill(one, one + ROT / 2, 1.0f);
        rope(one, st.place(std::max(0, P - 3 + i)));
        memcpy(in.rot + (size_t) i * ROT, one, ROT * 4);
    }
}
void Model::read_npu(State & st, Npu & npu, const int32_t * add, int count, std::vector<float> * hidden, const std::function<void(int)> & progress,
    const std::function<void(const std::function<void()> &)> & cpu) {
    auto on_cpu = [&](const std::function<void()> & f) {
        if (cpu) cpu(f);
        else f();
    };
    const int from = st.pos, n = from + count;
    if (count < 1 || n > std::min(st.n_ctx, (int) LAY_CTX)) throw std::runtime_error("too long for the NPU");
    if (st.k[MTP_LAYER].bits != 8) throw std::runtime_error("the NPU needs the 8bit KV");
    if (const Run r = next_run(st.images, from, n); r.to != n || r.image) throw std::runtime_error("the NPU reads text only");
    on_cpu([&] { commit(st); });
    std::vector<int32_t> all(st.tokens.begin(), st.tokens.begin() + from);
    all.insert(all.end(), add, add + count);
    st.room(n);
    copy_state(st, npu.state(), from, true);
    const int keep = hidden ? std::min(count, Npu::HIDDEN_MAX) : 0;
    if (hidden) hidden->resize((size_t) keep * HCD);
    auto prepare = [&](int i, int P) { npu_input(st, all.data(), P, std::min(Npu::STEP, n - P), npu.input(i)); };
    prepare(0, from);
    {
        struct Use {
            Npu & npu;
            ~Use() { npu.end(); }
        } use{ npu };
        npu.begin(st.kv, n);
        for (int P = from, i = 0; P < n; i ^= 1) {
            const int T = std::min(Npu::STEP, n - P), next = P + T;
            std::future<void> ready;   // 次の入力は、NPU の計算中に用意する
            if (next < n) ready = std::async(std::launch::async, prepare, i ^ 1, next);
            const float16_t * res = npu.pass(i, P, T, next > n - keep);
            for (int t = std::max(P, n - keep); t < next; t++) {
                const float16_t * x = res + (size_t) (t - P) * HCD;
                float * y = &(*hidden)[(size_t) (t - (n - keep)) * HCD];
                for (int j = 0; j < HCD; j++) y[j] = x[j];
            }
            if (ready.valid()) ready.get();
            P = next;
            if (progress) progress(P);
        }
    }
    copy_state(st, npu.state(), n, false);
    on_cpu([&] {   // 番号の列は、読んでいる間も他の要求が会話を選ぶために読んでいる
        st.tokens = std::move(all);
        st.pos = n;
        st.pending = 0;
        if (from) return;   // 続きのときは、st.h と MTP 層のキャッシュを warm_mtp が使う
        st.h_ok = false;
        st.mtp_pos = st.mtp_from = 0;
    });
}
}
