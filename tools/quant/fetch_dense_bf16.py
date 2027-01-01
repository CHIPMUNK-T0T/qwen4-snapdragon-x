"""公開 BF16 GGUF から、原本に差し替える重みだけを Range 取得する (全体113GBのうち約3.4GB)。
使い方: python -I fetch_dense_bf16.py <保存先ディレクトリ>   途中で止めても、取得済みのテンソルは飛ばして再開する"""

import concurrent.futures as cf, http.client, json, os, re, sys, time

out = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[:1]
G = {"__name__": "gh"}
exec(
    compile(
        open(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "gguf_head.py"), encoding="utf-8"
        ).read(),
        "gguf_head",
        "exec",
    ),
    G,
)
R, val, T, fetch = G["R"], G["val"], G["T"], G["fetch"]
WANT = re.compile(r"^output\.weight$|\.(attn_qkv_gate|ssm_out|hc_attn_up|hc_attn_down_inject)\.weight$")
jobs, idx = [], {}
for i in (1, 2):
    url = (
        f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/BF16/Qwen4-35B-A3B-BF16-0000{i}-of-00003.gguf"
    )
    r = R(url)
    assert r.take(4) == b"GGUF"
    r.u("I")
    nt, nk = r.u("Q"), r.u("Q")
    kv = {}
    for _ in range(nk):
        k = r.st()
        kv[k] = val(r, r.u("I"))
    ts = []
    for _ in range(nt):
        n = r.st()
        d = [r.u("Q") for _ in range(r.u("I"))]
        ts.append((n, d, r.u("I"), r.u("Q")))
    al = kv.get("general.alignment", 32)
    base = (r.p + al - 1) // al * al
    for n, d, ty, off in ts:
        if WANT.search(n):
            if ty != 30:
                sys.exit(f"{n}: BF16 の重みが必要です (型番号 {ty})")
            sz = 2
            for x in d:
                sz *= x
            idx[n] = {"dims": d, "bytes": sz}
            jobs.append((url, n, base + off, sz))
total = sum(j[3] for j in jobs)
print(len(jobs), "tensors, %.2f GB" % (total / 1e9), flush=True)


def get(j):
    url, n, off, sz = j
    p = os.path.join(out, n + ".bin")
    if os.path.exists(p) and os.path.getsize(p) == sz:
        return 0
    buf = bytearray()
    CH = 64 << 20
    while len(buf) < sz:
        for a in range(7):
            try:
                b = fetch(url, off + len(buf), off + min(sz, len(buf) + CH) - 1)
                if not b:
                    raise OSError(f"{n}: empty response")
                break
            except (OSError, http.client.HTTPException):
                if a == 6:
                    raise
                time.sleep(2**a)
        buf += b
    assert len(buf) == sz, n
    with open(p + ".part", "wb") as f:
        f.write(buf)
    os.replace(p + ".part", p)
    return sz


t0 = time.time()
done = 0
with cf.ThreadPoolExecutor(6) as ex:
    for f in cf.as_completed([ex.submit(get, j) for j in jobs]):
        done += f.result()
json.dump(idx, open(os.path.join(out, "index.json"), "w"), indent=1)
print("downloaded %.2f GB in %.0f s" % (done / 1e9, time.time() - t0))
