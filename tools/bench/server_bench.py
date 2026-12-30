"""llama-server を1構成ずつ起動し、固定プロンプトで prefill / decode 速度と MTP 受理率を測る。

使い方: python -I server_bench.py <出力.jsonl> <構成名> [<構成名> ...]
測定同士が帯域を奪い合うため、構成は必ず逐次実行する。
"""

import ctypes, json, os, subprocess, sys, time, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.path.join(ROOT, "third_party", "llama.cpp-b13689-win-cpu-arm64", "llama-server.exe")
MODEL = os.environ.get("QWEN_MODEL") or os.path.join(
    ROOT, "models", "qwen4-ggml-org", "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
)
MTP = os.path.join(ROOT, "models", "qwen4-mtp", "mtp-Qwen4-35B-A3B-Q4_0.gguf")
PORT = 18999
N_PREDICT = 128

PROMPTS = {
    "code": "Write a Python class implementing an LRU cache with get and put in O(1), with type hints and a short usage example.",
    "ja": "日本の四季の特徴を、それぞれの季節の行事や食べ物を交えて説明してください。",
    "math": "A train travels 120 km at 80 km/h, then 90 km at 60 km/h. What is its average speed for the whole trip? Show each step.",
}


def threads(n, mask=None):
    a = ["-t", str(n), "-tb", str(n)]  # 複数トークンのMTP検証は -tb 側で動く
    return a + (["-C", mask, "--cpu-strict", "1", "-Cb", mask, "--cpu-strict-batch", "1"] if mask else [])


def mtp(n):
    return ["-md", MTP, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]


CONFIGS = {
    "t12": threads(12),
    "t10": threads(10),
    "t8": threads(8),
    "t6": threads(6),
    "t6-spread": threads(6, "0x333"),
    "t9-spread": threads(9, "0x777"),
    "t4-c1": threads(4, "0xf0"),
}
for base in list(CONFIGS):
    for n in (1, 2, 3):
        CONFIGS[f"{base}+mtp{n}"] = CONFIGS[base] + mtp(n)


class Power(ctypes.Structure):
    _fields_ = [
        ("ac", ctypes.c_ubyte),
        ("flag", ctypes.c_ubyte),
        ("pct", ctypes.c_ubyte),
        ("r", ctypes.c_ubyte),
        ("life", ctypes.c_ulong),
        ("full", ctypes.c_ulong),
    ]


def power():
    p = Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return {"ac": p.ac, "battery": p.pct}


def call(path, body=None, timeout=300):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        headers={"Content-Type": "application/json"},
        data=None if body is None else json.dumps(body).encode(),
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def run(name, out):
    log = open(out + f".{name}.log", "w", encoding="utf-8")
    args = [
        BIN,
        "-m",
        MODEL,
        "-c",
        "8192",
        "-np",
        "1",
        "--port",
        str(PORT),
        "--host",
        "127.0.0.1",
        "-lm",
        "none",
    ] + CONFIGS[name]
    t0 = time.time()
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode}; see {log.name}")
            if time.time() - t0 > 240:
                raise RuntimeError("server start timeout")
            try:
                if call("/health", timeout=2).get("status") == "ok":
                    break
            except OSError:
                time.sleep(0.5)
        load_s = time.time() - t0

        def chat(text, n):
            return call(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": text}],
                    "temperature": 0,
                    "max_tokens": n,
                    "cache_prompt": False,
                },
            )

        chat("Hello", 16)  # ページキャッシュとスレッドの暖機。集計しない
        rows = []
        for key, text in PROMPTS.items():
            r = chat(text, N_PREDICT)
            t = r["timings"]
            m = r["choices"][0]["message"]
            rows.append(
                {
                    "prompt": key,
                    "decode": t["predicted_per_second"],
                    "n": t["predicted_n"],
                    "prefill": t["prompt_per_second"],
                    "prompt_n": t["prompt_n"],
                    "draft_n": t.get("draft_n", 0),
                    "accepted": t.get("draft_n_accepted", 0),
                    "text": ((m.get("reasoning_content") or "") + "|" + (m.get("content") or ""))[:300],
                }
            )
        res = {"config": name, "args": args[1:], "power": power(), "load_s": round(load_s, 1), "rows": rows}
        # 全体速度 = 総トークン / 総時間 (平均の平均を避ける)
        res["decode_all"] = sum(r["n"] for r in rows) / sum(r["n"] / r["decode"] for r in rows)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        acc = " ".join(f"{r['accepted']}/{r['draft_n']}" for r in rows)
        print(
            f"{name:16s} load {load_s:5.1f}s  decode {res['decode_all']:5.2f} tok/s  ["
            + " ".join(f"{r['prompt']} {r['decode']:.1f}" for r in rows)
            + f"]  accepted {acc}  AC={res['power']['ac']}",
            flush=True,
        )
    finally:
        p.terminate()
        p.wait(30)
        log.close()


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for c in sys.argv[2:]:
        try:
            run(c, out)
        except Exception as e:
            print(f"{c:16s} FAILED: {e}", flush=True)
