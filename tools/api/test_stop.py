"""サーバーの二重起動と終了の試験: python test_stop.py [ポート]。サーバーは自分で起動する
同じポートの2つ目が、モデルを読まずにすぐ断られるか。生成中に止めても、数秒以内に終わるか"""

import http.client, json, os, signal, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8094
CMD = [
    f"{ROOT}/build/release/qwen4.exe",
    f"{ROOT}/models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf",
    "--serve",
    str(PORT),
    "--npu",
    "off",
]
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, info, flush=True)


def call(method, path, body=None, timeout=60):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request(method, path, body)
    r = c.getresponse()
    return r.status, r.read()


def second():  # 直っていなければモデルを2つ載せてしまうので、5秒で打ち切る
    t = time.time()
    try:
        q = subprocess.run(CMD, capture_output=True, timeout=5)
        return q.returncode, q.stderr.decode(errors="replace").strip()[-90:], time.time() - t
    except subprocess.TimeoutExpired:
        return None, "still running", time.time() - t


p = subprocess.Popen(CMD, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
try:
    time.sleep(1)
    r = second()
    check("second server is refused while the first one loads", r[0] == 1 and "in use" in r[1], r)
    for _ in range(90):
        try:
            call("GET", "/health", timeout=5)
            break
        except OSError:
            time.sleep(1)
    r = second()
    check("second server is refused while the first one runs", r[0] == 1 and "in use" in r[1], r)
    check("the first one still answers", call("GET", "/health")[0] == 200)
    out = []

    def go():
        try:
            out.append(
                call(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({"messages": [{"role": "user", "content": "長い物語を書いて"}]}),
                )
            )
        except (OSError, http.client.HTTPException) as e:
            out.append(repr(e))

    t = threading.Thread(target=go)
    t.start()
    time.sleep(3)
    a = time.time()
    p.send_signal(signal.CTRL_BREAK_EVENT)
    code = p.wait(20)
    check("stops during a request", code == 0 and time.time() - a < 5, f"exit {code}, {time.time() - a:.2f} s")
    t.join()
    print("     the request got", str(out)[:120])
finally:
    if p.poll() is None:
        p.kill()
        print("killed the server")
print("FAILED" if bad else "all passed", bad)
sys.exit(bad != 0)
