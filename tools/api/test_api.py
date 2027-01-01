"""API の試験。サーバーを起動してから使う: python test_api.py <種類> [ポート] [ファイル]。まとめて流すのは tools/check.sh
basic   公式の openai ライブラリでの使い方一通り
http    接続の作法と異常な要求
exact   会話を使い回した結果が、最初から読み直した結果と同じか (CPU だけのとき)
slots   4つの会話を同時に保持できるか
share   長い出だしを、新しい会話で使い回せるか (結果の一致は CPU だけのとき)
mix     同時に送った要求の答えが、1つずつ送ったときと同じか (CPU だけのとき)
both    NPU が長い入力を読む間に、別の会話を生成できるか (NPU 用)
team    1〜4件を同時に生成したときの合計の速さ
tools   ツール呼び出しの一通り
calls   逐次の引数と、壊れた呼び出し (モデル不要。build/release/fake_server.exe <model.gguf> <ポート> に対して使う)
memory  空きメモリが足りないときに、捨てる・待つ・断る (モデル不要。fake_server.exe <model.gguf> <ポート> 20 900 に対して使う)
agent   ファイルを読み書きする小さなエージェント
json    文法で縛った生成 (--with jsonschema が要る)。ファイルを付けると、結果を書き出すか、あれば比べる (先読みの有無で比べる)
image   画像の入力 (Pillow が要る)
combo   画像、ツール、JSON、逐次出力の組み合わせ (Pillow が要る)
queue   4本の生成中に、待っている要求を80回切断しても、次の要求を断らないか
record  乱数を使う生成の結果をファイルに書く (先読みの有無で比べる)
long    長い入力と、その続き、途中での切断"""

import http.client, json, os, socket, sys, threading, time
from openai import OpenAI, BadRequestError, LengthFinishReasonError

mode = sys.argv[1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
c = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="none", max_retries=0, timeout=600)
M = "qwen4-35b-a3b"
bad = 0
on_npu = os.environ.get("NPU") == "1"  # check.sh npu が付ける


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, info, flush=True)


def ask(ms, **k):
    if isinstance(ms, str):
        ms = [{"role": "user", "content": ms}]
    return c.chat.completions.create(model=M, messages=ms, **k)


def stream(ms, **k):
    t = r = ""
    fin = use = None
    for x in ask(ms, stream=True, stream_options={"include_usage": True}, **k):
        if x.usage:
            use = x.usage
        for h in x.choices:
            t += h.delta.content or ""
            r += getattr(h.delta, "reasoning_content", None) or ""
            fin = h.finish_reason or fin
    return t, r, fin, use


text = lambda r: r.choices[0].message.content
kept = lambda r: r.usage.prompt_tokens_details.cached_tokens


def turn(q, a):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def raw(b, wait=5, port_=port):
    s = socket.create_connection(("127.0.0.1", port_))
    s.settimeout(wait)
    s.sendall(b)
    o = b""
    try:
        while True:
            d = s.recv(65536)
            if not d:
                break
            o += d
    except socket.timeout:
        pass
    s.close()
    return o


def test_basic():
    check("models", [m.id for m in c.models.list().data] == [M] and c.models.retrieve(M).id == M)
    q = "日本で一番高い山の名前と高さを、1文で答えてください。"
    r = ask(q, temperature=0, max_tokens=100)
    a = text(r)
    check("answer", "富士山" in a and r.choices[0].finish_reason == "stop", a)
    t, _, fin, use = stream(q, temperature=0, max_tokens=100)
    check(
        "stream equals plain",
        t == a and fin == "stop" and use.completion_tokens == r.usage.completion_tokens,
        f"kept {use.prompt_tokens_details.cached_tokens}/{use.prompt_tokens}",
    )
    r2 = ask(
        turn(q, a) + [{"role": "user", "content": "その山がある県を2つ、県名だけで答えてください。"}],
        temperature=0,
        max_tokens=100,
    )
    check(
        "second turn",
        "静岡" in text(r2) and "山梨" in text(r2) and kept(r2) == r.usage.total_tokens,
        f"{text(r2)!r} kept {kept(r2)}, first turn {r.usage.total_tokens}",
    )
    s = [text(ask("短い詩を1つ書いてください。", seed=x, max_tokens=60)) for x in (1, 1, 2)]
    check("seed", s[0] == s[1] != s[2], repr(s[0][:30]))
    r = ask("1から20までの数字を、カンマ区切りで書いてください。", temperature=0, max_tokens=8)
    check("max_tokens", r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 8, text(r))
    r = ask(
        "1から20までの数字を、半角のカンマ区切りで書いてください。", temperature=0, stop=["7", "xyz"], max_tokens=100
    )
    t, _, fin, _ = stream(
        "1から20までの数字を、半角のカンマ区切りで書いてください。", temperature=0, stop=["7", "xyz"], max_tokens=100
    )
    check(
        "stop",
        r.choices[0].finish_reason == fin == "stop" and "6" in text(r) and "7" not in text(r) and t == text(r),
        text(r),
    )
    q = "17かける23はいくつですか?"
    t, th, fin, use = stream(q, temperature=0, reasoning_effort="low", max_tokens=1500)
    check(
        "thinking",
        "391" in t and th and "<think>" not in t + th and "</think>" not in t + th,
        f"{len(th)} chars of thought, {t[:40]!r}",
    )
    r = ask(
        turn(q, t) + [{"role": "user", "content": "それに9を足すと?数字だけ答えてください。"}],
        temperature=0,
        reasoning_effort="low",
        max_tokens=1500,
    )
    check("thought dropped by the client", "400" in text(r) and kept(r) > 0, f"{text(r)!r} kept {kept(r)}")
    m = turn(q, t)
    m[1]["reasoning_content"] = th
    r = ask(
        m + [{"role": "user", "content": "それに10を足すと?数字だけ答えてください。"}],
        temperature=0,
        reasoning_effort="low",
        max_tokens=1500,
    )
    check("thought sent back", "401" in text(r), f"{text(r)!r} kept {kept(r)}")
    r = ask(
        [
            {"role": "system", "content": "必ず英語で答えてください。"},
            {"role": "user", "content": [{"type": "text", "text": "空は"}, {"type": "text", "text": "何色ですか?"}]},
        ],
        temperature=0,
        max_tokens=60,
    )
    check("system and parts", "blue" in text(r).lower(), text(r))
    for name, k in {
        "web_search": dict(tools=[{"type": "web_search"}]),
        "nameless tool": dict(tools=[{"type": "function", "function": {}}]),
        "tool_choice": dict(tool_choice="required"),
        "n": dict(n=2),
        "logprobs": dict(logprobs=True),
        "penalty": dict(presence_penalty=1),
        "temperature": dict(temperature=3),
        "json schema": dict(
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": {"type": "string", "pattern": "a"}},
            }
        ),
        "json type": dict(response_format={"type": "xml"}),
        "max": dict(max_tokens=0),
    }.items():
        try:
            ask("a", **k)
            check("refuses " + name, False)
        except BadRequestError as e:
            check("refuses " + name, True, e.body["message"])


def test_http():
    ok = lambda b, s: b.startswith(b"HTTP/1.1 " + str(s).encode())
    H = b"Host: localhost\r\n"
    P = b"POST /v1/chat/completions HTTP/1.1\r\n" + H
    J = json.dumps({"messages": [{"role": "user", "content": '\u3042\U0001f600"\\'}], "max_tokens": 3}).encode()
    check(
        "chunked body",
        ok(
            raw(
                P
                + b"Connection: close\r\nTransfer-Encoding: chunked\r\n\r\n"
                + b"".join(b"%x\r\n%s\r\n" % (len(J[i : i + 7]), J[i : i + 7]) for i in range(0, len(J), 7))
                + b"0\r\n\r\n"
            ),
            200,
        ),
    )
    two = raw((b"GET /v1/models HTTP/1.1\r\n" + H + b"\r\n") * 2, 1)
    check("keep-alive, pipelined", two.count(b"HTTP/1.1 200") == 2)
    check("foreign host", ok(raw(b"GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n", 1), 403))
    check(
        "foreign origin", ok(raw(b"GET /v1/models HTTP/1.1\r\n" + H + b"Origin: https://evil.example\r\n\r\n", 1), 403)
    )
    check(
        "local origin", ok(raw(b"GET /v1/models HTTP/1.1\r\n" + H + b"Origin: http://localhost:3000\r\n\r\n", 1), 200)
    )
    for name, b, s in [
        ("bad JSON", b'{"messages": [}', 400),
        ("not an object", b"[1]", 400),
        ("no messages", b"{}", 400),
        ("bad escape", b'{"a":"\\x"}', 400),
        ("deep nesting", b"[" * 100000, 400),
        ("broken text", b'{"messages":[{"role":"user","content":"\xff\xfe a"}],"max_tokens":2}', 200),
        ("lone surrogate", b'{"messages":[{"role":"user","content":"\\ud800"}],"max_tokens":2}', 200),
    ]:
        check(name, ok(raw(P + b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(b) + b), s))
    check("path", ok(raw(b"GET /x HTTP/1.1\r\n" + H + b"\r\n", 1), 404))
    check("method", ok(raw(b"GET /v1/chat/completions HTTP/1.1\r\n" + H + b"\r\n", 1), 405))
    check("garbage", ok(raw(b"hello\r\n\r\n", 1), 400))
    check("two lengths", ok(raw(P + b"Content-Length: 1\r\nContent-Length: 2\r\n\r\n", 1), 400))
    check("huge", ok(raw(P + b"Content-Length: 99999999999\r\n\r\n", 1), 413))
    big = 70 << 20  # 本文を送っている相手にも、断った理由が届く
    check("huge body", ok(raw(P + b"Content-Length: %d\r\n\r\n" % big + b" " * big, 1), 413))
    check("huge header", ok(raw(b"GET / HTTP/1.1\r\n" + b"a: " + b"b" * 70000, 1), 431))
    # 途中で切断したら、計算を止めて次の要求にすぐ応える
    s = socket.create_connection(("127.0.0.1", port))
    b = json.dumps(
        {"messages": [{"role": "user", "content": "千文字の物語を書いてください。"}], "stream": True}
    ).encode()
    s.sendall(P + b"Content-Length: %d\r\n\r\n" % len(b) + b)
    s.recv(4096)
    time.sleep(2)
    s.close()
    t = time.time()
    ask("はい", max_tokens=1)
    check("disconnect while generating", time.time() - t < 3, f"{time.time() - t:.2f} s")
    s = socket.create_connection(("127.0.0.1", port))
    b = json.dumps({"messages": [{"role": "user", "content": "千文字の物語を書いてください。"}]}).encode()
    s.sendall(P + b"Content-Length: %d\r\n\r\n" % len(b) + b)
    time.sleep(2)
    t = time.time()
    c.models.list()
    d = time.time() - t
    s.close()
    t = time.time()
    ask("はい", max_tokens=1)
    check(
        "models answers during generation, disconnect without stream",
        d < 0.5 and time.time() - t < 3,
        f"{d:.3f} s, {time.time() - t:.2f} s",
    )
    out = {}
    th = [
        threading.Thread(
            target=lambda i=i: out.__setitem__(
                i, text(ask(f"{i}+{i}=? 数字だけ答えてください。", temperature=0, max_tokens=20))
            )
        )
        for i in range(11, 15)
    ]
    [x.start() for x in th]
    [x.join() for x in th]
    check("four at once", all(str(2 * i) in out[i] for i in out) and len(out) == 4, str(out))


def test_exact():

    def flush(tag):  # 保持している4つの会話をすべて追い出す
        for i in range(4):
            ask(f"{tag}-{i}: はい、とだけ答えてください。", max_tokens=1)

    k = dict(temperature=0.8, seed=5, max_tokens=60)
    sysm = [{"role": "system", "content": "あなたは料理の先生です。"}]
    q = [
        {"role": "user", "content": x}
        for x in ("カレーの作り方を短く教えてください。", "辛くするには?", "材料を1つだけ挙げてください。")
    ]
    h = sysm + q[:1]
    a = ask(h, **k)
    h1 = h + [{"role": "assistant", "content": text(a)}, q[1]]
    b = ask(h1, **k)
    h2 = h1 + [{"role": "assistant", "content": text(b)}, q[2]]
    d = ask(h2, **k)
    again = ask(h2, **k)
    check(
        "regenerate",
        text(again) == text(d) and kept(again) > kept(d),
        f"kept {kept(again)}/{again.usage.prompt_tokens}",
    )
    back = ask(h1, **k)
    check("back one turn", text(back) == text(b) and kept(back) > 0, f"kept {kept(back)}/{back.usage.prompt_tokens}")
    edit = ask(h1[:-1] + [{"role": "user", "content": "甘くするには?"}], **k)
    check("edited question", kept(edit) > 0, f"kept {kept(edit)}/{edit.usage.prompt_tokens}")
    th = ask(h, reasoning_effort="low", **(k | {"max_tokens": 400}))
    ht = h + [{"role": "assistant", "content": text(th)}, q[1]]
    tb = ask(ht, reasoning_effort="low", **k)
    for name, ms, want, ex in [
        ("third turn", h2, d, {}),
        ("second turn", h1, b, {}),
        ("edited question", h1[:-1] + [{"role": "user", "content": "甘くするには?"}], edit, {}),
        ("dropped thought", ht, tb, {"reasoning_effort": "low"}),
    ]:
        flush(name)
        r = ask(ms, **(k | ex))
        same = lambda x: (x.choices[0].message.content, getattr(x.choices[0].message, "reasoning_content", None))
        check(
            name + " equals a fresh reading",
            kept(r) == 0 and same(r) == same(want),
            f"kept then {kept(want)}, now {kept(r)}",
        )


def test_slots():
    chats = [[{"role": "user", "content": f"私の好きな数は{n}です。覚えてください。"}] for n in (31, 47, 58, 62)]
    first = [ask(x, temperature=0, max_tokens=30) for x in chats]
    for x, y in zip(chats, first):
        x += [
            {"role": "assistant", "content": text(y)},
            {"role": "user", "content": "私の好きな数は?数字だけ答えてください。"},
        ]
    r = [ask(x, temperature=0, max_tokens=20) for x in chats]
    check(
        "four conversations kept",
        all(n in text(x) and kept(x) > 20 for n, x in zip(("31", "47", "58", "62"), r)),
        str([(text(x), kept(x)) for x in r]),
    )
    ask("5本目の会話です。", max_tokens=1)
    r = [ask(x, temperature=0, max_tokens=20) for x in chats[1:]]
    check("only the oldest is dropped", all(kept(x) > 20 for x in r), str([kept(x) for x in r]))


# ---- tools、calls、agent で使う ----


def fn(name, desc, **p):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": p, "required": list(p)},
        },
    }


S = {"type": "string"}


def tstream(ms, **k):  # 逐次出力を組み立てて、通常の応答と同じ形にする
    t = r = ""
    calls = {}
    fin = None
    for x in ask(ms, stream=True, **k):
        for h in x.choices:
            t += h.delta.content or ""
            r += getattr(h.delta, "reasoning_content", None) or ""
            fin = h.finish_reason or fin
            for q in h.delta.tool_calls or []:
                e = calls.setdefault(q.index, ["", "", ""])
                e[0] += q.id or ""
                e[1] += q.function.name or ""
                e[2] += q.function.arguments or ""
    return t, r, [calls[i] for i in sorted(calls)], fin


def got(r):
    return [(q.function.name, json.loads(q.function.arguments)) for q in r.choices[0].message.tool_calls or []]


def whole(r):
    return [(q.function.name, q.function.arguments) for q in r.choices[0].message.tool_calls or []]


def pieces(ms, stop=0, **k):  # 引数の断片を、届いた時刻と一緒に集める。stop 個で切断する
    calls = {}
    fin = None
    err = []
    t = ""
    t0 = time.time()
    r = ask(ms, stream=True, **k)
    for x in r:
        for h in x.choices:
            t += h.delta.content or ""
            fin = h.finish_reason or fin
            err += (h.model_extra or {}).get("tool_call_errors") or []
            for q in h.delta.tool_calls or []:
                e = calls.setdefault(q.index, dict(ids=[], name="", args=[], at=[]))
                e["ids"] += [q.id] if q.id else []
                e["name"] += q.function.name or ""
                if q.function.arguments:
                    e["args"].append(q.function.arguments)
                    e["at"].append(time.time() - t0)
        if stop and sum(len(e["args"]) for e in calls.values()) >= stop:
            r.close()
            break
    return [calls[i] for i in sorted(calls)], fin, err, t, time.time() - t0


def test_tools():
    W = [
        fn("get_weather", "指定した都市の今の天気を返す", city=S, days={"type": "integer", "description": "何日分か"}),
        fn("lookup_zip", "郵便番号から住所を調べる", zip=S),
    ]
    T0 = dict(temperature=0, max_tokens=300)
    q = "東京と大阪の今日の天気を調べてください。daysは1にしてください。"
    r = ask(q, tools=W, **T0)
    m = r.choices[0].message
    g = got(r)
    check(
        "two calls",
        len(g) == 2
        and all(n == "get_weather" and a["days"] == 1 for n, a in g)
        and "東京" in g[0][1]["city"]
        and "大阪" in g[1][1]["city"]
        and r.choices[0].finish_reason == "tool_calls"
        and len({x.id for x in m.tool_calls}) == 2,
        f"{g} text {m.content!r}",
    )
    t, _, calls, fin = tstream(q, tools=W, **T0)
    check(
        "stream equals plain",
        [(n, a) for _, n, a in calls] == whole(r) and fin == "tool_calls" and t == (m.content or ""),
    )
    h = [{"role": "user", "content": q}, m.model_dump(exclude_none=True)] + [
        {"role": "tool", "tool_call_id": x.id, "content": w}
        for x, w in reversed(list(zip(m.tool_calls, ("晴れ、12度", "雨、9度"))))
    ]
    a = ask(h, tools=W, **T0)
    check(
        "results in the wrong order",
        "晴" in text(a)
        and "雨" in text(a)
        and text(a).index("晴") < text(a).index("雨")
        and kept(a) >= r.usage.total_tokens - 1
        and a.choices[0].finish_reason == "stop",
        f"{text(a)!r} kept {kept(a)}/{a.usage.prompt_tokens}, first turn {r.usage.total_tokens}",
    )
    m2 = json.loads(json.dumps(h))
    f = m2[1]["tool_calls"][0]["function"]
    f["arguments"] = json.dumps(dict(reversed(json.loads(f["arguments"]).items())), separators=(",", ":"))
    b = ask(m2, tools=W, **T0)
    check(
        "arguments rewritten by the client",
        kept(b) >= kept(a) and text(b) == text(a),
        f"kept {kept(b)}/{b.usage.prompt_tokens}",
    )
    g = got(ask("郵便番号 0600001 の住所を調べてください。", tools=W, **T0))
    check(
        "digits stay text", g == [("lookup_zip", {"zip": "0600001"})] or g == [("lookup_zip", {"zip": "060-0001"})], g
    )
    r = ask("1+1は?数字だけ答えてください。", tools=W, **T0)
    check("no needless call", not got(r) and "2" in text(r) and r.choices[0].finish_reason == "stop", text(r))
    r = ask(q, tools=W, tool_choice="none", **T0)
    check("tool_choice none", not got(r) and text(r) and "<tool_call>" not in text(r), text(r)[:60])
    r = ask("こんにちは。札幌に住んでいます。", tools=W, tool_choice="required", **T0)
    check("tool_choice required", len(got(r)) >= 1 and r.choices[0].finish_reason == "tool_calls", got(r))
    r = ask(
        "〒100-0001 の千代田区について。",
        tools=W,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        **T0,
    )
    check("tool_choice function", [n for n, _ in got(r)] == ["get_weather"], got(r))
    r = ask(q, tools=W, parallel_tool_calls=False, **T0)
    check("one call at a time", len(got(r)) == 1 and r.choices[0].finish_reason == "tool_calls", got(r))
    t, th, calls, fin = tstream(
        q + "傘が要るかを後で判断します。", tools=W, reasoning_effort="high", temperature=0, max_tokens=1000
    )
    check(
        "thinking, then calls",
        th and len(calls) == 2 and fin == "tool_calls" and "<tool_call>" not in t + th,
        f"{len(th)} chars of thought, text {t!r}, {[c[1:] for c in calls]}",
    )
    t, th, calls, fin = tstream(
        "こんにちは", tools=W, reasoning_effort="low", tool_choice="required", temperature=0, max_tokens=1000
    )
    check("thinking, required", th and calls and fin == "tool_calls", [c[1:] for c in calls])
    r = ask(q, tools=W, temperature=0, max_tokens=12)
    check(
        "cut off in a call",
        not got(r) and r.choices[0].finish_reason == "length" and "<" not in (text(r) or ""),
        repr(text(r)),
    )
    r = ask(q, temperature=0, max_tokens=60)
    check("no tools, no calls", not got(r) and text(r))
    for name, k in {
        "unknown choice": dict(tools=W, tool_choice={"type": "function", "function": {"name": "x"}}),
        "bad arguments": dict(
            messages=[
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{"}}],
                }
            ]
        ),
    }.items():
        try:
            c.chat.completions.create(model=M, **({"messages": [{"role": "user", "content": "a"}]} | k))
            check("refuses " + name, False)
        except BadRequestError as e:
            check("refuses " + name, True, e.body["message"])
    # 引数の逐次送信
    F = [fn("write_file", "ファイルを書く", path=S, content=S, lines={"type": "integer", "description": "行数"})]
    q = "numbers.pyに、1から12までの英語の数詞を1行ずつprintするPythonを書いてください。先頭に日本語のコメントを付け、ループは使わないでください。"
    k = dict(tools=F, temperature=0)
    r = ask(q, max_tokens=600, **k)
    w = whole(r)
    p, fin, err, t, d = pieces(q, max_tokens=600, **k)
    e = p[0]
    check(
        "arguments in pieces",
        len(p) == 1
        and [(e["name"], "".join(e["args"]))] == w
        and len(e["ids"]) == 1
        and fin == "tool_calls"
        and not err
        and len(e["args"]) > 20
        and t == (r.choices[0].message.content or ""),
        f"{len(e['args'])} pieces, {len(w[0][1])} characters",
    )
    check("first piece comes early", e["at"][0] < d * 0.4, f"{e['at'][0]:.2f} s of {d:.2f} s")
    p, fin, err, _, _ = pieces("東京と大阪の今日の天気を調べてください。daysは1にしてください。", tools=W, **T0)
    check(
        "two calls in pieces",
        len(p) == 2
        and all(len(x["args"]) > 1 and len(x["ids"]) == 1 and json.loads("".join(x["args"]))["days"] == 1 for x in p)
        and p[0]["ids"] != p[1]["ids"]
        and fin == "tool_calls",
        [x["args"] for x in p],
    )
    with c.chat.completions.stream(model=M, messages=[{"role": "user", "content": q}], max_tokens=600, **k) as z:
        f = z.get_final_completion() if [0 for _ in z] else None
    check("stream helper of the library", whole(f) == w and f.choices[0].finish_reason == "tool_calls")
    p, fin, err, t, _ = pieces(q, max_tokens=60, **k)
    a = "".join(p[0]["args"])
    closed = True
    try:
        json.loads(a)
    except ValueError:
        closed = False
    check(
        "cut off after some pieces",
        len(p) == 1
        and fin == "length"
        and a.endswith('"]')
        and w[0][1].startswith(a[:-2])
        and not closed
        and "<" not in t
        and [(x["index"], x["code"], x["function"], x["parameter"]) for x in err]
        == [(0, "cut_off", "write_file", "content")],
        err,
    )
    h = [
        {"role": "user", "content": q},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "x", "type": "function", "function": {"name": "write_file", "arguments": a}}],
        },
        {
            "role": "tool",
            "tool_call_id": "x",
            "content": "The arguments were cut off. Nothing was written. Answer in one sentence without calling a tool.",
        },
    ]
    r2 = ask(h, max_tokens=80, **k)
    check("the cut call can be sent back", r2.usage.prompt_tokens > 0, repr(text(r2)))
    r = ask(q, max_tokens=60, **k)
    x = r.choices[0].model_extra.get("tool_call_errors")
    check(
        "cut off, not streamed",
        not got(r)
        and r.choices[0].finish_reason == "length"
        and "<" not in (text(r) or "")
        and x
        and x[0]["code"] == "cut_off"
        and x[0]["index"] is None
        and x[0]["parameter"] == "content",
        x,
    )
    try:  # 長さの上限で切れると、ライブラリは自分の決まりとして例外を出す。それまでの断片は completion に入る
        with c.chat.completions.stream(model=M, messages=[{"role": "user", "content": q}], max_tokens=60, **k) as z:
            f = z.get_final_completion() if [0 for _ in z] else None
    except LengthFinishReasonError as e:
        f = e.completion
    check("stream helper, cut off", whole(f) == [("write_file", a)] and f.choices[0].finish_reason == "length")
    pieces(q, stop=5, max_tokens=600, **k)
    t = time.time()
    ask("はい", max_tokens=1)
    check("disconnect inside a call", time.time() - t < 3, f"{time.time() - t:.2f} s")


def test_calls():
    F = [fn("write_file", "x", path=S, content=S, lines={"type": "integer"}, edits={"type": "array"}), fn("ping", "x")]
    k = dict(tools=F, temperature=0)
    errs = lambda r: (r.choices[0].model_extra or {}).get("tool_call_errors") or []
    P = lambda n, v: f"<parameter={n}>\n{v}\n</parameter>\n"

    def call(*p, name="write_file"):
        return f"<tool_call>\n<function={name}>\n" + "".join(p) + "</function>\n</tool_call>"

    def both(q, **o):
        r = ask(q, **(k | o))
        return r, pieces(q, **(k | o))

    code = '# 日本語 "引用" \\ と👍🏽\nif a < b: print("</parameter>")\n' * 30
    r, (p, fin, err, t, _) = both(
        "調べます。\n"
        + call(P("path", "a.py"), P("content", code), P("lines", 60))
        + "\n"
        + call(name="ping")
        + "\n"
        + call(P("edits", '[{"a": 1}, null]'), P("path", ""))
    )
    check(
        "three calls",
        got(r)
        == [
            ("write_file", {"path": "a.py", "content": code, "lines": 60}),
            ("ping", {}),
            ("write_file", {"edits": [{"a": 1}, None], "path": ""}),
        ]
        and not errs(r)
        and [(x["name"], "".join(x["args"])) for x in p] == whole(r)
        and len(p[0]["args"]) > 1
        and all(len(x["ids"]) == 1 for x in p)
        and fin == r.choices[0].finish_reason == "tool_calls"
        and t == text(r) == "調べます。"
        and not err,
        f"{[len(x['args']) for x in p]} pieces",
    )
    r, (p, fin, err, t, _) = both(call(P("path", "a.py"), name="nope"))
    check(
        "a function that is not in tools is returned as text",
        not got(r)
        and not p
        and r.choices[0].finish_reason == fin == "stop"
        and [e["code"] for e in errs(r)] == [e["code"] for e in err] == ["unknown_function"]
        and t == text(r)
        and "<function=nope>" in t,
        (r.choices[0].finish_reason, fin, errs(r), err),
    )
    # 名前, 返答, 一括での finish, 逐次での finish, 逐次で送った引数 (None: 呼び出しとして送らない), 理由
    for name, q, f0, f1, sent, want in [
        (
            "value never closed",
            call(P("path", "a.py"), "<parameter=content>\nabc\n"),
            "stop",
            "tool_calls",
            '{"path": "a.py", "content": "abc\\n</function>"]',
            ("missing_parameter_end", "write_file", "content"),
        ),
        (
            "text after a value",
            call(P("path", "a.py"), "junk\n"),
            "stop",
            "tool_calls",
            '{"path": "a.py\\n</parameter>\\njunk\\n</function>"]',
            ("text_after_parameter", "write_file", "path"),
        ),
        (
            "no function end",
            "<tool_call>\n<function=write_file>\n" + P("path", "a.py") + "</tool_call>",
            "stop",
            "tool_calls",
            '{"path": "a.py"]',
            ("missing_function_end", "write_file", None),
        ),
        (
            "JSON instead of the format",
            '<tool_call>\n{"name": "write_file", "arguments": {}}\n</tool_call>',
            "stop",
            "stop",
            None,
            ("missing_function", None, None),
        ),
        (
            "text before the first argument",
            call("junk\n", P("path", "a.py")),
            "stop",
            "stop",
            None,
            ("unexpected_text", "write_file", None),
        ),
        (
            "ends without </tool_call>",
            "<tool_call>\n<function=write_file>\n" + P("path", "a.py") + "<parameter=content>\nab",
            "stop",
            "tool_calls",
            '{"path": "a.py", "content": "ab"]',
            ("missing_tool_call_end", "write_file", "content"),
        ),
    ]:
        r, (p, fin, err, t, _) = both(
            "はい。" + q + "\n続きの文章" if name != "ends without </tool_call>" else "はい。" + q
        )
        x = errs(r)
        a = "".join(p[0]["args"]) if p else None
        brief = lambda y: (y["code"], y["function"], y["parameter"])
        check(
            name,
            not got(r)
            and "<tool_call>" in text(r)
            and r.choices[0].finish_reason == f0
            and fin == f1
            and a == sent
            and len(x) == len(err) == 1
            and brief(x[0]) == brief(err[0]) == want
            and x[0]["index"] is None
            and err[0]["index"] == (None if sent is None else 0)
            and (t == text(r) if sent is None else "<" not in t and t.startswith("はい。"))
            and x[0]["message"].startswith("failed to parse model-generated tool call"),
            f"{err[0]['message'] if err else r.choices[0]}, {fin}, {a!r}",
        )
        if sent:
            h = [
                {"role": "user", "content": "a"},
                {
                    "role": "assistant",
                    "content": t,
                    "tool_calls": [{"id": "x", "type": "function", "function": {"name": p[0]["name"], "arguments": a}}],
                },
                {"role": "tool", "tool_call_id": "x", "content": "bad"},
                {"role": "user", "content": "はい"},
            ]
            check("  sent back", text(ask(h, **k)) == "はい")
    r, (p, fin, err, t, _) = both(call(P("path", "a.py"), P("edits", '[{"a": 1]'), P("content", "z")))
    check(
        "broken JSON in a value",
        whole(r) == [(p[0]["name"], "".join(p[0]["args"]))]
        and got(r)[0][1]["edits"] == '[{"a": 1]'
        and fin == "tool_calls"
        and errs(r) == err
        and (err[0]["code"], err[0]["index"], err[0]["parameter"]) == ("invalid_json", 0, "edits"),
        err,
    )
    r, (p, fin, err, t, _) = both(call(P("path", "a"), P("content", "b"), P("path", "c")))
    a = "".join(p[0]["args"])
    check(
        "repeated name",
        got(r) == [("write_file", {"path": "c", "content": "b"})]
        and json.loads(a) == got(r)[0][1]
        and list(json.loads(a)) == list(got(r)[0][1])
        and not err,
        a,
    )
    r, (p, fin, err, t, _) = both(call("<parameter=path>\nab\n") + call(P("path", "c")), parallel_tool_calls=False)
    check(
        "one call at a time, broken",
        got(r) == [("write_file", {"path": "c"})] and len(p) == 1 and fin == "tool_calls" and err[0]["index"] == 0,
        p,
    )
    r, (p, fin, err, t, _) = both(call("<parameter=path>\nab\n") + call(P("path", "c")))
    check(
        "a good call after a broken one",
        got(r) == [("write_file", {"path": "c"})]
        and len(p) == 2
        and "".join(p[1]["args"]) == '{"path": "c"}'
        and err[0]["index"] == 0
        and errs(r)[0]["index"] is None,
        p,
    )
    r, (p, fin, err, t, _) = both(call(P("path", "a.py"), P("content", code)), max_tokens=100)
    a = "".join(p[0]["args"])
    check(
        "cut off",
        not got(r)
        and r.choices[0].finish_reason == fin == "length"
        and errs(r)[0]["code"] == err[0]["code"] == "cut_off"
        and json.dumps({"path": "a.py", "content": code}, ensure_ascii=False).startswith(a[:-2])
        and a.endswith('"]')
        and len(a) > 100,
        a[-30:],
    )
    # 断るもの。断った後もサーバーは動いている
    U = [{"role": "user", "content": "はい"}]
    old = {"role": "assistant", "content": None, "function_call": {"name": "f", "arguments": "{}"}}
    for name, x in {
        "tool_choice as the word function": dict(tools=F, tool_choice="function"),
        "strict as text": dict(tools=[{"type": "function", "function": {"name": "f", "strict": "true"}}]),
        "an old function_call": dict(messages=U + [old] + U),
        "audio": dict(modalities=["text", "audio"]),
        "verbosity": dict(verbosity="low"),
        "min_p": dict(min_p=0.1),
        "repetition_penalty": dict(repetition_penalty=1.1),
        "chat_template_kwargs": dict(chat_template_kwargs={"enable_thinking": True}),
        "enable_thinking": dict(enable_thinking=True),
        "top_logprobs": dict(top_logprobs=3),
        "guided_json": dict(guided_json={"type": "object"}),
        "web search": dict(web_search_options={"user_location": None}),
    }.items():
        try:
            ask(x.pop("messages", U), extra_body=x)
            check("refuses " + name, False)
        except BadRequestError as e:
            check("refuses " + name, True, e.body["message"])
        except Exception as e:
            check("refuses " + name, False, repr(e))
    check(
        "takes values that change nothing",
        text(
            ask(
                U,
                extra_body=dict(
                    modalities=["text"],
                    verbosity="medium",
                    min_p=0,
                    repetition_penalty=1,
                    top_logprobs=None,
                    chat_template_kwargs={},
                    logit_bias={},
                    presence_penalty=0,
                    user="x",
                    metadata={"a": "b"},
                    store=False,
                ),
            )
        )
        == "はい",
    )

    # 長い会話の途中から分かれる質問。4本とも埋まっていて、捨てるのがその会話自身なら、控えに戻って続ける。他に捨てる会話があれば、両方を残す
    def fork(tag):
        return [{"role": "user", "content": tag + "の話です。"}, {"role": "assistant", "content": "はい"}]

    def long(tag):
        ask(fork(tag)[:1], max_tokens=1)
        return ask(fork(tag) + [{"role": "user", "content": "x" + " 2" * 3000}], max_tokens=1)

    def others(tag):
        [ask(f"{tag}{i}", max_tokens=1) for i in range(3)]

    long("山")
    others("甲")
    r = ask(fork("山") + U)
    check("a branch of the oldest conversation", kept(r) > 0, f"kept {kept(r)}/{r.usage.prompt_tokens}")
    others("乙")
    z = long("川")
    r = ask(fork("川") + U)
    s = ask(fork("川") + [{"role": "user", "content": "x" + " 2" * 3000}, {"role": "assistant", "content": "x"}] + U)
    check(
        "a branch of a newer conversation leaves it alone",
        kept(r) == 0 and kept(s) >= z.usage.prompt_tokens - 8,
        f"kept {kept(r)}, then {kept(s)}/{s.usage.prompt_tokens}",
    )
    import random

    R = random.Random(3)
    B = [
        "a",
        " ",
        "\n",
        "\n",
        "\r\n",
        '"',
        "\\",
        "日本",
        "👍🏽",
        "\u0001",
        "</parameter>",
        "</parameter>\n",
        "</param",
        "<parameter=",
        "</function>",
        "{",
        "1",
        "x = 1\n",
    ]
    n = 0
    for i in range(400):
        q = (
            "<tool_call>\n<function=write_file>\n"
            + "".join(
                "<parameter="
                + R.choice(["path", "content", "lines", "edits", "zz"])
                + ">\n"
                + "".join(R.choice(B) for _ in range(R.randrange(12)))
                + "\n</parameter>\n"
                for _ in range(R.randrange(4))
            )
            + "</function>\n</tool_call>"
        )
        if R.random() < 0.3:
            at = R.randrange(11, len(q) - 12)
            q = q[:at] + q[at + R.randrange(1, 9) : -12][:-1] + "</tool_call>"
        r, (p, fin, err, t, _) = both(q)
        g = whole(r)
        a = [(x["name"], "".join(x["args"])) for x in p]
        ok = (
            (len(a) == 1 and (a == g or json.loads(a[0][1]) == got(r)[0][1]) and err == errs(r))
            if g
            else (len(err) == len(errs(r)) == 1 and (t == text(r) if not a else a[0][1] == "" or err[0]["index"] == 0))
        )
        n += ok
        if not ok:
            check("random call", False, (q, g, a, err, t))
    check("random calls", n == 400, n)


def test_agent():
    T = [
        fn("list_files", "ファイルの一覧を返す"),
        fn("read_file", "ファイルの中身を返す", path=S),
        fn("write_file", "ファイルを丸ごと書き換える", path=S, content=S),
        fn("run_tests", "テストを実行し、結果を返す"),
    ]
    for effort in ("off", "low"):
        F = {
            "calc.py": 'def average(xs):\n    return sum(xs) / len(xs) + 1\n\n\ndef greet(name):\n    return f"Hello, {name}!\\n"\n',
            "test_calc.py": 'from calc import average, greet\n\nassert average([1, 2, 3]) == 2\nassert average([]) == 0\nassert greet("A") == "Hello, A!\\n"\n',
        }

        def tests():
            env = {}
            try:
                exec(F["calc.py"], env)
                exec(F["test_calc.py"].split("\n", 1)[1], env)
                return "all tests passed"
            except Exception as e:
                return f"FAILED: {type(e).__name__} {e}"

        ms = [
            {"role": "system", "content": "You are a coding agent. Use the tools to do the work, then report briefly."},
            {"role": "user", "content": "run_testsが通るようにcalc.pyを直してください。テストは変えないでください。"},
        ]
        steps = []
        t0 = time.time()
        fine = True
        last = 0
        for _ in range(12):
            r = ask(ms, tools=T, temperature=0, max_tokens=1200, reasoning_effort=effort)
            m = r.choices[0].message
            fine = fine and (last == 0 or kept(r) >= last - 1)
            last = r.usage.total_tokens
            ms.append(m.model_dump(exclude_none=True))
            if not m.tool_calls:
                break
            for n, q in zip([x.id for x in m.tool_calls], got(r)):
                steps.append(q[0])
                p = q[1].get("path", "").lstrip("./")
                o = (
                    "\n".join(F)
                    if q[0] == "list_files"
                    else F.get(p, "no such file")
                    if q[0] == "read_file"
                    else tests()
                    if q[0] == "run_tests"
                    else "ok"
                )
                if q[0] == "write_file":
                    F[p] = q[1]["content"]
                ms.append({"role": "tool", "tool_call_id": n, "content": o})
        check(
            f"agent, thinking {effort}",
            tests() == "all tests passed" and fine and not m.tool_calls,
            f"{steps} {time.time() - t0:.1f} s, {last} tokens, only new parts read: {fine}, {text(r)!r}",
        )


def test_share():
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    k = dict(temperature=0.8, seed=5, max_tokens=40)
    T = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": f"Reads record {i} of table {i * 7 % 13} and returns its fields. " * 3,
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string", "description": "The key of the record"}},
                },
            },
        }
        for i in range(n)
    ]

    def go(sysm, q, tools=T):
        t = time.time()
        r = ask([{"role": "system", "content": sysm}, {"role": "user", "content": q}], tools=tools, **k)
        return text(r), kept(r), r.usage.prompt_tokens, time.time() - t

    A = "You are a careful assistant. " + " ".join(f"Rule {i}: keep answer {i} short and polite." for i in range(30))
    a = go(A, "好きな色は?")
    show = lambda x: f"kept {x[1]}/{x[2]}, {x[3]:.2f} s"
    check("first conversation", a[1] == 0, show(a))
    b = go(A, "好きな動物は?")
    check("same tools and system text", b[1] > a[2] * 0.9, show(b))
    e = go(A.replace("careful", "cheerful"), "好きな色は?")
    check("same tools, other system text", 0 < e[1] < b[1], show(e))
    for i in range(5):
        ask(f"{i}: はい、とだけ答えてください。", max_tokens=1)  # 保持している会話をすべて追い出す
    a2 = go(A, "好きな色は?")
    check(
        "after the conversations are gone",
        a2[1] == b[1] and (a2[0] == a[0] or on_npu),
        f"{show(a2)}, same text {a2[0] == a[0]}",
    )
    e2 = go(A.replace("careful", "cheerful"), "好きな動物は?")
    check("second system text", e2[1] > e[1], show(e2))
    B = A.replace("careful", "patient")
    T2 = T[:-1]
    r = [None] * 3
    th = [
        threading.Thread(
            target=lambda i=i: r.__setitem__(i, go(B, f"{i}番目の質問です。はい、とだけ答えてください。", T2))
        )
        for i in range(3)
    ]
    [x.start() for x in th]
    [x.join() for x in th]
    ks = sorted(x[1] for x in r)
    check(
        "three new conversations at once read the start only once",
        ks[0] == 0 and ks[1] == ks[2] > r[0][2] * 0.9,
        [show(x) for x in r],
    )
    o = go(A, "好きな色は?", T[1:])
    check("other tools start fresh", o[1] == 0, show(o))


def test_both():

    def timed(q, **k):  # 最初の文字までの時間と、その後の速さ
        t = time.time()
        first = None
        s = ""
        use = None
        for x in ask(q, stream=True, stream_options={"include_usage": True}, **k):
            if x.usage:
                use = x.usage
            for h in x.choices:
                if h.delta.content:
                    first = first or time.time()
                    s += h.delta.content
        e = time.time()
        return s, first - t, use.completion_tokens / max(e - first, 1e-9), use

    Q = "Write a Python class for a stack with push, pop and peek."
    k = dict(temperature=0, max_tokens=150)
    timed(Q, **k)
    s0, f0, v0, _ = timed(Q, **k)
    body = lambda w, n: "".join(f"{i}番の{w}には箱が{i * 7 % 23 + 1}個あります。" for i in range(1, n))
    out = {}

    def long(name, n):
        t = time.time()
        r = ask(body(name, n) + f"100番の{name}の箱の数を数字だけで答えてください。", temperature=0, max_tokens=20)
        out[name] = (text(r), r.usage.prompt_tokens, time.time() - t)

    a = threading.Thread(target=long, args=("倉庫", 300))
    a.start()
    a.join()
    a = threading.Thread(target=long, args=("工場", 300))
    a.start()
    time.sleep(1.5)
    s1, f1, v1, _ = timed(Q, **k)
    busy = a.is_alive()
    mid = ask("短い質問です。1+1は?" + "あ" * 600, temperature=0, max_tokens=5)
    busy2 = a.is_alive()
    a.join()
    want = str(100 * 7 % 23 + 1)
    check(
        "chat while the NPU reads",
        s1 == s0 and busy and f1 < 2,
        f"first text {f0:.2f} -> {f1:.2f} s, {v0:.1f} -> {v1:.1f} tok/s",
    )
    check("short input does not wait for the NPU", busy2, f"{mid.usage.prompt_tokens} tokens")
    check("long input is read correctly", all(want in out[x][0] for x in out), str(out))
    b = [threading.Thread(target=long, args=(x, 300)) for x in ("港", "駅")]
    [x.start() for x in b]
    time.sleep(1)
    s = socket.create_connection(("127.0.0.1", port))
    q = json.dumps({"messages": [{"role": "user", "content": body("空港", 400)}]}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(q) + q)
    time.sleep(1)
    s.close()
    t = time.time()
    s2 = text(ask(Q, **k))
    d = time.time() - t
    [x.join() for x in b]
    check(
        "two long inputs, one leaves the line",
        all(want in out[x][0] for x in out) and s2 == s0,
        f"chat took {d:.1f} s, {[out[x] for x in ('港', '駅')]}",
    )


def test_team():
    P = [
        "Write a Python class for a priority queue with tests.",
        "Write a JavaScript function that parses CSV, with comments.",
        "日本の四季について、それぞれ2文で説明してください。",
        "Explain how HTTP keep-alive works, step by step.",
    ]
    k = dict(temperature=0, max_tokens=160)
    [ask(p, **k) for p in P]
    want = {}
    for n in (1, 2, 3, 4):
        o = [None] * n
        time.sleep(3)
        th = [threading.Thread(target=lambda i=i: o.__setitem__(i, ask(P[i], **k))) for i in range(n)]
        t = time.time()
        [x.start() for x in th]
        [x.join() for x in th]
        d = time.time() - t
        c_ = sum(x.usage.completion_tokens for x in o)
        for i in range(n):
            want.setdefault(i, text(o[i]))
        check(
            f"{n} at once",
            all(want[i] == text(o[i]) for i in range(n)),
            f"total {c_ / d:.1f} tok/s, {d:.1f} s for {c_} tokens",
        )


def test_memory():  # 1トークン 13.4KB。2万トークンの会話は、控えと返答の余裕を含めて約 390MB
    from openai import InternalServerError

    def talk(name, n, q="はい"):
        return [
            {"role": "user", "content": name + " 1" * (n // 2)},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": q},
        ]

    def more(name, n):
        return talk(name, n) + [{"role": "assistant", "content": "はい"}, {"role": "user", "content": "次"}]

    a, b, d = (ask(talk(x, 20000)) for x in "abd")
    check(
        "three conversations of 20,000 tokens",
        all(kept(x) == 0 and 19000 < x.usage.prompt_tokens < 21000 for x in (a, b, d)),
        [x.usage.prompt_tokens for x in (a, b, d)],
    )
    x = [kept(ask(more(n, 20000))) for n in "bd"]
    check("the newer two are still held", min(x) > 19000, x)

    def refused(f):
        try:
            f()
            return None
        except InternalServerError as e:
            return e.status_code, e.message
        except Exception as e:
            return 0, str(e)

    r = refused(lambda: ask(talk("big", 64000)))
    check("too long is refused with 503", r and r[0] == 503 and "not enough memory" in r[1], r)
    r = refused(lambda: stream(talk("big", 64000)))
    check("and when streaming", r and "not enough memory" in r[1], r)
    h = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h.request("POST", "/v1/chat/completions", json.dumps({"messages": talk("big", 64000), "stream": True}), {"Content-Type": "application/json"})
    try:
        r = h.getresponse().read().decode()
    except http.client.IncompleteRead as e:
        r = repr(e)
    h.close()
    check("the refused stream ends properly", r.startswith("data: ") and "not enough memory" in r, r[-200:])
    x = [kept(ask(more(n, 20000))) for n in "bd"]
    check("refusing dropped nothing", min(x) > 19000, x)
    x = kept(ask(more("a", 20000)))
    check("the oldest was dropped", x == 0, x)
    out = {}

    def go(n, q):
        t = time.time()
        r = ask(talk(n, 40000, q))
        out[n] = text(r), t, time.time()

    th = [
        threading.Thread(target=go, args=("p", "長い返事です。" * 40)),
        threading.Thread(target=go, args=("q", "短い返事")),
    ]
    th[0].start()
    time.sleep(1.5)
    th[1].start()
    time.sleep(1)
    early = "q" in out
    s = ask("hi")
    mid = "p" in out
    [x.join() for x in th]
    check(
        "two large ones: the second waits for the first",
        not early and out["p"][0] == "長い返事です。" * 40 and out["q"][0] == "短い返事" and out["q"][2] >= out["p"][2],
        f"{out['p'][2] - out['p'][1]:.1f} s, {out['q'][2] - out['q'][1]:.1f} s",
    )
    check("a short one does not wait", text(s) == "hi" and not mid)
    s = [{"role": "system", "content": "s" + " 2" * 15000}]
    x = [ask(s + [{"role": "user", "content": q}]) for q in ("い", "ろ", "は")]
    check(
        "a long system prompt without room for a copy", [text(y) for y in x] == ["い", "ろ", "は"], [kept(y) for y in x]
    )


def test_mix():
    P = [
        "短い詩を書いてください。",
        "Write a haiku about rain.",
        "1から30まで数えてください。",
        "def fib(n): を完成させてください。",
        "なぜ空は青いのですか?",
        "List five animals.",
        "お茶のいれ方を教えてください。" + "ていねいに。" * 60,
        "Explain recursion briefly.",
    ]
    k = lambda i: dict(temperature=0.9, seed=i, max_tokens=60)
    t = time.time()
    one = [text(ask(p, **k(i))) for i, p in enumerate(P)]
    a = time.time() - t
    two = [None] * len(P)
    ts = [0] * len(P)
    for i in range(4):
        ask(f"{i}番目です。", max_tokens=1)

    def go(i):
        r = ask(P[i], **k(i))
        two[i] = text(r)
        r2 = ask(turn(P[i], two[i]) + [{"role": "user", "content": "続けて。"}], **k(i))
        ts[i] = kept(r2) - r.usage.total_tokens

    th = [threading.Thread(target=go, args=(i,)) for i in range(len(P))]
    t = time.time()
    [x.start() for x in th[:4]]
    [x.join() for x in th[:4]]
    b = time.time() - t
    check("follow-ups reuse their own conversation", ts[:4] == [0] * 4, ts[:4])
    [x.start() for x in th[4:]]
    [x.join() for x in th[4:]]
    check(
        "eight answers, four at a time, same as one by one",
        one == two,
        f"{a:.1f} s one by one, wrong: {[i for i in range(len(P)) if one[i] != two[i]]}",
    )
    r = [None] * 3
    h = turn(P[0], one[0]) + [{"role": "user", "content": "題名をつけて。"}]
    ask(h, **k(1))
    th = [threading.Thread(target=lambda i=i: r.__setitem__(i, text(ask(h, **k(1))))) for i in range(3)]
    [x.start() for x in th]
    [x.join() for x in th]
    check("the same question three times at once", r[0] == r[1] == r[2], repr(r[0][:40]))
    h = [
        {
            "role": "user",
            "content": "次を要約してください。" + "".join(f"{i}日目は{i * 3}ページ読んだ。" for i in range(120)),
        }
    ]
    b = json.dumps({"messages": h, "stream": True}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
    time.sleep(9)
    s.close()
    x = ask(h, max_tokens=5)
    check("stop and send again", kept(x) > x.usage.prompt_tokens * 0.9, f"kept {kept(x)}/{x.usage.prompt_tokens}")
    h[0]["content"] = "X" + h[0]["content"]
    b = json.dumps({"messages": h, "stream": True}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
    time.sleep(3)
    s.close()
    x = ask(h, max_tokens=5)
    check("stop while reading and send again", kept(x) >= 128, f"kept {kept(x)}/{x.usage.prompt_tokens}")


def test_json():
    import os
    from jsonschema import Draft202012Validator

    def obj(**p):
        return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}

    def form(s):
        return {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": s}}

    def fits(v, s):
        try:
            v = json.loads(v) if isinstance(v, str) else v
        except ValueError:
            return False
        return not list(Draft202012Validator(s).iter_errors(v))

    for name, f in (("json_object", {"type": "json_object"}), ("json_schema", form(obj(a={"type": "string"})))):
        for st in (False, True):
            try:
                ask("JSONで", response_format=f, stop=["}"], stream=st, max_tokens=20)
                check(f"{name} with stop is refused, stream {st}", False)
            except BadRequestError as e:
                check(f"{name} with stop is refused, stream {st}", e.param == "stop", e.param)

    S = {"type": "string"}
    I = {"type": "integer"}
    log = []
    keep = lambda r: (
        log.append(
            [
                r.choices[0].message.content,
                [(x.function.name, x.function.arguments) for x in r.choices[0].message.tool_calls or []],
                r.choices[0].finish_reason,
            ]
        )
        or r
    )
    BOOK = obj(
        題名=S,
        ジャンル={"enum": ["小説", "科学", "歴史"]},
        発行年={"type": "integer", "minimum": 1900, "maximum": 2026},
        著者={"type": "array", "items": obj(名前=S, 生年={"type": ["integer", "null"]}), "minItems": 1, "maxItems": 2},
        評価={"type": "number", "minimum": 0, "maximum": 5},
        在庫={"type": "boolean"},
    )
    TREE = obj(root={"$ref": "#/$defs/node"}) | {
        "$defs": {"node": obj(name=S, children={"type": "array", "items": {"$ref": "#/$defs/node"}})}
    }
    SHORT = obj(
        answer={"type": "string", "minLength": 1, "maxLength": 12},
        sure={"anyOf": [{"type": "boolean"}, {"type": "null"}]},
    )
    r = keep(
        ask(
            "日本の都市を3つ、名前と人口をJSONで書いてください。",
            temperature=0,
            response_format={"type": "json_object"},
            max_tokens=300,
        )
    )
    check("json_object", isinstance(json.loads(text(r)), dict) and r.choices[0].finish_reason == "stop", text(r)[:150])
    r2 = ask(
        turn("日本の都市を3つ、名前と人口をJSONで書いてください。", text(r))
        + [{"role": "user", "content": "1つ増やしてください。"}],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=400,
    )
    check(
        "follow-up keeps the conversation",
        isinstance(json.loads(text(r2)), dict) and kept(r2) == r.usage.total_tokens,
        f"kept {kept(r2)}, first turn {r.usage.total_tokens}",
    )
    q = "架空の本を1冊考えて、JSONで書いてください。"
    r = keep(ask(q, temperature=0, response_format=form(BOOK), max_tokens=400))
    check("nested schema", fits(text(r), BOOK) and r.choices[0].finish_reason == "stop", text(r))
    t, _, fin, use = stream(q, temperature=0, response_format=form(BOOK), max_tokens=400)
    check("stream equals plain", t == text(r) and fin == "stop" and use.completion_tokens == r.usage.completion_tokens)
    r = keep(
        ask(
            "会社の組織図を、社長の下に部が2つ、それぞれの下に課が1つか2つある形で作ってください。",
            temperature=0,
            response_format=form(TREE),
            max_tokens=600,
        )
    )
    check("recursive schema", fits(text(r), TREE) and json.loads(text(r))["root"]["children"], text(r)[:200])
    P = [
        (q, BOOK),
        ("動物の分類を木の形で書いてください。", TREE),
        ("空はなぜ青いのですか?詳しく説明してください。JSONは使わず、文章で答えてください。", SHORT),
        ("Answer inside a ```json code block: is the earth round?", SHORT),
    ]
    one = [keep(ask(p, temperature=1, seed=i, response_format=form(s), max_tokens=500)) for i in range(3) for p, s in P]
    ok = [
        (x.choices[0].finish_reason == "stop" and fits(text(x), s))
        or (x.choices[0].finish_reason == "length" and s is TREE)
        for x, (p, s) in zip(one, P * 3)
    ]
    check("temperature 1, three seeds", all(ok), f"{ok} {[text(x) for x in one[2:4]]}")
    two = [None] * 12
    go = lambda i: two.__setitem__(
        i, text(ask(P[i % 4][0], temperature=1, seed=i // 4, response_format=form(P[i % 4][1]), max_tokens=500))
    )
    for k in range(0, 12, 4):
        th = [threading.Thread(target=go, args=(i,)) for i in range(k, k + 4)]
        [x.start() for x in th]
        [x.join() for x in th]
    check("four at once, same as one by one", two == [text(x) for x in one])
    r = keep(ask(q, temperature=1, seed=3, extra_body={"top_k": 0}, response_format=form(BOOK), max_tokens=500))
    r2 = keep(
        ask(q, temperature=1, seed=4, top_p=1, extra_body={"top_k": 0}, response_format=form(BOOK), max_tokens=500)
    )
    check(
        "top_k 0",
        all(fits(text(x), BOOK) or x.choices[0].finish_reason == "length" for x in (r, r2)),
        [text(r)[:80], text(r2)[:80]],
    )
    t, th, fin, _ = stream(
        "17かける23は?", temperature=0, reasoning_effort="low", response_format=form(obj(答え=I)), max_tokens=1500
    )
    log.append([t, th])
    check(
        "thinking, then JSON",
        th and json.loads(t) == {"答え": 391} and fin == "stop",
        f"{len(th)} chars of thought, {t}",
    )
    r = ask(q, temperature=0, response_format=form(BOOK), max_tokens=10)
    check("cut off", r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 10, text(r))

    def sfn(name, desc, p):
        return {"type": "function", "function": {"name": name, "description": desc, "strict": True, "parameters": p}}

    ORDER = obj(
        品番=S,
        個数={"type": "integer", "minimum": 1, "maximum": 99},
        色={"enum": ["赤", "青", "白"]},
        備考={"type": ["string", "null"]},
        届け先=obj(市=S, 番地={"type": "array", "items": I}),
    )
    W = [
        sfn("order", "品物を注文する", ORDER),
        {
            "type": "function",
            "function": {
                "name": "note",
                "description": "メモを残す",
                "parameters": {"type": "object", "properties": {"text": S}},
            },
        },
    ]
    got = lambda r: [(x.function.name, json.loads(x.function.arguments)) for x in r.choices[0].message.tool_calls or []]
    good = lambda g: bool(g) and all(n != "order" or fits(a, ORDER) for n, a in g)
    q = "品番 00123 の赤いのを3個、札幌市の1-2に送ってください。備考は無しです。"
    r = keep(ask(q, tools=W, temperature=0, max_tokens=400))
    g = got(r)
    check(
        "strict tool",
        good(g)
        and g[0][1]["品番"] == "00123"
        and g[0][1]["個数"] == 3
        and g[0][1]["備考"] in (None, "", "無し", "なし")
        and r.choices[0].finish_reason == "tool_calls",
        g,
    )
    r = [
        keep(ask(q + "同じものを青でも1個お願いします。", tools=W, temperature=1, seed=i, max_tokens=600))
        for i in range(3)
    ]
    check("strict tool, temperature 1", all(good(got(x)) for x in r), [[a.get("色") for _, a in got(x)] for x in r])

    def parts(ms, **k):  # 引数の断片
        a = {}
        fin = None
        err = []
        for x in ask(ms, stream=True, **k):
            for h in x.choices:
                fin = h.finish_reason or fin
                err += (h.model_extra or {}).get("tool_call_errors") or []
                for y in h.delta.tool_calls or []:
                    a.setdefault(y.index, []).append(y.function.arguments or "")
        return a, fin, err

    x = q + "同じものを青でも1個お願いします。"
    k = dict(tools=W, temperature=1, seed=1)
    a, fin, err = parts(x, max_tokens=600, **k)
    check(
        "strict tool in pieces",
        ["".join(y) for y in a.values()] == [y.function.arguments for y in r[1].choices[0].message.tool_calls]
        and fin == "tool_calls"
        and not err
        and all(len(y) > 3 for y in a.values()),
        [len(y) for y in a.values()],
    )
    a, fin, err = parts(x, max_tokens=70, **k)
    y = "".join(a.get(0, []))
    check(
        "strict tool, cut off",
        fin == "length"
        and err
        and err[-1]["code"] == "cut_off"
        and not fits(y, ORDER)
        and y.endswith("]")
        or fits(y, ORDER),
        (y, err),
    )
    r = keep(ask("こんにちは。", tools=W[:1], tool_choice="required", temperature=0, max_tokens=400))
    check("strict, required", good(got(r)) and r.choices[0].finish_reason == "tool_calls", got(r))
    r = keep(
        ask(
            "百個ください。",
            tools=W,
            tool_choice={"type": "function", "function": {"name": "order"}},
            temperature=0,
            max_tokens=400,
        )
    )
    check("strict, chosen function", good(got(r)) and len(got(r)) == 1, got(r))
    r = keep(ask(q + "青も1個。", tools=W, parallel_tool_calls=False, temperature=0, max_tokens=400))
    check("strict, one call", good(got(r)) and len(got(r)) == 1)
    r = keep(
        ask("「牛乳を買う」とメモしてください。", tools=W, tool_choice="required", temperature=0, max_tokens=200)
    )  # 任せると、1割ほどは文章で答える
    check("the other tool is not strict", [n for n, _ in got(r)] == ["note"] and "牛乳" in got(r)[0][1]["text"], got(r))
    r = keep(ask("1+1は?", tools=W, temperature=0, max_tokens=50))
    check("strict tools leave text alone", not got(r) and "2" in text(r), text(r))
    A = obj(返事=S)
    r = keep(ask(q, tools=W, response_format=form(A), temperature=0, max_tokens=400))
    h = [{"role": "user", "content": q}, r.choices[0].message.model_dump(exclude_none=True)] + [
        {"role": "tool", "tool_call_id": x.id, "content": "注文しました"} for x in r.choices[0].message.tool_calls or []
    ]
    b = keep(ask(h, tools=W, response_format=form(A), temperature=0, max_tokens=200))
    check(
        "tools, then a JSON answer",
        good(got(r))
        and not text(r)
        and (fits(text(b), A) or on_npu and good(got(b)))
        and kept(b) >= r.usage.total_tokens - 1,
        f"{text(b) or got(b)} kept {kept(b)}/{b.usage.prompt_tokens}",
    )
    r = keep(ask(q, tools=W, tool_choice="none", response_format=form(A), temperature=0, max_tokens=200))
    check("tool_choice none and JSON", not got(r) and fits(text(r), A), text(r))
    for name, k in {
        "pattern": dict(response_format=form(obj(a={"type": "string", "pattern": "x"}))),
        "missing schema": dict(response_format={"type": "json_schema"}),
        "endless recursion": dict(
            response_format=form({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]})
        ),
        "strict tool with oneOf": dict(tools=[sfn("f", "", obj(a={"oneOf": [S, I]}))]),
    }.items():
        try:
            ask("a", **k)
            check("refuses " + name, False)
        except BadRequestError as e:
            check("refuses " + name, True, e.body["message"])
    if len(sys.argv) > 3:
        if os.path.exists(sys.argv[3]):
            old = json.load(open(sys.argv[3], encoding="utf8"))
            check(
                "same as the recorded results",
                old == json.loads(json.dumps(log)),
                f"{len(log)} results, different: {[i for i, (a, b) in enumerate(zip(old, json.loads(json.dumps(log)))) if a != b]}",
            )
        else:
            json.dump(log, open(sys.argv[3], "w", encoding="utf8"), ensure_ascii=False, indent=1)
            print(len(log), "results recorded")


def test_image():
    import base64, io
    from PIL import Image, ImageDraw

    def pic(f, size=(640, 480), kind="PNG", im=None):
        im = im or Image.new("RGB", size, "white")
        f(ImageDraw.Draw(im))
        b = io.BytesIO()
        im.save(b, kind, **({"lossless": True} if kind == "WEBP" else {}))
        return b.getvalue()

    url = lambda b, t="png": f"data:image/{t};base64," + base64.b64encode(b).decode()
    part = lambda b, **k: {"type": "image_url", "image_url": {"url": url(b), **k}}
    user = lambda *p: [
        {"role": "user", "content": [{"type": "text", "text": x} if isinstance(x, str) else part(x) for x in p]}
    ]
    add = lambda ms, r, q: ms + [{"role": "assistant", "content": text(r)}, {"role": "user", "content": q}]
    k = dict(temperature=0, max_tokens=60)
    circle = lambda c, d: d.ellipse((60, 60, 220, 220), fill=c)
    red, blue = pic(lambda d: circle("red", d)), pic(lambda d: circle("blue", d))
    where = pic(lambda d: (circle("red", d), d.rectangle((400, 280, 580, 440), fill="blue")))
    Q = "円の色を、漢字1文字だけで答えてください。"
    a = ask(user(red, Q), **k)
    n = a.usage.prompt_tokens
    check("colour", "赤" in text(a), f"{text(a)!r} {n} tokens")
    b = ask(user(blue, Q), **k)
    check(
        "another picture of the same size",
        "青" in text(b) and kept(b) < 40,
        f"{text(b)!r} kept {kept(b)}/{b.usage.prompt_tokens}",
    )
    a2 = ask(add(user(red, Q), a, "図形の種類は?1語で答えてください。"), **k)
    check(
        "follow-up reuses the picture",
        "円" in text(a2) and kept(a2) == a.usage.total_tokens,
        f"{text(a2)!r} kept {kept(a2)}/{a2.usage.prompt_tokens}",
    )
    x = ask(add(user(blue, Q), a, "図形の色をもう一度確かめて、漢字1文字だけで答えてください。"), **k)
    check("same history, other picture", "青" in text(x), f"{text(x)!r} kept {kept(x)}")
    r = ask(
        user(
            where, "赤い図形と青い図形は、それぞれ画像のどこにありますか?「赤は左上」のような形で短く答えてください。"
        ),
        **k,
    )
    check("positions", "左上" in text(r) and "右下" in text(r), repr(text(r)))
    r = ask(user("1枚目:", red, "2枚目:", blue, "1枚目と2枚目の円の色を、順番に答えてください。"), **k)
    s = text(r)
    check("two pictures", 0 <= s.find("赤") < s.find("青"), repr(s))
    m = ask(user("1枚目:", blue, "2枚目:", red, "1枚目と2枚目の円の色を、順番に答えてください。"), **k)
    s = text(m)
    check("two pictures, other order", 0 <= s.find("青") < s.find("赤"), repr(s))
    num = lambda v, size=(800, 300): pic(lambda d: d.text((40, 90), v, font_size=90, fill="black"), size)
    r = ask(user(num("No. 48271"), "画像の番号を数字だけで答えてください。"), **k)
    check("text in a picture", "48271" in text(r), repr(text(r)))
    t, _, fin, use = stream(user(red, Q), **k)
    check("stream equals plain", t == text(a) and fin == "stop" and use.prompt_tokens == n, repr(t))
    for kind in ("JPEG", "WEBP"):
        r = ask(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": url(pic(lambda d: circle("red", d), kind=kind), kind.lower())},
                        },
                        {"type": "text", "text": Q},
                    ],
                }
            ],
            **k,
        )
        check(kind, "赤" in text(r), repr(text(r)))
    r = ask(
        user(
            pic(lambda d: circle("red", d), im=Image.new("RGBA", (640, 480), (0, 0, 0, 0))),
            "背景は白ですか、黒ですか?1文字で答えてください。",
        ),
        **k,
    )
    check("transparent background is white", "白" in text(r), repr(text(r)))
    big = pic(lambda d: d.rectangle((200, 200, 1500, 1500), fill="green"), (2000, 1700))
    u = lambda d: ask(
        [{"role": "user", "content": [part(big, detail=d), {"type": "text", "text": "四角形の色は?1文字で。"}]}], **k
    )
    lo, hi = u("low"), u("high")
    check(
        "detail",
        lo.usage.prompt_tokens < 300 < hi.usage.prompt_tokens and "緑" in text(lo) and "緑" in text(hi),
        f"low {lo.usage.prompt_tokens}, high {hi.usage.prompt_tokens} tokens",
    )
    for name, v in {
        "http url": {"url": "http://127.0.0.1/a.png"},
        "broken base64": {"url": "data:image/png;base64,@@@@"},
        "not a picture": {"url": url(b"hello")},
        "cut off picture": {"url": url(red[: len(red) // 2])},
        "gif": {"url": url(pic(lambda d: None, kind="GIF"), "gif")},
        "no url": {},
        "detail": {"url": url(red), "detail": "best"},
        "long and thin": {"url": url(pic(lambda d: None, (4000, 10)))},
    }.items():
        try:
            ask([{"role": "user", "content": [{"type": "image_url", "image_url": v}]}], **k)
            check("refuses " + name, False)
        except BadRequestError as e:
            check("refuses " + name, True, e.body["message"])
    try:
        ask([{"role": "user", "content": [{"type": "text", "text": "a b " * 200000}, part(b"hello")]}], **k)
        check("refuses a picture past the context", False)
    except BadRequestError as e:
        check(
            "refuses a picture past the context", e.code == "context_length_exceeded", e.body["message"]
        )  # 画像を復号する前に断る
    P = [user(num(f"{v}"), "画像の数字だけを答えてください。") for v in (3158, 7420, 9061, 2684)]
    o = [None] * 4
    th = [threading.Thread(target=lambda i=i: o.__setitem__(i, ask(P[i], **k))) for i in range(4)]
    [x.start() for x in th]
    [x.join() for x in th]
    got = [text(x) for x in o]
    check("four at once", all(w in g for w, g in zip(("3158", "7420", "9061", "2684"), got)), got)
    one = [text(ask(p, **k)) for p in P]
    check("same as one by one", one == got, one)
    f = [ask(add(P[i], o[i], "その数字に1を足すと?数字だけ答えてください。"), **k) for i in range(4)]
    check(
        "follow-ups after four at once",
        all(str(w + 1) in text(x) for w, x in zip((3158, 7420, 9061, 2684), f)),
        [(text(x), kept(x), x.usage.prompt_tokens) for x in f],
    )
    body = "".join(f"{i}番の倉庫には箱が{i * 7 % 23 + 1}個あります。" for i in range(1, 100))
    ms = user(
        num("No. 48271"), "次の一覧も覚えてください。" + body + "50番の倉庫の箱の数を、数字だけで答えてください。"
    )
    r = ask(ms, **k)
    check("long text after a picture", str(50 * 7 % 23 + 1) in text(r), f"{text(r)!r} {r.usage.prompt_tokens} tokens")
    ms = add(
        ms, r, body.replace("倉庫", "棚").replace("箱", "本") + "画像の番号と、70番の棚の本の数を、短く答えてください。"
    )
    r2 = ask(ms, **k)
    check(
        "long follow-up still sees the picture",
        "48271" in text(r2) and str(70 * 7 % 23 + 1) in text(r2) and kept(r2) == r.usage.total_tokens,
        f"{text(r2)!r} kept {kept(r2)}/{r2.usage.prompt_tokens}",
    )
    r3 = ask(
        add(ms, r2, [{"type": "text", "text": "この図形の色と、最初の画像の番号を答えてください。"}, part(blue)]), **k
    )
    check(
        "second picture in a later turn",
        "青" in text(r3) and "48271" in text(r3) and kept(r3) == r2.usage.total_tokens,
        f"{text(r3)!r} kept {kept(r3)}/{r3.usage.prompt_tokens}",
    )


def test_combo():
    import base64, io
    from PIL import Image, ImageDraw

    def num(v):
        im = Image.new("RGB", (800, 300), "white")
        ImageDraw.Draw(im).text((40, 90), v, font_size=90, fill="black")
        b = io.BytesIO()
        im.save(b, "PNG")
        return {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()},
        }

    say = lambda s: {"type": "text", "text": s}
    k = dict(temperature=0, max_tokens=300)
    user = lambda *p: {"role": "user", "content": [say(x) if isinstance(x, str) else x for x in p]}
    tool = lambda strict: [
        {
            "type": "function",
            "function": {
                "name": "save_number",
                "description": "画像から読んだ番号を保存する",
                "strict": strict,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "number": {"type": "integer", "description": "番号"},
                        "note": {"type": ["string", "null"], "description": "備考。無ければ null"},
                    },
                    "required": ["number", "note"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    form = {
        "type": "json_schema",
        "json_schema": {
            "name": "reading",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "digits": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 9}},
                    "note": {"type": ["string", "null"]},
                },
                "required": ["number", "digits", "note"],
                "additionalProperties": False,
            },
        },
    }

    def collect(ms, **o):  # 逐次出力の、本文と引数の断片をつなぐ
        s, args, name, fin, n = "", "", None, None, 0
        for x in ask(ms, stream=True, **o):
            if not x.choices:
                continue
            d = x.choices[0].delta
            s += d.content or ""
            fin = x.choices[0].finish_reason or fin
            for q in d.tool_calls or []:
                name = q.function.name or name
                args += q.function.arguments or ""
                n += 1
        return s, name, args, fin, n

    for strict in (False, True):
        ms = [user(num("No. 48271"), "この番号を save_number で保存して、受付番号を教えてください。備考はありません。")]
        T = tool(strict)
        o = dict(tool_choice="required") if strict else {}
        r = ask(ms, tools=T, **k, **o)  # strict のほうは必ず呼ばせる (任せると、呼ばずに答えることがある)
        q = (r.choices[0].message.tool_calls or [None])[0]
        a = json.loads(q.function.arguments) if q else {}
        check(
            f"picture to tool call, strict {strict}",
            a in ({"number": 48271, "note": None}, *([] if strict else [{"number": 48271, "note": ""}])),
            a or repr(text(r)),
        )
        s = collect(ms, tools=T, **k, **o)
        check(
            f"the same call as a stream, strict {strict}",
            q and s[1] == "save_number" and s[2] == q.function.arguments and s[3] == "tool_calls",
            f"{s[2]!r} in {s[4]} pieces",
        )
        if q:
            ms += [
                r.choices[0].message.model_dump(exclude_none=True),
                {"role": "tool", "tool_call_id": q.id, "content": "保存しました。受付番号は 77 です。"},
            ]
            r = ask(ms, tools=T, **k)
            check(
                "answer after the tool result",
                "77" in text(r) and kept(r) > r.usage.prompt_tokens - 60,
                f"{text(r)!r} kept {kept(r)}/{r.usage.prompt_tokens}",
            )
    if q:
        r = ask(
            ms
            + [
                {"role": "assistant", "content": text(r)},
                {"role": "user", "content": "画像の番号をもう一度、数字だけで答えてください。"},
            ],
            tools=T,
            **k,
        )
        check(
            "the picture is still seen after the call",
            "48271" in text(r) and kept(r) > r.usage.prompt_tokens - 60,
            f"{text(r)!r} kept {kept(r)}/{r.usage.prompt_tokens}",
        )
    shot = [
        {"role": "user", "content": "画面を撮って、写っている番号を答えてください。"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [say("撮影しました。"), num("No. 90613")]},
    ]
    r = ask(
        shot,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "screenshot",
                    "description": "画面を撮る",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        **k,
    )
    check("picture in a tool result", "90613" in text(r), repr(text(r)))
    r = ask(
        [user(num("No. 3158"), "この番号を読み取ってください。備考は null にしてください。")], response_format=form, **k
    )
    v = json.loads(text(r))
    check("picture to JSON", v["number"] == 3158 and v["digits"] == [3, 1, 5, 8] and v["note"] is None, v)
    N = (3158, 7420, 9061, 2684)
    jobs = [
        (
            [user(num(f"No. {N[0]}"), "この番号を save_number で保存してください。備考はありません。")],
            dict(tools=tool(True)),
        ),
        (
            [user(num(f"No. {N[1]}"), "この番号を読み取ってください。備考は null にしてください。")],
            dict(response_format=form),
        ),
        ([user(num(f"No. {N[2]}"), "画像の番号を数字だけで答えてください。")], {}),
        ([{"role": "user", "content": "def fib(n): を完成させてください。"}], {}),
    ]
    out = [None] * 4
    th = [
        threading.Thread(target=lambda i=i: out.__setitem__(i, collect(jobs[i][0], **jobs[i][1], **k)))
        for i in range(4)
    ]
    [x.start() for x in th]
    [x.join() for x in th]
    check(
        "tool, JSON, text and code at once",
        json.loads(out[0][2])["number"] == N[0]
        and json.loads(out[1][0])["number"] == N[1]
        and str(N[2]) in out[2][0]
        and "fib" in out[3][0],
        [x[2] or x[0][:60] for x in out],
    )
    one = [collect(m, **o, **k) for m, o in jobs]
    check(
        "same as one by one",
        [x[:4] for x in one] == [x[:4] for x in out],
        [i for i in range(4) if one[i][:4] != out[i][:4]],
    )


def test_queue():
    def post(q, **k):
        b = json.dumps({"messages": [{"role": "user", "content": q}], "temperature": 0, **k}).encode()
        s = socket.create_connection(("127.0.0.1", port), timeout=300)
        s.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b
        )
        return s

    long = [
        post(f"数字を1から順に、終わらずに書き続けて。{i} " + "1、2、3、" * 120, stream=True, max_tokens=4000) for i in range(4)
    ]
    for s in long:
        s.recv(4096)
    for i in range(80):
        s = post(f"hello {i}", max_tokens=8)
        time.sleep(0.03)
        s.close()
    time.sleep(1.5)
    out = {}

    def go(st):
        s = post("東京", max_tokens=16, stream=st)
        d = b""
        while x := s.recv(65536):
            d += x
        out[st] = d

    th = [threading.Thread(target=go, args=(st,)) for st in (False, True)]
    for t in th:
        t.start()
    time.sleep(2)
    check("80 dropped requests leave room in the queue", not out, {k: v[:60] for k, v in out.items()})
    for s in long:
        s.close()
    for t in th:
        t.join(120)
    for st in (False, True):
        check(f"and the next one is answered, stream {st}", b" 200 " in out.get(st, b"")[:20], out.get(st, b"")[:60])


def test_record():
    o = [
        text(ask(q, max_tokens=120, seed=s, **k))
        for q in ("短い昔話を書いてください。", "Write a Python function that reverses a string.")
        for s, k in (
            (1, {}),
            (2, dict(temperature=0.7, top_p=0.9)),
            (3, dict(top_p=1, extra_body={"top_k": 0})),
            (4, dict(top_p=0.8, extra_body={"top_k": 0})),
            (5, dict(temperature=0)),
        )
    ]
    for s in (1, 2, 3):
        m = (
            ask(
                "東京と大阪の天気を調べて、比べてください。",
                max_tokens=150,
                seed=s,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "天気を返す",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ],
                tool_choice=("auto", "none", "required")[s - 1],
            )
            .choices[0]
            .message
        )
        o.append([m.content, [(q.function.name, q.function.arguments) for q in m.tool_calls or []]])
    json.dump(o, open(sys.argv[3], "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print(len(o), "texts")


def test_long():
    body = "".join(f"{i}番の倉庫には箱が{i * 7 % 23 + 1}個あります。" for i in range(1, 160))
    ms = [{"role": "user", "content": "次を覚えてください。" + body + "覚えたら「はい」とだけ答えてください。"}]
    t = time.time()
    r = ask(ms, temperature=0, max_tokens=20)
    a = time.time() - t
    ms += [
        {"role": "assistant", "content": text(r)},
        {"role": "user", "content": "100番の倉庫の箱の数を数字だけで答えてください。"},
    ]
    t = time.time()
    r2 = ask(ms, temperature=0, max_tokens=20)
    b = time.time() - t
    check(
        "follow-up reads only the new part",
        str(100 * 7 % 23 + 1) in text(r2) and kept(r2) == r.usage.total_tokens,
        f"{r.usage.prompt_tokens} tokens {a:.1f} s, then {r2.usage.prompt_tokens - kept(r2)} tokens {b:.2f} s, {text(r2)!r}",
    )
    ms += [
        {"role": "assistant", "content": text(r2)},
        {
            "role": "user",
            "content": "追加です。"
            + body.replace("倉庫", "棚").replace("箱", "本")
            + "3番の棚の本の数と、5番の倉庫の箱の数を短く答えてください。",
        },
    ]
    r3 = ask(ms, temperature=0, max_tokens=40)
    check(
        "long follow-up",
        "22" in text(r3) and "13" in text(r3) and kept(r3) == r2.usage.total_tokens,
        f"{text(r3)!r} kept {kept(r3)}/{r3.usage.prompt_tokens}",
    )
    s = socket.create_connection(("127.0.0.1", port))
    q = json.dumps({"stream": True, "messages": [{"role": "user", "content": "X" + body * 4}]}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(q) + q)
    time.sleep(8)
    got = s.recv(65536)
    s.close()
    t = time.time()
    r = ask("はい", max_tokens=1)
    check("disconnect while reading", time.time() - t < 6 and b": read" in got, f"{time.time() - t:.2f} s")
    r4 = ask(
        ms
        + [
            {"role": "assistant", "content": text(r3)},
            {"role": "user", "content": "7番の倉庫の箱の数は?数字だけ答えてください。"},
        ],
        temperature=0,
        max_tokens=20,
    )
    check(
        "conversation survives", "4" in text(r4) and kept(r4) == r3.usage.total_tokens, f"{text(r4)!r} kept {kept(r4)}"
    )


if "test_" + mode not in globals():
    sys.exit(f"unknown test {mode}")
globals()["test_" + mode]()
print("FAILED" if bad else "all passed", bad)
sys.exit(bad > 0)
