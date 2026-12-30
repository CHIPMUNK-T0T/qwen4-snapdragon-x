# 100トークン前後の新しい質問が、単独なら CPU、他の会話の生成中なら NPU で読まれるか (数はサーバーの記録で見る)
import sys, threading, time, random
from openai import OpenAI

c = OpenAI(base_url=f"http://127.0.0.1:{sys.argv[1]}/v1", api_key="x")
R = random.Random(5)
text = lambda n: (
    " ".join(R.choice(["river", "stone", "light", "paper", "seven", "green", "window", "quiet"]) for _ in range(n))
    + "\nReply with the word OK."
)
ask = lambda q, n: c.chat.completions.create(
    model="m", messages=[{"role": "user", "content": q}], max_tokens=n, temperature=0
)


def timed(name, n):
    t = time.time()
    r = ask(text(n), 4)
    print(f"{name}: {r.usage.prompt_tokens} tokens in {time.time() - t:.2f} s", flush=True)


timed("alone", 80)
timed("alone", 600)
w = threading.Thread(target=ask, args=("Write a long story about a lighthouse keeper.", 700))
w.start()
time.sleep(2)
timed("while another is written", 80)
w.join()
