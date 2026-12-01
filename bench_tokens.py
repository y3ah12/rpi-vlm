"""
이미지 토큰 상한(--image-max-tokens)별 VLM 처리 시간 측정 (llama-server 사용)

- 설정마다 llama-server를 새로 띄우고(포트 8081), 같은 사진으로 워밍업 1회 + 측정 N회
- 서버가 돌려주는 timings로 '이미지+질문 처리(prompt_ms)'와 '글 생성(predicted_ms)'을 분리 측정
- 프롬프트 캐시를 끄고(cache_prompt=false) 매번 이미지를 새로 처리하게 함

사용법:
  ~/camera_test/.venv311/bin/python ~/edge-vlm/bench_tokens.py            # 기본: ~/fixed.jpg, 64/256/1024, 3회
  ~/camera_test/.venv311/bin/python ~/edge-vlm/bench_tokens.py 사진.jpg
"""
import base64
import csv
import datetime
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

SERVER_BIN = os.path.expanduser("~/llama.cpp/build/bin/llama-server")
MODEL = "ggml-org/SmolVLM2-256M-Video-Instruct-GGUF"
PORT = 8081
TOKENS = [64, 256, 1024]
REPEAT = 3
PROMPT = "Describe this image in one sentence."
IMAGE = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/fixed.jpg")

OUT_DIR = os.path.expanduser("~/edge-vlm/logs")
os.makedirs(OUT_DIR, exist_ok=True)
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
CSV_PATH = os.path.join(OUT_DIR, f"bench_tokens_{STAMP}.csv")
BASE = f"http://127.0.0.1:{PORT}"


def wait_ready(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def ask(b64):
    body = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": PROMPT},
            ],
        }],
        "max_tokens": 80,
        "temperature": 0,
        "cache_prompt": False,
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.load(r)
    wall = (time.time() - t0) * 1000
    tm = res.get("timings", {})
    return {
        "prompt_n": tm.get("prompt_n"),
        "prompt_ms": tm.get("prompt_ms"),
        "predicted_n": tm.get("predicted_n"),
        "predicted_ms": tm.get("predicted_ms"),
        "wall_ms": round(wall, 1),
        "text": res["choices"][0]["message"]["content"].strip().replace("\n", " "),
    }


def main():
    with open(IMAGE, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    print(f"image: {IMAGE}\nresults: {CSV_PATH}\n", flush=True)

    rows = []
    for T in TOKENS:
        print(f"===== image-max-tokens = {T}: starting server =====", flush=True)
        log = open(os.path.join(OUT_DIR, f"bench_server_{T}_{STAMP}.log"), "w")
        proc = subprocess.Popen(
            [SERVER_BIN, "-hf", MODEL, "--image-max-tokens", str(T),
             "--host", "127.0.0.1", "--port", str(PORT), "-t", "4", "-c", "4096", "-np", "1"],
            stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_ready():
                print("server did not start; see log", flush=True)
                continue
            ask(b64)  # 워밍업 (기록 안 함)
            for i in range(1, REPEAT + 1):
                r = ask(b64)
                r.update({"image_max_tokens": T, "run": i})
                rows.append(r)
                print(f"  run {i}: image+question {r['prompt_ms']:.0f} ms ({r['prompt_n']} tok) | "
                      f"text {r['predicted_ms']:.0f} ms ({r['predicted_n']} tok) | total {r['wall_ms']:.0f} ms",
                      flush=True)
            print(f"  answer: {rows[-1]['text']}\n", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_max_tokens", "run", "prompt_n", "prompt_ms",
                                          "predicted_n", "predicted_ms", "wall_ms", "text"])
        w.writeheader()
        w.writerows(rows)

    print("===== summary (mean ± stdev over runs) =====")
    print(f"{'tokens':>6} | {'prompt tok':>10} | {'image+question ms':>18} | {'text ms':>12} | {'total ms':>14} | image share")
    for T in TOKENS:
        rs = [r for r in rows if r["image_max_tokens"] == T]
        if not rs:
            continue
        def ms(key):
            xs = [r[key] for r in rs]
            sd = statistics.stdev(xs) if len(xs) > 1 else 0
            return statistics.mean(xs), sd
        p, ps = ms("prompt_ms")
        g, gs = ms("predicted_ms")
        t, ts = ms("wall_ms")
        print(f"{T:>6} | {rs[0]['prompt_n']:>10} | {p:>9.0f} ± {ps:<6.0f} | {g:>5.0f} ± {gs:<4.0f} | "
              f"{t:>6.0f} ± {ts:<5.0f} | {100 * p / (p + g):.0f}%")
    print(f"\nsaved: {CSV_PATH}")


if __name__ == "__main__":
    main()
