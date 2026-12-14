"""
정책별 문장 정확도 평가용: 각 정책이 사건마다 실제로 호출했을 프레임을 VLM에 넣어 문장을 받는다.

- 입력: 녹화 세션 폴더들 (각각 video.mp4, gt.csv, eval/triggers.csv 필요 = eval_policies.py 실행 결과)
- 사건마다 eval_policies.py와 같은 규칙으로 '대응 호출'을 찾는다
  (사건 시각 이후, 12초 안이면서 다음 사건 전인 첫 호출)
- 대응 호출 프레임만 llama-server에 보낸다 (같은 프레임은 한 번만). 프롬프트/길이는 timeline.py 최종 설정과 동일
- 결과: ~/edge-vlm/policy_captions/<시각>/captions.csv + 프레임 사진

사용 (llama-server가 127.0.0.1:8080에서 실행 중이어야 함):
  $PY caption_policies.py ~/edge-vlm/sessions/S1 ~/edge-vlm/sessions/S2 ~/edge-vlm/sessions/S3
  (안정 대기 실험) --policies semantic@0.5 --offsets 2,4 : 호출 시점 2초, 4초 뒤 프레임을 보냄
"""
import argparse
import base64
import csv
import json
import os
import re
import time
import urllib.request

import cv2

p = argparse.ArgumentParser()
p.add_argument("sessions", nargs="+")
p.add_argument("--policies", default="periodic,pixel@5,pixel_to@5,semantic@0.5")
p.add_argument("--window", type=float, default=12.0)
p.add_argument("--offsets", default="0", help="호출 시각 뒤 몇 초 후의 프레임을 보낼지, 쉼표로 여러 개 (예: 2,4)")
p.add_argument("--prompt", default="Describe what is happening in this image in one short sentence of at most 15 words.")
p.add_argument("--max-tokens", type=int, default=30)
p.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
args = p.parse_args()
POL = args.policies.split(",")
OFFS = [float(x) for x in args.offsets.split(",")]

OUT = os.path.expanduser(time.strftime("~/edge-vlm/policy_captions/%Y%m%d_%H%M%S"))
os.makedirs(OUT, exist_ok=True)


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def caption(frame):
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()}},
        {"type": "text", "text": args.prompt}]}],
        "max_tokens": args.max_tokens, "temperature": 0, "cache_prompt": False}
    req = urllib.request.Request(args.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                text = json.load(r)["choices"][0]["message"]["content"].strip().replace("\n", " ")
            m = re.search(r"^(.+?[.!?])(\s|$)", text)          # timeline.py와 같이 첫 문장만
            return m.group(1) if m else text + "..."
        except Exception as e:
            print(f"    retry ({e})")
            time.sleep(2)
    return "[ERROR]"


rows = []
total_calls = 0
for S in args.sessions:
    S = os.path.expanduser(S.rstrip("/"))
    name = os.path.basename(S)
    gt = [(int(r["event"]), float(r["t_sec"]), r["kind"], r["instruction"]) for r in load(os.path.join(S, "gt.csv"))]
    ftimes = [float(r["t_sec"]) for r in load(os.path.join(S, "frames.csv"))]
    trig = {}
    for r in load(os.path.join(S, "eval", "triggers.csv")):
        trig.setdefault(r["policy"], []).append((int(r["frame"]), float(r["t_sec"])))
    missing = [x for x in POL if x not in trig]
    if missing:
        print(f"[warn] {name}: triggers.csv에 없는 정책 {missing} (eval_policies.py를 --diff-th 5 --sem-th 0.5 포함해 다시 실행)")

    # 사건별 대응 호출 찾기 (eval_policies.py score()와 같은 규칙)
    match = []
    for pol in POL:
        times = trig.get(pol, [])
        used = set()
        for i, (eid, te, kind, ins) in enumerate(gt):
            t_next = gt[i + 1][1] if i + 1 < len(gt) else 1e9
            hit = next((j for j, (_, tt) in enumerate(times)
                        if j not in used and te <= tt < min(te + args.window, t_next)), None)
            if hit is not None:
                used.add(hit)
            for off in OFFS:
                h = None
                if hit is not None:
                    k0, t0 = times[hit]
                    k = next((i for i in range(k0, len(ftimes)) if ftimes[i] >= t0 + off), len(ftimes) - 1)
                    h = (k, ftimes[k])
                match.append((eid, te, kind, ins, pol if off == 0 else f"{pol}+{off:g}s", h))

    need = sorted({m[5][0] for m in match if m[5] is not None})
    print(f"\n== {name}: 사건 {len(gt)}개, 정책 {len(POL)}개 × 지연 {len(OFFS)}개 → VLM 호출 {len(need)}회 (중복 프레임 제외)")
    frames, cap, k = {}, cv2.VideoCapture(os.path.join(S, "video.mp4")), 0
    while need and k <= need[-1]:
        ok, fr = cap.read()
        if not ok:
            break
        if k in need:
            frames[k] = fr
        k += 1
    cap.release()

    caps = {}
    for k in sorted(frames):
        t0 = time.time()
        caps[k] = caption(frames[k])
        cv2.imwrite(os.path.join(OUT, f"{name}_f{k:05d}.jpg"), frames[k])
        total_calls += 1
        print(f"  frame {k:5d}: {caps[k]}  ({time.time() - t0:.1f}s)", flush=True)

    for eid, te, kind, ins, pol, hit in match:
        rows.append({"session": name, "event": eid, "kind": kind, "instruction": ins, "policy": pol,
                     "call_t": "" if hit is None else f"{hit[1]:.1f}",
                     "delay_s": "" if hit is None else f"{hit[1] - te:.1f}",
                     "frame_file": "" if hit is None else f"{name}_f{hit[0]:05d}.jpg",
                     "caption": "(missed)" if hit is None else caps.get(hit[0], "[no frame]"),
                     "judge": ""})

with open(os.path.join(OUT, "captions.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\n========== 사건별 문장 (정책별) ==========")
for r in rows:
    print(f"{r['session']} E{r['event']} {r['policy']:<13} {r['delay_s']:>5}s | {r['caption']}")
print(f"\nVLM 호출 {total_calls}회. saved: {OUT}")
