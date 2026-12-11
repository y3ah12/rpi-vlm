"""
VLM 호출 정책 비교 (녹화된 시나리오 영상을 같은 조건으로 재생)

정책
  periodic          : 일정 주기마다 호출
  pixel@TH          : 픽셀 변화 + 화면 정지 1초 후 호출 (timeline.py와 같은 규칙)
  pixel_to@TH       : pixel + 변화 후 MAX_WAIT초가 지나도 안 멈추면 강제 호출
  semantic@TH       : MobileNetV2 특징 벡터의 코사인 거리로 '장면 내용 변화'를 판단해 호출

모든 정책에 VLM 처리 시간(--vlm-busy 초) 동안은 새 호출을 못 하는 제약을 똑같이 적용.
정답 사건(gt.csv)과 비교해 검출/놓침/불필요 호출/지연을 계산.

전처리(영상 디코딩, 밝기 보정, 손떨림 보정, MobileNet)는 한 번만 하고 eval/cache_*.npz에 저장.
같은 옵션으로 다시 실행하면 캐시를 읽어 몇 초 안에 끝남.

예:
  PY=~/camera_test/.venv311/bin/python
  $PY eval_policies.py ~/edge-vlm/sessions/<세션> --norm --stabilize --diff-th 3,5,8,12 --sem-th 0.3,0.5,0.7
  (옵션) --show-triggers : 정책별 호출 시각 출력
  (옵션) --save-frames   : 호출 시점 사진 저장
  (옵션) --vlm           : 호출 장면을 llama-server(127.0.0.1:8080)로 설명 (기준값 첫 번째 설정만)
"""
import argparse
import base64
import csv
import json
import os
import time
import urllib.request

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("session")
p.add_argument("--model", default=os.path.expanduser("~/edge-vlm/models/mobilenet_v2_1.0_224.tflite"))
p.add_argument("--vlm-busy", type=float, default=7.0, help="VLM 1회 처리 시간(초); 이 동안 새 호출 불가")
p.add_argument("--window", type=float, default=12.0, help="사건 발생 후 이 시간 안의 호출을 '검출'로 인정")
p.add_argument("--period", type=float, default=10.0)
p.add_argument("--diff-th", default="12", help="픽셀 기준값, 쉼표로 여러 개 (예: 3,5,8,12)")
p.add_argument("--stable-th", type=float, default=4.0)
p.add_argument("--stable-sec", type=float, default=1.0)
p.add_argument("--max-wait", type=float, default=5.0)
p.add_argument("--sem-every", type=int, default=5, help="몇 프레임마다 특징 벡터를 계산할지")
p.add_argument("--sem-th", default="auto", help="의미 기준값, 쉼표로 여러 개 또는 auto")
p.add_argument("--sem-confirm", type=int, default=2, help="기준을 연속 몇 번 넘어야 호출할지")
p.add_argument("--sem-smooth", type=int, default=1, help="최근 몇 개 특징 벡터를 평균해 비교할지")
p.add_argument("--norm", action="store_true", help="자동 노출(전체 밝기) 변화 보정")
p.add_argument("--stabilize", action="store_true", help="손떨림 보정: 모든 프레임을 첫 장면에 정렬 (1회 계산)")
p.add_argument("--start", type=float, default=0.0, help="이 시각(초) 이전 프레임은 무시")
p.add_argument("--show-triggers", action="store_true")
p.add_argument("--save-frames", action="store_true")
p.add_argument("--vlm", action="store_true")
p.add_argument("--no-cache", action="store_true")
args = p.parse_args()

S = os.path.expanduser(args.session)
OUT = os.path.join(S, "eval")
os.makedirs(OUT, exist_ok=True)
DIFF_THS = [float(x) for x in args.diff_th.split(",")]


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


ftimes_all = [float(r["t_sec"]) for r in load_csv(os.path.join(S, "frames.csv"))]
gt = [(int(r["event"]), float(r["t_sec"]), r["kind"], r["instruction"])
      for r in load_csv(os.path.join(S, "gt.csv"))]


# ---------------- 전처리 (1회) ----------------
class Embedder:
    def __init__(self, path):
        try:
            import tflite_runtime.interpreter as tfl
        except ImportError:
            from ai_edge_litert import interpreter as tfl
        self.it = tfl.Interpreter(model_path=path, num_threads=4)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.size = tuple(int(v) for v in self.inp["shape"][1:3])
        self.ms = []

    def __call__(self, frame):
        if args.norm:                       # 화이트밸런스(gray-world) + 밝기 보정
            f = frame.astype(np.float32)
            m = f.reshape(-1, 3).mean(0) + 1e-6
            f = f * (m.mean() / m)
            f = f * (128.0 / (f.mean() + 1e-6))
            frame = np.clip(f, 0, 255).astype(np.uint8)
        x = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), self.size[::-1])
        x = x.astype(np.uint8) if self.inp["dtype"] == np.uint8 else x.astype(np.float32) / 127.5 - 1.0
        t0 = time.time()
        self.it.set_tensor(self.inp["index"], x[None])
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"]).reshape(-1).astype(np.float32)
        self.ms.append((time.time() - t0) * 1000)
        if self.out["dtype"] == np.uint8:
            sc, zp = self.out["quantization"]
            y = (y - zp) * sc
        return y / (np.linalg.norm(y) + 1e-8)


def small_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(cv2.resize(g, (160, 120)), (5, 5), 0)
    if args.norm:                           # 자동 노출(전체 밝기 배율) 변화 제거
        gf = g.astype(np.float32)
        g = np.clip(gf * (128.0 / (gf.mean() + 1e-6)), 0, 255).astype(np.uint8)
    return g


ECC_CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)


def stabilize_all(grays, k0):
    """모든 프레임을 k0번째 프레임(기준)에 정렬. 직전 프레임의 변환을 초기값으로 써서 빠르게 수렴."""
    anchor = grays[k0].astype(np.float32)
    h, w = anchor.shape
    warp = np.eye(2, 3, dtype=np.float32)
    out, fails = list(grays), 0
    t0 = time.time()
    for k in range(k0, len(grays)):
        try:
            _, warp_new = cv2.findTransformECC(anchor, grays[k].astype(np.float32), warp.copy(),
                                               cv2.MOTION_EUCLIDEAN, ECC_CRIT, None, 1)
            warp = warp_new
        except cv2.error:
            fails += 1                      # 실패 시 직전 변환 유지
        out[k] = cv2.warpAffine(grays[k], warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
    print(f"stabilized {len(grays) - k0} frames in {time.time() - t0:.1f} s (ECC failures {fails})")
    return out


have_model = os.path.exists(args.model)
cache = os.path.join(OUT, f"cache_norm{int(args.norm)}_stab{int(args.stabilize)}_start{args.start:g}"
                          f"_every{args.sem_every}_model{int(have_model)}.npz")
if os.path.exists(cache) and not args.no_cache:
    z = np.load(cache)
    grays = list(z["grays"])
    sems = {int(k): v for k, v in zip(z["sem_keys"], z["sem_vals"])}
    mobilenet_ms = float(z["mobilenet_ms"])
    print(f"cache loaded: {os.path.basename(cache)}")
else:
    emb = Embedder(args.model) if have_model else None
    if emb is None:
        print(f"[warn] model not found: {args.model} -> semantic policy skipped")
    t0 = time.time()
    cap = cv2.VideoCapture(os.path.join(S, "video.mp4"))
    grays, sems, i = [], {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        grays.append(small_gray(frame))
        if emb is not None and i % args.sem_every == 0:
            sems[i] = emb(frame)
        i += 1
    cap.release()
    print(f"decoded {len(grays)} frames in {time.time() - t0:.1f} s")
    if args.stabilize:
        k0 = next(k for k, t in enumerate(ftimes_all[:len(grays)]) if t >= args.start)
        grays = stabilize_all(grays, k0)
    mobilenet_ms = float(np.mean(emb.ms)) if emb is not None and emb.ms else 0.0
    ks = sorted(sems)
    np.savez_compressed(cache, grays=np.array(grays), sem_keys=np.array(ks, dtype=np.int64),
                        sem_vals=np.array([sems[k] for k in ks]) if ks else np.zeros((0, 1)),
                        mobilenet_ms=mobilenet_ms)

n = min(len(grays), len(ftimes_all))
grays, ftimes = grays[:n], ftimes_all[:n]
sems = {k: v for k, v in sems.items() if k < n}
print(f"frames: {n}, duration {ftimes[-1]:.1f} s")

M = 12 if args.stabilize else 0             # 정렬 시 생기는 가장자리 제외


def d(a, b):
    if M:
        a, b = a[M:-M, M:-M], b[M:-M, M:-M]
    return float(np.mean(cv2.absdiff(a, b)))


# 프레임 간 움직임은 기준값과 무관하므로 미리 계산
motion = [0.0] + [d(grays[k], grays[k - 1]) for k in range(1, n)]


# ---------------- 정책 시뮬레이션 ----------------
def sim_periodic():
    trig, last, busy = [], -1e9, 0
    for k, t in enumerate(ftimes):
        if t < args.start:
            continue
        if t >= busy and t - last >= args.period:
            trig.append(k); last = t; busy = t + args.vlm_busy
    return trig


def sim_pixel(th, timeout):
    trig, ref, busy = [], None, 0
    change_start = stable_since = None
    for k, t in enumerate(ftimes):
        if t < args.start:
            continue
        g = grays[k]
        if ref is None:
            trig.append(k); ref = g; busy = t + args.vlm_busy
            continue
        if d(g, ref) > th:
            change_start = change_start if change_start is not None else t
            stable = motion[k] < args.stable_th
            stable_since = (stable_since if stable_since is not None else t) if stable else None
            fire = stable_since is not None and t - stable_since >= args.stable_sec
            if timeout and t - change_start >= args.max_wait:
                fire = True
            if fire and t >= busy:
                trig.append(k); ref = g; busy = t + args.vlm_busy
                change_start = stable_since = None
        else:
            change_start = stable_since = None
    return trig


def sim_semantic(th):
    trig, ref, busy, over, recent = [], None, 0, 0, []
    for k in sorted(sems):
        t = ftimes[k]
        if t < args.start:
            continue
        recent = (recent + [sems[k]])[-args.sem_smooth:]
        cur = np.mean(recent, axis=0)
        cur = cur / (np.linalg.norm(cur) + 1e-8)
        if ref is None:
            trig.append(k); ref = cur; busy = t + args.vlm_busy
            continue
        over = over + 1 if 1 - float(np.dot(cur, ref)) > th else 0
        if over >= args.sem_confirm and t >= busy:
            trig.append(k); ref = cur; busy = t + args.vlm_busy; over = 0
    return trig


# ---------------- 채점 ----------------
def score(trig):
    times = [ftimes[k] for k in trig]
    used, rows = set(), []
    for idx, (eid, te, kind, _) in enumerate(gt):
        t_next = gt[idx + 1][1] if idx + 1 < len(gt) else 1e9
        hit = next((j for j, tt in enumerate(times)
                    if j not in used and te <= tt < min(te + args.window, t_next)), None)
        if hit is not None:
            used.add(hit)
        rows.append((eid, kind, None if hit is None else times[hit] - te))
    first_event = gt[0][1] if gt else float("inf")
    before = [j for j, tt in enumerate(times) if tt < first_event]
    initial = before[:1] if not gt else before
    extra = [j for j in range(len(times)) if j not in used and j not in initial]
    det = [r for r in rows if r[2] is not None]
    return {
        "calls": len(times),
        "detected": len(det),
        "missed": len(rows) - len(det),
        "detected_discrete": sum(1 for r in det if r[1] == "discrete"),
        "detected_continuous": sum(1 for r in det if r[1] == "continuous"),
        "extra_calls": len(extra),
        "mean_delay_s": round(float(np.mean([r[2] for r in det])), 1) if det else None,
        "per_event": rows,
        "trigger_times": [round(x, 1) for x in times],
    }


policies = {"periodic": sim_periodic()}
for th in DIFF_THS:
    policies[f"pixel@{th:g}"] = sim_pixel(th, timeout=False)
    policies[f"pixel_to@{th:g}"] = sim_pixel(th, timeout=True)

sem_ths = []
if sems:
    ks = sorted(sems)
    dists = [1 - float(np.dot(sems[a], sems[b])) for a, b in zip(ks[:-1], ks[1:])]
    with open(os.path.join(OUT, "semantic_distance.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_sec", "dist_to_prev"])
        for k, dv in zip(ks[1:], dists):
            w.writerow([f"{ftimes[k]:.2f}", f"{dv:.4f}"])
    if args.sem_th == "auto":
        med = float(np.median(dists)); mad = float(np.median(np.abs(np.array(dists) - med)))
        sem_ths = [max(med + 6 * mad, 0.05)]
    else:
        sem_ths = [float(x) for x in args.sem_th.split(",")]
    for th in sem_ths:
        policies[f"semantic@{th:g}"] = sim_semantic(th)

results = {name: score(tr) for name, tr in policies.items()}

# ---------------- 출력 ----------------
print(f"\nGT events: {len(gt)} (discrete {sum(g[2] == 'discrete' for g in gt)}, "
      f"continuous {sum(g[2] == 'continuous' for g in gt)}) | VLM busy {args.vlm_busy}s | window {args.window}s"
      f" | norm {args.norm} | stabilize {args.stabilize}")
if sems:
    print(f"MobileNetV2 {mobilenet_ms:.1f} ms/frame (every {args.sem_every} frames)")
W = max(len(k) for k in results) + 1
hdr = f"{'policy':<{W}}| calls | detected | discrete | continuous | missed | extra | mean delay"
print(hdr + "\n" + "-" * len(hdr))
for name, r in results.items():
    print(f"{name:<{W}}| {r['calls']:>5} | {r['detected']:>4}/{len(gt):<3} | {r['detected_discrete']:>8} | "
          f"{r['detected_continuous']:>10} | {r['missed']:>6} | {r['extra_calls']:>5} | "
          f"{'-' if r['mean_delay_s'] is None else str(r['mean_delay_s']) + ' s':>10}")
if gt:
    print("\nper-event delay (s, '-' = missed):  " + "  ".join(f"E{g[0]}({g[2][:4]})" for g in gt))
    for name, r in results.items():
        print(f"  {name:<{W}} " + "  ".join(f"{'-' if x[2] is None else f'{x[2]:.1f}':>10}" for x in r["per_event"]))
if args.show_triggers:
    print("\ntrigger times (s):  GT = " + ", ".join(f"E{g[0]}@{g[1]:.0f}" for g in gt))
    for name, r in results.items():
        print(f"  {name:<{W}} {r['trigger_times']}")

# ---------------- (옵션) 호출 시점 사진 / VLM 설명 ----------------
captions = {}
if args.save_frames or args.vlm:
    first = ["periodic", f"pixel@{DIFF_THS[0]:g}", f"pixel_to@{DIFF_THS[0]:g}"] + \
            ([f"semantic@{sem_ths[0]:g}"] if sem_ths else [])
    need = sorted({k for name in first for k in policies[name]})
    frames, cap, k = {}, cv2.VideoCapture(os.path.join(S, "video.mp4")), 0
    while need and k <= need[-1]:
        ok, fr = cap.read()
        if not ok:
            break
        if k in need:
            frames[k] = fr
            if args.save_frames:
                cv2.imwrite(os.path.join(OUT, f"f{k:05d}_{ftimes[min(k, n - 1)]:.1f}s.jpg"), fr)
        k += 1
    cap.release()
    if args.vlm:
        print("\ncaptioning triggered frames with llama-server ...")
        for k in sorted(frames):
            ok, jpg = cv2.imencode(".jpg", frames[k], [cv2.IMWRITE_JPEG_QUALITY, 85])
            body = {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()}},
                {"type": "text", "text": "Describe what is happening in this image in one short sentence."}]}],
                "max_tokens": 60, "temperature": 0, "cache_prompt": False}
            req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                captions[k] = json.load(r)["choices"][0]["message"]["content"].strip().replace("\n", " ")
            print(f"  {ftimes[min(k, n - 1)]:6.1f}s: {captions[k]}", flush=True)

with open(os.path.join(OUT, "triggers.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["policy", "frame", "t_sec", "caption"])
    for name, tr in policies.items():
        for k in tr:
            w.writerow([name, k, f"{ftimes[k]:.2f}", captions.get(k, "")])
summary = dict(results)
summary["_settings"] = dict(vars(args), semantic_thresholds=sem_ths, mobilenet_ms=round(mobilenet_ms, 1))
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"\nsaved: {OUT}")
