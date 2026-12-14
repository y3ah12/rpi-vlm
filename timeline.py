"""
Edge VLM 실시간 타임라인 (Raspberry Pi 5 + llama-server)

장면 변화를 판단해 필요할 때만 VLM(llama-server)을 호출하고, 설명을 타임라인 로그로 남김.
  - 호출 판단(기본): MobileNetV2 의미 특징 거리 (실험 5 결과, 기준 0.5)
  - 선택: 픽셀 변화(pixel) / 픽셀 + 최대 대기(pixel_timeout)

입력
  카메라(기본)             : python timeline.py
  녹화 영상(실시간 재생)    : python timeline.py --video ~/edge-vlm/sessions/<세션>
    - 녹화 시각대로 실시간 속도로 재생하며 실제 VLM을 호출 (추가 녹화 불필요)
    - 세션에 gt.csv가 있으면 정답 사건과 비교해 검출/지연도 계산

화면: SSH에서 파이 화면에 띄우려면 앞에 DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority 를 붙임. --no-display로 끌 수 있음.
결과: ~/edge-vlm/logs/run_<시각>/ 에 timeline.csv, summary.json, screen.mp4, frames/
종료: q 또는 Ctrl+C (녹화 영상은 끝나면 자동 종료)

먼저 llama-server를 켜 둘 것:
  ~/llama.cpp/build/bin/llama-server -hf ggml-org/SmolVLM2-256M-Video-Instruct-GGUF \
    --image-max-tokens 64 --host 127.0.0.1 --port 8080 -t 4 -c 4096
"""
import argparse
import base64
import csv
import datetime
import json
import os
import re
import textwrap
import threading
import time
import urllib.request

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--video", help="녹화 세션 폴더 (video.mp4, frames.csv). 없으면 카메라")
p.add_argument("--policy", default="semantic", choices=["semantic", "pixel", "pixel_timeout"])
p.add_argument("--sem-th", type=float, default=0.3)
p.add_argument("--sem-every", type=int, default=5)
p.add_argument("--sem-confirm", type=int, default=2)
p.add_argument("--diff-th", type=float, default=5.0)
p.add_argument("--stable-th", type=float, default=4.0)
p.add_argument("--stable-sec", type=float, default=1.0)
p.add_argument("--max-wait", type=float, default=5.0)
p.add_argument("--capture-delay", type=float, default=4.0,
               help="변화 감지 후 이 시간(초)만큼 기다렸다가 그때 장면을 VLM에 보냄 (손이 빠진 장면을 찍기 위함)")
p.add_argument("--window", type=float, default=12.0, help="정답 비교 시 사건 후 이 시간 안의 호출을 검출로 인정")
p.add_argument("--model", default=os.path.expanduser("~/edge-vlm/models/mobilenet_v2_1.0_224.tflite"))
p.add_argument("--server", default="http://127.0.0.1:8080/v1/chat/completions")
p.add_argument("--prompt", default="Describe what is happening in this image in one short sentence of at most 15 words.")
p.add_argument("--max-tokens", type=int, default=30, help="VLM 설명 최대 길이(토큰)")
p.add_argument("--no-display", action="store_true")
p.add_argument("--no-record", action="store_true")
args = p.parse_args()

STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = os.path.expanduser(f"~/edge-vlm/logs/run_{STAMP}")
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
WIN = "Edge VLM Timeline"
SHOW = 3


# ---------------- 입력 ----------------
class CameraSource:
    def __init__(self):
        self.cap = self._open()
        self.t0 = time.time()
        for _ in range(10):
            self.cap.read()

    @staticmethod
    def _open():
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def read(self):
        for attempt in range(6):
            ok, f = self.cap.read()
            if ok:
                return f, time.time() - self.t0
            if attempt % 3 == 2:
                self.cap.release(); time.sleep(1); self.cap = self._open()
        return None, None

    def release(self):
        self.cap.release()


class VideoSource:
    """녹화 영상을 녹화 당시 시각대로 실시간 재생"""
    def __init__(self, session):
        self.cap = cv2.VideoCapture(os.path.join(session, "video.mp4"))
        with open(os.path.join(session, "frames.csv")) as f:
            self.times = [float(r["t_sec"]) for r in csv.DictReader(f)]
        self.k = 0
        self.t0 = time.time()
        self.lag = 0.0

    def read(self):
        ok, f = self.cap.read()
        if not ok or self.k >= len(self.times):
            return None, None
        t = self.times[self.k]
        self.k += 1
        wait = self.t0 + t - time.time()
        if wait > 0:
            time.sleep(wait)
        else:
            self.lag = max(self.lag, -wait)
        return f, t

    def release(self):
        self.cap.release()


# ---------------- 장면 판단 ----------------
def norm_bgr(frame):
    f = frame.astype(np.float32)
    m = f.reshape(-1, 3).mean(0) + 1e-6
    f = f * (m.mean() / m)
    return np.clip(f * (128.0 / (f.mean() + 1e-6)), 0, 255).astype(np.uint8)


class Embedder:
    def __init__(self, path):
        try:
            import tflite_runtime.interpreter as tfl
        except ImportError:
            from ai_edge_litert import interpreter as tfl
        self.it = tfl.Interpreter(model_path=path, num_threads=2)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.size = tuple(int(v) for v in self.inp["shape"][1:3])
        self.ms = []

    def __call__(self, frame):
        x = cv2.resize(cv2.cvtColor(norm_bgr(frame), cv2.COLOR_BGR2RGB), self.size[::-1])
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
    g = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120)), (5, 5), 0)
    gf = g.astype(np.float32)
    return np.clip(gf * (128.0 / (gf.mean() + 1e-6)), 0, 255).astype(np.uint8)


def gdiff(a, b):
    return float(np.mean(cv2.absdiff(a, b)))


class SemanticTrigger:
    def __init__(self):
        self.emb = Embedder(args.model)
        self.ref = None
        self.over = 0
        self.k = 0
        self.change_start = None
        self.score = 0.0

    def update(self, frame, t, busy):
        """호출해야 하면 (사건 시작 시각) 반환"""
        self.k += 1
        if self.ref is None:
            self.ref = self.emb(frame)
            return t
        if self.k % args.sem_every:
            return None
        e = self.emb(frame)
        self.score = 1 - float(np.dot(e, self.ref))
        if self.score > args.sem_th:
            self.over += 1
            self.change_start = self.change_start if self.change_start is not None else t
        else:
            self.over, self.change_start = 0, None
        if self.over >= args.sem_confirm and not busy:
            start, self.ref, self.over, self.change_start = self.change_start, e, 0, None
            return start
        return None


class PixelTrigger:
    def __init__(self, timeout):
        self.timeout = timeout
        self.ref = self.prev = None
        self.change_start = self.stable_since = None
        self.score = 0.0

    def update(self, frame, t, busy):
        g = small_gray(frame)
        motion = gdiff(g, self.prev) if self.prev is not None else 0.0
        self.prev = g
        if self.ref is None:
            self.ref = g
            return t
        self.score = gdiff(g, self.ref)
        if self.score > args.diff_th:
            self.change_start = self.change_start if self.change_start is not None else t
            self.stable_since = (self.stable_since if self.stable_since is not None else t) \
                if motion < args.stable_th else None
            fire = self.stable_since is not None and t - self.stable_since >= args.stable_sec
            if self.timeout and t - self.change_start >= args.max_wait:
                fire = True
            if fire and not busy:
                start = self.change_start
                self.ref, self.change_start, self.stable_since = g, None, None
                return start
        else:
            self.change_start = self.stable_since = None
        return None


# ---------------- VLM 호출 (백그라운드) ----------------
lock = threading.Lock()
state = {"busy": False, "waiting": False, "entries": [], "rows": [], "errors": 0}
csv_f = open(os.path.join(OUT, "timeline.csv"), "w", newline="", encoding="utf-8")
writer = csv.writer(csv_f)
writer.writerow(["t_event_s", "t_detect_s", "t_sent_s", "t_logged_s", "event_to_log_s", "score",
                 "prompt_ms", "predicted_ms", "request_ms", "text"])


def ask_vlm(frame):
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()}},
        {"type": "text", "text": args.prompt}]}],
        "max_tokens": args.max_tokens, "temperature": 0, "cache_prompt": False}
    req = urllib.request.Request(args.server, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        res = json.load(r)
    tm = res.get("timings", {})
    text = res["choices"][0]["message"]["content"].strip().replace("\n", " ")
    m = re.search(r"^(.+?[.!?])(\s|$)", text)          # 첫 문장만 남김 (가독성)
    text = m.group(1) if m else text.rstrip(" ,") + "..."
    return (text,
            tm.get("prompt_ms"), tm.get("predicted_ms"), (time.time() - t0) * 1000, len(jpg))


def worker(frame, t_event, t_detect, t_sent, score, clock):
    cv2.imwrite(os.path.join(OUT, "frames", f"{t_sent:07.2f}s.jpg"), frame)
    try:
        text, pms, gms, rms, nbytes = ask_vlm(frame)
        t_logged = clock()
        row = {"t_event": t_event, "t_detect": t_detect, "t_sent": t_sent, "t_logged": t_logged, "lat": t_logged - t_event,
               "score": score, "prompt_ms": pms, "predicted_ms": gms, "request_ms": rms,
               "text": text, "jpg_bytes": nbytes}
        with lock:
            state["rows"].append(row)
            state["entries"].append(f"[{t_logged:6.1f}s] {text}")
            writer.writerow([f"{t_event:.2f}", f"{t_detect:.2f}", f"{t_sent:.2f}", f"{t_logged:.2f}", f"{row['lat']:.2f}",
                             f"{score:.3f}", pms, gms, f"{rms:.0f}", text])
            csv_f.flush()
        print(f"[{t_logged:6.1f}s] (+{row['lat']:.1f}s, score {score:.2f}) {text}", flush=True)
    except Exception as e:
        with lock:
            state["errors"] += 1
        print("VLM error:", e, flush=True)
    finally:
        with lock:
            state["busy"] = False


# ---------------- 화면 ----------------
def draw(frame, t, score, n, fps):
    v = frame.copy()
    h, w = v.shape[:2]
    with lock:
        busy, calls, entries = state["busy"], len(state["rows"]), state["entries"][-SHOW:]
        waiting = state["waiting"]
    cv2.rectangle(v, (0, 0), (w, 26), (0, 0, 0), -1)
    th = args.sem_th if args.policy == "semantic" else args.diff_th
    cv2.putText(v, f"{args.policy} {score:.2f}/{th:g} | VLM {'waiting' if waiting else 'thinking' if busy else 'idle'} | "
                   f"calls {calls}/{n} | {fps:4.1f} fps | t {t:5.1f}s",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255) if busy else (180, 255, 180), 1, cv2.LINE_AA)
    lines = [l for e in entries for l in textwrap.wrap(e, 78)[:2]]
    if lines:
        bh = 10 + 18 * len(lines)
        ov = v.copy()
        cv2.rectangle(ov, (0, h - bh), (w, h), (0, 0, 0), -1)
        v = cv2.addWeighted(ov, 0.6, v, 0.4, 0)
        for i, l in enumerate(lines):
            cv2.putText(v, l, (8, h - bh + 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return v


# ---------------- 메인 ----------------
def main():
    src = VideoSource(os.path.expanduser(args.video)) if args.video else CameraSource()
    trig = SemanticTrigger() if args.policy == "semantic" else PixelTrigger(args.policy == "pixel_timeout")
    clock = (lambda: time.time() - src.t0)
    display = not args.no_display
    if display:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    video, n, fps, fc, tf = None, 0, 0.0, 0, time.time()
    pending = None                          # (사건 시작, 감지 시각, 점수): 촬영 대기 중
    print(f"policy: {args.policy} | input: {args.video or 'camera'} | out: {OUT}", flush=True)
    try:
        while True:
            frame, t = src.read()
            if frame is None:
                break
            n += 1
            with lock:
                busy = state["busy"]
            t_event = trig.update(frame, t, busy)
            if t_event is not None:
                with lock:
                    state["busy"] = True
                if args.capture_delay > 0:          # 감지만 하고, 장면이 안정되도록 기다렸다 촬영
                    pending = (t_event, t, trig.score)
                    with lock:
                        state["waiting"] = True
                else:
                    threading.Thread(target=worker, args=(frame.copy(), t_event, t, t, trig.score, clock),
                                     daemon=True).start()
            elif pending is not None and t - pending[1] >= args.capture_delay:
                if isinstance(trig, SemanticTrigger):   # 기준 장면 = 실제로 VLM에 보낸 장면
                    trig.ref = trig.emb(frame)
                else:
                    trig.ref = small_gray(frame)
                with lock:
                    state["waiting"] = False
                threading.Thread(target=worker, args=(frame.copy(), pending[0], pending[1], t, pending[2], clock),
                                 daemon=True).start()
                pending = None
            fc += 1
            if time.time() - tf >= 1:
                fps, fc, tf = fc / (time.time() - tf), 0, time.time()
            if display or not args.no_record:
                view = draw(frame, t, trig.score, n, fps)
                if not args.no_record:
                    if video is None:
                        hh, ww = view.shape[:2]
                        video = cv2.VideoWriter(os.path.join(OUT, "screen.mp4"),
                                                cv2.VideoWriter_fourcc(*"mp4v"), 15, (ww, hh))
                    video.write(view)
                if display:
                    cv2.imshow(WIN, view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        duration = clock()
        src.release()
        if video is not None:
            video.release()
        if display:
            cv2.destroyAllWindows()
        for _ in range(60):                 # 진행 중인 VLM 응답 대기
            with lock:
                if not state["busy"]:
                    break
            time.sleep(1)
        csv_f.close()
        summarize(duration, n, trig, src)


def summarize(duration, n, trig, src):
    rows = state["rows"]
    mean = lambda xs: round(float(np.mean(xs)), 1) if xs else None
    s = {
        "policy": args.policy,
        "threshold": args.sem_th if args.policy == "semantic" else args.diff_th,
        "capture_delay_s": args.capture_delay,
        "input": args.video or "camera",
        "duration_s": round(duration, 1),
        "frames": n,
        "vlm_calls": len(rows),
        "vlm_errors": state["errors"],
        "call_ratio_percent": round(100 * len(rows) / n, 3) if n else None,
        "avg_event_to_log_s": mean([r["lat"] for r in rows]),
        "avg_prompt_ms": mean([r["prompt_ms"] for r in rows if r["prompt_ms"] is not None]),
        "avg_predicted_ms": mean([r["predicted_ms"] for r in rows if r["predicted_ms"] is not None]),
        "avg_request_ms": mean([r["request_ms"] for r in rows]),
        "text_bytes": sum(len(r["text"].encode()) for r in rows),
        "video_bytes_estimate": int((np.mean([r["jpg_bytes"] for r in rows]) if rows else 0) * n),
    }
    if isinstance(trig, SemanticTrigger) and trig.emb.ms:
        s["mobilenet_ms"] = mean(trig.emb.ms)
    if isinstance(src, VideoSource):
        s["replay_max_lag_s"] = round(src.lag, 2)
    if s["text_bytes"]:
        s["data_reduction_x"] = round(s["video_bytes_estimate"] / s["text_bytes"])

    gt_path = os.path.join(os.path.expanduser(args.video), "gt.csv") if args.video else None
    if gt_path and os.path.exists(gt_path):
        with open(gt_path) as f:
            gt = [(int(r["event"]), float(r["t_sec"]), r["kind"]) for r in csv.DictReader(f)]
        sent = [r["t_detect"] for r in rows]       # 검출 여부는 감지 시각 기준 (실험 5와 동일)
        used, per = set(), []
        for i, (eid, te, kind) in enumerate(gt):
            t_next = gt[i + 1][1] if i + 1 < len(gt) else 1e9
            j = next((j for j, tt in enumerate(sent) if j not in used and te <= tt < min(te + args.window, t_next)), None)
            if j is not None:
                used.add(j)
            per.append({"event": eid, "kind": kind,
                        "detect_delay_s": None if j is None else round(sent[j] - te, 1),
                        "call_delay_s": None if j is None else round(rows[j]["t_sent"] - te, 1),
                        "log_delay_s": None if j is None else round(rows[j]["t_logged"] - te, 1),
                        "text": None if j is None else rows[j]["text"]})
        s["gt_detected"] = f"{sum(p['call_delay_s'] is not None for p in per)}/{len(gt)}"
        s["per_event"] = per

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(s, f, indent=2, ensure_ascii=False)
    print("\n===== summary =====")
    for k, v in s.items():
        if k != "per_event":
            print(f"{k}: {v}")
    for pe in s.get("per_event", []):
        d = "-" if pe["call_delay_s"] is None else f"call +{pe['call_delay_s']}s, log +{pe['log_delay_s']}s"
        print(f"  E{pe['event']} {pe['kind']:<10} {d:<26} {pe['text'] or ''}")
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()
