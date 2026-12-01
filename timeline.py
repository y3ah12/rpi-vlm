"""
Edge VLM real-time timeline (Raspberry Pi 5 + USB camera + llama-server)

- 카메라 영상을 실시간으로 화면에 띄움
- 장면 변화를 감지하고, 화면이 안정되면 VLM(llama-server)에 프레임을 보냄
- VLM 설명을 타임라인 로그(CSV)로 저장하고 화면 하단에 표시
- 종료(q 또는 Ctrl+C) 시 측정 요약(summary JSON) 저장

실행 전: llama-server 가 127.0.0.1:8080 에서 실행 중이어야 함
"""
import base64
import csv
import datetime
import json
import os
import textwrap
import threading
import time
import urllib.request

import cv2
import numpy as np

# ---------------- 설정 ----------------
SERVER = "http://127.0.0.1:8080/v1/chat/completions"
PROMPT = "Describe what is happening in this image in one short sentence."
MAX_TOKENS = 60

DIFF_THRESH = 12.0    # 마지막으로 설명한 장면과의 평균 차이(0~255)가 이보다 크면 '장면 변화'
STABLE_THRESH = 4.0   # 연속 프레임 간 차이가 이보다 작으면 '화면이 멈춤(안정)'
STABLE_SEC = 1.0      # 변화 후 이 시간(초)만큼 안정되면 VLM 호출
SHOW_ENTRIES = 3      # 화면 하단에 보여줄 최근 로그 수
FULLSCREEN = True     # 파이 화면에 전체 화면으로 표시 (False면 일반 창)
WIN = "Edge VLM Timeline"
RECORD = True         # 화면(상태 바 + 타임라인 포함)을 mp4로 녹화
CAM_FPS = 15          # 카메라/녹화 프레임레이트

OUT_DIR = os.path.expanduser("~/edge-vlm/logs")
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
FRAME_DIR = os.path.join(OUT_DIR, f"frames_{STAMP}")   # VLM에 보낸 사진
os.makedirs(FRAME_DIR, exist_ok=True)
CSV_PATH = os.path.join(OUT_DIR, f"timeline_{STAMP}.csv")
SUMMARY_PATH = os.path.join(OUT_DIR, f"summary_{STAMP}.json")
VIDEO_PATH = os.path.join(OUT_DIR, f"screen_{STAMP}.mp4")


# ---------------- 카메라 ----------------
def open_cam():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def small_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (160, 120))
    return cv2.GaussianBlur(g, (5, 5), 0)


def diff(a, b):
    return float(np.mean(cv2.absdiff(a, b)))


# ---------------- VLM 호출 ----------------
def ask_vlm(frame):
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(jpg.tobytes()).decode()
    body = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": PROMPT},
            ],
        }],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        SERVER, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        res = json.load(r)
    wall_ms = (time.time() - t0) * 1000
    text = res["choices"][0]["message"]["content"].strip().replace("\n", " ")
    tm = res.get("timings", {})
    return {
        "text": text,
        "prompt_ms": tm.get("prompt_ms"),        # 이미지 + 질문 처리
        "predicted_ms": tm.get("predicted_ms"),  # 글 생성
        "predicted_n": tm.get("predicted_n"),    # 생성 토큰 수
        "wall_ms": wall_ms,
        "jpg_bytes": len(jpg),
    }


# ---------------- 공유 상태 ----------------
lock = threading.Lock()
state = {"busy": False, "entries": [], "calls": 0, "errors": 0}
stats = {"latency": [], "prompt_ms": [], "predicted_ms": [], "wall_ms": [],
         "text_bytes": 0, "jpg_bytes": []}

csv_file = open(CSV_PATH, "w", newline="", encoding="utf-8")
writer = csv.writer(csv_file)
writer.writerow(["time", "event_to_log_s", "scene_diff", "prompt_ms",
                 "predicted_ms", "predicted_n", "wall_ms", "text"])


def worker(frame, t_change, score):
    sent = datetime.datetime.now().strftime("%H%M%S")
    cv2.imwrite(os.path.join(FRAME_DIR, f"{sent}.jpg"), frame)   # VLM 입력 사진 보관
    try:
        r = ask_vlm(frame)
        t_log = time.time()
        latency = t_log - t_change
        clock = datetime.datetime.now().strftime("%H:%M:%S")
        with lock:
            state["entries"].append(f"[{clock}] {r['text']}")
            state["calls"] += 1
            stats["latency"].append(latency)
            stats["wall_ms"].append(r["wall_ms"])
            stats["jpg_bytes"].append(r["jpg_bytes"])
            stats["text_bytes"] += len(r["text"].encode())
            if r["prompt_ms"] is not None:
                stats["prompt_ms"].append(r["prompt_ms"])
            if r["predicted_ms"] is not None:
                stats["predicted_ms"].append(r["predicted_ms"])
            writer.writerow([clock, f"{latency:.2f}", f"{score:.1f}", r["prompt_ms"],
                             r["predicted_ms"], r["predicted_n"], f"{r['wall_ms']:.0f}", r["text"]])
            csv_file.flush()
        print(f"[{clock}] ({latency:.1f}s, diff {score:.1f}) {r['text']}", flush=True)
    except Exception as e:
        with lock:
            state["errors"] += 1
        print("VLM error:", e, flush=True)
    finally:
        with lock:
            state["busy"] = False


def trigger(frame, t_change, score):
    with lock:
        if state["busy"]:
            return False
        state["busy"] = True
    threading.Thread(target=worker, args=(frame.copy(), t_change, score), daemon=True).start()
    return True


# ---------------- 화면 표시 ----------------
def draw(frame, scene, n_frames, fps):
    view = frame.copy()
    h, w = view.shape[:2]
    with lock:
        busy, calls = state["busy"], state["calls"]
        entries = state["entries"][-SHOW_ENTRIES:]

    # 상단 상태 바
    cv2.rectangle(view, (0, 0), (w, 26), (0, 0, 0), -1)
    status = f"VLM: {'thinking...' if busy else 'idle'} | diff {scene:4.1f} | calls {calls}/{n_frames} frames | {fps:4.1f} fps"
    cv2.putText(view, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 200, 255) if busy else (180, 255, 180), 1, cv2.LINE_AA)

    # 하단 타임라인
    lines = []
    for e in entries:
        lines += textwrap.wrap(e, 78)[:2]
    if lines:
        box_h = 10 + 18 * len(lines)
        overlay = view.copy()
        cv2.rectangle(overlay, (0, h - box_h), (w, h), (0, 0, 0), -1)
        view = cv2.addWeighted(overlay, 0.6, view, 0.4, 0)
        for i, line in enumerate(lines):
            cv2.putText(view, line, (8, h - box_h + 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return view


# ---------------- 창 관리 ----------------
def make_window():
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    if FULLSCREEN:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def window_closed():
    try:
        return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# ---------------- 메인 루프 ----------------
def main():
    make_window()
    cap = open_cam()
    ref = prev = None
    change_start = stable_since = None
    n_frames, fails = 0, 0
    scene, fps, t_fps, fps_count = 0.0, 0.0, time.time(), 0
    t_start = time.time()
    video = None
    print(f"log: {CSV_PATH}", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                print(f"frame read failed ({fails}), retrying...", flush=True)
                if fails % 3 == 0:
                    cap.release(); time.sleep(1); cap = open_cam()
                continue
            fails = 0
            n_frames += 1
            if n_frames <= 10:          # 카메라 노출 안정화
                continue

            now = time.time()
            g = small_gray(frame)
            motion = diff(g, prev) if prev is not None else 0.0
            prev = g

            if ref is None:             # 시작 장면 설명
                if trigger(frame, now, 0.0):
                    ref = g
            else:
                scene = diff(g, ref)
                if scene > DIFF_THRESH:
                    change_start = change_start or now
                    if motion < STABLE_THRESH:
                        stable_since = stable_since or now
                        if now - stable_since >= STABLE_SEC and trigger(frame, change_start, scene):
                            ref = g
                            change_start = stable_since = None
                    else:
                        stable_since = None
                else:
                    change_start = stable_since = None

            fps_count += 1
            if now - t_fps >= 1.0:
                fps, fps_count, t_fps = fps_count / (now - t_fps), 0, now

            view = draw(frame, scene, n_frames, fps)
            if RECORD:
                if video is None:
                    h, w = view.shape[:2]
                    video = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), CAM_FPS, (w, h))
                video.write(view)
            if window_closed():         # 창이 닫히면 다시 띄움 (종료는 Ctrl+C)
                make_window()
            cv2.imshow(WIN, view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if video is not None:
            video.release()
            print(f"video: {VIDEO_PATH}", flush=True)
        cv2.destroyAllWindows()
        # 진행 중인 VLM 호출이 끝날 때까지 잠깐 대기
        for _ in range(60):
            with lock:
                if not state["busy"]:
                    break
            time.sleep(1)
        csv_file.close()
        write_summary(time.time() - t_start, n_frames)


def mean(xs):
    return round(sum(xs) / len(xs), 1) if xs else None


def write_summary(duration, n_frames):
    with lock:
        calls = state["calls"]
        avg_jpg = mean(stats["jpg_bytes"]) or 0
        summary = {
            "duration_s": round(duration, 1),
            "frames": n_frames,
            "avg_fps": round(n_frames / duration, 1) if duration else None,
            "vlm_calls": calls,
            "vlm_errors": state["errors"],
            "call_ratio_percent": round(100 * calls / n_frames, 3) if n_frames else None,
            "avg_event_to_log_s": mean(stats["latency"]),
            "avg_prompt_ms (image+question)": mean(stats["prompt_ms"]),
            "avg_predicted_ms (text generation)": mean(stats["predicted_ms"]),
            "avg_request_ms": mean(stats["wall_ms"]),
            "text_log_bytes": stats["text_bytes"],
            "video_bytes_estimate (all frames as JPEG)": int(avg_jpg * n_frames),
        }
    if summary["text_log_bytes"]:
        summary["data_reduction_x"] = round(
            summary["video_bytes_estimate (all frames as JPEG)"] / summary["text_log_bytes"])
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n===== summary =====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"saved: {CSV_PATH}\n       {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
