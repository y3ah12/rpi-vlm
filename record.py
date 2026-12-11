"""
평가용 시나리오 녹화 (Raspberry Pi 5 + USB 카메라)

- 파이 화면에 정해진 시각마다 지시문(영어)을 띄우고, 카메라 원본 영상을 녹화
- 지시문을 띄운 시각을 '정답 사건 시각'으로 gt.csv에 저장
- 프레임별 실제 시각을 frames.csv에 저장 (평가 때 시간 계산에 사용)

실행:
  DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority ~/camera_test/.venv311/bin/python ~/edge-vlm/record.py
결과: ~/edge-vlm/sessions/<시각>/ 에 video.mp4, frames.csv, gt.csv
"""
import csv
import datetime
import os
import time

import cv2
import numpy as np

# (시각[초], 화면 지시문, 사건 종류) — 사건 종류: discrete(놓고 손 빼기) / continuous(움직임이 이어짐)
SCENARIO = [
    (12, "PUT the MOUSE on the desk, then remove your hand", "discrete"),
    (27, "PUT the PHONE next to the mouse, then remove your hand", "discrete"),
    (42, "BRING paper and pen, start WRITING - KEEP your hands moving", "continuous"),
    (60, "Without stopping, PICK UP the PHONE and tap the screen", "continuous"),
    (78, "PUT DOWN phone, REMOVE paper and pen, remove your hand", "discrete"),
    (93, "REMOVE the MOUSE, then remove your hand", "discrete"),
]
END_SEC = 108

# 빈 장면 녹화: python record.py --idle 180  → 지시 없이 180초 동안 그대로 녹화 (정답 사건 0개)
import sys
if "--idle" in sys.argv:
    SCENARIO = []
    END_SEC = int(sys.argv[sys.argv.index("--idle") + 1])
CAM_FPS = 15

OUT = os.path.expanduser("~/edge-vlm/sessions/" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(OUT, exist_ok=True)
WIN = "Scenario Recorder"


def open_cam():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def put_lines(img, text, y, scale, color, max_chars=34):
    words, line, lines = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > max_chars:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    lines.append(line)
    for i, l in enumerate(lines):
        cv2.putText(img, l, (20, y + i * int(42 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 2, cv2.LINE_AA)


def screen(frame, t):
    """왼쪽: 카메라 미리보기, 오른쪽: 현재/다음 지시문"""
    h = 480
    panel = np.zeros((h, 560, 3), np.uint8)
    cur = [s for s in SCENARIO if s[0] <= t]
    nxt = [s for s in SCENARIO if s[0] > t]
    cv2.putText(panel, f"t = {t:5.1f} s / {END_SEC} s", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
    if cur:
        cv2.putText(panel, f"NOW (step {len(cur)}/{len(SCENARIO)}):", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        put_lines(panel, cur[-1][1], 145, 0.9, (255, 255, 255))
    else:
        put_lines(panel, "Keep the desk EMPTY. Recording started.", 145, 0.9, (255, 255, 255))
    if nxt:
        remain = nxt[0][0] - t
        color = (0, 128, 255) if remain <= 3 else (160, 160, 160)
        cv2.putText(panel, f"NEXT in {remain:4.1f} s:", (20, 330),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        put_lines(panel, nxt[0][1], 365, 0.6, color, max_chars=48)
    else:
        put_lines(panel, "Last step. Keep still until the end.", 365, 0.6, (160, 160, 160), 48)
    return np.hstack([frame, panel])


def main():
    cap = open_cam()
    for _ in range(15):          # 노출 안정화
        cap.read()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    writer = None
    ftimes = []
    t0 = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("frame read failed; reopening camera", flush=True)
                cap.release(); time.sleep(1); cap = open_cam()
                continue
            t = time.time() - t0
            if t > END_SEC:
                break
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(os.path.join(OUT, "video.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), CAM_FPS, (w, h))
            writer.write(frame)            # 원본만 저장 (지시문 없음)
            ftimes.append(t)
            cv2.imshow(WIN, screen(frame, t))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    with open(os.path.join(OUT, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_sec"])
        for i, t in enumerate(ftimes):
            w.writerow([i, f"{t:.3f}"])
    with open(os.path.join(OUT, "gt.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event", "t_sec", "kind", "instruction"])
        for i, (t, text, kind) in enumerate(SCENARIO, 1):
            w.writerow([i, t, kind, text])
    dur = ftimes[-1] if ftimes else 0
    print(f"saved: {OUT}\nframes: {len(ftimes)} ({len(ftimes) / max(dur, 1e-6):.1f} fps over {dur:.1f} s)")


if __name__ == "__main__":
    main()
