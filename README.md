# Edge VLM Timeline

라즈베리파이 5와 USB 카메라로 실시간 영상을 받고, **장면이 바뀔 때만** 소형 VLM(SmolVLM2-256M)을 호출해 상황을 문장 타임라인으로 기록하는 온디바이스 시스템입니다.
영상은 기기 밖으로 나가지 않고 텍스트 로그만 남습니다.

```
USB 카메라 (640x480, 15 FPS)
   └─ 장면 변화 판단 (초당 3회, MobileNetV2 출력 벡터, 마지막 기록 장면과의 코사인 거리 > 0.3 이 2회 연속)
         └─ 감지 후 4초 대기 (손이 빠진 장면을 찍기 위함)
               └─ llama-server (SmolVLM2-256M, 이미지 토큰 64, 요청당 약 9–12초)
                     └─ "[63.6s] A person is drawing on a piece of paper with a pen."  → 화면 표시 + CSV 기록
```


## 환경

| 항목 | 사양 |
| --- | --- |
| 보드 | Raspberry Pi 5 Model B Rev 1.0, RAM 2GB |
| OS | Raspberry Pi OS 64-bit (Debian 13 trixie), kernel 6.18.50 |
| Python | 3.11.11 (pyenv), numpy 1.26.4, opencv-python 4.10.0.84, tflite-runtime |
| 추론 엔진 | llama.cpp (commit e8906e6), CPU 4스레드 |
| VLM | ggml-org/SmolVLM2-256M-Video-Instruct-GGUF (Q4_K_M + mmproj Q8_0) |
| 장면 판단 | MobileNetV2 1.0 224 TFLite (float32) |
| 카메라 | USB HD camera, MJPG 640x480 (노출 조절 불가 → 소프트웨어 보정) |

## 설치

```bash
sudo apt install -y cmake git build-essential libcurl4-openssl-dev tmux

# llama.cpp (CPU 빌드)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2 --target llama-mtmd-cli llama-server

# Python 3.11 가상환경
pyenv install 3.11.11
~/.pyenv/versions/3.11.11/bin/python -m venv ~/camera_test/.venv311
~/camera_test/.venv311/bin/python -m pip install "numpy==1.26.4" "opencv-python==4.10.0.84" tflite-runtime

# MobileNetV2 (장면 판단)
mkdir -p ~/edge-vlm/models && cd ~/edge-vlm/models
wget https://storage.googleapis.com/download.tensorflow.org/models/tflite_11_05_08/mobilenet_v2_1.0_224.tgz
tar xzf mobilenet_v2_1.0_224.tgz
```

VLM 모델은 처음 실행할 때 `-hf` 옵션으로 자동 다운로드됩니다.

## 실행

```bash
PY=~/camera_test/.venv311/bin/python

# 1) VLM 서버 (계속 실행)
~/llama.cpp/build/bin/llama-server -hf ggml-org/SmolVLM2-256M-Video-Instruct-GGUF \
  --image-max-tokens 64 --host 127.0.0.1 --port 8080 -t 4 -c 4096

# 2) 실시간 타임라인 (카메라). 기본값 = 최종 설정 (의미 0.3, 감지 후 4초 대기)
#    SSH에서 파이 화면에 띄우려면 DISPLAY 지정
DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority $PY timeline.py
#    녹화 영상을 실시간으로 재생하며 실행 (gt.csv가 있으면 정답과 비교)
$PY timeline.py --video ~/edge-vlm/sessions/<세션> --no-display
#    설정 변경 예: --sem-th 0.5 --capture-delay 0 (바로 촬영), --policy pixel_timeout --diff-th 5
```

결과는 `~/edge-vlm/logs/run_<시각>/`에 저장됩니다 (`timeline.csv`, `summary.json`, `screen.mp4`, `frames/`).

### 실험 재현

```bash
# 시나리오 녹화 (화면 지시에 따라 행동, 시작 전 5초 위치 조정) / 빈 장면 180초 녹화
DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority $PY record.py
DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority $PY record.py --idle 180

# 호출 정책 비교 (전처리 1회 후 캐시, 기준값 여러 개 동시 비교)
$PY eval_policies.py ~/edge-vlm/sessions/<세션> --norm --stabilize --diff-th 5,8 --sem-th 0.3,0.5,0.7

# 여러 녹화 합산
$PY aggregate.py <세션1> <세션2> <세션3>

# 정책별 문장 평가 (llama-server 필요): 사건마다 호출된 프레임을 VLM에 넣어 captions.csv 생성
$PY caption_policies.py <세션1> <세션2> <세션3>
$PY caption_policies.py <세션1> <세션2> <세션3> --policies pixel@5,pixel_to@5,semantic@0.3,semantic@0.5,semantic@0.7 --offsets 2,4

# 이미지 토큰 상한별 처리 시간 (실험 3)
$PY bench_tokens.py [사진.jpg]
```


## 핵심 결과

| 질문 | 결과 |
| --- | --- |
| 엣지 VLM은 어디서 느린가 | 요청 시간의 97–99%가 이미지 처리, 글 생성은 0.2–0.4초 |
| 한 번의 호출을 어떻게 빠르게 하나 | 이미지 토큰 상한 64 → 61.2초에서 6.8초 (핵심 물체 인식 유지) |
| 언제 호출하나 | 의미 기반 호출: 반응 지연 중앙값 3.0초 (주기 호출 6.6초), 빈 장면 불필요 호출 0회 (주기 호출 17회) |
| 문장은 맞는가 | 감지 직후에 찍으면 손이 화면에 있어 부정확 (의미 0.5: 정확 4/18). 감지 후 4초 기다리면 모든 정책에서 정확도 상승 (의미 0.5: 9/18, 의미 0.3: 10/18) |
| 최종 시스템 (의미 0.3 + 4초 대기) | 사건 6/6 기록, 정확 4 · 부분 2, 호출은 프레임의 0.43%, 영상 대비 데이터 약 9.1만 배 감소, 사건 → 문장 기록 평균 19.5초 |



## 파일

| 파일 | 설명 |
| --- | --- |
| `timeline.py` | 장면 변화 판단 + (감지 후 대기) + VLM 호출 + 타임라인 표시·기록·녹화 (카메라 또는 녹화 영상 입력) |
| `record.py` | 평가용 시나리오/빈 장면 녹화, 정답 사건 시각(`gt.csv`) 저장 |
| `eval_policies.py` | 녹화 영상으로 호출 정책 비교 (주기 / 픽셀 / 픽셀+최대 대기 / 의미) |
| `aggregate.py` | 여러 녹화의 평가 결과 합산 |
| `caption_policies.py` | 정책별로 사건마다 호출된 프레임(+N초 대기)을 VLM에 넣어 문장 정확도 평가용 CSV 생성 |
| `bench_tokens.py` | 이미지 토큰 상한별 처리 시간 측정 |
| `preview.py` | 카메라 미리보기 |
| `results/` | 실험 1–4 로그·측정값, `exp5_sessions/` (실험 5 평가 결과), `final_run/` (의미 0.5 바로 촬영 실행), `caption_eval/` (문장 평가 CSV·판정 규칙·프레임 사진 frames.zip), `final_run2/` (감지 후 대기 실행: 0.5 + 2초, 0.3 + 4초 최종) |
