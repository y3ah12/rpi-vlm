# Edge VLM Timeline

라즈베리파이 5와 USB 카메라로 실시간 영상을 받고, **장면이 바뀔 때만** 소형 VLM(SmolVLM2-256M)을 호출해 상황을 문장 타임라인으로 기록하는 온디바이스 시스템입니다.
영상은 기기 밖으로 나가지 않고 텍스트 로그만 남습니다.

```
USB 카메라 (640x480, 15 FPS)
   └─ 장면 변화 판단 (초당 3회, MobileNetV2 출력 벡터, 마지막 기록 장면과의 코사인 거리 > 0.3 이 2회 연속)
         └─ 감지 후 4초 대기 (손이 빠진 장면을 찍기 위함)
               └─ llama-server (SmolVLM2-256M, 이미지 토큰 64, 요청당 약 9~12초)
                     └─ "[63.6s] A person is drawing on a piece of paper with a pen."  → 화면 표시 + CSV 기록
```

## 핵심 결과

| 질문 | 결과 |
| --- | --- |
| 엣지 VLM은 어디서 느린가 | 요청 시간의 97~99%가 이미지 처리, 글 생성은 0.2~0.4초 |
| 한 번의 호출을 어떻게 빠르게 하나 | 이미지 토큰 상한 64 → 61.2초에서 6.8초 (핵심 물체 인식 유지) |
| 언제 호출하나 | 의미 기반 호출: 반응 지연 중앙값 3.0초 (주기 호출 6.6초), 빈 장면 불필요 호출 0회 (주기 호출 17회) |
| 문장은 맞는가 | 감지 직후에 찍으면 손이 화면에 있어 부정확 (의미 0.5: 정확 4/18). 감지 후 4초 기다리면 모든 정책에서 정확도 상승 (의미 0.5: 9/18, 의미 0.3: 10/18) |
| 최종 시스템 (의미 0.3 + 4초 대기) | 사건 6/6 기록, 정확 4 · 부분 2, 호출은 프레임의 0.43%, 영상 대비 데이터 약 9.1만 배 감소, 사건 → 문장 기록 평균 19.5초 |

### 실험 3: 이미지 토큰 상한별 처리 시간 (llama-server, 3회 평균, temperature 0)

| image-max-tokens | 처리 토큰 | 이미지+질문 처리 (s) | 글 생성 (s) | 전체 (s) |
| --- | --- | --- | --- | --- |
| 64 | 150 | 6.52 ± 0.66 | 0.21 | 6.76 |
| 256 | 216 | 12.18 ± 0.32 | 0.27 | 12.50 |
| 1024 | 878 | 60.65 ± 3.49 | 0.41 | 61.20 |

- 입력 사진을 줄여도 전처리가 다시 확대하므로, 실제 조절 변수는 `--image-max-tokens`입니다.
- 연속 부하 시 발열 제한(`vcgencmd get_throttled` = 0xe0000)으로 처리 시간이 점점 늘었습니다.

### 실험 5: VLM 호출 정책 비교

같은 녹화 영상을 여러 정책에 똑같이 재생해 비교했습니다. 시나리오 108초 × 3회(사건 18개: 물건 놓기·치우기 12개, 손을 멈추지 않는 연속 동작 6개), 빈 장면 180초 × 1회.
모든 정책에 VLM 처리 중(7초)에는 새 호출을 못 하는 제약을 똑같이 두었습니다.

| 정책 | 검출 (18) | 연속 동작 (6) | 호출 / 불필요 | 지연 중앙값 (s) | 빈 장면 180초 불필요 호출 |
| --- | --- | --- | --- | --- | --- |
| 주기 호출 (10초) | 18/18 | 6/6 | 32 / 9 | 6.6 | 17 |
| 픽셀 변화 (기준 5) | 13/18 | 2/6 | 25 / 9 | 4.3 | 2 |
| 픽셀 + 최대 대기 5초 | 16/18 | 6/6 | 33 / 14 | 3.9 | 2 |
| **의미 변화 (기준 0.5)** | 16/18 | 6/6 | 33 / 14 | **3.0** | **0** |

- 의미 기반은 반응이 가장 빠르고, 손떨림·그림자·밝기 변화에 반응하지 않습니다.
- 움직임이 많은 구간에서는 호출 수 이득이 없고, 절약은 조용한 구간에서 나옵니다.
- 화면 정지를 기다리는 픽셀 방식은 연속 동작을 놓칩니다 (2/6).

### 실험 5 추가: 문장 정확도와 감지 후 대기

각 정책이 사건마다 호출한 프레임(사건 후 12초 안의 첫 호출)을 실제 VLM에 넣어 문장을 받고, 사진과 대조해 판정했습니다 (`caption_policies.py`).
대기 실험은 같은 호출 시각에서 2초, 4초 뒤의 프레임을 넣었습니다. 판정 규칙은 `results/caption_eval/judge.py`, 288건 전체 판정은 `results/caption_eval/all_judged.csv`.

| 정책 | 정확 (바로) | 정확 (+2초) | 정확 (+4초) | 미검출 | 빈 장면 불필요 호출 |
| --- | --- | --- | --- | --- | --- |
| 주기 (10초) | 9 | – | – | 0 | 17 |
| 픽셀 (5) | 3 | 6 | 7 | 5 | 2 |
| 픽셀 + 최대 대기 5초 | 2 | 8 | 9 | 2 | 2 |
| 의미 0.3 | 7 | 8 | **10** | 1 | 0 |
| 의미 0.5 | 4 | 7 | 9 | 2 | 0 |
| 의미 0.7 | 3 | 6 | 9 | 4 | 0 |

- 정확 = 사건 후 상태의 핵심 물체·행동을 맞게 설명 (사건 18개 중). 나머지는 부분(물체를 뭉뚱그리거나 오인), 오류(사건 전 상태 등), 미검출.
- 감지 직후 사진은 손이 아직 물건을 쥐고 있는 경우가 많아, 대기를 넣으면 정책과 상관없이 정확도가 오릅니다.
- 4초 대기 후에도 남는 '부분'은 대부분 휴대폰 옆 매직마우스를 "smartphone"으로 부른 VLM 인식 한계입니다.

### 최종 시스템 실행 (녹화 영상 실시간 재생 + 실제 VLM)

`timeline.py --capture-delay N`: 변화를 감지하면 N초 뒤 장면을 VLM에 보내고, 그 장면을 새 기준 장면으로 삼습니다. 기다리는 동안과 VLM 처리 중에는 새 호출을 하지 않습니다.
실험 5의 2회차 녹화(`20261211_162652`, 사건 6개)로 실행했습니다.

| 설정 | 검출 | 정확 / 부분 / 오류 | 사건 → 문장 기록 평균 |
| --- | --- | --- | --- |
| 의미 0.5, 바로 촬영 | 6/6 | 2 / 4 / 0 | 12.6 s |
| 의미 0.5 + 2초 | 5/6 | 3 / 2 / 0 | 16.9 s |
| 의미 0.5 + 4초 | 4/6 | 3 / 1 / 0 | 15.1 s |
| 의미 0.3, 바로 촬영 | 6/6 | 2 / 2 / 2 | 15.2 s |
| 의미 0.3 + 2초 | 5/6 | 2 / 3 / 0 | 16.2 s |
| **의미 0.3 + 4초 (최종)** | **6/6** | **4 / 2 / 0** | 19.5 s |

- 최종 설정: VLM 호출 7회 (1,628프레임의 0.43%), 로그 351 B, 영상 대비 약 9.1만 배 감소.
- 기다릴수록 문장은 정확해지지만, 대기 + VLM 처리(약 9~12초) 동안 감지가 막혀 이어지는 사건을 놓칠 수 있습니다.
- 녹화 1개(사건 6개)라 결과가 대기 시간 순서대로 깔끔하지 않습니다. 최종 선정은 사건 18개 재현에서도 0.3 + 4초가 가장 좋았다는 점과 방향이 같다는 데 근거를 둡니다.
- 바로 촬영 버전은 설명 최대 30토큰, 첫 문장만 남기도록 줄여 글 생성이 1,009ms → 366ms, 로그가 약 3분의 1이 되었습니다 (`results/final_run/`).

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
| `results/` | 실험 1~4 로그·측정값, `exp5_sessions/` (실험 5 평가 결과), `final_run/` (의미 0.5 바로 촬영 실행), `caption_eval/` (문장 평가 CSV·판정 규칙·프레임 사진 frames.zip), `final_run2/` (감지 후 대기 실행: 0.5 + 2초, 0.3 + 4초 최종) |

## 한계

- 큰 물체가 남은 채 작은 물체가 사라지는 변화(휴대폰 옆 마우스 치우기)는 픽셀 평균과 전역 의미 특징 모두에서 신호가 약해 놓칠 수 있습니다.
- 소형 모델이라 흔하지 않은 모양의 물체(납작한 매직마우스를 "휴대폰"으로), 빈 장면("흐린 하늘")에서 설명이 틀릴 수 있습니다.
- 실험 5의 카메라는 손으로 들고 촬영해 손떨림 보정(ECC)을 썼고, 손과 물체가 화면을 가리는 구간에서는 정렬 실패가 많았습니다.
- 연속 부하에서 발열 제한으로 처리 시간이 늘어납니다 (연속 실행 후반 VLM 1회 약 9초 → 11.6초).
- 감지 후 대기는 문장 정확도를 높이지만 기록이 늦어지고(약 19.5초), VLM이 느려 이어지는 사건을 놓칠 수 있습니다. 근본 해결은 VLM 가속입니다.
- 문장 판정은 한 사람이 사진과 대조해 매긴 것이고, 표본이 작습니다 (재현 18개, 최종 실행 6개).
