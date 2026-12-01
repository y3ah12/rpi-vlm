# Edge VLM Timeline

라즈베리파이 5와 USB 카메라로 실시간 영상을 받고, **장면이 바뀔 때만** 소형 VLM(SmolVLM2-256M)을 호출해 상황을 문장 타임라인으로 기록하는 온디바이스 시스템입니다.
영상은 기기 밖으로 나가지 않고 텍스트 로그만 남습니다.

```
USB 카메라 (640x480, 15 FPS)
   └─ 장면 변화 감지 (매 프레임, 저해상도 흑백 차이)
         └─ 변화 후 1초간 화면이 안정되면 → llama-server (SmolVLM2-256M, 이미지 토큰 64)
               └─ "[16:35:39] A clear water bottle is placed on a desk ..."  → 화면 표시 + CSV 기록
```

## 결과 요약

| 항목 | 결과 |
| --- | --- |
| VLM 호출 비율 | 전체 프레임의 0.44% (80.9초, 1,147프레임 중 5회) |
| 사건 → 기록 지연 | 평균 10.9초 |
| 요청 시간 구성 (64토큰) | 이미지+질문 처리 6.52초 (97%), 글 생성 0.21초 |
| 통신량 | 영상 약 69.9MB → 텍스트 612바이트 (약 11만 배 감소) |
| 정확도 (실시간 5장면) | 핵심 물체 4/5 정답 |

### 이미지 토큰 상한별 처리 시간 (llama-server, 3회 평균, temperature 0)

| image-max-tokens | 처리 토큰 | 이미지+질문 처리 (s) | 글 생성 (s) | 전체 (s) |
| --- | --- | --- | --- | --- |
| 64 | 150 | 6.52 ± 0.66 | 0.21 | 6.76 |
| 256 | 216 | 12.18 ± 0.32 | 0.27 | 12.50 |
| 1024 | 878 | 60.65 ± 3.49 | 0.41 | 61.20 |

- 병목은 이미지 처리(97~99%)이며, 글 생성은 1초 미만입니다.
- 입력 사진을 줄여도 전처리가 다시 확대하므로, 실제 조절 변수는 `--image-max-tokens`입니다.
- 연속 부하 시 발열 제한(`vcgencmd get_throttled` = 0xe0000)으로 처리 시간이 점점 늘었습니다.

## 환경

| 항목 | 사양 |
| --- | --- |
| 보드 | Raspberry Pi 5 Model B Rev 1.0, RAM 2GB |
| OS | Raspberry Pi OS 64-bit (Debian 13 trixie), kernel 6.18.50 |
| Python | 3.11.11 (pyenv), numpy 1.26.4, opencv-python 4.10.0.84 |
| 추론 엔진 | llama.cpp (commit e8906e6), CPU 4스레드 |
| 모델 | ggml-org/SmolVLM2-256M-Video-Instruct-GGUF (Q4_K_M + mmproj Q8_0) |
| 카메라 | USB HD camera, MJPG 640x480 |

## 설치

```bash
# 빌드 도구
sudo apt install -y cmake git build-essential libcurl4-openssl-dev tmux

# llama.cpp (CPU 빌드)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2 --target llama-mtmd-cli llama-server

# Python 3.11 가상환경 (pyenv)
pyenv install 3.11.11
~/.pyenv/versions/3.11.11/bin/python -m venv ~/camera_test/.venv311
~/camera_test/.venv311/bin/python -m pip install "numpy==1.26.4" "opencv-python==4.10.0.84"
```

모델은 처음 실행할 때 `-hf` 옵션으로 자동 다운로드됩니다.

## 실행

```bash
# 1) VLM 서버 (tmux 세션 등에서 계속 실행)
~/llama.cpp/build/bin/llama-server -hf ggml-org/SmolVLM2-256M-Video-Instruct-GGUF \
  --image-max-tokens 64 --host 127.0.0.1 --port 8080 -t 4 -c 4096

# 2) 실시간 타임라인 (파이 화면에 표시, SSH에서 실행 시 DISPLAY 지정)
DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority ~/camera_test/.venv311/bin/python timeline.py
# 종료: Ctrl+C → 요약 출력
```

결과는 `~/edge-vlm/logs/`에 저장됩니다.

| 파일 | 내용 |
| --- | --- |
| `timeline_*.csv` | 시각, 사건→기록 지연, 장면 차이, 처리 시간, 설명 문장 |
| `summary_*.json` | 호출 비율, 평균 지연, 단계별 시간, 통신량 비교 |
| `screen_*.mp4` | 상태 바와 타임라인이 그려진 화면 녹화 |
| `frames_*/` | VLM에 보낸 사진 |

### 토큰별 측정

```bash
~/camera_test/.venv311/bin/python bench_tokens.py [사진.jpg]   # 기본: ~/fixed.jpg
```

## 파일

| 파일 | 설명 |
| --- | --- |
| `timeline.py` | 장면 변화 감지 + VLM 호출 + 타임라인 표시/기록/녹화 |
| `bench_tokens.py` | 이미지 토큰 상한별(64/256/1024) 처리 시간 측정 |
| `preview.py` | 카메라 미리보기 + 1초마다 최신 프레임 저장 (단일 사진 테스트용) |
| `results/` | 실험 로그, 측정 CSV, 요약 |

## 한계

- 소형 모델(256M)이라 가려진 물체를 앞의 물체와 합쳐 설명하거나(주황색 케이스 + 선풍기 → "red and white fan"), 애매한 대상(고양이/곰 인형)에서 답이 흔들립니다.
- 사건 → 기록까지 약 10초가 걸려 빠른 연속 변화는 하나로 묶여 기록됩니다.
- 카메라·화면·녹화와 VLM이 CPU를 나눠 쓰므로, 실시간 시스템 안에서는 단독 실행보다 이미지 처리가 약 2초 느려집니다.
