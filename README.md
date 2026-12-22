# <img src="docs/images/logo.png" width="60" align="absmiddle" alt="Aitkoo logo"> Aitkoo <img src="docs/images/year-2026.png" width="127" height="60" align="right" alt="2026" title="2026"> <img src="docs/images/badge-top.png" width="60" height="60" align="right" alt="Top Excellence Award" title="Top Excellence Award">

[![tests](https://github.com/composedly13/Aitkoo/actions/workflows/tests.yml/badge.svg)](https://github.com/composedly13/Aitkoo/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![Data](https://img.shields.io/badge/data-97%20recordings%20in%20repo-FFD21E)
[![License](https://img.shields.io/badge/license-permission%20required-lightgrey)](LICENSE)

Camera-free fall alerts for hospital beds from the **Wi-Fi channel state information (CSI) of two ESP32-S3 boards**,
with a Korean alert summary written by an **on-device language model**. This repository holds the board firmware,
the backend, the AI worker, the nurses' dashboard, the 97 recordings made on site and the code that evaluates the
model, built at:

> AI Hack Camp 2026 (인공지능 해크 캠프 2026, National Science Museum of Korea, finals 16–17 May 2026 in Daejeon),
> Digital Health category, **Top Excellence Award (최우수상)**, team CSI: Taeyoun Kim, Ingeun Yoo, Jaewon Seo and Junyoung Park
> ([news](https://view.asiae.co.kr/article/2026051909391598696)).

Data: 97 recordings made on site, in [ai/data/raw](ai/data/raw) (NORMAL 16, MOVE 32, FALL 49).

> **License:** not open source. Use requires permission of the rights holders — see [LICENSE](LICENSE).

## Method in one paragraph

Each board pings the access point every 50 ms and sends the amplitude of 64 subcarriers per reply (280-byte packet)
to a FastAPI backend, which queues it in a Redis stream. On a Raspberry Pi 5 the AI worker turns every 1 s window of
the main board (20 frames) into two channels, the amplitude and its frame-to-frame change, and a CNN+LSTM (TFLite
INT8, 159 KB) classifies it as NORMAL (lying still), MOVE (moving on the bed) or FALL (leaving the bed by a fall).
A FALL is kept only if the second board also saw movement in the last 5 s (energy standard deviation above 0.03);
otherwise it is reported as MOVE. The check targets false alarms such as lying down on a sofa, which looked
like a fall to one board; its effect was not measured. A risk score from 0 to 100
turns the bed card red at 80.1, opens a pop-up, and EXAONE 3.5 2.4B (llama.cpp) writes a short Korean summary,
at most once per bed every 2 minutes. On each alert the last 600 risk scores are compressed and encrypted.

![Aitkoo service](docs/images/service-architecture.png)

![Aitkoo activity model](docs/images/model-architecture.png)

## What the data look like

Amplitude of the 64 subcarriers in one recording of each class (frames at 20 per second):

![CSI examples](evaluation/results/csi_examples.png)

The service running on one machine, fed with these recordings by `tools/replay_csi.py`:

| Live dashboard | Fall alert |
|---|---|
| ![Dashboard](docs/images/dashboard.png) | ![Alert](docs/images/alert.png) |

## Results (held-out recordings)

| | Window accuracy | NORMAL | MOVE | FALL |
|---|---|---|---|---|
| Retrained 5 times, each recording tested by a model that never saw it | **87.0%** | 87.6% | 83.9% | 86.8% |
| Same, one decision per recording | **90.7%** (88/97) | 15/16 | 27/32 | 46/49 |

![Confusion matrices](evaluation/results/confusion.png)

Same room and sensor layout as the training data; the second-board fall check is not included because the recordings
hold one board. The 97–99% validation accuracy seen during the camp came from a split that let parts of one recording
appear in training and validation; the numbers above are the honest estimate. See [evaluation/](evaluation/README.md).

## Repository

```
firmware/                 ESP32-S3 CSI collector (PlatformIO, Arduino); include/config.example.h for Wi-Fi and node ID
backend/                  FastAPI: CSI ingest, beds, WebSocket alerts, encrypted risk history, tests
ai/                       AI worker on the Raspberry Pi 5
  src/activity_engine/    20-frame window (amplitude and change channels), TFLite inference
  src/core/               NODE002 fall check, risk score, results to Redis
  src/summary_engine/     EXAONE prompt and inference (template fallback without the model)
  tools/                  data_collector.py, train.py (CNN+LSTM, TFLite INT8)
  data/raw/               97 recordings made on site (frames × 64 amplitudes, 20 frames/s)
  models/                 activity_cnn_int8.tflite (deployed); the summary model is downloaded separately
frontend/                 React dashboard
tools/replay_csi.py       runs the service on recorded CSI, exactly as the boards send it
evaluation/               evaluate_model.py (grouped 5-fold), plot_data.py, results/
tests/                    packet format across firmware, backend and replay; AI pipeline on recorded CSI
monitoring/               Prometheus configuration
docs/                     architecture.md (packet and stream formats), devlog.md, figures/ and images/
.github/workflows/        tests.yml: backend and pipeline tests, dashboard build, firmware build, on every push
```

## Reproduce

```bash
pip install -r backend/requirements.txt pytest fakeredis ai-edge-litert
python -m pytest backend/tests tests                 # backend, packet format, AI pipeline on recorded CSI

pip install tensorflow scikit-learn matplotlib
python evaluation/evaluate_model.py                  # grouped 5-fold retraining: about 20 min on 2 CPU cores
python evaluation/plot_data.py                       # CSI examples figure
```

The evaluation retrains the model five times with `StratifiedGroupKFold` over recordings (20 epochs, balanced class
weights, seed 0) and writes `evaluation/results/metrics.json` and `confusion.png`.

## Use the trained model

Run from `ai/` (the model path is `models/activity_cnn_int8.tflite`):

```python
import sys, numpy as np
sys.path.insert(0, "src")
from activity_engine.preprocessing import Preprocessor
from activity_engine.model_engine import ActivityEngine

x = np.load("data/raw/FALL_1778949316_45samples.npy")         # frames × 64 amplitudes
pre, eng = Preprocessor(), ActivityEngine()
labels = [eng.predict(w)[0] for w in (pre.push(f) for f in x) if w is not None]
#   26 windows, all FALL;  NORMAL_1778948816_284samples.npy: 265 windows, all NORMAL
```

## Run the service

```bash
cp .env.example .env                               # set FERNET_KEY (command in the file)
docker compose up -d --build                       # PostgreSQL, Redis, backend :8000, AI worker, dashboard :5173
python tools/replay_csi.py --node002 copy          # without boards: NORMAL, MOVE, FALL, NORMAL from ai/data/raw
```

Open http://localhost:5173, add a bed with node ID `NODE001`, and watch. The recordings hold one board, so
`--node002 copy` repeats it as NODE002 to exercise the fall check. Optional monitoring:
`docker compose --profile monitoring up -d` (Prometheus :9090, Grafana :3000).

## Hardware

- Two ESP32-S3 boards next to the bed (NODE001 main sensor, NODE002 fall check), a 2.4 GHz access point and a
  Raspberry Pi 5 running Redis and the AI worker. Firmware: [firmware/](firmware/).
- Development during the camp, including the sensor move that the 97 recordings follow: [docs/devlog.md](docs/devlog.md).

## Citation

See [CITATION.cff](CITATION.cff).

## License and contact

Copyright (c) 2026 Taeyoun Kim, Ingeun Yoo, Jaewon Seo and Junyoung Park. All rights reserved.
Permission requests: Taeyoun Kim (representative of the rights holders), composedly13@hs.ac.kr. See [LICENSE](LICENSE).

## 한국어 요약

ESP32-S3 보드 2대의 와이파이 채널 상태 정보(CSI)로 병상의 낙상을 감지하고, 온디바이스 언어 모델이 쓴 한국어 요약과 함께 간호사 대시보드로 알리는 서비스의 코드입니다.
보드 펌웨어, 백엔드, AI 워커, 대시보드, 현장 녹화 97건과 모델 평가 코드가 들어 있으며, '인공지능 해크 캠프 2026'(국립중앙과학관 주최) 디지털 헬스 분야에서 CSI팀(김태연, 유인근, 서재원, 박준영)이 만들어 최우수상을 받았습니다.
학습에 쓰지 않은 녹화로 다시 평가하면 1초 구간 정확도는 87.0%, 녹화 단위는 90.7%(97건 중 88건)이며, 대회 중 기록한 97~99%는 같은 녹화의 일부가 학습과 검증에 함께 들어간 분할의 결과였습니다.
`docker compose up -d --build` 뒤 `python tools/replay_csi.py --node002 copy`로 장비 없이 현장 녹화를 재생해 볼 수 있고, `evaluation/evaluate_model.py`로 평가를 다시 할 수 있습니다.
공개 라이선스가 아니며, 사용하려면 권리자의 허가가 필요합니다(대표 김태연, composedly13@hs.ac.kr).
