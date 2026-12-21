# Aitkoo (아잇쿠)

[![tests](https://github.com/composedly13/Aitkoo/actions/workflows/tests.yml/badge.svg)](https://github.com/composedly13/Aitkoo/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![Platform](https://img.shields.io/badge/edge-Raspberry%20Pi%205%20%2B%20ESP32--S3-C51A4A)
[![License](https://img.shields.io/badge/license-permission%20required-lightgrey)](LICENSE)

**Camera-free fall alerts for hospital beds.** Two ESP32-S3 boards next to a bed measure how the Wi-Fi signal
changes (channel state information, CSI). A Raspberry Pi 5 classifies every 1 s window as lying still, moving
or falling, confirms a fall with the second board, and pushes the alert, with a Korean summary written by an on-device
language model, to the nurses' dashboard.

Built by team CSI at **AI Hack Camp 2026** (인공지능 해크 캠프 2026, organized by the National Science Museum of Korea,
theme "AI solutions that change people's lives"): 410 teams applied in four categories, 12 reached the finals on
16–17 May 2026 in Daejeon. Entered in the Digital Health category, Aitkoo received the **Excellence Award (최우수상)**, the award after the grand prize
([news](https://view.asiae.co.kr/article/2026051909391598696)).

| Live dashboard | Fall alert |
|---|---|
| ![Dashboard](docs/images/dashboard.png) | ![Alert](docs/images/alert.png) |

Screens of this repository running on one machine, fed with recorded CSI by `tools/replay_csi.py` (see
[Run without hardware](#run-without-hardware)).

## How it works

```mermaid
flowchart LR
    A["ESP32-S3 NODE001<br/>main sensor"] -- "280-byte packet<br/>20 per second" --> B["FastAPI<br/>POST /csi/raw"]
    A2["ESP32-S3 NODE002<br/>fall check"] --> B
    B --> R[("Redis<br/>csi_log_stream")]
    R --> W["AI worker on Raspberry Pi 5<br/>CNN+LSTM, TFLite INT8"]
    W -- "risk ≥ 80.1" --> L["EXAONE 3.5 2.4B<br/>llama.cpp summary"]
    W --> S[("Redis<br/>csi_analysis_stream")]
    L --> S
    S --> B2["FastAPI WebSocket<br/>/ws/csi, /ws/alert"]
    B2 --> D["React dashboard"]
    B2 --> P[("PostgreSQL<br/>encrypted risk history")]
```

- **Sensing:** each board pings the access point every 50 ms and sends the amplitude of 64 subcarriers per reply.
- **Activity model:** 1 s windows (20 frames) of amplitude and frame-to-frame change → CNN+LSTM, 159 KB INT8,
  3 classes: NORMAL (lying still), MOVE (moving on the bed), FALL (leaving the bed by a fall).
- **Fall check with a second sensor:** lying down on the sofa looked like a fall to one board. A FALL is kept only
  if NODE002 also sees movement in the last 5 s (energy standard deviation > 0.03); otherwise it is reported as MOVE.
- **Alert:** risk score 0–100 from class and confidence; at 80.1 the bed card turns red, the pop-up opens and the
  summary model writes what happened (at most once per bed every 2 minutes).
- **Storage:** on each alert the last 600 risk scores of the bed are compressed (Gorilla) and encrypted (Fernet).

Details: [docs/architecture.md](docs/architecture.md). Development during the camp: [docs/devlog.md](docs/devlog.md).

## What the CSI looks like

![CSI examples](evaluation/results/csi_examples.png)

97 recordings made on site with the final sensor layout ([ai/data/raw](ai/data/raw)): NORMAL 16, MOVE 32, FALL 49.

## Model performance

| | Window accuracy | NORMAL | MOVE | FALL |
|---|---|---|---|---|
| Retrained 5 times, each recording tested by a model that never saw it | **87.0%** | 87.6% | 83.9% | 86.8% |
| Same, one decision per recording | **90.7%** (88/97) | 15/16 | 27/32 | 46/49 |

![Confusion matrices](evaluation/results/confusion.png)

Same room and sensor layout as the training data; the second-sensor fall check is not included (the recordings hold
one board). The 97–99% validation accuracy seen during the camp came from a split that let parts of one recording
appear in training and validation; the numbers above are the honest estimate. See [evaluation/](evaluation/).

## Run

```bash
cp .env.example .env              # set FERNET_KEY (command in the file)
docker compose up -d --build      # PostgreSQL, Redis, backend :8000, AI worker, dashboard :5173
docker compose --profile monitoring up -d    # optional: Prometheus :9090, Grafana :3000
```

Boards: [firmware/](firmware/) (set Wi-Fi, `NODE001`/`NODE002` and the backend address, then `pio run -t upload`).
Summary model: download instructions in [ai/](ai/); without it the worker writes template summaries.
Then open http://localhost:5173, add a bed with node ID `NODE001`, and watch.

### Run without hardware

```bash
python tools/replay_csi.py --node002 copy     # NORMAL, MOVE, FALL, NORMAL from ai/data/raw, 20 frames/s
```

Sends recorded CSI to `POST /csi/raw` exactly as the boards do. The recordings hold one board, so `--node002 copy`
repeats it as NODE002 to exercise the fall check; without it a fall is shown as MOVE.

## Tests

```bash
pip install -r backend/requirements.txt pytest fakeredis ai-edge-litert
python -m pytest backend/tests tests
```

- `backend/tests`: encryption and compression of the risk history, WebSocket messages, error handling
- `tests/test_packet_format.py`: the 280-byte packet is identical in firmware, backend and replay tool
- `tests/test_ai_pipeline.py`: recorded CSI through the AI worker: a NORMAL recording stays NORMAL, a FALL is raised
  only with the second sensor and reaches the alert level

GitHub Actions also builds the dashboard and the firmware on every push.

## Repository

```
firmware/        ESP32-S3 CSI collector (PlatformIO, Arduino)
backend/         FastAPI: CSI ingest, beds, WebSocket alerts, encrypted history, tests
ai/              AI worker: activity model, fall check, risk score, summary; training tool and on-site data
frontend/        React dashboard
monitoring/      Prometheus configuration
tools/           replay_csi.py: run the service on recorded CSI
evaluation/      model evaluation and figures
docs/            architecture, development log, screenshots
```

## Team

Team CSI: Taeyoun Kim, Ingeun Yoo, Jaewon Seo and Junyoung Park. Hardware, model, backend, dashboard and on-site deployment were built by the team together.

## License

Not open source. Use requires permission of the rights holders (the team members); see [LICENSE](LICENSE).
Contact: Taeyoun Kim, composedly13@hs.ac.kr.

## 한국어 요약

카메라 없이 와이파이 신호(CSI)로 병상의 낙상을 감지해 간호사 대시보드로 알리는 서비스입니다. 침대 옆 ESP32-S3
보드 2대가 신호 변화를 보내면, 라즈베리파이 5가 1초 구간마다 정지, 움직임, 낙상을 분류합니다. 두 번째 보드로 낙상을
교차 확인하고, 위험도가 80.1을 넘으면 경고창과 함께 온디바이스 언어 모델(EXAONE 3.5 2.4B)이 쓴 상황 요약을
띄웁니다. 국립중앙과학관이 주최한 '인공지능 해크 캠프 2026'(AI Hack Camp 2026, 410팀 신청, 본선 12팀, 2026년 5월 16~17일
대전) 디지털 헬스 분야에서 CSI팀(김태연, 유인근, 서재원, 박준영)이 만들었고 최우수상을 받았습니다.

- 실행: `docker compose up -d --build` 후 http://localhost:5173. 장비가 없으면 `python tools/replay_csi.py --node002 copy`로 현장 녹화를 재생합니다.
- 모델 성능: 학습에 쓰지 않은 녹화로 다시 평가하면 1초 구간 정확도 87.0%, 녹화 단위 90.7%(97건 중 88건)입니다.
  대회 중 기록한 97~99%는 같은 녹화의 일부가 학습과 검증에 함께 들어간 분할의 결과였습니다.
- 공개 라이선스가 아니며, 사용하려면 팀의 허가가 필요합니다(대표 김태연, composedly13@hs.ac.kr).
