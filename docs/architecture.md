# Architecture

```
ESP32-S3 boards (NODE001, NODE002)          20 CSI frames/s each, 64 subcarrier amplitudes
   │  HTTP POST /csi/raw, 280-byte packet
   ▼
FastAPI backend ──► Redis stream csi_log_stream (last 200 frames)
                         │
                         ▼
                    AI worker (Raspberry Pi 5)
                    ├─ CNN thread: NODE001 → 20-frame window → CNN+LSTM (TFLite INT8) → NORMAL / MOVE / FALL
                    │              NODE002 → energy history for the fall check
                    │              → risk score → csi_analysis_stream (last 600 results)
                    └─ summary thread: risk ≥ 80.1 → EXAONE 3.5 2.4B (llama.cpp, GGUF Q4_K_M) → summary
                         │
                         ▼
FastAPI backend ──► WebSocket /ws/csi/{node_id}  risk score per bed (graph)
                ├─► WebSocket /ws/alert          alert pop-up with the latest summary
                └─► PostgreSQL                   beds; on each alert the last 600 risk scores,
                                                 Gorilla-compressed and Fernet-encrypted
React dashboard (Vite) ◄── /api, /ws through the Vite proxy
```

## CSI packet (board → backend)

280 bytes, little-endian, `struct.Struct("<4s8sIIi64f")`. Defined in `firmware/src/main.cpp` (`BinaryPacket`, with a
compile-time size check), parsed in `backend/services/csi_service.py`, produced by `tools/replay_csi.py`;
`tests/test_packet_format.py` checks that the three agree.

| Offset | Field | Type | Meaning |
|---|---|---|---|
| 0 | header | char[4] | `CSI!` |
| 4 | node_id | char[8] | `NODE001` (main sensor) or `NODE002` (fall-check sensor), null-padded |
| 12 | detected_at | uint32 | board time, ms |
| 16 | seq_num | uint32 | packet counter |
| 20 | rssi | int32 | dBm |
| 24 | csi_data | float32[64] | amplitude sqrt(I² + Q²) of subcarriers 0–63 |

The board pings the access point every 50 ms over UDP so that a CSI callback fires 20 times per second
(channel 13, 20 MHz).

## Streams

`csi_log_stream` (backend → AI worker): `node_id`, `seq_num`, `csi_matrix` (JSON list of 64 floats), `rssi`, `detected_at`.

`csi_analysis_stream` (AI worker → backend), one entry per NODE001 frame once 20 frames are buffered:

| Field | Meaning |
|---|---|
| `label` | NORMAL, MOVE or FALL (FALL only if NODE002 confirms, see below) |
| `cnn_score` | softmax probability of the label |
| `energy` | mean squared amplitude channel of the window |
| `risk_score` | 0–100, see below |
| `is_anomaly` | `risk_score > 43` |
| `fall_confirmed`, `d1_movement`, `d1_history_len` | result and state of the NODE002 check |
| `cnn_timestamp` | ms |

Summary entries (`node_id`, `sllm_summary`, `sllm_timestamp`, no `risk_score`) are added to the same stream and
forwarded to the alert pop-up.

## Activity model

- Input: 20 frames × 64 subcarriers × 2 channels: amplitude `clip(x / 20, 0, 1)` and frame-to-frame change
  `clip(Δx / 5, -1, 1)` (`ai/src/activity_engine/preprocessing.py`).
- Network: Conv2D(16) → Conv2D(32) → LSTM(32, unrolled for TFLite) → Dense(16) → softmax(3), L2 and dropout;
  INT8 TFLite, 159 KB (`ai/tools/train.py`, `ai/models/activity_cnn_int8.tflite`).
- Training data: 97 recordings made on site after the sensors were moved (`ai/data/raw`, NORMAL 16, MOVE 32, FALL 49).
- Evaluation: [evaluation/](../evaluation/).

## Risk score and fall check

`ai/src/core/risk_scoring.py`: `risk = base × cnn_score + 15 × clip(energy / 100, 0, 1)` with base 20 (NORMAL),
65 (MOVE), 85 (FALL). Only a confirmed FALL with a confident model reaches the alert level 80.1; MOVE never does.

`ai/src/core/orchestrator.py`: lying on the sofa looked like a fall to the main sensor. When the model says FALL, the
worker looks at the energy of NODE002 over the last 5 s; the FALL stands only if its standard deviation exceeds 0.03,
otherwise the frame is reported as MOVE. Without NODE002 frames no FALL is reported.

## Alerts and summaries

- Dashboard: a bed card turns red and the pop-up opens at risk ≥ 80.1; the pop-up stays until closed.
- Summary: at most one per bed every 2 minutes, only for risk ≥ 80.1. Without llama.cpp or the GGUF file the worker
  writes a short template text instead (`ai/src/summary_engine/llama_cpp_wrapper.py`).
- Storage: on each alert the backend stores the last 600 risk scores of the bed, Gorilla-compressed and
  Fernet-encrypted (`FERNET_KEY`), with the summary (`backend/services/risk_score_secure_service.py`).
- The database tables are recreated when the backend starts (demo setting in `backend/main.py`).
