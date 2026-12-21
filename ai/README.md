# AI worker

Runs on the Raspberry Pi 5 next to Redis. Reads `csi_log_stream`, classifies NORMAL / MOVE / FALL with a CNN+LSTM
(TFLite INT8), confirms falls with the second sensor, writes risk scores to `csi_analysis_stream`, and writes a Korean
summary for high-risk events with EXAONE 3.5 2.4B (llama.cpp). Design: [docs/architecture.md](../docs/architecture.md).

```bash
pip install -r requirements.txt
cp .env.example .env
python src/worker.py                                   # needs Redis
```

The summary model is not included (1.7 GB). Without it the worker writes short template summaries.

```bash
huggingface-cli download bartowski/EXAONE-3.5-2.4B-Instruct-GGUF EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf --local-dir models
mv models/EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf models/sllm_model.gguf
```

| Path | Role |
|---|---|
| `src/worker.py` | CNN thread and summary thread |
| `src/core/orchestrator.py` | per-sensor windows, NODE002 fall check, results to Redis |
| `src/core/risk_scoring.py` | risk score 0–100 |
| `src/activity_engine/` | 20-frame window (amplitude and change channels), TFLite inference |
| `src/summary_engine/` | EXAONE prompt and inference |
| `tools/data_collector.py` | record labelled CSI from Redis: `--label FALL --duration 3` |
| `tools/train.py` | train and convert to TFLite INT8 (`--data_dir data/raw`) |
| `tools/test_local.py` | quick pipeline check used on site (`--mode pipeline`, `inject`, `read`) |
| `data/raw/` | 97 recordings made on site (`LABEL_time_Nsamples.npy`, frames × 64 amplitudes, 20 frames/s) |
| `models/activity_cnn_int8.tflite` | deployed activity model |
