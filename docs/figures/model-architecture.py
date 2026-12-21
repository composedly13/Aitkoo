import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archlib import Fig

f = Fig(214, 66, scale=0.085)
f.title("Aitkoo activity model", "Camera-free fall alerts for hospital beds from Wi-Fi CSI", y=62)
Y, H = 28, 22
B_FC, B_EC, B_IN = "#e8f0fb", "#2563b0", "#cfe0f6"

inp = f.box(11, Y, 18, H, "Wi-Fi CSI\nNODE001", fc="#f6f8fa", weight="bold", sub="ESP32-S3 at the bed\n64 subcarriers\n20 frames/s", size=10.5)
win = f.box(33, Y, 18, H, "1 s window", fc="#fff4e0", ec="#b26b00", weight="bold",
            sub="20 frames\namplitude ÷ 20\nframe change ÷ 5\n→ 20 × 64 × 2", size=10.5)
f.right(inp, win)

x0 = 46
f.container(x0, Y - H / 2 - 4, x0 + 90, Y + H / 2 + 6, B_FC, B_EC, label="CNN + LSTM, TFLite INT8")
layers = [("Conv 3×3, 2 → 16", "BN, ReLU", True), ("Max pool 1 × 2", "Dropout 0.2", False),
          ("Conv 3×3, 16 → 32", "BN, ReLU", True), ("Max pool 1 × 2", "Dropout 0.2", False),
          ("Reshape", "20 steps × 512", False), ("LSTM, 32 units", "1 s → one vector", True),
          ("Dropout 0.5", None, False), ("Dense 16", "ReLU", False), ("Dense 3", "softmax", True)]
prev = win
for i, (t, s, hi) in enumerate(layers):
    b = f.bar(x0 + 6.5 + i * 9.6, Y, 6.8, H, t, sub=s, fc=B_IN if hi else "#ffffff", ec=B_EC)
    f.right(prev, b)
    prev = b

chk = f.box(149, Y, 20, H, "Two-sensor\nfall check", fc="#fdecea", ec="#c0392b", weight="bold",
            sub="FALL kept only\nif NODE002\nalso moved,\nelse MOVE", size=10.5)
risk = f.box(172, Y, 18, H, "Risk score", fc="#f6f8fa", weight="bold", sub="base 20/65/85\n× confidence\n+ energy bonus", size=10.5)
alert = f.box(197, Y, 22, H, "Alert ≥ 80.1", fc="#eef2ff", ec="#3b5bdb", weight="bold",
              sub="dashboard pop-up\nEXAONE 3.5 2.4B\nsummary", size=10.5)
f.right(prev, chk); f.right(chk, risk); f.right(risk, alert)

# NODE002 path along the bottom
yb = Y - H / 2 - 7
n2 = f.box(11, yb, 18, 6, "NODE002", fc="#f6f8fa", weight="bold", size=10)
f.poly([(20, yb), (149, yb), (149, Y - H / 2)], color="#c0392b", ls=(0, (4, 3)))
f.text(84, yb - 1.9, "energy of the second board over the last 5 s", size=8.8, color="#c0392b")

top = Y + H / 2 + 9
f.vnote(11, top, "FastAPI → Redis stream\n→ AI worker on a\nRaspberry Pi 5", to=(11, Y + H / 2))
f.vnote(33, top, "How strong the signal is\nand how fast it changes", to=(33, Y + H / 2))
f.vnote(91, top + 0.5, "≈ 75k parameters, 159 KB after INT8 quantization; three classes NORMAL / MOVE / FALL\nheld-out recordings (5-fold): 87.0 % of 1 s windows, 90.7 % of recordings correct",
        to=(91, Y + H / 2 + 6))
f.vnote(149, top, "NODE002 energy std > 0.03;\nlying down on a sofa\nstays MOVE", to=(149, Y + H / 2))
f.vnote(184.5, top, "Anomaly above 43; summary at\nmost once per bed every 2 min;\nhistory stored encrypted", to=(197, Y + H / 2))
f.save(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "model-architecture.png"))
