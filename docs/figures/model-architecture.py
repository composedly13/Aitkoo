import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archlib import Fig, C

f = Fig(214, 66, scale=0.085)
f.title("Aitkoo activity model", "Camera-free fall alerts for hospital beds from Wi-Fi CSI", y=62)
Y, H = 28, 22

inp = f.box(11, Y, 18, H, "Wi-Fi CSI\nNODE001", fc=C["input"], weight="bold", sub="ESP32-S3 at the bed\n64 subcarriers\n20 frames/s", size=10.5)
win = f.box(33, Y, 18, H, "1 s window", fc=C["prep"], weight="bold",
            sub="20 frames\namplitude ÷ 20\nframe change ÷ 5\n→ 20 × 64 × 2", size=10.5)
f.right(inp, win)

x0 = 46
f.container(x0, Y - H / 2 - 4, x0 + 90, Y + H / 2 + 6, label="CNN + LSTM, TFLite INT8")
layers = [("Conv 3×3, 2 → 16", "BN, ReLU", "conv"), ("Max pool 1 × 2", "Dropout 0.2", "light"),
          ("Conv 3×3, 16 → 32", "BN, ReLU", "conv"), ("Max pool 1 × 2", "Dropout 0.2", "light"),
          ("Reshape", "20 steps × 512", "light"), ("LSTM, 32 units", "1 s → one vector", "seq"),
          ("Dropout 0.5", None, "light"), ("Dense 16", "ReLU", "dense"), ("Dense 3", "softmax", "out")]
prev = win
for i, (t, s, hi) in enumerate(layers):
    b = f.bar(x0 + 6.5 + i * 9.6, Y, 6.8, H, t, sub=s, fc=C[hi])
    f.right(prev, b)
    prev = b

chk = f.box(149, Y, 20, H, "Two-sensor\nfall check", fc=C["gate"], weight="bold",
            sub="FALL kept only\nif NODE002\nalso moved,\nelse MOVE", size=10.5)
risk = f.box(172, Y, 18, H, "Risk score", fc=C["prep"], weight="bold", sub="base 20/65/85\n× confidence\n+ energy bonus", size=10.5)
alert = f.box(197, Y, 22, H, "Alert ≥ 80.1", fc=C["out"], weight="bold",
              sub="dashboard pop-up\nEXAONE 3.5 2.4B\nsummary", size=10.5)
f.right(prev, chk); f.right(chk, risk); f.right(risk, alert)

# NODE002 path along the bottom
yb = Y - H / 2 - 7
n2 = f.box(11, yb, 18, 6, "NODE002", fc=C["input"], weight="bold", size=10)
f.poly([(20, yb), (149, yb), (149, Y - H / 2)], color="#1a1a1a", ls=(0, (4, 3)))
f.text(84, yb - 1.9, "energy of the second board over the last 5 s", size=8.8, color="#1a1a1a")

top = Y + H / 2 + 9
f.vnote(11, top, "FastAPI → Redis stream\n→ AI worker on a\nRaspberry Pi 5", to=(11, Y + H / 2))
f.vnote(33, top, "How strong the signal is\nand how fast it changes", to=(33, Y + H / 2))
f.vnote(91, top + 0.5, "≈ 75k parameters, 159 KB after INT8 quantization; three classes NORMAL / MOVE / FALL\nheld-out recordings (5-fold): 87.0 % of 1 s windows, 90.7 % of recordings correct",
        to=(91, Y + H / 2 + 6))
f.vnote(149, top, "NODE002 energy std > 0.03;\nlying down on a sofa\nstays MOVE", to=(149, Y + H / 2))
f.vnote(184.5, top, "Anomaly above 43; summary at\nmost once per bed every 2 min;\nhistory stored encrypted", to=(197, Y + H / 2))
f.save(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "model-architecture.png"))
