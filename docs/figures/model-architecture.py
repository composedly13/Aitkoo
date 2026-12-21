import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archlib import Fig, C

f = Fig(112, 112, scale=0.1)
f.title("Aitkoo activity model", "Camera-free fall alerts for hospital beds from Wi-Fi CSI", y=108)

f.panel(2, 8, 36, 52, "1  Input")
s1 = f.stack(19, 11, 28, [
    ("Wi-Fi CSI, NODE001", "64 subcarriers, 20 frames/s", "input"),
    ("1 s window", "20 frames", "prep"),
    ("Two channels", "amplitude ÷ 20, change ÷ 5", "prep"),
], gap=4.4)

f.panel(40, 8, 74, 100, "2  CNN + LSTM", "INT8")
s2 = f.stack(57, 11, 28, [
    ("Conv 3×3, 2 → 16", "BatchNorm, ReLU", "conv"),
    ("Max pool 1 × 2", "Dropout 0.2", "light"),
    ("Conv 3×3, 16 → 32", "BatchNorm, ReLU", "conv"),
    ("Max pool 1 × 2", "Dropout 0.2", "light"),
    ("Reshape", "20 steps × 512", "light"),
    ("LSTM, 32 units", None, "seq"),
    ("Dropout 0.5", None, "light"),
    ("Dense 16, ReLU", None, "dense"),
    ("Dense 3, softmax", "NORMAL / MOVE / FALL", "out"),
], gap=2.4)

f.panel(78, 8, 110, 62, "3  Decision")
s3 = f.stack(94, 20, 26, [
    ("Two-sensor check", "FALL kept only if NODE002 moved", "gate"),
    ("Risk score 0–100", "base × confidence + energy", "prep"),
    ("Alert ≥ 80.1", "pop-up + EXAONE summary", "out"),
], gap=4.4, subsize=9.2)
n2 = f.box(94, 13, 20, 5, "NODE002", fc=C["input"], weight="bold", size=11)
f.up(n2, s3[0])

top1, bot2 = s1[-1], s2[0]
f.poly([(top1[0] + top1[2] / 2, top1[1]), (38, top1[1]), (38, bot2[1]), (bot2[0] - bot2[2] / 2, bot2[1])])
top2, bot3 = s2[-1], s3[0]
f.poly([(top2[0] + top2[2] / 2, top2[1]), (76, top2[1]), (76, bot3[1]), (bot3[0] - bot3[2] / 2, bot3[1])])

f.note(4, 66, "Input tensor 20 × 64 × 2:\nhow strong the signal is\nand how fast it changes", size=10.5, color="#333333")
f.note(4, 80, "≈ 75k parameters, 159 KB INT8\nHeld-out recordings: 87.0 %\nof windows, 90.7 % of recordings", size=10.5, color="#333333")
f.note(79, 76, "Energy std of NODE002 over\nthe last 5 s > 0.03; lying down\non a sofa stays MOVE", size=10.5, color="#333333")
f.save(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "model-architecture.png"))
