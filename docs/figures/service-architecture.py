import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archlib import Fig

f = Fig(190, 74, scale=0.085)
f.title("Aitkoo service", "From a Wi-Fi packet to a bedside alert", y=70)
Y, H = 33, 20
RD = dict(fc="#fff4e0", ec="#b26b00")
SV = dict(fc="#e8f0fb", ec="#2563b0")

b1 = f.box(12, Y + 7, 18, 10, "NODE001", fc="#f6f8fa", weight="bold", sub="main sensor", size=10)
b2 = f.box(12, Y - 7, 18, 10, "NODE002", fc="#f6f8fa", weight="bold", sub="fall check", size=10)
ing = f.box(38, Y, 20, H, "FastAPI ingest", **SV, weight="bold", sub="POST /csi/raw\n280-byte packets\n20 per second", size=10.5)
f.poly([(21, Y + 7), (25, Y + 7), (25, Y + 2), (28, Y + 2)])
f.poly([(21, Y - 7), (25, Y - 7), (25, Y - 2), (28, Y - 2)])
r1 = f.box(62, Y, 18, H, "Redis", **RD, weight="bold", sub="csi_log_stream", size=10.5)
wk = f.box(88, Y, 22, H, "AI worker", fc="#e8f5ec", ec="#2e8b57", weight="bold",
           sub="Raspberry Pi 5\nCNN + LSTM INT8\nfall check, risk", size=10.5)
r2 = f.box(114, Y, 18, H, "Redis", **RD, weight="bold", sub="csi_analysis_stream", size=10.5)
ws = f.box(140, Y, 20, H, "FastAPI", **SV, weight="bold", sub="WebSocket\n/ws/csi, /ws/alert", size=10.5)
da = f.box(171, Y + 7, 26, 10, "React dashboard", fc="#eef2ff", ec="#3b5bdb", weight="bold", sub="beds, pop-up alerts", size=10)
pg = f.box(171, Y - 9, 26, 10, "PostgreSQL", fc="#f6f8fa", weight="bold", sub="encrypted risk history", size=10)
f.right(ing, r1); f.right(r1, wk); f.right(wk, r2); f.right(r2, ws)
f.poly([(150, Y + 4), (154, Y + 4), (154, Y + 7), (158, Y + 7)])
f.poly([(150, Y - 4), (154, Y - 4), (154, Y - 9), (158, Y - 9)])
llm = f.box(101, Y + 22, 30, 9, "EXAONE 3.5 2.4B", fc="#fdecea", ec="#c0392b", weight="bold",
            sub="llama.cpp summary in Korean", size=10)
f.poly([(88, Y + H / 2), (88, Y + 22), (86, Y + 22)], arrow=False)
f.arrow(88, Y + H / 2, 88, Y + 17.5)
f.arrow(114, Y + 17.5, 114, Y + H / 2)

f.vnote(62, Y - H / 2 - 6, "Streams decouple ingest\nfrom the model", to=(62, Y - H / 2), va="top")
f.vnote(88, Y - H / 2 - 6, "1 s windows; FALL kept only\nif NODE002 also moved", to=(88, Y - H / 2), va="top")
f.vnote(140, Y - H / 2 - 6, "On each alert: last 600 risk\nscores compressed (Gorilla)\nand encrypted (Fernet)", to=(140, Y - H / 2), va="top")
f.note(118, Y + 22, "only when risk ≥ 80.1,\nat most once per bed\nevery 2 minutes", size=8.4)
f.save(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "service-architecture.png"))
