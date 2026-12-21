import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archlib import Fig, C

f = Fig(116, 74, scale=0.1)
f.title("Aitkoo service", "From a Wi-Fi packet to a bedside alert", y=70)
W = 23

f.panel(2, 6, 28, 58, "1  Sense")
n1 = f.box(15, 40, W, 9, "NODE001", fc=C["input"], sub="main sensor, 20/s", size=11.5, subsize=9.4)
n2 = f.box(15, 20, W, 9, "NODE002", fc=C["input"], sub="fall check, 20/s", size=11.5, subsize=9.4)

f.panel(30, 6, 58, 58, "2  Ingest")
b = f.stack(44, 14, W + 2, [("FastAPI", "POST /csi/raw", "svc"), ("Redis", "csi_log_stream", "store")], gap=10)

f.panel(60, 6, 86, 58, "3  Analyse")
wk = f.box(73, 14, W, 9, "AI worker", fc=C["conv"], sub="Raspberry Pi 5, INT8", size=11.5, subsize=9.2)
rd = f.box(73, 44, W, 9, "Redis", fc=C["store"], sub="csi_analysis_stream", size=11.5, subsize=9.2)
ex = f.box(78.5, 29, 13, 9, "EXAONE", fc=C["dense"], sub="risk ≥ 80.1", size=11, subsize=9)
f.arrow(66, wk[1] + wk[3] / 2, 66, rd[1] - rd[3] / 2)
f.arrow(78.5, wk[1] + wk[3] / 2, 78.5, ex[1] - ex[3] / 2, ls=(0, (4, 3)))
f.arrow(78.5, ex[1] + ex[3] / 2, 78.5, rd[1] - rd[3] / 2, ls=(0, (4, 3)))
c = [wk, ex, rd]

f.panel(88, 6, 114, 58, "4  Show")
ws = f.box(101, 42, W, 8, "FastAPI WebSocket", fc=C["svc"], sub="/ws/csi, /ws/alert", size=10.8, subsize=9.2)
da = f.box(101, 26, W, 8, "Dashboard", fc=C["ui"], sub="beds, pop-up alerts", size=11.5, subsize=9.2)
pg = f.box(101, 13, W, 7, "PostgreSQL", fc=C["store"], sub="encrypted history", size=11, subsize=9.2)
f.down(ws, da)
f.poly([(ws[0] + W / 2, ws[1]), (112, ws[1]), (112, pg[1]), (ws[0] + W / 2, pg[1])])

f.poly([(n1[0] + W / 2, n1[1]), (29, n1[1]), (29, b[0][1] + 1.5), (b[0][0] - (W + 2) / 2, b[0][1] + 1.5)])
f.poly([(n2[0] + W / 2, n2[1]), (29.8, n2[1]), (29.8, b[0][1] - 1.5), (b[0][0] - (W + 2) / 2, b[0][1] - 1.5)])
f.poly([(b[1][0] + (W + 2) / 2, b[1][1]), (59, b[1][1]), (59, wk[1]), (wk[0] - W / 2, wk[1])])
f.poly([(rd[0] + W / 2, rd[1]), (87, rd[1]), (87, ws[1]), (ws[0] - W / 2, ws[1])])

f.note(31, 2.6, "Dashed: summaries only for alerts. On each alert the last 600 risk scores are compressed and encrypted", size=9.8, color="#333333")
f.save(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "service-architecture.png"))
