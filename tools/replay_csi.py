#!/usr/bin/env python3
"""Replay recorded CSI (ai/data/raw/*.npy) to the backend as the ESP32 boards would send it: one 280-byte packet
per frame to POST /csi/raw, 20 frames per second. Use it to run and demonstrate the whole service without hardware.

    python tools/replay_csi.py                                   # NORMAL, MOVE, FALL, NORMAL scenario
    python tools/replay_csi.py --files FALL_1778949316_45samples.npy --loop
    python tools/replay_csi.py --node002 copy                    # also send a stand-in NODE002 stream

The dataset holds one sensor (NODE001). The service confirms a FALL only when the second sensor (NODE002) sees
movement at the same time; without it, FALL is reported as MOVE. `--node002 copy` sends the NODE001 frames again
as NODE002 so that the confirmation path can be exercised. It is a stand-in for demonstration, not a measurement.
Standard library and NumPy only."""
import argparse
import glob
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

PACKET = struct.Struct("<4s8sIIi64f")     # must match backend/services/csi_service.py and firmware/src/main.cpp
assert PACKET.size == 280
DATA = Path(__file__).resolve().parents[1] / "ai" / "data" / "raw"
SCENARIO = ["NORMAL_1778948816_284samples.npy", "MOVE_1778949168_45samples.npy",
            "FALL_1778949316_45samples.npy", "NORMAL_1778948845_300samples.npy"]


def packet(node_id, seq, frame, t0):
    return PACKET.pack(b"CSI!", node_id.encode()[:8], int((time.monotonic() - t0) * 1000) & 0xFFFFFFFF,
                       seq & 0xFFFFFFFF, -50, *[float(v) for v in frame])


def post(url, body):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/octet-stream"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/csi/raw")
    ap.add_argument("--files", nargs="*", help="recordings in ai/data/raw (default: a short scenario)")
    ap.add_argument("--rate", type=float, default=20.0, help="frames per second (20 on the boards)")
    ap.add_argument("--node002", choices=["none", "copy"], default="none")
    ap.add_argument("--loop", action="store_true")
    a = ap.parse_args()
    files = a.files or SCENARIO
    seq = {"NODE001": 0, "NODE002": 0}
    t0 = time.monotonic()
    while True:
        for name in files:
            x = np.load(DATA / name if not Path(name).is_absolute() else name)
            print(f"{name}: {len(x)} frames", flush=True)
            for frame in x:
                post(a.url, packet("NODE001", seq["NODE001"], frame, t0))
                seq["NODE001"] += 1
                if a.node002 == "copy":
                    post(a.url, packet("NODE002", seq["NODE002"], frame, t0))
                    seq["NODE002"] += 1
                time.sleep(1.0 / a.rate)
        if not a.loop:
            break


if __name__ == "__main__":
    main()
