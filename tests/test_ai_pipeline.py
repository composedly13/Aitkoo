"""AI worker without Redis or hardware: recorded CSI through the same Orchestrator the service runs.
A FALL is reported only when the second sensor (NODE002) shows movement at the same time."""
import sys
from pathlib import Path

import fakeredis
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ai" / "src"))
DATA = REPO / "ai" / "data" / "raw"


@pytest.fixture()
def orch(monkeypatch):
    monkeypatch.chdir(REPO / "ai")                      # model path in config is relative to ai/
    import redis
    server = fakeredis.FakeServer()
    monkeypatch.setattr(redis, "Redis", lambda *a, **k: fakeredis.FakeRedis(server=server))
    from core.orchestrator import Orchestrator
    o = Orchestrator()
    o.r = fakeredis.FakeRedis(server=server, decode_responses=True)
    return o


def run(o, name, node002=False):
    x = np.load(DATA / name)
    for i, frame in enumerate(x):
        if node002:
            o.process("NODE002", i, frame.tolist())
        o.process("NODE001", i, frame.tolist())
    rows = [f for _, f in o.r.xrange("csi_analysis_stream")]
    o.r.delete("csi_analysis_stream")
    return rows


def test_normal_recording_stays_normal(orch):
    rows = run(orch, "NORMAL_1778948816_284samples.npy")
    assert len(rows) == 284 - 19
    assert sum(r["label"] == "NORMAL" for r in rows) / len(rows) > 0.95
    assert not any(r["is_anomaly"] == "true" and float(r["risk_score"]) >= 80.1 for r in rows)


def test_fall_needs_second_sensor(orch):
    alone = run(orch, "FALL_1778949316_45samples.npy")
    assert not any(r["label"] == "FALL" for r in alone)            # no NODE002 data: reported as MOVE
    both = run(orch, "FALL_1778949316_45samples.npy", node002=True)
    falls = [r for r in both if r["label"] == "FALL"]
    assert falls and all(r["fall_confirmed"] == "true" for r in falls)
    assert max(float(r["risk_score"]) for r in falls) >= 80.1      # alert threshold of the dashboard
