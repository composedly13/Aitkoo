"""The 280-byte CSI packet must be the same in the firmware, the backend and the replay tool."""
import re
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import replay_csi  # noqa: E402

C_SIZES = {"char": 1, "uint32_t": 4, "int32_t": 4, "float": 4}


def firmware_layout():
    src = (REPO / "firmware" / "src" / "main.cpp").read_text(encoding="utf-8")
    body = re.search(r"struct __attribute__\(\(packed\)\) BinaryPacket \{(.*?)\};", src, re.S).group(1)
    fields = re.findall(r"^\s*(char|uint32_t|int32_t|float)\s+(\w+)(?:\[(\d+)\])?;", body, re.M)
    return [(t, n, int(k or 1)) for t, n, k in fields]


def test_firmware_struct_matches_backend_format():
    from backend.services.csi_service import PACKET_FORMAT, PACKET_SIZE
    fields = firmware_layout()
    assert [n for _, n, _ in fields] == ["header", "node_id", "detected_at", "seq_num", "rssi", "csi_data"]
    assert sum(C_SIZES[t] * k for t, _, k in fields) == PACKET_SIZE == struct.calcsize(PACKET_FORMAT) == 280
    assert replay_csi.PACKET.format == PACKET_FORMAT


def test_backend_parses_replayed_packet():
    from backend.services.csi_service import parse_csi_packet
    frame = [float(i) / 4 for i in range(64)]
    tag, node, _, seq, rssi, csi = parse_csi_packet(replay_csi.packet("NODE002", 7, frame, 0.0))
    assert (tag, node, seq, rssi) == ("CSI!", "NODE002", 7, -50)
    assert csi == frame
