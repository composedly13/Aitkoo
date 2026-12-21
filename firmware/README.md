# Firmware (ESP32-S3)

Collects Wi-Fi CSI on an ESP32-S3 N16R8 (Arduino on ESP-IDF, PlatformIO) and posts one 280-byte packet per frame to
the backend, 20 frames per second. Two boards are used: `NODE001` (main sensor) and `NODE002` (fall check).

```bash
cp include/config.example.h include/config.h     # Wi-Fi SSID and password, NODE_ID, backend URL
pio run -t upload                                 # build and flash
pio device monitor                                # [OK] seq=... rssi=... csi_len=64
```

| File | Role |
|---|---|
| `src/csi_collector.cpp` | CSI callback (`esp_wifi_set_csi_rx_cb`), amplitude sqrt(I² + Q²) of up to 64 subcarriers, FreeRTOS queue |
| `src/main.cpp` | Wi-Fi connection and reconnection, UDP ping to the access point every 50 ms (keeps CSI at 20 Hz), packet, HTTP POST, LED on GPIO 48 while sending |
| `include/config.example.h` | settings template; `include/config.h` is ignored by git |

Wi-Fi: station mode, channel 13, 20 MHz (`WIFI_SECOND_CHAN_NONE`). Packet layout: [docs/architecture.md](../docs/architecture.md).
