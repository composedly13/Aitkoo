#pragma once

// Copy to include/config.h (ignored by git) and fill in.
#define WIFI_SSID       "your_ssid"
#define WIFI_PASSWORD   "your_password"

// Up to 8 characters. NODE001 = main sensor (activity model), NODE002 = fall-check sensor.
#define NODE_ID         "NODE001"
#define FASTAPI_URL     "http://<server-ip>:8000/csi/raw"
