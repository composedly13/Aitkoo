# Backend (FastAPI)

Receives CSI packets, passes them to the AI worker through Redis, streams risk scores and alerts to the dashboard
over WebSocket, and stores beds and encrypted risk-score history in PostgreSQL.

| Endpoint | Role |
|---|---|
| `POST /csi/raw` | 280-byte CSI packet from a board → `csi_log_stream` |
| `POST /beds`, `GET /beds` | register and list beds (`bed_id`, `node_id`, nickname, age, condition) |
| `WS /ws/csi/{node_id}` | risk score of one bed for the live graph |
| `WS /ws/alert` | alert when a risk score crosses the threshold, then its updates and summary |
| `GET /metrics` | Prometheus metrics |

Run with the whole stack (`docker compose up` in the repository root) or alone:

```bash
pip install -r backend/requirements.txt
DATABASE_URL=... REDIS_HOST=localhost FERNET_KEY=... uvicorn backend.main:app --port 8000   # from the repository root
python -m pytest backend/tests
```
