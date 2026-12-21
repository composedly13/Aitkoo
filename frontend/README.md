# Dashboard (React, Vite, Tailwind CSS)

Bed cards with live risk-score graphs, bed registration, and an alert pop-up with the summary. `/api` and `/ws`
are proxied to the backend (`VITE_BACKEND_URL`, default `http://app:8000` inside docker compose).

```bash
npm ci
VITE_BACKEND_URL=http://localhost:8000 npm run dev      # http://localhost:5173
npm run build
```

The temperature and SpO₂ tiles on the bed cards are fixed display values of the mock-up; they are not measured.
