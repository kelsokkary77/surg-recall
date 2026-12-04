# SurgRecall

Personal, single-user, mobile-first PWA for a practicing general and laparoscopic surgeon:
1. **Consult** *(Phase 2)*: Guideline-grounded decision support answered strictly from uploaded guideline PDFs.
2. **Train** *(Phase 3)*: Active-recall flashcards scheduled by FSRS with guideline-grounded case mutations.
3. **Library** *(Phase 1)*: PDF ingestion with table preservation, per-page quality flags, page inspector, manual flowchart notes, and hybrid BM25 + Vector + RRF search testing.

> **Recall aid. Verify against the source. De-identified data only.** It is not a diagnostic device.
>
> **Live deployment:** [https://surg-recall.mooo.com](https://surg-recall.mooo.com) *(protected by `APP_TOKEN`)*

---

## Local Setup (Mac + Tailscale)

1. Copy `.env.example` to `.env` (or let `./start.sh` create it with a random `APP_TOKEN`) and set:
   - `LLM_API_KEY` (and `LLM_BASE_URL`, `LLM_MODEL`, `EMBEDDING_MODEL` for OpenAI, Gemini, or DeepSeek)
   - Optional `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, and `EMBEDDING_FALLBACK_API_KEYS` if your chat LLM provider doesn't host embeddings or you want automatic backup keys on quota limits (for example: DeepSeek `deepseek-flash` for chat + Gemini `gemini-embedding-001` for embeddings)
   - `APP_TOKEN` (required in `X-App-Token` on every `/api/*` request)
2. Start the app:
   ```bash
   ./start.sh
   ```
   To force-reinstall dependencies and rebuild the frontend:
   ```bash
   ./start.sh --rebuild
   ```
3. Expose securely over HTTPS to your iPhone via Tailscale:
   ```bash
   tailscale serve https / http://127.0.0.1:8000
   ```
   Open the Tailscale HTTPS URL on iPhone Safari, tap **Share → Add to Home Screen**, and enter your `APP_TOKEN` once.

---

## Cloud Deployment (No Mac / No Tailscale Required)

SurgRecall serves both `/api/*` and the built PWA (`frontend/dist`) from a single port and stores all state (SQLite database + uploaded PDFs) under `DATA_DIR`.

1. Deploy using the included `Dockerfile` on **Fly.io**, **Railway**, **Render**, or any VPS behind HTTPS (Caddy/Nginx/Cloudflare).
2. Mount a **persistent volume** at `/app/data` so `surg_recall.db` and uploaded PDFs survive restarts/redeploys.
3. Set environment variables on your cloud service:
   - `HOST=0.0.0.0`
   - `PORT=8000` (or platform-injected `PORT`)
   - `DATA_DIR=/app/data`
   - `APP_TOKEN=<long-random-secret>` (required to unlock the UI and call `/api/*`)
   - `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`
4. Open your cloud HTTPS URL on iPhone Safari, install as a PWA, and enter your `APP_TOKEN`.

---

## Development & Tests

Run backend unit & API tests:
```bash
.venv/bin/pytest -v
```

Run frontend typecheck & production build:
```bash
cd frontend && npm run build
```

Run Vite dev server (proxies `/api` to `http://localhost:8000`):
```bash
cd frontend && npm run dev
```
