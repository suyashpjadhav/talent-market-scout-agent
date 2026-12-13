# Deploying Talent Market Scout

Deploy the backend on **Render** first, then the frontend on **Vercel**, then link CORS back on Render.

---

## 1. Deploy the Backend on Render

1. Open the [Render Dashboard](https://dashboard.render.com/) and click **New +** -> **Blueprint** (or **Web Service** connected to your GitHub repo).
2. If using **Blueprint**, Render reads `render.yaml` automatically (`talent-market-scout-api`, Python 3.12.8, `pip install -r requirements.txt`, `uvicorn api.main:app --host 0.0.0.0 --port $PORT --workers 1`, health check `/health`).
   - Note: `--workers 1` is intentional because the run registry, LangGraph `MemorySaver`, and `InMemoryStore` live in process memory.
3. Fill in the environment variables prompted by `render.yaml`:
   - `LLM_PROVIDER` = `google` (or `openai`)
   - `GOOGLE_API_KEY` = your Gemini API key
   - `LLM_MODEL` = `gemini-3.5-flash-lite`
   - `LLM_FALLBACK_MODEL` = `gemini-3.1-flash-lite`
   - `LLM_CACHE` = `true`
   - `RAPIDAPI_KEY` = your RapidAPI JSearch key
   - `JSEARCH_OFFLINE` = `false`
   - `MAX_PAGES_PER_RUN` = `8`
   - `ALLOWED_ORIGINS` = `http://localhost:3000` (temporary; update in Step 3)
4. Click **Apply** / **Create Web Service** and wait for the deploy to finish.
5. Copy your Render service URL, e.g. `https://talent-market-scout-api.onrender.com`.

---

## 2. Deploy the Frontend on Vercel

1. Open the [Vercel Dashboard](https://vercel.com/dashboard) and click **Add New...** -> **Project**.
2. Import the same GitHub repository.
3. Under **Configure Project**:
   - Set **Root Directory** to `web`.
   - Framework Preset: **Next.js** (auto-detected).
4. Under **Environment Variables**, add:
   - `API_URL` = your Render URL from Step 1 (e.g. `https://talent-market-scout-api-xbzm.onrender.com`, no trailing slash).
   - Browser requests go through Next.js rewrites (`/api/*` -> `${API_URL}/*`), avoiding cross-origin blocking from privacy shields like Brave Shields.
5. Click **Deploy** and copy your Vercel URL, e.g. `https://talent-market-scout.vercel.app`.

---

## 3. Update `ALLOWED_ORIGINS` on Render

1. Go back to your Render service -> **Environment**.
2. Update `ALLOWED_ORIGINS` to your Vercel URL (e.g. `https://talent-market-scout.vercel.app`, no trailing slash) as a second-layer CORS restriction. For multiple origins, separate with commas.
3. Save changes (Render will automatically redeploy with the updated origin).

---

## 4. Smoke Test

1. Open `https://<your-render-url>/health` in your browser and confirm it returns `{"status":"ok"}`.
2. Open `https://<your-vercel-url>`, enter `Data Analyst, Bangalore`, and click **Run**.
3. Click **Approve and search** on the search plan screen and confirm the full market brief renders.

---

## Troubleshooting CORS

If the UI shows `"Can't reach the server"` or requests fail:
- Confirm `API_URL` on Vercel is set to your Render URL with `https://` and **no trailing slash**, and redeploy Vercel if you changed it (Next.js reads `API_URL` at build/server startup for `/api/*` rewrites).
- Check `ALLOWED_ORIGINS` on Render matches the exact Vercel origin (`https://...` with **no trailing slash**).
- Wait for Render's redeploy after saving `ALLOWED_ORIGINS` (free instances also take up to ~60s to wake from sleep).
