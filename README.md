# EasyBee

EasyBee is a lightweight document comparison app with two workflows:

- **Document comparison** calculates word and character similarity and shows matching passages and phrases for two uploaded documents.
- **External source search** searches Wikipedia, Crossref, OpenAlex and arXiv, then compares available source text with the uploaded document. It requires explicit consent because selected excerpts are sent to those providers.

Similarity is evidence for review. It does not determine plagiarism, and external search only covers material returned by the registered providers.

## Requirements

- Python 3.10 or newer (Python 3.12 is supported)
- A modern browser

Install the backend dependencies in a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

Run the API from the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

The API listens on `http://127.0.0.1:8000`. Health information is available at `/api/health`; interactive API docs are at `/docs` during development. Run it behind an HTTPS reverse proxy for public hosting.

## Run the frontend locally

Serve the `frontend` directory with any static HTTP server. For example, with Node.js installed:

```powershell
cd frontend
npx http-server -p 5500
```

Open the address printed by the server. The frontend defaults to the API at `http://127.0.0.1:8000`. To point it at a different backend, update `EASYBEE_API_BASE` in `frontend/config.js`:

```js
window.EASYBEE_API_BASE = "https://your-api.example";
```

## Hosting configuration

The frontend and API are separate services. On the API host, set `EASYBEE_ENVIRONMENT=production` and `EASYBEE_CORS_ORIGINS` to a comma-separated list of exact HTTPS frontend origins, for example:

```text
EASYBEE_CORS_ORIGINS=https://your-project.web.app,https://your-project.firebaseapp.com
```

Production startup fails when the allowed origins are missing, wildcarded, malformed or use HTTP. API docs are disabled in production. Upload routes have per-process rolling limits (10 document comparisons and 3 external searches per client IP each minute by default); tune them with the variables in `.env.example`. These counters are local to each API process, so configure a shared rate limit at the hosting proxy when running multiple instances. Use `.env.example` as a settings reference; the app does not load `.env` automatically. If using OpenAlex, an optional `EASYBEE_OPENALEX_API_KEY` can be set on the backend. `EASYBEE_CONTACT_EMAIL` can set the email in provider identification headers. Keep secrets in the backend host's environment settings, never in frontend files or Git.

The root `firebase.json` points Firebase Hosting at `frontend/` and sets browser security headers. Set the Firebase project with the Firebase CLI before deploying. Configure `EASYBEE_API_BASE` in `frontend/config.js` for the HTTPS URL of the separately hosted API, and add the deployed Firebase origin to `EASYBEE_CORS_ORIGINS` on the API host.

`render.yaml` defines the API as a free Render web service. The free instance sleeps after inactivity and can be restarted by the host, so the first API call after idle can take longer and service availability is not guaranteed. It is suitable for a free demo, not a production service. Firebase Hosting serves the static frontend at `https://easybee-0904nadit.web.app` and `https://easybee-0904nadit.firebaseapp.com` after Hosting is initialized and deployed.

The API accepts TXT, PDF and DOCX files, up to 10 MB per uploaded file, and rejects request bodies larger than 21 MB before multipart parsing. At most four POST requests are processed concurrently per worker by default; configure `EASYBEE_MAX_CONCURRENT_UPLOADS` to match the memory available to each instance. PDF extraction is limited to 300 pages. Scanned PDFs without a text layer are not OCR processed. Documents are handled in memory for the request and are not stored by the app. Hosting should also enforce request timeouts and connection limits at its HTTPS proxy.

## API endpoints

- `GET /` — service and version
- `GET /api/health` — health status
- `POST /api/similarity` — multipart fields `document_a`, `document_b`
- `POST /api/plagiarism-check` — multipart fields `document`, `external_search_consent=true`; optional search-limit fields are documented in `/docs`

External providers can be unavailable or rate-limited. Provider failures are reported separately, and available results can still be returned. No single web-wide plagiarism percentage is calculated.

## Tests

Install dependencies, then from the repository root run:

```powershell
python -m pip install -r backend\requirements-dev.txt
python -m pytest -q
```
