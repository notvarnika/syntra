# SYNTRA — Multimodal Human-Computer Interaction Framework

SYNTRA lets you control your desktop by combining **where you look** (gaze), **how you move your hand** (gestures) and **what you say** (voice). Each input alone is ambiguous; fused together they become a reliable command. Looking at Chrome, pinching and saying "open it" opens Chrome. Risky actions such as deleting a file need an explicit confirmation first.

> **Status:** the Python backend is functional. The React dashboard is in progress (Overview, Calibration, Personalization, Analytics and History pages).

---

## Features

- **Gaze tracking (WHERE):** MediaPipe FaceMesh iris and head-pose features mapped to screen coordinates, with optional 9-point polynomial calibration and gaze-dwell selection.
- **Hand gestures (HOW):** MediaPipe Hands with seven gestures: `POINT`, `PINCH`, `TWO_FINGERS`, `PALM`, `FIST`, `THUMBS_UP`, `THUMBS_DOWN`.
- **Voice (WHAT):** local speech recognition with Faster-Whisper and energy-based voice activity detection.
- **Intent parser:** a fast rule-based parser for common commands, with an optional local LLM (Ollama) fallback for complex requests.
- **Fusion engine:** a 2.5 s temporal window combines modalities into a weighted confidence score (default 0.40 gaze, 0.30 gesture, 0.30 voice). Disabled modalities are excluded from the score.
- **Context engine:** resolves references such as "it", "this" and "the first result" using recent gaze targets and the active window.
- **Security layer:** classifies actions as LOW, MEDIUM or HIGH risk. HIGH and MEDIUM actions wait for a thumbs-up or a spoken "confirm" (10 s timeout). Destructive actions with an unresolved target are blocked outright.
- **Personalization:** per-user profiles with their own weights, thresholds, dwell time and gesture-to-action mappings.
- **Analytics:** every action is logged with confidence, latency and risk level, plus a benchmark module for comparing modes.

## Architecture

```
Camera ──► Gaze Tracker ──┐
       └─► Gesture Tracker ┤
Mic ────► Voice Engine ────┤
                           ▼
                    Fusion Engine ◄── Context Engine
                           │
                           ▼
                    Security Layer
                           │
                           ▼
                    Action Executor ──► OS (mouse, keyboard, apps)
                           │
                           ▼
          SQLite/PostgreSQL logs ──► FastAPI REST + WebSocket ──► React dashboard
```

```
backend/
  run.py                  entry point (uvicorn on :8000)
  app/
    main.py               runtime loop, REST API, WebSocket
    config.py             settings and environment variables
    schemas.py            Pydantic models
    perception/           camera, gaze, gesture, voice, screen inspector
    intelligence/         intent parser, fusion engine, context engine
    execution/            security layer, action executor
    database/             SQLAlchemy models and CRUD
    evaluation/           benchmark recorder
  tests/                  pytest suite (fusion engine, security layer)
  data/                   calibration matrix, benchmarks CSV, screenshots
frontend/                 React + Vite + TypeScript dashboard (in progress)
```

## Requirements

- Python 3.10 or newer
- A webcam and a microphone
- Windows is the primary target (window inspection uses `pygetwindow`, which is Windows-only)
- Node.js 18 or newer for the dashboard
- Optional: [Ollama](https://ollama.com) for the LLM fallback parser

## Getting started

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python run.py
```

The API is served at `http://localhost:8000` and interactive docs at `http://localhost:8000/docs`. The first run downloads the Whisper model.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The dashboard runs at `http://127.0.0.1:5173` and proxies `/api` and `/ws` to the backend on port 8000.

### Optional: PostgreSQL

SQLite is used by default. To use PostgreSQL, start the database, install `psycopg2-binary` and set `DATABASE_URL`:

```bash
docker compose up -d
```

## Configuration

Create `backend/.env` to override any default:

| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_URL` | SQLite file in `backend/data` | Database connection string |
| `CAMERA_INDEX` | `0` | Webcam device index |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` / `CAMERA_FPS` | `1280` / `720` / `30` | Capture settings |
| `MIC_SAMPLE_RATE` | `16000` | Microphone sample rate |
| `WHISPER_MODEL_SIZE` | `base.en` | Faster-Whisper model |
| `WHISPER_COMPUTE_TYPE` | `int8` | Whisper compute type |
| `LLM_PROVIDER` | `ollama` | LLM fallback provider (only Ollama is implemented) |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2:3b` | Ollama settings |
| `DEFAULT_CONFIDENCE_THRESHOLD` | `0.50` | Minimum fusion score to act |
| `TEMPORAL_WINDOW_SECONDS` | `2.5` | Fusion time window |
| `SYNTRA_ENV` | `development` | Environment name |

## Using SYNTRA

### Gestures (default profile)

| Gesture | Action |
| --- | --- |
| Point (index finger) | Move the cursor |
| Pinch | Click, or open the app you are looking at |
| Two fingers | Scroll |
| Open palm | Stop |
| Fist | Grab (hold mouse button) |
| Thumbs up / down | Confirm / cancel a pending prompt |

### Example voice commands

`Open Chrome` · `Search for Python` · `Open the first result` · `Open the browser and search for MCA project ideas` · `Scroll down a little` · `Take a screenshot` · `Go back` · `Close that` · `Delete this file` (asks for confirmation)

### Calibration

Open the dashboard's Calibration page and click through the 9 points while looking at each one. The mapping is saved to `backend/data/calibration_matrix.json`. Re-calibrate if you change monitor or sit differently.

## Demo scenarios

`POST /api/simulate/demo/{id}` triggers each scenario without hardware input:

| ID | Scenario |
| --- | --- |
| 1 | Look at Chrome and pinch to open it |
| 2 | Voice only: "Open YouTube" |
| 3 | Gaze dwell selection |
| 4 | Fusion: gaze + pinch + "Open it" |
| 5 | Context chain: "Open Chrome", then "Search for Python" |
| 6 | Security: "Delete this file" waits for confirmation |

Commands are rate-limited by a 3-second global cooldown, so wait a few seconds between demos.

## API overview

| Endpoint | Purpose |
| --- | --- |
| `WS /ws/telemetry` | Live telemetry stream (gaze, gesture, voice, fusion score, camera preview) |
| `GET /api/health` | Service status |
| `POST /api/control/toggle` | Enable or pause OS control |
| `GET/PUT /api/settings` | Read or update the active profile |
| `GET /api/profiles` | List profiles |
| `GET /api/calibration/current-feature` | Current raw gaze feature |
| `POST /api/calibration/save` | Save a calibration |
| `POST /api/security/respond` | Confirm or cancel a pending prompt |
| `POST /api/simulate/demo/{id}` | Run a demo scenario |
| `POST /api/benchmark/trials` | Record a benchmark trial |
| `POST /api/benchmark/session/start` · `GET …/status` · `POST …/stop` | Automatic benchmark session |
| `GET /api/logs` | Recent action log |
| `GET /api/analytics` | Summary and benchmark metrics |

## Testing

```bash
cd backend
pip install pytest
python -m pytest tests -q
```

The current suite covers fusion scoring, disabled modalities, event ordering and pruning, conflicting-intent blocking and the security layer's handling of unresolved destructive targets.

## Safety and privacy

- Camera and microphone processing is **local**. Speech is transcribed on your machine. The only runtime network call is the optional local Ollama request; the dashboard also loads web fonts from Google Fonts, and the first run downloads the Whisper model.
- **Do not expose the backend to an untrusted network.** The server currently binds to `0.0.0.0` with CORS open to any origin, and the REST endpoints (including `/api/simulate/demo/{id}` and `/api/security/respond`) have no authentication. Run it only on a trusted machine or network until the roadmap items below are done.
- High-risk actions require explicit confirmation, but they act on whichever window is focused at that moment (for example, `DELETE_FILE` presses the Delete key). Use with care.
- Voice is always listening with no wake word, so a spoken "confirm" in the background can approve a pending prompt.
- PyAutoGUI's fail-safe is on: move the mouse to a screen corner to abort automation.

## Known limitations

- Webcam gaze accuracy is limited; calibration helps, but expect target-level, not pixel-level, precision.
- The 3-second global cooldown also applies to confirm/cancel commands, so a "confirm" spoken within 3 seconds of a prompt can be ignored.
- Window switching, closing and minimizing rely on `pygetwindow` and only work on Windows.
- Benchmark figures shown before any real trials are recorded are placeholders, not measured results.
- The Docker image for the backend is not supported, since it needs a camera, microphone and display. Docker is used only for PostgreSQL.

## Roadmap

- [ ] Bind to localhost by default, restrict CORS and enforce `API_AUTH_TOKEN`
- [ ] Wake word or push-to-talk
- [ ] Exempt confirm/cancel from the global cooldown
- [ ] Safer file deletion (move to recycle bin)
- [ ] Unit tests for the intent parser and the confirmation flow
- [ ] Real benchmark trial recording
- [ ] Complete the React dashboard components
- [ ] Gemini and OpenAI intent-parser providers

## Tech stack

Python, FastAPI, SQLAlchemy, MediaPipe, OpenCV, Faster-Whisper, scikit-learn, PyAutoGUI, React, Vite, TypeScript, Recharts.

## Author

<!-- Replace with your name, institution and contact details. -->

## License

<!-- Add a license (for example MIT) before publishing. -->
