# SiteNotes

Site supervisors record a voice note in casual Hinglish ("woh wala kaam shayad parso tak ho jayega"). SiteNotes turns it into clear action points: tasks, issues, material requests, progress updates and safety concerns, each with its location, owner, deadline and priority. Anything vague becomes a specific follow-up question instead of a guess.

Everything runs on free tiers: Groq for speech-to-text and extraction, with Gemini as an automatic fallback.

## How it works

```
audio (record in browser / WhatsApp .opus / .m4a / .mp3 / .webm / .wav)
  │  ffmpeg → 16 kHz mono; long notes split at quiet moments (≤ 5 min per chunk)
  ▼
Stage 1 · Speech to text         Groq whisper-large-v3 → whisper-large-v3-turbo → Gemini
  │  forced Hindi decoding + a Hinglish example sentence, site vocabulary and weekdays as
  │  the prompt, so English words stay in Latin script ("false ceiling का POP done है")
  ▼
Stage 1.5 · Cleanup              gpt-oss-20b → qwen3.8-27b → Gemini flash-lite (best effort)
  │  fixes clear mishearings only ("wrong site" → "wrong shade", "पंडे" → "Monday").
  │  The model returns a list of word fixes; Python applies them only when the words are
  │  unique in the transcript. Corrected words are underlined, original shown on hover.
  ▼
Stage 2 · Transcript → points    Groq gpt-oss-120b → gpt-oss-20b → qwen3.8-27b →
                                 Gemini 3.5 flash-lite → 3.1 flash-lite
  │  strict JSON schema + "never guess" rules + optional project context
  ▼
Python checks (no AI)
  ├─ dates.py        the model only labels "मंडे तक" as "next monday"; code computes the date
  ├─ grounding       each quote must exist in the transcript; a location is kept only if it
  │                  was said about that action (not just in the same sentence)
  ├─ vague places    "upar wala kamra" / "woh wala room" → "(unclear)" + "Which room?"
  │                  unless the project context names exactly one room
  ├─ "woh wala X"    an unnamed thing always gets a "Which X?" question
  ├─ names           a person must be named in the transcript or context, and no extra
  │                  name words (no invented surnames)
  └─ language        descriptions in Devanagari when English was asked → one retry
  ▼
UI: editable transcript · summary · cards grouped by type · clarification questions ·
    click a card to highlight its quote · Re-extract · copy for WhatsApp · download JSON
```

Every model has its own free quota. A model that hits a rate limit is skipped until it resets (a daily limit: until the next day), so the chain never dead-ends on an exhausted model. Every result shows which model answered; if a backup model was used, the UI says so.

## Project layout

| Path | What it does |
|---|---|
| `main.py` | FastAPI server: `/transcribe`, `/extract`, `/process`, `/info`, `/health` |
| `auth.py` | Access-code gate for hosted demos (`ACCESS_CODE`) |
| `asr/` | Speech-to-text providers behind one interface (`groq`, `gemini`, `local_hf` stub) + fallback chain |
| `cleanup.py` | Fixes obvious mishearings between the two stages |
| `extract.py` | Prompt, JSON schema, provider chain and the Python checks |
| `dates.py` | Relative dates ("parso", "agle hafte", "5 tarikh") → real dates |
| `audio.py` | ffmpeg decoding and silence-aware chunking |
| `groq_client.py`, `gemini_client.py`, `providers.py` | API clients, retries, fallbacks, timeouts |
| `static/` | The single-page UI (plain HTML/CSS/JS) and the access-code screen |
| `compare.py` | Transcribe every clip in `test_audio/` → `outputs/asr_report.md` |
| `run_extract.py` | Run extraction on those transcripts → `outputs/extractions/*.json` |

`asr/`, `extract.py` and `dates.py` don't depend on FastAPI, so the same logic can be wrapped in a Gradio app later.

## Run locally

Needs Python 3.11+ and ffmpeg (`winget install Gyan.FFmpeg` on Windows).

```bash
pip install -r requirements.txt
cp .env.example .env        # then add GROQ_API_KEY (and GEMINI_API_KEY for the fallback)
python main.py              # open http://localhost:8000
```

Free keys: Groq at https://console.groq.com/keys (no card) and Gemini at https://aistudio.google.com/apikey.

Testing the two stages on your own clips:

```bash
python compare.py                       # transcribes test_audio/*  → outputs/asr_report.md
python run_extract.py                   # extracts every transcript → outputs/extractions/
python run_extract.py --only "Recording (2)" --context "Rooms: kitchen, master bedroom"
```

## Configuration

All settings are environment variables (or `.env` locally). See `.env.example` for the full list.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | | Primary provider (required for the default setup) |
| `GEMINI_API_KEY` | | Fallback provider (optional but recommended) |
| `ACCESS_CODE` | empty | Shared code for the hosted demo. Empty = no code screen |
| `EXTRACT_CHAIN` | Groq gpt-oss-120b → gpt-oss-20b → qwen3.8-27b → Gemini 3.5 / 3.1 flash-lite | Extraction models, `provider:model`, in order |
| `CLEANUP_CHAIN` | Groq gpt-oss-20b → qwen3.8-27b → Gemini 3.5 / 3.1 flash-lite | Mishearing-fix models, in order |
| `ASR_PROVIDERS` | `groq,gemini` | Speech-to-text provider order |
| `GROQ_REASONING_EFFORT` | `medium` | `low` uses about half the tokens |
| `CLEANUP_ENABLED` | `true` | The mishearing-fix step between transcription and extraction |
| `FORCE_IPV4` | `true` | Avoids hangs on networks with a broken IPv6 route |
| `PORT` / `HOST` | `8000` / `127.0.0.1` | The Docker image uses `10000` / `0.0.0.0` |

## Share it

### Option A: Render (a permanent link for the team)

The repo includes a `Dockerfile` (Python 3.13 + ffmpeg). Render's free tier runs it as is.

1. Push this folder to a GitHub repo (private is fine). `.env`, `outputs/` and `test_audio/` are git-ignored, so no keys or recordings are uploaded.
2. On https://dashboard.render.com: **New → Web Service** → **Git Provider** → connect GitHub → pick the repo.
3. **Language: Docker**, Branch: `main`, Region: **Singapore** (closest to India), Instance Type: **Free**.
4. Under **Environment Variables** add `GROQ_API_KEY`, `GEMINI_API_KEY` and `ACCESS_CODE`.
5. Under **Advanced → Health Check Path**: `/health`.
6. **Deploy Web Service**. When the log shows `Listening on http://0.0.0.0:10000`, open the `https://<name>.onrender.com` URL, enter the access code, and share the URL and code with the team.

Free-tier behaviour: the service sleeps after 15 minutes without visits, and the first visit afterwards takes about a minute to wake it. 512 MB RAM is plenty (the app uses well under 200 MB). Nothing is stored on the server; results live in the browser until the page is closed, so use Copy / JSON to keep them.

### Option B: Cloudflare quick tunnel (from your own machine)

```bash
python main.py
cloudflared tunnel --url http://localhost:8000 --allowed-mail you@example.com --allowed-mail founder@example.com
```

Visitors enter their email and get a one-time PIN from Cloudflare. The URL changes every time the tunnel restarts, and the app is only reachable while your laptop is running it.

## Known limitations

- **Free-tier rate limits.** Each Groq model allows about 8,000 tokens per minute; one extraction uses about 3,700 on `gpt-oss-120b`, so roughly 2 notes per minute before `gpt-oss-20b`, then `qwen3.8-27b` (a Groq *preview* model), then Gemini flash-lite (500 requests a day each) take over. Rate-limited models are skipped until they reset. Whisper on Groq allows 20 requests per minute.
- **Speech recognition is not perfect.** The cleanup step fixes clear mishearings, but it deliberately leaves anything it isn't sure about. The transcript is editable, and **Re-extract** reruns stage 2 on the corrected text. `compare.py` / `run_extract.py` work on the raw transcripts, without cleanup.
- **The AI can still vary between runs.** The prompt rules plus the Python checks catch the important cases (made-up locations, wrong dates, vague rooms), but types and priorities can occasionally differ. Every point shows its source quote so it can be checked.
- **Clarification questions may quote the supervisor's words in Devanagari**, even in English mode.
- **Privacy.** Audio and transcripts are sent to Groq, and to Google when the fallback is used. Google's free Gemini tier may use the data to improve its products. Don't use it for sensitive client information without checking with the team.
- **Access is a shared code**, not individual accounts. Change `ACCESS_CODE` on Render to revoke everyone's access.
- **No storage.** Notes aren't saved anywhere; there is no history or search yet.
- **Uploads** are limited to 50 MB (about 4 hours of WhatsApp-quality audio). Local Whisper (`local_hf`) is a stub for a future GPU or Hugging Face version.
