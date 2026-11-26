"""SiteNotes web server: a thin FastAPI layer over asr/ and extract.py.

    python main.py            # then open http://localhost:8000
    (Docker / Render: HOST=0.0.0.0 and PORT come from the environment.)

Endpoints (all paths are relative, so the app works behind a Cloudflare tunnel URL):
    GET  /            the single-page UI (static/index.html)
    GET  /health      public liveness check (Render pings it)
    GET  /login       access-code screen when ACCESS_CODE is set (see auth.py)
    GET  /info        which providers/models are configured (the UI uses it to spot fallbacks)
    POST /transcribe  multipart: audio (+ context)                  -> transcript (mishearings
                      fixed by cleanup.py), raw_transcript, corrections, timing
    POST /extract     JSON: transcript, context, language, recording_date -> action points
    POST /process     multipart: audio + same fields as /extract    -> both in one call

All real work lives in asr/ and extract.py (no FastAPI imports there), so a Gradio app.py
can reuse them later. Endpoints are plain `def`, so FastAPI runs them in a thread pool and
slow Gemini calls don't block other requests.
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import auth
from asr import get_asr
from audio import AudioError
from cleanup import cleanup
from config import BASE_DIR, settings
from extract import extract
from providers import ProviderError

log = logging.getLogger("sitenotes")
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    try:
        asr = get_asr()   # load the ASR provider once at startup (matters for local models)
        log.info("ASR ready: %s (%s)", asr.name, asr.model_id)
    except Exception as e:  # keep the server up so the UI can show the error
        log.error("ASR provider failed to start: %s", e)
    log.info("Extraction order: %s", " > ".join(settings.llm_providers))
    if auth.enabled():
        log.info("Access code gate: ON")
    else:
        log.warning("Access code gate: OFF (ACCESS_CODE is empty). Anyone with the URL can use the app.")
    log.info("Listening on http://%s:%d", settings.host, settings.port)
    yield


app = FastAPI(title="SiteNotes", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
auth.install(app)   # access-code gate: every route below needs the cookie when ACCESS_CODE is set


# --------------------------------------------------------------------------- errors
def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": message})


@app.exception_handler(AudioError)
async def _audio_error(_: Request, e: AudioError):
    return _error(400, str(e))


@app.exception_handler(ProviderError)   # Groq/Gemini failures, ExtractionError
async def _provider_error(_: Request, e: Exception):
    return _error(502, str(e))


@app.exception_handler(NotImplementedError)
async def _not_implemented(_: Request, e: NotImplementedError):
    return _error(500, str(e))


@app.exception_handler(RequestValidationError)
async def _bad_request(_: Request, e: RequestValidationError):
    first = e.errors()[0] if e.errors() else {}
    field = ".".join(str(x) for x in first.get("loc", [])[1:]) or "request"
    return _error(422, f"Invalid {field}: {first.get('msg', 'bad value')}")


@app.exception_handler(Exception)
async def _unexpected(_: Request, e: Exception):
    log.exception("Unexpected error")
    return _error(500, "Something went wrong on the server. Check the terminal for details.")


# --------------------------------------------------------------------------- helpers
ASR_MODELS = {"groq": settings.groq_asr_model, "gemini": settings.gemini_asr_model, "local_hf": settings.local_hf_model}
LLM_MODELS = {"groq": settings.groq_extract_model, "gemini": settings.gemini_extract_model, "ollama": settings.ollama_model}


def _primary(providers: list[str], models: dict[str, str]) -> str:
    """'provider:model' of the first provider in the chain, for spotting fallbacks in the UI."""
    first = providers[0] if providers else ""
    return f"{first}:{models.get(first, '')}"


def _save_upload(upload: UploadFile) -> Path:
    """Stream the upload to a temp file (ffmpeg needs a real, seekable file for .m4a)."""
    limit = settings.max_upload_mb * 1024 * 1024
    suffix = Path(upload.filename or "").suffix.lower() or ".audio"
    fd, name = tempfile.mkstemp(prefix="sitenotes_", suffix=suffix)
    path, size = Path(name), 0
    with os.fdopen(fd, "wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                break
            out.write(chunk)
    if size > limit or size == 0:
        path.unlink(missing_ok=True)
        if size == 0:
            raise HTTPException(400, "The uploaded file is empty.")
        raise HTTPException(413, f"The file is too large (limit {settings.max_upload_mb} MB).")
    return path


def _transcribe(upload: UploadFile, context: str = "") -> dict:
    """Speech to text, then the cleanup pass that fixes obvious mishearings (cleanup.py)."""
    path = _save_upload(upload)
    try:
        result = get_asr().transcribe(path)
    finally:
        path.unlink(missing_ok=True)
    start = time.perf_counter()
    cleaned = cleanup(result.transcript, context)
    return {
        "transcript": cleaned.text,               # what the UI shows and extraction uses
        "raw_transcript": result.transcript,      # exactly what speech recognition heard
        "corrections": cleaned.corrections_dicts(),
        "cleanup_model": cleaned.model_used,
        "duration": result.duration,
        "model_used": result.model_used,
        "time_taken": round(result.time_taken + time.perf_counter() - start, 2),
    }


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise HTTPException(422, "Invalid recording_date: use YYYY-MM-DD.")


# --------------------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "asr_providers": settings.asr_providers,
        "asr_primary": _primary(settings.asr_providers, ASR_MODELS),
        "llm_providers": settings.llm_providers,
        "extract_primary": _primary(settings.llm_providers, LLM_MODELS),
        "max_upload_mb": settings.max_upload_mb,
    }


@app.post("/transcribe")
def transcribe(audio: UploadFile = File(...), context: str = Form("")):
    return _transcribe(audio, context)


class ExtractRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=50_000)
    context: str = Field(default="", max_length=5_000)
    language: Literal["english", "hinglish"] = "english"
    recording_date: date | None = None


@app.post("/extract")
def extract_points(req: ExtractRequest):
    return extract(req.transcript, req.recording_date, req.context, req.language).to_dict()


@app.post("/process")
def process(
    audio: UploadFile = File(...),
    context: str = Form(""),
    language: Literal["english", "hinglish"] = Form("english"),
    recording_date: str = Form(""),
):
    transcription = _transcribe(audio, context)
    if not transcription["transcript"].strip():
        return {"transcription": transcription, "extraction": None, "detail": "No speech was detected."}
    extraction = extract(transcription["transcript"], _parse_date(recording_date), context, language).to_dict()
    return {"transcription": transcription, "extraction": extraction}


if __name__ == "__main__":
    import uvicorn

    # proxy_headers: behind Render's proxy, trust X-Forwarded-Proto so the app knows it's
    # served over https (the access cookie is then marked Secure).
    uvicorn.run(app, host=settings.host, port=settings.port, proxy_headers=True, forwarded_allow_ips="*")
