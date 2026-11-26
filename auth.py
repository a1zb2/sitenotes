"""Shared access-code gate for hosted demos (ACCESS_CODE env var).

How it works:
  * Every request passes through AccessGate. Without a valid cookie, page requests
    are redirected to /login, and API requests get 401 JSON.
  * /login checks the code (constant-time compare) and sets an HttpOnly cookie holding
    an HMAC derived from the code, never the code itself. Changing ACCESS_CODE logs
    everyone out.
  * Failed attempts are rate-limited per IP (10 per 10 minutes) to stop guessing.
  * Public paths: /login, /logout, /health (for Render's health check), and /static/*
    (CSS/JS/icons only; they contain no data or secrets).
  * If ACCESS_CODE is empty the gate is off (handy locally; main.py logs a warning).

This is a shared password for a demo, not per-user accounts.
"""
from __future__ import annotations

import hashlib
import hmac
import threading
import time

from fastapi import FastAPI, Form, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config import BASE_DIR, settings

COOKIE = "sitenotes_access"
COOKIE_DAYS = 30
PUBLIC_PATHS = {"/login", "/logout", "/health"}
PUBLIC_PREFIXES = ("/static/",)
MAX_FAILS, FAIL_WINDOW = 10, 600   # per IP, seconds

_fails: dict[str, list[float]] = {}
_fails_lock = threading.Lock()


def enabled() -> bool:
    return bool(settings.access_code)


def _token() -> str:
    return hmac.new(settings.access_code.encode(), b"sitenotes-access-v1", hashlib.sha256).hexdigest()


def has_access(request: Request) -> bool:
    return not enabled() or hmac.compare_digest(request.cookies.get(COOKIE, ""), _token())


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")


def _locked(ip: str) -> bool:
    now = time.time()
    with _fails_lock:
        recent = [t for t in _fails.get(ip, []) if now - t < FAIL_WINDOW]
        _fails[ip] = recent
        return len(recent) >= MAX_FAILS


def _record_fail(ip: str) -> None:
    with _fails_lock:
        _fails.setdefault(ip, []).append(time.time())


class AccessGate(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES) or has_access(request):
            return await call_next(request)
        if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
            return RedirectResponse("login", status_code=303)
        return JSONResponse({"detail": "Access code required. Reload the page and enter the code."}, status_code=401)


def install(app: FastAPI) -> None:
    app.add_middleware(AccessGate)

    @app.get("/login", include_in_schema=False)
    def login_page(request: Request):
        if has_access(request):
            return RedirectResponse("./", status_code=303)
        return FileResponse(BASE_DIR / "static" / "login.html", headers={"Cache-Control": "no-cache"})

    @app.post("/login", include_in_schema=False)
    def login(request: Request, code: str = Form("")):
        if not enabled():
            return RedirectResponse("./", status_code=303)
        ip = _client_ip(request)
        if _locked(ip):
            return RedirectResponse("login?error=locked", status_code=303)
        if not hmac.compare_digest(code.strip().encode(), settings.access_code.encode()):
            _record_fail(ip)
            return RedirectResponse("login?error=wrong", status_code=303)
        response = RedirectResponse("./", status_code=303)
        response.set_cookie(
            COOKIE, _token(),
            max_age=COOKIE_DAYS * 24 * 3600,
            httponly=True, samesite="lax", path="/",
            secure=request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https",
        )
        return response

    @app.get("/logout", include_in_schema=False)
    def logout():
        response = RedirectResponse("login", status_code=303)
        response.delete_cookie(COOKIE, path="/")
        return response
