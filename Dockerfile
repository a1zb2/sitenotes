# SiteNotes: Python + ffmpeg. Works on Render (free tier) or any Docker host.
# Secrets (GROQ_API_KEY, GEMINI_API_KEY, ACCESS_CODE) are NOT baked in: set them as
# environment variables on the host. .env is excluded by .dockerignore.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=10000

# ffmpeg converts browser/WhatsApp audio (.webm, .opus, .m4a ...) to 16 kHz mono WAV
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN useradd --create-home --uid 1000 sitenotes && chown -R sitenotes /app
USER sitenotes

EXPOSE 10000
# main.py reads HOST and PORT (Render sets PORT; 10000 is its default)
CMD ["python", "main.py"]
