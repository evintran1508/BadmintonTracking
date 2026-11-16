# Multi-platform Dockerfile for BadmintonTracking AI Studio
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    NODE_ENV=production \
    PORT=3000

# Install system dependencies: FFmpeg, OpenGL, GLib, and curl for Node.js
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    libgl1 \
    libglib2.0-0 \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies with caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Install Node.js dependencies
COPY frontend/package*.json /app/frontend/
RUN cd /app/frontend && npm install --omit=dev

# Copy application source code
COPY . /app

# Ensure weights exist or download them if missing
RUN python -m scripts.download_weights || true

EXPOSE 3000 8000

# Start FastAPI backend in background and Node.js Studio in foreground
CMD ["sh", "-c", "python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 & exec node frontend/server.mjs"]

