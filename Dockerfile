# Stage 1: Build React + Vite SPA and headless HUD renderer bundle
FROM node:24-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Nginx static web container proxying /api/* to FastAPI
FROM nginx:1.27-alpine AS web
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=frontend-builder /build/frontend/dist /usr/share/nginx/html
EXPOSE 80

# Stage 3: Shared Python 3.12 AI & Backend runtime base
FROM python:3.12-slim AS python-base
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY ai_core /app/ai_core
COPY backend /app/backend
COPY schema /app/schema
COPY config /app/config
COPY scripts /app/scripts
COPY fixtures /app/fixtures
COPY eval /app/eval

# Stage 4: FastAPI backend API service
FROM python-base AS api
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist
EXPOSE 8000
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]

# Stage 5: Dedicated Redis/RQ AI Worker (with Node.js for headless HUD MP4 export)
FROM python-base AS worker
RUN curl -fsSL https://deb.nodesource.com/setup_24.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*
COPY frontend/package*.json /app/frontend/
RUN cd /app/frontend && npm install --omit=dev --no-audit --no-fund
COPY frontend/scripts /app/frontend/scripts
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist
CMD ["python", "-m", "backend.worker"]
