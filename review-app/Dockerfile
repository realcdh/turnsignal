# 빌드 컨텍스트는 저장소 루트 (docker-compose.yml 참고)
FROM node:22-slim AS web
WORKDIR /web
COPY review-app/frontend/package*.json ./
RUN npm ci
COPY review-app/frontend/ ./
RUN npm run build

FROM python:3.12-slim
# WITH_ENGINE=1 이면 torch 등 엔진 의존성까지 설치 (이미지가 수 GB 커짐)
ARG WITH_ENGINE=0
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY review-app/backend/requirements.txt ./requirements.txt
COPY requirements.txt ./requirements-engine.txt
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_ENGINE" = "1" ]; then pip install --no-cache-dir -r requirements-engine.txt lap pyyaml; fi
COPY turnsignal_app.py /app/engine/
COPY review-app/backend/*.py /app/backend/
COPY --from=web /web/dist /app/frontend/dist
ENV TURNSIGNAL_DIR=/app/engine DATA_DIR=/data
WORKDIR /app/backend
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
