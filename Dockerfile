FROM python:3.11-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The model is trained during the build, so it always matches the code, data and libraries.
FROM base AS train
ARG GIT_SHA=local
COPY src ./src
COPY dermatology.data .
RUN GIT_SHA=$GIT_SHA python -m src.train

FROM base
COPY src ./src
COPY app ./app
COPY --from=train /app/models ./models
RUN useradd --create-home appuser
USER appuser
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
