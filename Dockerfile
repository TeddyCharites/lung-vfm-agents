# CUDA comes with the cu128 PyTorch wheels locked in uv.lock, so a slim base image is enough; the
# host only needs an NVIDIA driver and the container toolkit. No key, data or weight is copied in
# (see .dockerignore): they come from the environment and from mounted volumes.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
# Editable install: the code finds configs/ relative to src/
RUN uv sync --frozen --no-dev

ENV PATH=/opt/venv/bin:$PATH \
    DATA_DIR=/workspace/data \
    STORAGE_DIR=/workspace/storage \
    TORCH_HOME=/workspace/data/torch \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860 8000
CMD ["python", "-m", "lungvfm.ui.app"]
