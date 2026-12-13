FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

# unsloth требует эти пакеты для автосборки llama.cpp при экспорте в GGUF
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake \
        git \
        build-essential \
        libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src

# Базовый образ может содержать Python < 3.12, поэтому ставим нужный через uv.
RUN uv python install 3.12 \
    && uv sync --frozen --no-dev --package huefy-ml --python 3.12

ENV PATH="/app/.venv/bin:${PATH}"

CMD ["bash", "-c", "huefy-ml dataset && huefy-ml train"]
