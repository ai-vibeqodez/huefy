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

# 1. Копируем только манифесты пакетов, чтобы кэш зависимостей не слетал при правках кода
COPY pyproject.toml uv.lock ./
COPY src/huefy_core/pyproject.toml ./src/huefy_core/pyproject.toml
COPY src/huefy_ml/pyproject.toml ./src/huefy_ml/pyproject.toml
COPY src/huefy_bot/pyproject.toml ./src/huefy_bot/pyproject.toml

RUN uv python install 3.12 \
    && uv sync --frozen --no-dev --no-install-workspace --package huefy-ml --python 3.12

# 2. Копируем исходники и быстро доустанавливаем только сам workspace-пакет
COPY src ./src
RUN uv sync --frozen --no-dev --package huefy-ml --python 3.12

ENV PATH="/app/.venv/bin:${PATH}"

CMD ["bash", "-c", "huefy-ml dataset && huefy-ml train"]
