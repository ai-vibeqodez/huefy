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

# Сначала зависимости — слой кэшируется отдельно от кода
COPY pyproject.toml .
RUN uv pip install --system -r pyproject.toml

COPY src/ src/
RUN uv pip install --system --no-deps .

CMD ["bash", "-c", "huefy dataset && huefy train"]