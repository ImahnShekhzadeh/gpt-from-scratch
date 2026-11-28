FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Berlin

RUN apt-get update \
    && apt-get install -y curl ca-certificates git tzdata \
    && ln -fs /usr/share/zoneinfo/$TZ /etc/localtime \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory and expose default Jupyter port 8888
WORKDIR /app
EXPOSE 8888

COPY pyproject.toml .

ADD https://astral.sh/uv/0.9.0/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

RUN uv python install 3.11.11 \
    && uv venv --python 3.11.11 \
    && uv pip install -e . \
    && uv pip install jupyter \
    && git config --global --add safe.directory /app
