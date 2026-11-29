FROM nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Berlin

RUN apt-get update \
    && apt-get install -y curl ca-certificates git tzdata build-essential \
    && ln -fs /usr/share/zoneinfo/$TZ /etc/localtime \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV CC=gcc CXX=g++

# Set the working directory and expose default Jupyter port 8888
WORKDIR /app
EXPOSE 8888

# Copy the project files into the image explicitly (SonarQube docker:S6470
# forbids copying the whole build context via `COPY . ...`): pyproject.toml
# is needed by `uv pip install -e .` below; configs/ and transformer/ are
# needed at runtime. One image covers both deployment styles:
# - locally, `docker run -v $(pwd):/app` shadows /app with the host dir
#   (same content), while the venv stays at /opt/venv
# - on platforms without a host mount (e.g. RunPod), the copied code is used
#   directly. `.dockerignore` keeps .git, data, outputs etc. out of the
#   build context entirely
COPY pyproject.toml /app/
COPY configs/ /app/configs/
COPY transformer/ /app/transformer/

ADD https://astral.sh/uv/0.13.10/install.sh /uv-installer.sh
ENV UV_INSTALL_DIR=/usr/local/bin
RUN sh /uv-installer.sh && rm /uv-installer.sh
# Keep uv's managed pythons outside `$HOME`, so that non-root container
# users can read them (/opt/venv symlinks into this directory)
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
# Create the venv at /opt/venv, outside /app: the README mounts the host
# dir over /app at runtime, which would shadow a venv baked into /app and
# make `uv run` re-install all packages into the mounted dir on first run
RUN uv python install 3.11.11 \
    && uv venv /opt/venv --python 3.11.11 \
    && uv pip install --python /opt/venv/bin/python -e . \
    && uv pip install --python /opt/venv/bin/python jupyter \
    && git config --global --add safe.directory /app
# Cache dirs under /tmp for runtime use only: they must be writable by
# non-root container users, so they are deliberately NOT used during the
# build above (that would leave root-owned files behind and cause
# "Permission denied" at runtime). By default, uv's cache and triton's
# driver.c cache live under `$HOME`, which is not writable with `--user`
ENV UV_CACHE_DIR=/tmp/uv-cache
ENV TRITON_CACHE_DIR=/tmp/triton-cache

# Use the baked venv by default; `uv run --no-project ...` then reuses it.
# UV_PROJECT_ENVIRONMENT additionally redirects project-mode uv commands
# (`uv run` / `uv sync`) to the baked venv, so no .venv is ever created in
# the mounted /app
ENV VIRTUAL_ENV=/opt/venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Keep the container alive when no command is given (e.g. a RunPod pod that
# is exec'd into via web terminal/SSH). `docker run ... <image> <command>`
# overrides CMD, so the README commands are unaffected.
CMD ["sleep", "infinity"]
