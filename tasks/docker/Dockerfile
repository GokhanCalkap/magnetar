# Container image for the tasks: PostgreSQL 18.7 (base image), CPython 3.15.1 (standard library only), three
# environments with packages (3.14.5, 3.13.12 and 3.14.5 with pandas), rustc 1.94.1 (std only) and sample PE files from
# the Windows embeddable CPython 3.14.5 packages. The network is used only while building.
# Build in this folder's parent: docker build --platform linux/amd64 -t api-tasks:1 docker
FROM ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f AS uv

FROM postgres:18@sha256:64c8b0d31e4ab6ea665e8426ea406a94bf52de3c05b3a4a8bf713704eefa9328
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl unzip gcc libc6-dev libzstd1 libsystemd0 libssl3 \
      libgomp1 libgl1 libegl1 libx11-6 libxext6 libxrender1 libxi6 libxfixes3 libxkbcommon0 libsm6 libice6 libusb-1.0-0 tzdata \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
COPY requirements-py314.txt requirements-py313.txt /tmp/req/
# the venvs are reached through small wrapper scripts: a symlink to a venv's python would lose the venv
RUN uv python install 3.13.12 3.14.5 3.15.1 \
    && uv venv -p 3.14.5 /opt/venv/py314 && uv pip install -p /opt/venv/py314 -r /tmp/req/requirements-py314.txt \
    && uv venv -p 3.13.12 /opt/venv/py313 && uv pip install -p /opt/venv/py313 -r /tmp/req/requirements-py313.txt \
    && mkdir -p /opt/kgap/bin \
    && ln -s "$(uv python find 3.15.1)" /opt/kgap/bin/python3.15 \
    && printf '#!/bin/sh\nexec /opt/venv/py314/bin/python "$@"\n' > /opt/kgap/bin/python3.14 \
    && printf '#!/bin/sh\nexec /opt/venv/py313/bin/python "$@"\n' > /opt/kgap/bin/python3.13 \
    && chmod 755 /opt/kgap/bin/python3.14 /opt/kgap/bin/python3.13 \
    && rm -rf /tmp/uv-cache /tmp/req
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
RUN curl -sSf -o /tmp/rustup-init https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.94.1 \
    && rm /tmp/rustup-init && chmod -R a+rX /opt/rustup /opt/cargo
RUN mkdir -p /opt/kgap/pe && cd /tmp \
    && for a in amd64 win32; do \
         curl -sSfO "https://www.python.org/ftp/python/3.14.5/python-3.14.5-embed-$a.zip" \
         && mkdir -p "/opt/kgap/pe/$a" && unzip -q "python-3.14.5-embed-$a.zip" -d "/opt/kgap/pe/$a" \
         && rm "python-3.14.5-embed-$a.zip"; \
       done \
    && chmod -R a+rX,a-w /opt/kgap/pe
RUN useradd -u 1000 -m -s /bin/sh kgap \
    && mkdir -p /opt/pgdata && chown kgap /opt/pgdata \
    && su kgap -c "initdb -D /opt/pgdata -U postgres --auth=trust -E UTF8 --locale=en_US.utf8 >/dev/null"
# environment of the runtime data (pandas)
COPY requirements-pandas.txt /tmp/req/
RUN uv venv -p 3.14.5 /opt/venv/data && uv pip install -p /opt/venv/data -r /tmp/req/requirements-pandas.txt \
    && printf '#!/bin/sh\nexec /opt/venv/data/bin/python "$@"\n' > /opt/kgap/bin/python-data \
    && chmod 755 /opt/kgap/bin/python-data && rm -rf /tmp/uv-cache /tmp/req
COPY run.sh /opt/kgap/run.sh
RUN sed -i 's/\r$//' /opt/kgap/run.sh && chmod 755 /opt/kgap/run.sh
ENV PATH=/opt/kgap/bin:/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/postgresql/18/bin \
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
USER kgap
WORKDIR /tmp
ENTRYPOINT ["/opt/kgap/run.sh"]
