# kgap sandbox for Blender (part 3a): Blender 5.1.2 for Linux (the version installed on Windows for the
# G0 and screen tasks), background mode, run without network and without host mounts.
# Build: python scripts/kgap/sandbox.py build   (network is used only while building)
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
ARG BLENDER=blender-5.1.2-linux-x64
ARG SHA256=aaccb355f50183979b698bcce7467103a76261b5fa59f4972295842662a285fb
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils libgomp1 libgl1 libegl1 libx11-6 libxext6 libxrender1 libxi6 libxfixes3 \
      libxxf86vm1 libxkbcommon0 libsm6 libice6 libwayland-client0 libdecor-0-0 libglib2.0-0 tzdata \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSfo /tmp/b.tar.xz "https://download.blender.org/release/Blender5.1/$BLENDER.tar.xz" \
    && echo "$SHA256  /tmp/b.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/blender && tar -xJf /tmp/b.tar.xz -C /opt/blender --strip-components=1 && rm /tmp/b.tar.xz
COPY sbx-run.sh /opt/kgap/run.sh
RUN sed -i 's/\r$//' /opt/kgap/run.sh && chmod 755 /opt/kgap/run.sh && useradd -u 1000 -m -s /bin/sh kgap
ENV PATH=/opt/blender:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONIOENCODING=utf-8 HOME=/tmp
USER kgap
WORKDIR /tmp
ENTRYPOINT ["/opt/kgap/run.sh"]
