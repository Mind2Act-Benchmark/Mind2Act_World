FROM node:22-bookworm-slim AS claude-code
RUN npm install -g @anthropic-ai/claude-code@2.1.332

FROM python:3.12-slim

ARG APT_MIRROR=
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s/deb.debian.org/$APT_MIRROR/g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl procps git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=claude-code /usr/local/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe /usr/local/bin/claude
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN chmod +x /usr/local/bin/claude \
    && claude --version \
    && pip install --no-cache-dir --index-url "$PIP_INDEX_URL" pillow==13.0.0 numpy==2.5.5 opencv-python-headless==5.1.0.95

COPY m2a_client /usr/local/bin/m2a
RUN chmod +x /usr/local/bin/m2a

WORKDIR /app
