ARG BUILD_FROM=ghcr.io/home-assistant/base-python:3.14-alpine3.24

# Stage 1: Fetch static gasr binary + matching tools/, then export SODA en_us models (no C compiler)
FROM python:3.14-slim AS builder

ARG TARGETARCH
ARG BUILD_ARCH
ARG GITHUB_REPO=biemster/gasr
ARG GASR_VERSION=latest

EXPOSE 10300 8099

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir numpy marisa-trie

WORKDIR /work

RUN set -eu; \
    ARCH="${TARGETARCH:-${BUILD_ARCH:-$(uname -m)}}"; \
    case "${ARCH}" in \
        amd64|x86_64)  GARCH="amd64" ;; \
        arm64|aarch64) GARCH="arm64" ;; \
        *) echo "Unsupported architecture: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    if [ "${GASR_VERSION}" = "latest" ]; then \
        LATEST_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${GITHUB_REPO}/releases/latest")"; \
        TAG="${LATEST_URL##*/}"; \
    else \
        TAG="${GASR_VERSION}"; \
    fi; \
    test -n "${TAG}" && test "${TAG}" != "latest"; \
    BIN="gasr-${TAG}-linux-${GARCH}"; \
    curl -fsSL "https://github.com/${GITHUB_REPO}/releases/download/${TAG}/${BIN}" -o "/tmp/${BIN}"; \
    curl -fsSL "https://github.com/${GITHUB_REPO}/releases/download/${TAG}/${BIN}.sha256" -o "/tmp/${BIN}.sha256"; \
    (cd /tmp && sha256sum -c "${BIN}.sha256"); \
    mv "/tmp/${BIN}" /usr/local/bin/gasr; \
    chmod +x /usr/local/bin/gasr; \
    rm -f "/tmp/${BIN}.sha256"; \
    curl -fsSL "https://github.com/${GITHUB_REPO}/archive/refs/tags/${TAG}.tar.gz" -o /tmp/src.tar.gz; \
    tar -xzf /tmp/src.tar.gz --strip-components=1 -C /work --wildcards '*/tools/*'; \
    rm -f /tmp/src.tar.gz

RUN python3 /work/tools/export_conch.py /tmp/soda --output /tmp/conch_en_us.bin && \
    mkdir -p /models && \
    mv /tmp/conch_en_us.bin /models/conch_en_us.bin && \
    cp /tmp/soda/endtoendmodel/*.vocab.bin /models/ && \
    cp /tmp/soda/endtoendmodel/*.mean_stddev /models/ && \
    rm -rf /tmp/soda

# Stage 2: Home Assistant Alpine Python base image (S6-overlay v3 + Bashio, no C compiler)
FROM ${BUILD_FROM}

ARG BUILD_VERSION="1.0.3"
ARG BUILD_ARCH

RUN pip3 install --no-cache-dir --root-user-action=ignore "wyoming>=1.8,<2.0"

COPY --from=builder /usr/local/bin/gasr /usr/local/bin/gasr
COPY --from=builder /models /models
COPY rootfs /

# Ensure scripts are executable and register S6 services in whichever user bundle layout the base image uses
RUN chmod a+x \
        /etc/s6-overlay/s6-rc.d/gasr/run \
        /etc/s6-overlay/s6-rc.d/gasr/finish \
        /etc/s6-overlay/scripts/discovery && \
    if [ -d /etc/s6-overlay/user-bundles.d/user/contents.d ]; then \
        touch \
            /etc/s6-overlay/user-bundles.d/user/contents.d/gasr \
            /etc/s6-overlay/user-bundles.d/user/contents.d/discovery; \
    else \
        mkdir -p /etc/s6-overlay/s6-rc.d/user/contents.d && \
        touch \
            /etc/s6-overlay/s6-rc.d/user/contents.d/gasr \
            /etc/s6-overlay/s6-rc.d/user/contents.d/discovery; \
    fi

ENV PYTHONPATH="/usr/local/lib"

LABEL \
    io.hass.version="${BUILD_VERSION}" \
    io.hass.type="addon" \
    io.hass.arch="${BUILD_ARCH}" \
    org.opencontainers.image.title="gasr" \
    org.opencontainers.image.description="Streaming Conformer-Transducer ASR (SODA en_us) over Wyoming" \
    org.opencontainers.image.source="https://github.com/biemster/gasr"
