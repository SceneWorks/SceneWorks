# syntax=docker/dockerfile:1.7@sha256:a57df69d0ea827fb7266491f2813635de6f17269be881f696fbfdf2d83dda33e
# Shared multi-target build for the Rust API and Rust worker images. The builder
# stage (base image, workspace COPYs, cargo build) was previously copy-pasted
# between docker/rust-api.Dockerfile and docker/rust-worker.Dockerfile, differing
# only in the `-p` target and the runtime apt packages (sc-4284 / F-INFRA-7).
#
# Build a specific image with `--target` + `--build-arg BIN=…`; docker-compose
# sets both per service:
#   docker build -f docker/rust.Dockerfile --target rust-api   --build-arg BIN=sceneworks-rust-api   .
#   docker build -f docker/rust.Dockerfile --target rust-api-embed --build-arg BIN=sceneworks-rust-api .
#   docker build -f docker/rust.Dockerfile --target rust-worker --build-arg BIN=sceneworks-rust-worker .

# Immutable CUDA worker base for the RunPod target. Its source inputs are
# checked by scripts/check-runpod-prebuilt-inputs.mjs before publication.
ARG RUNPOD_PREBUILT_CANDLE_IMAGE=ghcr.io/sceneworks/sceneworks-runpod@sha256:9ed228be2079a6ca7ffa528093bf846986637929e62a3ccebe029db8374fbcaf

# Production SPA bundle for the opt-in rust-api-embed target. The plain rust-api
# target has no dependency on this stage, so it neither installs Node packages nor
# embeds web assets. The license corpus is imported directly by the production UI.
FROM node:22-bookworm-slim@sha256:4b150b48b4116e2a22f2c39cc27025fbf4f153e2078fd3b14d159fdb5c7279da AS web-builder
WORKDIR /app
COPY apps/web/package.json apps/web/package-lock.json ./apps/web/
RUN --mount=type=cache,target=/root/.npm npm ci --prefix apps/web
COPY apps/web ./apps/web
COPY apps/desktop/licenses ./apps/desktop/licenses
# Model Manager's build-time projection authenticates the retained CUDA evidence through the
# repository packager. These are build inputs only; the emitted browser payload is compact.
COPY scripts ./scripts
COPY config ./config
COPY packages/schemas ./packages/schemas
# The editor-guides Vite plugin bundles these first-party documents, and the help topics
# under docs/help (including the sidecar that makes the three guides topics).
COPY docs/film-script-writing.md docs/film-editor.md docs/refmods.md ./docs/
COPY docs/help ./docs/help
# Explicit empty (not unset): apps/web/src/api.js maps this to window.location.origin.
ENV VITE_API_BASE_URL=""
# Guard the built artifact, not just the Dockerfile environment declaration:
# an unset value bakes the local-Vite fallback into the production bundle.
RUN npm run build --prefix apps/web \
    && ! grep -R -q "http://localhost:8000" apps/web/dist

FROM rust:1-bookworm@sha256:9181b56c2a21ab1d5e73cffe04fc762426d30aa7fac3c91141dd033f49a7fc8b AS builder
# Which workspace binary to build (sceneworks-rust-api | sceneworks-rust-worker).
ARG BIN=sceneworks-rust-api
# Allows resource-constrained local builds without slowing the CI default.
ARG CARGO_BUILD_JOBS
WORKDIR /app

COPY Cargo.toml Cargo.lock rust-toolchain.toml rustfmt.toml ./
# Cargo resolves every root path patch even for server-only fetches. Copy the
# complete local dependency closure before the manifest-only cargo fetch layer.
COPY vendor ./vendor
COPY .cargo/config.toml ./.cargo/config.toml
COPY crates/sceneworks-core/Cargo.toml ./crates/sceneworks-core/Cargo.toml
COPY crates/sceneworks-options/Cargo.toml ./crates/sceneworks-options/Cargo.toml
COPY crates/sceneworks-options-wasm/Cargo.toml ./crates/sceneworks-options-wasm/Cargo.toml
COPY crates/sceneworks-worker/Cargo.toml ./crates/sceneworks-worker/Cargo.toml
COPY crates/sceneworks-image-quality/Cargo.toml ./crates/sceneworks-image-quality/Cargo.toml
COPY crates/sceneworks-memory-adapter/Cargo.toml ./crates/sceneworks-memory-adapter/Cargo.toml
COPY crates/sceneworks-mcp/Cargo.toml ./crates/sceneworks-mcp/Cargo.toml
COPY apps/rust-api/Cargo.toml ./apps/rust-api/Cargo.toml
COPY apps/rust-worker/Cargo.toml ./apps/rust-worker/Cargo.toml
COPY apps/desktop/Cargo.toml ./apps/desktop/Cargo.toml

RUN mkdir -p \
      apps/desktop/src \
      apps/rust-api/src \
      apps/rust-worker/src \
      crates/sceneworks-core/src \
      crates/sceneworks-options/src \
      crates/sceneworks-options-wasm/src \
      crates/sceneworks-worker/src \
      crates/sceneworks-image-quality/src \
      crates/sceneworks-memory-adapter/src/bin \
      crates/sceneworks-mcp/src \
    && printf 'fn main() {}\n' > apps/desktop/src/main.rs \
    && printf 'fn main() {}\n' > apps/rust-api/src/main.rs \
    && printf 'fn main() {}\n' > apps/rust-worker/src/main.rs \
    && touch crates/sceneworks-options/src/lib.rs crates/sceneworks-options-wasm/src/lib.rs crates/sceneworks-core/src/lib.rs crates/sceneworks-worker/src/lib.rs crates/sceneworks-image-quality/src/lib.rs crates/sceneworks-mcp/src/lib.rs \
      crates/sceneworks-memory-adapter/src/lib.rs \
      crates/sceneworks-memory-adapter/src/bin/candle.rs \
      crates/sceneworks-memory-adapter/src/bin/mlx.rs

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    cargo fetch --locked

COPY crates ./crates
COPY tests/fixtures/describer-compare/pulid-flux-portrait.png ./tests/fixtures/describer-compare/pulid-flux-portrait.png
COPY apps/rust-api ./apps/rust-api
COPY apps/rust-worker ./apps/rust-worker
COPY apps/web/content-security-policy.txt ./apps/web/content-security-policy.txt
# Copied purely to satisfy workspace membership (the desktop crate is in the
# workspace but is not built into either image).
COPY apps/desktop/Cargo.toml ./apps/desktop/Cargo.toml
COPY apps/desktop/build.rs ./apps/desktop/build.rs
# The builtin catalog: `sceneworks-core` embeds these manifests via `include_str!`
# so the API can seed an empty config dir, which means they must exist in the
# build context (not just the runtime bind mount) or the compile can't read them.
COPY config ./config
# `crates/sceneworks-core/build.rs` validates the product manifest against the
# JSON Schema at compile time, so the schema tree must be in the Rust build
# context just like `config` above.
COPY packages/schemas ./packages/schemas
# Same constraint, second source (sc-16080): `sceneworks-core` embeds generated calibration
# evidence and video-curve inputs via `include_str!`, and those embeds are NOT test-gated, so a
# release build of the API cannot compile without them.
#
# Deliberately the two singleton embeds plus the LTX evidence family rather than
# copying all of `docs/generated`: that directory may hold non-embedded generated reports,
# so copying only the embedded files avoids invalidating this layer on unrelated edits.
#
# Every `include_str!`/`include_bytes!` that reaches outside its crate needs a line
# here, or the Docker build breaks while `cargo build` on a checkout stays green — the
# two see different trees. Embeds inside `mod tests` are exempt: this stage builds
# `--release` without tests.
#
# `docs/calibration/<campaign>/` is copied as a DIRECTORY, one line per campaign — unlike
# `docs/generated/`, whose per-file lines copy only the compiled-in calibration artifacts. A campaign directory is append-only immutable evidence, so nothing in it invalidates this
# layer that the image does not already depend on. It used to be one COPY per corpus, and the
# sc-22738 campaign's 112 anchors pushed this stage past Docker's overlay layer limit (~125): the
# `parity-docker` lane died with `max depth exceeded` on layer 126/143 rather than any build error.
# Adding a campaign is one new line here; adding an anchor to an existing campaign is none.
COPY docs/generated/memory-calibration-evidence.json ./docs/generated/
COPY docs/generated/video-memory-curves.json ./docs/generated/
COPY docs/generated/ltx-mlx-*.json ./docs/generated/
COPY docs/calibration/sc-18791/ ./docs/calibration/sc-18791/
COPY docs/calibration/sc-15859/ ./docs/calibration/sc-15859/
COPY docs/calibration/sc-22738/ ./docs/calibration/sc-22738/
COPY docs/calibration/sc-24114/ ./docs/calibration/sc-24114/
COPY docs/calibration/sc-25690/ ./docs/calibration/sc-25690/
COPY docs/calibration/sc-25909/ ./docs/calibration/sc-25909/
COPY docs/calibration/sc-24217/ ./docs/calibration/sc-24217/
COPY docs/calibration/sw-f363-candle/ ./docs/calibration/sw-f363-candle/
COPY docs/calibration/sw-f363-q8/ ./docs/calibration/sw-f363-q8/
COPY docs/calibration/sw-f363/ ./docs/calibration/sw-f363/
COPY docs/calibration/sw-f287/ ./docs/calibration/sw-f287/
COPY docs/calibration/sw-f398/ ./docs/calibration/sw-f398/
COPY docs/calibration/sw-7490/ ./docs/calibration/sw-7490/
COPY docs/calibration/sw-resident-large/ ./docs/calibration/sw-resident-large/
COPY docs/calibration/sw-7549-candle/ ./docs/calibration/sw-7549-candle/
COPY docs/calibration/sw-7549-mlx/ ./docs/calibration/sw-7549-mlx/
COPY docs/calibration/sw-7549-final-iris-3b-mlx/ ./docs/calibration/sw-7549-final-iris-3b-mlx/
COPY docs/calibration/sw-7549-final-krea-2-raw-candle/ ./docs/calibration/sw-7549-final-krea-2-raw-candle/
COPY docs/calibration/sw-7549-final-ltx-2-3-mlx/ ./docs/calibration/sw-7549-final-ltx-2-3-mlx/
COPY docs/calibration/sw-7549-final-iris-3b-candle/ ./docs/calibration/sw-7549-final-iris-3b-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-bf16-3-candle/ ./docs/calibration/sw-7549-final-ltx-2-5-bf16-3-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ ./docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/
COPY docs/calibration/sw-7549-final-ltx-2-5-q4-2-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q4-2-mlx/
COPY docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/ ./docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/
COPY docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/
COPY docs/calibration/sw-f410-scail2/ ./docs/calibration/sw-f410-scail2/
COPY docs/calibration/sw-7549-final-mlx-resume-flux2-dev-bf16/ ./docs/calibration/sw-7549-final-mlx-resume-flux2-dev-bf16/
COPY docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/ ./docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/
COPY docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/ ./docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/
COPY docs/calibration/sw-7549-final-mlx-resume-wan-2-2-vace-fun-14b-1-progress/ ./docs/calibration/sw-7549-final-mlx-resume-wan-2-2-vace-fun-14b-1-progress/
COPY docs/generated/krea-candle-five-rung-sc-11045.json ./docs/generated/
COPY docs/generated/qwen-candle-five-rung-sc-15817.json ./docs/generated/

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/app/target \
    cargo fetch --locked \
    && cargo build --locked --offline -p "${BIN}" --release \
    && mkdir -p /out \
    && cp "target/release/${BIN}" "/out/${BIN}"

# --- Rust API runtime ---------------------------------------------------------
FROM debian:bookworm-slim@sha256:99c0b25c46d0214d5a2091092e7908907dcaecd6a962cde0ac700acee222b6f3 AS rust-api

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 sceneworks \
    && useradd --uid 1000 --gid sceneworks --create-home --shell /usr/sbin/nologin sceneworks

ENV HOME=/home/sceneworks

COPY --from=builder /out/sceneworks-rust-api /usr/local/bin/sceneworks-rust-api

USER sceneworks
CMD ["sceneworks-rust-api"]

# --- Rust API + embedded production web runtime ------------------------------
# Start from the unchanged API builder, add only the Node-built dist tree that
# rust-embed consumes, and rebuild the API with the opt-in feature. Deriving the
# runtime from rust-api keeps its packages and command identical to the plain image.
FROM builder AS embed-builder

COPY --from=web-builder /app/apps/web/dist ./apps/web/dist

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/app/target \
    cargo fetch --locked \
    && cargo build --locked --offline -p sceneworks-rust-api --release --features embed-web \
    && mkdir -p /out \
    && cp target/release/sceneworks-rust-api /out/sceneworks-rust-api

FROM rust-api AS rust-api-embed

COPY --from=embed-builder /out/sceneworks-rust-api /usr/local/bin/sceneworks-rust-api

# --- Rust worker runtime ------------------------------------------------------
FROM debian:bookworm-slim@sha256:99c0b25c46d0214d5a2091092e7908907dcaecd6a962cde0ac700acee222b6f3 AS rust-worker

# ffmpeg: candle video lanes encode mp4. No Python here: model downloads are the
# native in-process `ensure_hf_files_cached` path (sc-12227 / sc-12232), so the
# retired `huggingface_hub[cli]` venv is gone — keeping this image Python-free
# (epic 3482). Don't re-add the hf CLI; it would bypass the native download watchdog.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 sceneworks \
    && useradd --uid 1000 --gid sceneworks --create-home --shell /usr/sbin/nologin sceneworks

ENV HOME=/home/sceneworks

COPY --from=builder /out/sceneworks-rust-worker /usr/local/bin/sceneworks-rust-worker

USER sceneworks
CMD ["sceneworks-rust-worker"]

# --- Candle GPU worker build (CUDA; compute_80 PTX → sm_120) ------------------
# Separate builder: the candle backend needs the CUDA toolkit (nvcc) to compile
# candle-kernels, which the stock rust:bookworm builder above lacks. CUDA 12.9 is the
# toolchain the candle lane builds + validates against (server-candle-linux.yml + the
# dev box). CUDA_COMPUTE_CAP=80 emits compute_80 PTX the driver JITs forward to sm_120
# (RTX PRO 6000) — one binary covers Ampere→Blackwell, matching the Windows desktop
# bundle (build-sidecar.mjs) and the Linux candle CI lane. NB: that forward-JIT story
# holds for the DENSE (PTX) kernels only; the GGUF quant/moe kernels are a static SASS
# libmoe.a whose multi-arch coverage (sm_80+sm_90+sm_120 + compute_120 PTX) comes from
# the root Cargo.toml [patch] onto the inference repo's vendored candle-kernels
# (sc-7544 / sc-13510 — guarded by candle_kernels_patch_guard). The backend-candle
# feature lives on the sceneworks-worker library crate, enabled through the thin binary
# (epic 5483 Phase 7 / sc-5503 — the Docker torch→candle cutover).
FROM nvidia/cuda:12.9.1-devel-ubuntu22.04@sha256:bd4e2680a261c212f1e2fea241606f71497dc67a417f73175d794ec8212b5ba8 AS candle-builder
ARG CARGO_BUILD_JOBS
ENV DEBIAN_FRONTEND=noninteractive
# build-essential + pkg-config for the CUDA/native build scripts; libssl-dev because
# native-tls (pulled transitively by the worker's deps) links system OpenSSL on Linux
# — the Windows host build uses schannel instead, so this only surfaces here.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential pkg-config libssl-dev procps python3 \
    && rm -rf /var/lib/apt/lists/*
# Rust toolchain. The default rustup profile ships rustfmt+clippy; the COPY'd
# rust-toolchain.toml (a pinned concrete version + those components) is what any
# in-repo cargo actually resolves, auto-installed by rustup on first use.
ARG TARGETARCH
RUN case "$TARGETARCH" in \
      amd64) rustup_arch=x86_64; rustup_sha=20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c ;; \
      arm64) rustup_arch=aarch64; rustup_sha=e3853c5a252fca15252d07cb23a1bdd9377a8c6f3efa01531109281ae47f841c ;; \
      *) echo "Unsupported rustup architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac \
    && curl --proto '=https' --tlsv1.2 -sSfLo /tmp/rustup-init "https://static.rust-lang.org/rustup/archive/1.28.2/${rustup_arch}-unknown-linux-gnu/rustup-init" \
    && echo "$rustup_sha  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init && /tmp/rustup-init -y && rm /tmp/rustup-init
ENV PATH="/root/.cargo/bin:/usr/local/cuda/bin:${PATH}"
ENV CUDA_PATH=/usr/local/cuda
ARG CUDA_COMPUTE_CAP=80
ENV CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP}
WORKDIR /app

# Dependency-graph layer (mirrors the builder above): COPY the manifests + stub
# entrypoints, then `cargo fetch` so the candle dependency tree (candle-gen +
# candle/cudarc, all public git deps) caches independently of source edits.
COPY Cargo.toml Cargo.lock rust-toolchain.toml rustfmt.toml ./
# Cargo resolves every root path patch even for server-only fetches. Copy the
# complete local dependency closure before the manifest-only cargo fetch layer.
COPY vendor ./vendor
COPY .cargo/config.toml ./.cargo/config.toml
COPY crates/sceneworks-core/Cargo.toml ./crates/sceneworks-core/Cargo.toml
COPY crates/sceneworks-options/Cargo.toml ./crates/sceneworks-options/Cargo.toml
COPY crates/sceneworks-options-wasm/Cargo.toml ./crates/sceneworks-options-wasm/Cargo.toml
COPY crates/sceneworks-worker/Cargo.toml ./crates/sceneworks-worker/Cargo.toml
COPY crates/sceneworks-image-quality/Cargo.toml ./crates/sceneworks-image-quality/Cargo.toml
COPY crates/sceneworks-memory-adapter/Cargo.toml ./crates/sceneworks-memory-adapter/Cargo.toml
COPY crates/sceneworks-mcp/Cargo.toml ./crates/sceneworks-mcp/Cargo.toml
COPY apps/rust-api/Cargo.toml ./apps/rust-api/Cargo.toml
COPY apps/rust-worker/Cargo.toml ./apps/rust-worker/Cargo.toml
COPY apps/desktop/Cargo.toml ./apps/desktop/Cargo.toml
RUN mkdir -p \
      apps/desktop/src apps/rust-api/src apps/rust-worker/src \
      crates/sceneworks-core/src crates/sceneworks-options/src crates/sceneworks-options-wasm/src crates/sceneworks-worker/src crates/sceneworks-image-quality/src \
      crates/sceneworks-memory-adapter/src/bin crates/sceneworks-mcp/src \
    && printf 'fn main() {}\n' > apps/desktop/src/main.rs \
    && printf 'fn main() {}\n' > apps/rust-api/src/main.rs \
    && printf 'fn main() {}\n' > apps/rust-worker/src/main.rs \
    && touch crates/sceneworks-options/src/lib.rs crates/sceneworks-options-wasm/src/lib.rs crates/sceneworks-core/src/lib.rs crates/sceneworks-worker/src/lib.rs crates/sceneworks-image-quality/src/lib.rs crates/sceneworks-mcp/src/lib.rs \
      crates/sceneworks-memory-adapter/src/lib.rs \
      crates/sceneworks-memory-adapter/src/bin/candle.rs \
      crates/sceneworks-memory-adapter/src/bin/mlx.rs
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    cargo fetch --locked

COPY crates ./crates
COPY tests/fixtures/describer-compare/pulid-flux-portrait.png ./tests/fixtures/describer-compare/pulid-flux-portrait.png
COPY scripts/fetch-flash-prebuilt.py ./scripts/fetch-flash-prebuilt.py
COPY apps/rust-api ./apps/rust-api
COPY apps/rust-worker ./apps/rust-worker
COPY apps/web/content-security-policy.txt ./apps/web/content-security-policy.txt
# Workspace-membership only (not built into this image).
COPY apps/desktop/Cargo.toml ./apps/desktop/Cargo.toml
COPY apps/desktop/build.rs ./apps/desktop/build.rs
# The builtin catalog, embedded via include_str! by sceneworks-core (see above).
COPY config ./config
COPY packages/schemas ./packages/schemas
# Generated calibration inputs embedded by sceneworks-core (see the ordinary builder above, which
# also records why `docs/calibration/<campaign>/` is a directory COPY and `docs/generated/` is not).
COPY docs/generated/memory-calibration-evidence.json ./docs/generated/
COPY docs/generated/video-memory-curves.json ./docs/generated/
COPY docs/generated/ltx-mlx-*.json ./docs/generated/
COPY docs/calibration/sc-18791/ ./docs/calibration/sc-18791/
COPY docs/calibration/sc-15859/ ./docs/calibration/sc-15859/
COPY docs/calibration/sc-22738/ ./docs/calibration/sc-22738/
COPY docs/calibration/sc-24114/ ./docs/calibration/sc-24114/
COPY docs/calibration/sc-25690/ ./docs/calibration/sc-25690/
COPY docs/calibration/sc-25909/ ./docs/calibration/sc-25909/
COPY docs/calibration/sc-24217/ ./docs/calibration/sc-24217/
COPY docs/calibration/sw-f363-candle/ ./docs/calibration/sw-f363-candle/
COPY docs/calibration/sw-f363-q8/ ./docs/calibration/sw-f363-q8/
COPY docs/calibration/sw-f363/ ./docs/calibration/sw-f363/
COPY docs/calibration/sw-f287/ ./docs/calibration/sw-f287/
COPY docs/calibration/sw-f398/ ./docs/calibration/sw-f398/
COPY docs/calibration/sw-7490/ ./docs/calibration/sw-7490/
COPY docs/calibration/sw-resident-large/ ./docs/calibration/sw-resident-large/
COPY docs/calibration/sw-7549-candle/ ./docs/calibration/sw-7549-candle/
COPY docs/calibration/sw-7549-mlx/ ./docs/calibration/sw-7549-mlx/
COPY docs/calibration/sw-7549-final-iris-3b-mlx/ ./docs/calibration/sw-7549-final-iris-3b-mlx/
COPY docs/calibration/sw-7549-final-krea-2-raw-candle/ ./docs/calibration/sw-7549-final-krea-2-raw-candle/
COPY docs/calibration/sw-7549-final-ltx-2-3-mlx/ ./docs/calibration/sw-7549-final-ltx-2-3-mlx/
COPY docs/calibration/sw-7549-final-iris-3b-candle/ ./docs/calibration/sw-7549-final-iris-3b-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-bf16-3-candle/ ./docs/calibration/sw-7549-final-ltx-2-5-bf16-3-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ ./docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/
COPY docs/calibration/sw-7549-final-ltx-2-5-q4-2-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q4-2-mlx/
COPY docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/ ./docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/
COPY docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/
COPY docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/ ./docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/
COPY docs/calibration/sw-f410-scail2/ ./docs/calibration/sw-f410-scail2/
COPY docs/calibration/sw-7549-final-mlx-resume-flux2-dev-bf16/ ./docs/calibration/sw-7549-final-mlx-resume-flux2-dev-bf16/
COPY docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/ ./docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/
COPY docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/ ./docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/
COPY docs/calibration/sw-7549-final-mlx-resume-wan-2-2-vace-fun-14b-1-progress/ ./docs/calibration/sw-7549-final-mlx-resume-wan-2-2-vace-fun-14b-1-progress/
COPY docs/generated/krea-candle-five-rung-sc-11045.json ./docs/generated/
COPY docs/generated/qwen-candle-five-rung-sc-15817.json ./docs/generated/

# nvcc compiles the other candle providers' CUDA kernels here (compiling needs no GPU);
# FlashAttention links the verified Linux archive when the exact source/toolchain matches.
# The general Candle kernels retain compute_80 PTX, but the GGUF/MoE kernels in
# libmoe.a need explicit cubins. Inspect the exact executable copied to /out
# (rather than a Cargo build-directory candidate) so a stale cache entry cannot
# satisfy the check when the linked artifact is wrong. This prevents a
# dropped/changed vendored patch from silently narrowing the documented RunPod
# matrix (sc-10369; the same guard protects desktop packaging in
# apps/desktop/scripts/build-sidecar.mjs).
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/root/.cache/sceneworks/flash-attn \
    --mount=type=cache,target=/app/target \
    set -eu; \
    (while sleep 120; do \
      date -u; free -m; df -h /app; \
      ps -eo pid,etime,pcpu,pmem,rss,comm --sort=-rss | head -16; \
    done) & monitor=$!; \
    trap 'kill "$monitor" 2>/dev/null || true' EXIT; \
    cargo fetch --locked \
    && flash_dir="$(python3 scripts/fetch-flash-prebuilt.py)" \
    && if [ -n "$flash_dir" ]; then export CANDLE_FLASH_ATTN_PREBUILT_DIR="$flash_dir"; fi \
    && cargo build --locked --offline -p sceneworks-rust-worker --release \
        --features sceneworks-worker/backend-candle \
    && mkdir -p /out \
    && cp target/release/sceneworks-rust-worker /out/sceneworks-rust-worker \
    && cuobjdump --list-elf /out/sceneworks-rust-worker > /tmp/worker-elf.txt \
    && cuobjdump --list-ptx /out/sceneworks-rust-worker > /tmp/worker-ptx.txt \
    && grep -q 'sm_80\.cubin' /tmp/worker-elf.txt \
    && grep -q 'sm_90\.cubin' /tmp/worker-elf.txt \
    && grep -q 'sm_120\.cubin' /tmp/worker-elf.txt \
    && grep -q 'sm_120\.ptx' /tmp/worker-ptx.txt

# --- onnxruntime staging (the only stage that has a Python interpreter) -------
# pip is just the delivery mechanism for onnxruntime-gpu's shared libraries: PyPI is
# where NVIDIA and Microsoft publish the exact CUDA-12 build set we pin, but nothing at
# container runtime imports any of it — the `ort` crate dlopens libonnxruntime.so and
# ld.so resolves the rest off LD_LIBRARY_PATH. So the venv is built HERE and only its
# .so tree is copied forward, keeping the shipped worker image free of a Python
# interpreter entirely (epic 3482).
#
# ubuntu24.04 (Python 3.12) on purpose, and matching the runtime base that hard-codes
# this venv's site-packages path: onnxruntime-gpu >= 1.26 (the `ort` API floor — see
# below) ships no cp310 Linux wheel, so a 22.04 base's Python 3.10 caps at 1.23.2 and
# can't satisfy it; cp312 has 1.26.0. The wheels are manylinux, so the libraries they
# carry run on the CUDA runtime base unchanged.
FROM ubuntu:24.04@sha256:fe81560990fae86dc4743202b2cb4d3df98d0bcf949173cecef15ce1127ef852 AS ort-builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

# onnxruntime-gpu + the CUDA-12 deps its providers_cuda needs that the CUDA-runtime
# base doesn't ship — cuDNN-9 (incl. lazily-loaded sub-engines), cuFFT, nvJitLink,
# nvRTC. onnxruntime-gpu does NOT declare these as hard deps (they sit behind its
# `cuda`/`cudnn` extras), so request them explicitly (sc-6209). 1.26.0 matches the ORT
# API version the `ort` crate requests (its `api-26` feature, pinned in the workspace
# Cargo.toml); validated on RTX PRO 6000 with cuDNN-cu12 9.23. The two are bound at
# COMPILE time by `PROVISIONED_ONNXRUNTIME_MINOR` in crates/sceneworks-worker/src/
# pose_jobs.rs — the crate's floor is set by that api-N FEATURE, not by its rc version,
# so re-read it after any `ort` bump rather than assuming a version maps to an API.
#
# Do not "just bump" this to 1.27+: that release moved the CUDA execution provider to
# CUDA 13 (`nvidia-*-cu13`), which is incompatible with the CUDA 12.9 base and the
# cu12 pins below.
#
# The four nvidia-*-cu12 versions below are PINNED to exactly match the desktop CUDA
# provisioner (apps/desktop/src/cuda_provision.rs COMPONENTS table, REDIST_VERSION
# `cuda12.9-ort1.26.0-cudnn9.23-1`) so both surfaces stage the identical CUDA set that
# onnxruntime-gpu 1.26.0 was validated against — reproducible server builds, no silent
# cuDNN 10.x / floating-range drift (sc-13611). Each also satisfies onnxruntime-gpu
# 1.26.0's own declared ranges (cudnn~=9.0, cufft~=11.0, cuda-nvrtc~=12.0) and the
# CUDA 12.9 runtime base. Pip --require-hashes hardening is tracked in sc-14078.
#
# Keep this path identical to the ENV of the same name in rust-worker-candle: the
# libonnxruntime.so symlink written below is ABSOLUTE, so it only resolves if the tree
# lands back at the same place. `test -d` fails the build loudly if a base-image Python
# bump ever moves the venv's site-packages out from under the hard-coded 3.12.
ENV ORT_PY_SITE=/opt/ort/lib/python3.12/site-packages
ARG ONNXRUNTIME_GPU_VERSION=1.26.0
# Mirror apps/desktop/src/cuda_provision.rs — keep in lockstep if that manifest bumps.
ARG NVIDIA_CUDNN_CU12_VERSION=9.23.0.39
ARG NVIDIA_CUFFT_CU12_VERSION=11.4.1.4
ARG NVIDIA_NVJITLINK_CU12_VERSION=12.9.86
ARG NVIDIA_CUDA_NVRTC_CU12_VERSION=12.9.86
RUN python3 -m venv /opt/ort \
    && test -d "${ORT_PY_SITE}" \
    && /opt/ort/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/ort/bin/pip install --no-cache-dir \
        "onnxruntime-gpu==${ONNXRUNTIME_GPU_VERSION}" \
        "nvidia-cudnn-cu12==${NVIDIA_CUDNN_CU12_VERSION}" \
        "nvidia-cufft-cu12==${NVIDIA_CUFFT_CU12_VERSION}" \
        "nvidia-nvjitlink-cu12==${NVIDIA_NVJITLINK_CU12_VERSION}" \
        "nvidia-cuda-nvrtc-cu12==${NVIDIA_CUDA_NVRTC_CU12_VERSION}" \
    && ORT_SO="$(ls ${ORT_PY_SITE}/onnxruntime/capi/libonnxruntime.so* | head -1)" \
    && test -n "${ORT_SO}" \
    && ln -sf "${ORT_SO}" "${ORT_PY_SITE}/onnxruntime/capi/libonnxruntime.so"

# The packaging machinery pip installs alongside the wheels is pure Python that only an
# interpreter would ever read, and the runtime stage has none — drop it here rather than
# copy it forward. Only the venv's shared objects are load-bearing downstream.
RUN rm -rf "${ORT_PY_SITE}"/pip "${ORT_PY_SITE}"/pip-*.dist-info \
        "${ORT_PY_SITE}"/setuptools "${ORT_PY_SITE}"/setuptools-*.dist-info \
        "${ORT_PY_SITE}"/pkg_resources "${ORT_PY_SITE}"/_distutils_hack \
        "${ORT_PY_SITE}"/distutils-precedence.pth

# --- Candle GPU worker runtime (CUDA-12) -------------------------------------
# The off-Mac torch replacement: Docker GPU inference runs on the native candle/CUDA
# worker, not the Python torch worker. The CUDA-runtime base provides cudart/cublas/
# cublasLt for candle; the `ort` CV-aux lanes (DWPose/YOLO/Real-ESRGAN, sc-6209) get a
# version-matched onnxruntime-gpu + its cuDNN-9 / cuFFT / nvJitLink / nvRTC deps from
# the ort-builder stage above, dlopened via ORT_DYLIB_PATH (`ort` links load-dynamic).
#
# ubuntu24.04 base. The candle builder stays on 22.04 — its older-glibc binary runs fine
# on 24.04 (glibc is backward-compatible).
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04@sha256:1287141d283b8f06f45681b56a48a85791398c615888b1f96bfb9fc981392d98 AS rust-worker-candle-base

# Ubuntu may already own UID/GID 1000. Keep its accounts intact and provision
# only our dedicated home; both leaves use numeric IDs, without inherited groups.
RUN install -d -m 0755 -o 1000 -g 1000 /home/sceneworks
ENV DEBIAN_FRONTEND=noninteractive
# ffmpeg: candle video lanes encode mp4. libgomp1: onnxruntime's OpenMP runtime.
# No Python: the onnxruntime libraries arrive pre-staged from ort-builder, and model
# downloads are the native in-process path with no hf CLI (sc-12227 / sc-12232). Don't
# add python3/python3-venv back here — nothing in the container would run them.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Same absolute path the venv was built at, so the staged libonnxruntime.so symlink
# still resolves. What lands here is shared objects, not an importable package.
ENV ORT_PY_SITE=/opt/ort/lib/python3.12/site-packages
COPY --from=ort-builder ${ORT_PY_SITE} ${ORT_PY_SITE}

# Point the `ort` crate (load-dynamic) at the staged onnxruntime, and tell ort_cuda
# where the CUDA-12 runtime (base) + cuDNN-9 (pip wheel) live. LD_LIBRARY_PATH is the
# Linux analogue of the Windows PATH-prepend in ort_cuda::preload_cuda_dylibs — the
# dynamic linker resolves the providers' CUDA/cuDNN deps + cuDNN's lazy sub-engines.
ENV ORT_DYLIB_PATH=${ORT_PY_SITE}/onnxruntime/capi/libonnxruntime.so
ENV SCENEWORKS_ORT_CUDA_DIR=/usr/local/cuda/lib64
ENV SCENEWORKS_ORT_CUDNN_DIR=${ORT_PY_SITE}/nvidia/cudnn/lib
ENV LD_LIBRARY_PATH=${ORT_PY_SITE}/onnxruntime/capi:${ORT_PY_SITE}/nvidia/cudnn/lib:${ORT_PY_SITE}/nvidia/cufft/lib:${ORT_PY_SITE}/nvidia/nvjitlink/lib:${ORT_PY_SITE}/nvidia/cuda_nvrtc/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
# Resolve the cross-stage COPY at BUILD time: a dangling symlink here would otherwise
# only surface as a failed dlopen on the first DWPose/YOLO job in a running pod.
RUN test -e "${ORT_DYLIB_PATH}"

COPY --from=candle-builder /out/sceneworks-rust-worker /usr/local/bin/sceneworks-rust-worker

# RunPod uses the root base for mount initialization before dropping privileges.
# The standalone candle worker and its Compose UID/GID override use this leaf.
FROM rust-worker-candle-base AS rust-worker-candle
ENV HOME=/home/sceneworks
USER 1000:1000
CMD ["sceneworks-rust-worker"]

# --- Combined RunPod GPU runtime ---------------------------------------------
# RunPod starts one image per pod, so this target packages the embedded-web API
# and the candle/CUDA worker together. The PID-1 entrypoint starts the API, waits
# for its loopback health endpoint, then starts the worker in `auto` mode. The
# worker's existing supervisor discovers the visible NVIDIA GPU(s) and starts a
# dedicated CPU utility child alongside the GPU child; those children advertise
# disjoint capabilities, so generation cannot leak onto the utility lane and
# downloads/imports/exports cannot occupy the GPU lane.
#
# This digest is the 0.11.2 worker built from source 716cc32ca36240acdba91a25db6d3189ff3d5f39
# by build-runpod-candle-base.yml (Actions run 49009239173). It contains the CUDA/Candle
# worker and the validated CUDA 12.9.1 + cuDNN 9 + onnxruntime-gpu runtime. The
# publication workflow rejects changes to its worker build inputs before this
# stage is used; only the API/web and RunPod wrapper are rebuilt here. Refresh
# the digest after a separately validated worker build when those inputs change.
# Model Manager downloads use the native in-process path; do not install the retired Hugging Face CLI (sc-12227 / sc-12232).
FROM ${RUNPOD_PREBUILT_CANDLE_IMAGE} AS runpod
USER root

COPY --from=embed-builder /out/sceneworks-rust-api /usr/local/bin/sceneworks-rust-api
COPY docker/runpod-entrypoint.sh /usr/local/bin/sceneworks-runpod-entrypoint
COPY docker/runpod-privileges.sh /usr/local/bin/runpod-privileges.sh
# Root is required only for provider mount initialization. The entrypoint drops
# the supervisor, API and worker to this unprivileged identity before startup.
RUN apt-get update \
    && apt-get install -y --no-install-recommends acl util-linux \
    && rm -rf /var/lib/apt/lists/* \
    && chmod 0755 /usr/local/bin/sceneworks-runpod-entrypoint
ENV SCENEWORKS_SERVICE_UID=1000 SCENEWORKS_SERVICE_GID=1000 HOME=/home/sceneworks

ENV SCENEWORKS_API_HOST=0.0.0.0 \
    SCENEWORKS_API_PORT=8010 \
    SCENEWORKS_API_URL=http://127.0.0.1:8010 \
    SCENEWORKS_VOLUME=/workspace \
    SCENEWORKS_JOBS_DB_PATH=/tmp/sceneworks/cache/jobs.db \
    SCENEWORKS_CANDLE_REQUIRED=1 \
    SCENEWORKS_CANDLE_UNSUPPORTED_MODE=enforce \
    SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE=1 \
    SCENEWORKS_WORKER_ID=runpod-worker-0

EXPOSE 8010
VOLUME ["/workspace"]
HEALTHCHECK --interval=20s --timeout=5s --retries=3 --start-period=10s \
    CMD curl -fsS "http://127.0.0.1:${SCENEWORKS_API_PORT:-8010}/api/v1/health" >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/sceneworks-runpod-entrypoint"]
