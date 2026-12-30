# Everything a contributor needs on Linux: the notary (Rust), the examiner and its tests (Python, Node). x86-64 or, without the 3D parts, ARM.
#   docker build -t alethes . && docker run --rm -it -v "$PWD":/alethes alethes
FROM rust:1-bookworm AS rust
FROM ghcr.io/astral-sh/uv:python3.12-bookworm
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV PATH=/usr/local/cargo/bin:$PATH CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup
RUN apt-get update && apt-get install -y --no-install-recommends zsh nodejs procps ffmpeg libgl1 libegl1 libgles2 librsvg2-bin && rm -rf /var/lib/apt/lists/*
WORKDIR /alethes
CMD ["bash"]
