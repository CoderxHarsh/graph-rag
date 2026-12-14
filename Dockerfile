# syntax=docker/dockerfile:1

# ---- build ----
FROM rust:1.90-slim-bookworm AS build
# aws-lc-sys (TLS for reqwest) needs a C toolchain and cmake
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# cache dependencies: build once with stub sources, then with the real ones
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src/bin static \
    && echo 'fn main() {}' > src/main.rs && echo '' > src/lib.rs \
    && for b in eval prepare_hotpot scale_bench llm_bench; do echo 'fn main() {}' > src/bin/$b.rs; done \
    && cargo build --release && rm -rf src
COPY src ./src
COPY static ./static
RUN touch src/main.rs src/lib.rs && cargo build --release --bin graph-rag

# ---- runtime ----
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 app
COPY --from=build /app/target/release/graph-rag /usr/local/bin/graph-rag
USER app
ENV BIND_ADDR=0.0.0.0:8080 RUST_LOG=info
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s CMD curl -fs http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/local/bin/graph-rag"]
