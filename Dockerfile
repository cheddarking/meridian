# syntax=docker/dockerfile:1

FROM rust:1.83-bookworm AS rust-builder
WORKDIR /build
COPY Cargo.toml ./
COPY crates ./crates
RUN cargo build --release --workspace

FROM python:3.12-slim-bookworm AS runtime
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    MERIDIAN_SYNTH_MODE=extractive \
    PATH="/app/target/release:${PATH}"

COPY --from=rust-builder /build/target/release/libmeridian_compress.so /app/target/release/
COPY --from=rust-builder /build/target/release/libmeridian_net.so /app/target/release/
COPY --from=rust-builder /build/target/release/libmeridian_crawl.so /app/target/release/
COPY --from=rust-builder /build/target/release/libmeridian_rank.so /app/target/release/
COPY --from=rust-builder /build/target/release/meridian-node /app/target/release/
COPY --from=rust-builder /build/target/release/meridian-eval /app/target/release/

COPY pyproject.toml README.md ./
COPY meridian_app ./meridian_app
COPY oracle1 ./oracle1
COPY oracle2 ./oracle2
COPY oracle3 ./oracle3
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir "numpy>=2.0" "sentence-transformers>=3.0" \
    && pip install --no-cache-dir --no-deps --no-build-isolation -e .

EXPOSE 8787 9101 9102 9103
CMD ["meridian", "doctor"]
