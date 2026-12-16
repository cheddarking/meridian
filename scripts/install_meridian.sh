#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Checking prerequisites (cargo, uv, python3)..."
command -v cargo >/dev/null 2>&1 || { echo "Error: Rust 'cargo' is required (https://rustup.rs)." >&2; exit 1; }
command -v uv >/dev/null 2>&1 || { echo "Error: 'uv' is required (https://docs.astral.sh/uv/)." >&2; exit 1; }

echo "==> Compiling Rust engines and meridian-node daemon..."
cargo build --release --workspace

echo "==> Installing Python environment & 'meridian' command..."
if [ -d ".venv" ]; then
  uv pip install --no-deps --no-build-isolation -e .
else
  uv sync --python 3.12 --extra dev --extra scale
  uv pip install --no-deps --no-build-isolation -e .
fi

echo "==> Verifying installation..."
uv run meridian doctor

cat <<'EOF'

Meridian is ready. Quick commands:
  uv run meridian start                              # Launch local search UI at http://127.0.0.1:8787
  uv run meridian swarm --nodes 6 --replicas 3       # Launch 6-node local encrypted P2P swarm
  uv run meridian node --shards 0,1,2 --bind 0.0.0.0:9101 --advertise YOUR_IP:9101 --allow-public-relays
  uv run meridian start --bootstrap http://PEER_IP:8787
  uv run meridian publish --domain mysite.org --input ./site --output ./.well-known/webindex
EOF
