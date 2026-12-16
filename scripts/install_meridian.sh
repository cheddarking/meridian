#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WITH_DEMO=0
OFFLINE_DEMO=0
for arg in "$@"; do
  case "$arg" in
    --with-demo)
      WITH_DEMO=1
      ;;
    --offline-demo)
      WITH_DEMO=1
      OFFLINE_DEMO=1
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/install_meridian.sh [--with-demo] [--offline-demo]

  --with-demo      Also build a starter search index at data/demo
  --offline-demo   Build data/demo completely offline (no model downloads)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "==> Checking prerequisites (cargo, uv, python3)..."
command -v cargo >/dev/null 2>&1 || { echo "Error: Rust 'cargo' is required (https://rustup.rs)." >&2; exit 1; }
command -v uv >/dev/null 2>&1 || { echo "Error: 'uv' is required (https://docs.astral.sh/uv/)." >&2; exit 1; }

echo "==> Compiling Rust engines and meridian-node daemon..."
cargo build --release --workspace

echo "==> Installing Python environment & 'meridian' command..."
if [ -d ".venv" ]; then
  if [ -x ".venv/bin/python" ] && .venv/bin/python -c "import setuptools" >/dev/null 2>&1; then
    uv pip install --no-deps --no-build-isolation -e .
  else
    uv pip install --no-deps -e .
  fi
else
  uv sync --python 3.12 --extra dev --extra scale
fi

if [ "$WITH_DEMO" -eq 1 ]; then
  echo "==> Building starter demo index (data/demo)..."
  if [ "$OFFLINE_DEMO" -eq 1 ]; then
    uv run --no-sync meridian init --demo --offline
  else
    uv run --no-sync meridian init --demo
  fi
fi

echo "==> Verifying installation..."
uv run --no-sync meridian doctor

cat <<'EOF'

Meridian is ready. Quick commands:
  uv run meridian init --demo                        # Build a starter index in seconds
  uv run meridian start                              # Launch local search UI at http://127.0.0.1:8787
  uv run meridian setup-agent --client claude-code --apply
  uv run meridian swarm --nodes 6 --replicas 3       # Launch 6-node local encrypted P2P swarm
  uv run meridian node --shards 0,1,2 --bind 0.0.0.0:9101 --advertise YOUR_IP:9101 --allow-public-relays
  uv run meridian publish --domain mysite.org --input ./site --output ./.well-known/webindex
EOF
