#!/usr/bin/env bash
# Control script for Qwen3.8-27B-8bit Bare-Metal Metal 4.1 Native C++20 Engine (MLX8 + Q4_0 DFlash2 + SoloSpec + 5-Gram).
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${QWEN38_HOST:-${HOST:-0.0.0.0}}"
PORT="${QWEN38_PORT:-${PORT:-8111}}"
MAX_CTX="${QWEN38_MAX_CTX:-${MAX_CTX:-32768}}"
detect_dir() {
  for cand in "$@"; do
    if [[ -n "$cand" && -d "$cand" ]]; then echo "$cand"; return 0; fi
  done
  echo "$1"
}
MODEL_DIR="${QWEN38_MODEL_DIR:-${MODEL_DIR:-$(detect_dir \
  "$HOME/apps/ai/models/mlx-serve/ddalcu/Qwen3.8-27B-MLX-Serve-8bit" \
  "$HOME/apps/ai/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit" \
  "/Users/Shared/ai/models/mlx-serve/ddalcu/Qwen3.8-27B-MLX-Serve-8bit" \
  "$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit")}}"
DFLASH_DIR="${QWEN38_DFLASH_DIR:-${DRAFT_DIR:-$(detect_dir \
  "$HOME/apps/ai/models/incoai/Qwen3.8-27B-DFlash2" \
  "/Users/Shared/ai/models/incoai/Qwen3.8-27B-DFlash2" \
  "$HOME/models/incoai/Qwen3.8-27B-DFlash2")}}"
SOLOSPEC_DIR="${QWEN38_SOLOSPEC_DIR:-$(detect_dir \
  "$HOME/apps/ai/models/nvidia/Qwen3.8-27B-SoloSpec" \
  "/Users/Shared/ai/models/nvidia/Qwen3.8-27B-SoloSpec" \
  "$HOME/models/nvidia/Qwen3.8-27B-SoloSpec")}"
DRAFT_MODE="${QWEN38_DRAFT_MODE:-auto}"
USE_PY="${QWEN38_USE_PYTHON_SERVER:-0}"
PYTHON_BIN="${QWEN38_PYTHON:-${DIR}/.venv/bin/python}"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

# Auto-select Split-K=4 (uniform BK=64 DB) & SLOTS=16 on >=60-core M5 Ultra, SK=4 & SLOTS=8 on M5 Max
GPU_CORES="$(ioreg -l 2>/dev/null | grep -m1 '"gpu-core-count"' | awk -F= '{gsub(/[^0-9]/,"",$2); print $2}' || true)"
DEF_SK=4
DEF_SLOTS=8
if [[ -n "$GPU_CORES" && "$GPU_CORES" -ge 60 ]]; then DEF_SK=4; DEF_SLOTS=16; fi

export QWEN38_DFLASH_TAU="${QWEN38_DFLASH_TAU:-0.0}"
export QWEN38_MAX_TREE_BR="${QWEN38_MAX_TREE_BR:-4}"
export QWEN38_SPLIT_K="${QWEN38_SPLIT_K:-$DEF_SK}"
export QWEN38_SLOTS="${QWEN38_SLOTS:-$DEF_SLOTS}"
export QWEN38_DRAFT_MODE="$DRAFT_MODE"
export QWEN38_NGRAM="${QWEN38_NGRAM:-1}"
export QWEN38_PYTHON="$PYTHON_BIN"

usage() {
  cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server flags...]

Environment variables:
  MODEL_DIR / QWEN38_MODEL_DIR   Target model directory
  DRAFT_DIR / QWEN38_DFLASH_DIR  DFlash2 drafter directory
  QWEN38_SOLOSPEC_DIR            SoloSpec adapter+LiteTree directory
  QWEN38_DRAFT_MODE              auto | solospec | dflash2 | none (default: auto)
  HOST / QWEN38_HOST             Bind host (default: 0.0.0.0)
  PORT / QWEN38_PORT             Bind port (default: 8111)
  MAX_CTX / QWEN38_MAX_CTX       Max context per slot (default: 32768)
  QWEN38_SPLIT_K                 Split-K factor 1..8 (auto: 6 on >=60 GPU cores, 4 otherwise)
  QWEN38_MAX_TREE_BR             Max speculative tree branches 1, 2, or 4 (default: 4)
  QWEN38_USE_PYTHON_SERVER       Set to 1 to use legacy FastAPI server.py instead of native C++20 qwen38-http
EOF
}

ensure_env() {
  if [[ ! -d "$DIR/.venv" && -z "${QWEN38_PYTHON:-}" ]]; then
    uv sync
  fi
  if [[ "$USE_PY" == "1" ]]; then
    if [[ ! -f "$DIR/build/libqwen38_metal.dylib" ]]; then
      echo "Building libqwen38_metal.dylib..."
      if xcrun --find metal >/dev/null 2>&1; then make -j4 metallib; fi
      make -j4 dylib
    fi
  else
    if [[ ! -x "$DIR/build/qwen38-http" ]]; then
      echo "Building native C++20 qwen38-http..."
      if xcrun --find metal >/dev/null 2>&1; then make -j4 metallib; fi
      make -j4 http
    fi
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_run() {
  ensure_env
  if [[ "$USE_PY" == "1" ]]; then
    exec "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$SOLOSPEC_DIR" \
      --draft-mode "$DRAFT_MODE" \
      --max-ctx "$MAX_CTX" "$@"
  else
    exec "$DIR/build/qwen38-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$SOLOSPEC_DIR" \
      --draft-mode "$DRAFT_MODE" \
      --max-ctx "$MAX_CTX" \
      --repo-dir "$DIR" "$@"
  fi
}

cmd_start() {
  if url_ready; then echo "qwen38-27b-metal already running at ${URL}"; return 0; fi
  ensure_env
  if [[ "$USE_PY" == "1" ]]; then
    nohup /usr/bin/caffeinate -dims /usr/sbin/taskpolicy -a -t 0 -l 0 "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$SOLOSPEC_DIR" \
      --draft-mode "$DRAFT_MODE" \
      --max-ctx "$MAX_CTX" "$@" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup /usr/bin/caffeinate -dims /usr/sbin/taskpolicy -a -t 0 -l 0 "$DIR/build/qwen38-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$SOLOSPEC_DIR" \
      --draft-mode "$DRAFT_MODE" \
      --max-ctx "$MAX_CTX" \
      --repo-dir "$DIR" "$@" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  echo $! >"$PID_FILE"
  for _ in $(seq 1 120); do
    if url_ready; then echo "qwen38-27b-metal ready at ${URL}"; return 0; fi
    sleep 0.25
  done
  echo "ERROR: qwen38-27b-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "${1:-}" in
  -h|--help|help) usage ;;
  start) shift; cmd_start "$@" ;;
  stop) cmd_stop ;;
  restart) shift; cmd_stop; cmd_start "$@" ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  run) shift; cmd_run "$@" ;;
  *) usage >&2; exit 2 ;;
esac
