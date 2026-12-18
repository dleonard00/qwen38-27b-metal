#!/usr/bin/env bash
# Control script for Qwen3.8-27B-8bit Bare-Metal Metal 4.1 Engine (MLX8 + Q4_0 DFlash2 + 4-Branch Adaptive Tree + Batched c2..c4).
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${QWEN38_HOST:-${HOST:-0.0.0.0}}"
PORT="${QWEN38_PORT:-${PORT:-8111}}"
MAX_CTX="${QWEN38_MAX_CTX:-${MAX_CTX:-32768}}"
MODEL_DIR="${QWEN38_MODEL_DIR:-${MODEL_DIR:-$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit}}"
DFLASH_DIR="${QWEN38_DFLASH_DIR:-${DRAFT_DIR:-$HOME/models/incoai/Qwen3.8-27B-DFlash2}}"
PYTHON_BIN="${QWEN38_PYTHON:-${DIR}/.venv/bin/python}"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

# Auto-detect GPU core count so M5 Ultra (80 cores) gets Split-K=6 while M5 Max (40 cores) keeps Split-K=4
GPU_CORES="$(ioreg -rc AGXAccelerator -d 2 2>/dev/null | awk -F= '/"gpu-core-count"/{gsub(/[^0-9]/,"",$2); v=$2} END{print v+0}' || true)"
if [[ "${GPU_CORES:-0}" -ge 60 ]]; then
  DEF_SK=6
else
  DEF_SK=4
fi

export QWEN38_DFLASH_TAU="${QWEN38_DFLASH_TAU:-0.0}"
export QWEN38_MAX_TREE_BR="${QWEN38_MAX_TREE_BR:-4}"
export QWEN38_SPLIT_K="${QWEN38_SPLIT_K:-$DEF_SK}"

usage() {
  cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server.py flags...]

Environment variables:
  MODEL_DIR / QWEN38_MODEL_DIR   Target model directory (default: \$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit)
  DRAFT_DIR / QWEN38_DFLASH_DIR  DFlash2 drafter directory (default: \$HOME/models/incoai/Qwen3.8-27B-DFlash2)
  HOST / QWEN38_HOST             Bind host (default: 0.0.0.0)
  PORT / QWEN38_PORT             Bind port (default: 8111)
  MAX_CTX / QWEN38_MAX_CTX       Max context per slot (default: 32768)
  QWEN38_SPLIT_K                 Split-K factor 1..8 (auto: 6 on >=60 GPU cores, 4 otherwise)
  QWEN38_MAX_TREE_BR             Max speculative tree branches 1, 2, or 4 (default: 4)
  QWEN38_BAYES_PRUNER            Enable Bayes speculative pruner (default: 1)
  QWEN38_Q4_DRAFT_HEAD           Use Q4_0 draft LM head (default: 1)
  QWEN38_DFLASH_TAU              DFlash2 confidence early-exit threshold (default: 0.0)
  QWEN38_NO_DFLASH               Set to 1 to disable DFlash2 speculation
EOF
}

ensure_env() {
  if [[ ! -d "$DIR/.venv" && -z "${QWEN38_PYTHON:-}" ]]; then
    uv sync
  fi
  if [[ ! -f "$DIR/build/libqwen38_metal.dylib" ]]; then
    echo "Building libqwen38_metal.dylib..."
    make -j4 metallib && make -j4 dylib
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_run() {
  ensure_env
  exec "$PYTHON_BIN" "$DIR/server.py" \
    --host "$HOST" --port "$PORT" \
    --model-dir "$MODEL_DIR" \
    --dflash-dir "$DFLASH_DIR" \
    --max-ctx "$MAX_CTX" "$@"
}

cmd_start() {
  if url_ready; then echo "qwen38-27b-metal already running at ${URL}"; return 0; fi
  ensure_env
  nohup "$PYTHON_BIN" "$DIR/server.py" \
    --host "$HOST" --port "$PORT" \
    --model-dir "$MODEL_DIR" \
    --dflash-dir "$DFLASH_DIR" \
    --max-ctx "$MAX_CTX" "$@" \
    </dev/null >>"$LOG_FILE" 2>&1 &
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
