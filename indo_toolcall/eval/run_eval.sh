#!/usr/bin/env bash
# ONE command: score the base model and the tuned adapter on the whole suite, 3 seeds, then print the comparison table.
#   bash indo_toolcall/eval/run_eval.sh                       # base vs the published adapter (ADAPTER below)
#   bash indo_toolcall/eval/run_eval.sh --adapter ./my_adapter --out eval_runs/mine
#   bash indo_toolcall/eval/run_eval.sh --eval-data indo_toolcall/heval/eval_fresh_seed777.jsonl     # fresh items
#   bash indo_toolcall/eval/run_eval.sh --adapter none        # base model only
#   bash indo_toolcall/eval/run_eval.sh --limit 5 --seeds 0   # smoke test
# Needs 1 GPU (4B model, bf16, ~12 GB) and no tokens: the model and the (public) adapter are downloaded from the Hub.
# Backend: vLLM if `vllm` is on PATH (about 10-15 min on an L40S/H100), else the plain-transformers fallback server (hf_server.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$HERE")"
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
ADAPTER="${ADAPTER:-giladam01/qwen3-4b-indo-toolcall-lora}"   # TODO(final): the public HF repo of the adapter
OUT="eval_runs/latest"; BACKEND="auto"; PORT="${PORT:-8000}"; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --adapter) ADAPTER="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;   # passed to run_suite.py: --seeds --eval-data --limit --phases --workers
  esac
done
# the official vLLM image has python3 but no `python`, so fall back to python3
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"; elif command -v python >/dev/null 2>&1; then PY=python; else PY=python3; fi
# resolve the adapter: a local folder, or a Hub repo id (downloaded to the HF cache)
if [ "$ADAPTER" != "none" ] && [ ! -d "$ADAPTER" ]; then
  ADAPTER="$($PY - "$ADAPTER" <<'PYEOF'
import sys; from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1]))
PYEOF
)"
fi
[ "$ADAPTER" = "none" ] || [ -f "$ADAPTER/adapter_config.json" ] || { echo "no adapter_config.json in $ADAPTER" >&2; exit 2; }
if [ "$BACKEND" = "auto" ]; then if command -v vllm >/dev/null 2>&1; then BACKEND=vllm; else BACKEND=hf; fi; fi
mkdir -p "$OUT"; LOG="$OUT/server.log"
if [ "$BACKEND" = "vllm" ]; then
  CMD=(vllm serve "$MODEL" --served-model-name base --port "$PORT" --max-model-len 8192 --gpu-memory-utilization 0.88 --dtype bfloat16
       --enable-auto-tool-choice --tool-call-parser hermes --max-num-seqs 32)
  [ "$ADAPTER" = "none" ] || CMD+=(--enable-lora --max-lora-rank 128 --lora-modules "tuned=$ADAPTER")
else
  CMD=("$PY" "$HERE/hf_server.py" --model "$MODEL" --port "$PORT"); [ "$ADAPTER" = "none" ] || CMD+=(--adapter "$ADAPTER")
fi
MODELS="base,tuned"; [ "$ADAPTER" = "none" ] && MODELS="base"
echo "backend=$BACKEND model=$MODEL adapter=$ADAPTER out=$OUT"
"${CMD[@]}" > "$LOG" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null || true' EXIT
# wait for the server (python, not curl: the official images do not all ship curl); give up after 30 min
up=0
for i in $(seq 1 600); do
  "$PY" -c "import sys,urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { up=1; break; }
  kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -30 "$LOG"; exit 1; }
  sleep 3
done
[ "$up" = 1 ] || { echo "server not up after 30 min:"; tail -30 "$LOG"; exit 1; }
echo "server up after $((i*3)) s"
"$PY" "$HERE/run_suite.py" --base-url "http://127.0.0.1:$PORT/v1" --models "$MODELS" --out "$OUT" ${EXTRA[@]+"${EXTRA[@]}"}
"$PY" "$HERE/compare.py" "$OUT" --models "$MODELS"
