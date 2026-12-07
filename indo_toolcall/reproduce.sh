#!/usr/bin/env bash
# One command for a judge: base vs tuned on the whole suite (3 seeds), then on fresh heval items from a seed you pick.
#   bash indo_toolcall/reproduce.sh                                  # published adapter, fresh seed 4242
#   bash indo_toolcall/reproduce.sh --adapter ./checkpoint-784 --fresh-seed 9001 --out eval_runs/judge
# Runs unmodified in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (1 GPU, no tokens, no installs);
# elsewhere it falls back to plain transformers (slower). Training is a separate step: see indo_toolcall/README.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="eval_runs/reproduce"; SEED=4242; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --fresh-seed) SEED="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;   # --adapter, --model, --backend, --port: passed to run_eval.sh
  esac
done
if command -v python >/dev/null 2>&1; then PY=python; else PY=python3; fi
mkdir -p "$OUT"; T0=$(date +%s)
echo "== 1/3 whole suite, 3 seeds -> $OUT/suite"
bash "$HERE/eval/run_eval.sh" ${ARGS[@]+"${ARGS[@]}"} --out "$OUT/suite" | tee "$OUT/suite.txt"
T1=$(date +%s)
echo "== 2/3 fresh heval items, seed $SEED"
"$PY" "$HERE/heval/build_eval.py" --seed "$SEED" --out "$OUT/fresh_seed$SEED.jsonl"
echo "== 3/3 fresh items, 3 seeds -> $OUT/fresh"
bash "$HERE/eval/run_eval.sh" ${ARGS[@]+"${ARGS[@]}"} --out "$OUT/fresh" --eval-data "$OUT/fresh_seed$SEED.jsonl" --phases heval | tee "$OUT/fresh.txt"
T2=$(date +%s)
echo "done: suite $(( (T1-T0)/60 )) min, fresh $(( (T2-T1)/60 )) min; tables in $OUT/suite.txt and $OUT/fresh.txt"
