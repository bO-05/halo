#!/bin/bash
# usage: wc/run_wc_eval.sh model...  (sequential: one process paces the project's Event limit)
cd /workspace/halo-upstream-comp
for m in "$@"; do for s in w2c fresh; do
  PYTHONPATH=. /workspace/wc-venv/bin/python /workspace/halo-ft-hf/wc/wc_score.py /workspace/halo-ft-hf/results/eval_v5/$m/wc_in_$s.jsonl /workspace/halo-ft-hf/results/eval_v5/$m/wc_$s.jsonl
done; done
