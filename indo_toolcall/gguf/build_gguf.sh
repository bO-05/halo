#!/usr/bin/env bash
# Merge the LoRA into Qwen3-4B-Instruct-2507 and build a Q4_K_M GGUF for llama.cpp (CPU is enough; ~3 min on 8 cores).
#   LLAMA_CPP=~/llama.cpp bash indo_toolcall/gguf/build_gguf.sh ./checkpoint-784 out_dir
# Needs: torch, transformers, peft, sentencepiece; a llama.cpp checkout (for convert_hf_to_gguf.py and gguf-py) and its
# llama-quantize binary (built, or from a release zip) on PATH or in $LLAMA_CPP/build/bin.
# Run it: llama-server -m out_dir/model-Q4_K_M.gguf --jinja -t 4   (OpenAI-compatible, tool calls on /v1/chat/completions)
set -euo pipefail
ADAPTER="${1:?adapter dir}"; OUT="${2:-gguf_out}"; LLAMA_CPP="${LLAMA_CPP:?set LLAMA_CPP to a llama.cpp checkout}"
BASE="${BASE:-Qwen/Qwen3-4B-Instruct-2507}"
if command -v python >/dev/null 2>&1; then PY=python; else PY=python3; fi
Q=$(command -v llama-quantize || echo "$LLAMA_CPP/build/bin/llama-quantize")
mkdir -p "$OUT"
"$PY" - "$BASE" "$ADAPTER" "$OUT/merged" <<'P'
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base, adapter, out = sys.argv[1:]
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
PeftModel.from_pretrained(m, adapter).merge_and_unload().save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
P
PYTHONPATH="$LLAMA_CPP/gguf-py" "$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$OUT/merged" --outtype f16 --outfile "$OUT/model-f16.gguf"
"$Q" "$OUT/model-f16.gguf" "$OUT/model-Q4_K_M.gguf" Q4_K_M
ls -la "$OUT"/*.gguf
