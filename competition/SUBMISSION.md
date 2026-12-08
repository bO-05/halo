# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: nebius, modal, white-circle
- Team lead: @bO-05
- Branch of the public fork that holds the final code: work

## What changed and why

I post-trained Qwen3-4B-Instruct-2507 with Halo 1.3.0 SFT so that it gets tool-call arguments right in Bahasa Indonesia (and English): relative dates, Indonesian times, rupiah shorthand, +62 phone numbers, courier/unit names, multi-step calls, and not calling a tool when none fits.
Gold arguments are computed by code and each generated row is replayed against mock tools by a second model. Two SFT runs (v4: 40,651 rows, v4b: 42,596 rows; LoRA r=64, seed 42, 1x H100 each) are averaged exactly in weight space into one rank-128 adapter (`indo_toolcall/mix_adapters.py`); the mixing weight was chosen on a dev split only.
Recipes: `examples/sft/qwen3/qwen3-4b-indo-toolcall-lora-v4.yaml` and `...-v4b.yaml`; data and eval code: `indo_toolcall/`. Variants that were tried and rejected (v4c, SMPO preference training) are in the writeup appendix.

## Result

Task success on 406 held-out Indonesian/English tool-calling items (heval), base vs tuned: **61.3 -> 99.3 percent**, 3 repeats, seed 42, one H100, official image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, base and tuned in the same job with the same script (conditions in `result.conditions` of the manifest).
Fresh generator seeds never used in training: 4242: 65.8 -> 99.1, 31337: 65.6 -> 98.3, 777: 69.0 -> 99.3. TUGAS exact match 62.7 -> 76.5 (51 tasks), BFCL irrelevance 89.5 -> 92.0, BFCL AST mean 93.4 -> 91.5, MMLU-300 72.3 -> 73.0, GSM8K-150 92.7 -> 94.7, IFEval subset prompt-loose 87.6 -> 85.8, When2Call (300) 62.0 -> 61.3.
All measured points, slowdowns included, are listed in `result.points`.

## How to reproduce

```bash
bash indo_toolcall/eval/run_eval.sh
```

1 GPU (H100 measured), about 16 minutes including the vLLM start and the fresh-seed items; no tokens, the model and the public adapter are downloaded from the Hub. In the judge image: `bash indo_toolcall/reproduce.sh --fresh-seed 1234`. Training (about 91 + 98 minutes on one H100) is the `finetune.command` in the manifest.

## What it builds on

Qwen3-4B-Instruct-2507, Hermes function-calling v1, ToolACE, When2Call (train split), Nemotron-Agentic-v1, Tulu-3 persona instruction prompts (base-model answers for the self-distillation anchor); evaluation only: BFCL v4, TUGAS, MMLU, GSM8K, IFEval, When2Call eval. Links and licenses are in `builds_on`.

## Limits

heval is synthetic and in-distribution, so its gain does not transfer one-to-one. General benchmarks: BFCL AST about -2 points and IFEval about -2 points, When2Call flat in the 300-item harness, TUGAS +13.8 on only 51 tasks, MMLU and GSM8K level. Not tested on real users, real tool back-ends, long conversations or regional languages. The LLM-judge panel, GGUF/CPU-speed and hosted-model figures in the writeup were measured on the earlier v3 adapter and not repeated. The adapter has rank 128 (`--max-lora-rank 128` in vLLM).

## Acknowledgment

- Rules read and accepted by: @bO-05, 2026-12-08
