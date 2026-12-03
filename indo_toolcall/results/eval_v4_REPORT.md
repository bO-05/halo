# HAL-3: v3 adapter vs v2 vs base (eval_v4, 2026-12-03 WIB)
Recommended for submission: **v3** = halo-runs:/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3/checkpoint-784

## Data (data/final_v3)
24,333 train / 245 val. Built from v2 (18,261) + 3,364 targeted v3 rows (date/month-end 1,430, courier 648, tool-use/calculate 521, units 403, abstain-near-domain 362) + 2,772 public rows (11.3%; Hermes FC v1 + ToolACE, both Apache-2.0; xlam skipped, gated). Dedupe dropped 171 exact, 148 near-train, 12 near-eval (heval/TUGAS/BFCL). 3 rows with eval-only tool names removed. 550 v2 notool rows had `calculate` removed from the offered tools. 0 TUGAS tool names, 0.0% tics.
## Training
Same recipe as v2: r64/a128, 2 ep, 784 steps, 1x H100. Resumed from checkpoint-200 after a client-death cancel (model-only checkpoint, so optimizer moments were reset at step 200). Eval loss: 0.0454 (200), 0.0416 (400), 0.0400 (600), 0.0399 (784). Wall 2,733 s after resume. Peak 27.7 GB.
## Results (heval mean±sd over 3 seeds, rescored with fixed scorer; BFCL 200/category, AST)
| metric | base | v2 | v3 |
|---|---|---|---|
| heval ALL | 61.6 | 98.7±0.1 | **99.0** |
| heval id_single / id_multi / id_abstain / en / general | 54.8/40.0/98.6/77.3/85.2 | 98.9/98.3/95.8/98.5/100 | 99.1/98.3/95.8/100/100 |
| TUGAS EM / tool_sel / arg_acc | 62.7/75.8/69.7 | **66.7**/72.9/73.2 | 64.7/**79.7**/72.2 |
| BFCL simple / multiple / parallel / par_multiple | 97.5/93.5/93.5/89.5 | 97.0/93.5/91.5/90.5 | 97.0/94.0/94.5/89.0 |
| BFCL AST mean | 93.5 | 93.1 | **93.6** |
| BFCL irrelevance | **89.0** | 74.0 | 86.5 |
| MMLU-300 / GSM8K-150 / reg24 | 73.0/93.3/23 | 72.3/94.0/24 | 72.0/93.3/24 |
## Remaining errors: see errors_v3.txt and errors_v2.txt
