# Judge-command GPU run (8 Dec 2026, Asia/Jakarta)

Real end-to-end run of `python3 scripts/docguard/judge_eval.py` on 1× H200
(public Halo vLLM image `vllm-0.32.0-1.3.0`), seeds 42–44, temperature 0.6.

- 420 episodes (base + M3-det × unseen/fresh/seen × 3 seeds), 0 episode errors.
- `base/` = `google/gemma-4-26B-A4B-it`; `adapter/` = `giladam01/docguard-gemma4-26b-m3-det`.
- `analysis.json` = rates and paired bootstrap CIs (same `paired_ci.py` as the writeup).
- Older Modal M0 files remain at `results/eval_m0_*.json` (earlier eval-script build; unseen full pass 32.5%).

Source log notes: `/workspace/docguard-gpu-validation/README.md` on the build box (not in this repo).
