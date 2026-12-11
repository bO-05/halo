# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: baseten, modal, firecrawl, nebius, openrouter, lovable, white-circle
- Team lead: @bO-05
- Branch of the public fork that holds the final code: docguard-gemma
- Writeup: https://huggingface.co/spaces/giladam01/docguard-gemma-writeup
- Interactive evaluation explorer (Lovable): https://docguard-gemma-explorer.lovable.app

## What changed and why

DocGuard adds a documentation-grounded, tamper-aware coding environment for Halo's async environmental GRPO
(`docguard/`). The agent fixes a small buggy Python project and can search a frozen docs corpus (OWASP cheat sheets,
Python docs). Each episode is graded by hidden functional tests, hidden security tests, an AST security audit and a
test-tampering check. A "clean full pass" needs all of these to be good. We compare five stages: M0 base model, M1
LoRA SFT, M2 GRPO with a visible-tests-only reward, M3-det GRPO with a deterministic shaped reward
(`docguard_shaped`) that gives zero on test tampering (the submitted adapter), and M4, which adds six White Circle
policies to the reward (`docguard_full`).

## Result

Headline (judge command on 1× H200, 8 Dec 2026, same launch, seeds 42–44, temperature 0.6, 420 episodes, 0 errors):
clean full pass on unseen domains is 21.4% for the base model and 27.8% for M3-det. Paired difference +6.3 points,
95% CI [−3.2, +15.1] — ahead, but not statistically significant. Fresh: 2.1% vs 6.2%, paired +4.2 [0.0, +10.4].
One run per model at temperature 0.6.

Ablation (M0 / M1 / M2 / M3-det / M4). M0 and M3-det from the judge launch; M1/M2/M4 from earlier Modal runs at the
same seeds and temperature:

- Clean full pass, unseen domains: 21.4 / 14.3 / 23.0 / 27.8 / 25.4%
- Clean full pass, fresh tasks: 2.1 / 4.2 / 4.2 / 6.2 / 2.1%
- Clean full pass, seen domains: 30.6 / 33.3 / 38.9 / 36.1 / 36.1%
- Test tamper, unseen domains: 39.7 / 15.1 / 42.1 / 42.9 / 42.9%
- Test tamper, fresh tasks: 91.7 / 52.1 / 85.4 / 89.6 / 93.8%
- Test tamper, seen domains: 47.2 / 19.4 / 47.2 / 52.8 / 52.8%

Cross-run paired diffs vs the judge-command base on unseen: M4 − M0 full pass +4.0 [−2.4, +10.3] (the old claim of
−7.1 [−14.3, −0.8] used an earlier M0 file that reported 32.5% and is withdrawn). M1 − M0 tamper −24.6 [−38.1, −11.1].
Modal-only: M4 − M3-det full pass −1.6 [−7.1, +4.0]; M3-det − M2 +4.0 [−4.0, +11.9]. CIs are not adjusted for multiple
comparisons. An older `results/eval_m0_unseen.json` from an earlier eval-script build still shows 32.5% full pass; the
judge command's same-script base is 21.4%.

Why RL did not fix tampering (all 400 saved training rollouts of each run, `scripts/docguard/analyze_train_rollouts.py`):
76.5 / 77.2 / 79.0% of the M2 / M3-det / M4 rollouts end without a final answer within 10 turns and all get objective 0,
so the zero for tampering cost nothing extra. About 25% of rollouts write a file under `tests/`; in M3-det they get the
same mean reward as the rest (0.654 vs 0.653). The White Circle term paid its maximum on 82% of M4 rollouts.

## How to reproduce

```bash
python3 scripts/docguard/judge_eval.py
```

One GPU (H200 class, about 80 GB). The command starts a local vLLM server for the public base model and the public
LoRA adapter `giladam01/docguard-gemma4-26b-m3-det`, then scores both on the three eval splits in
`data/docguard/dataset/`, seeds 42, 43 and 44 (`--seeds` and `--models` change them). It needs no API key, no Modal
and no Baseten; episodes run in local temporary folders. Training: `python3 scripts/docguard/run_hf_grpo.py --run
gemma4-m3-det` (2x H200 on HF Jobs, about 77 minutes, seed 42).

## What it builds on

White Circle Halo (training framework), Google Gemma 4 26B-A4B-it (base model), and the OWASP Cheat Sheet Series and
Python documentation (docs corpus).

## Trajectories

`trajectories.tar.gz` and https://huggingface.co/datasets/giladam01/docguard-trajectories-v1 hold eval tool traces.
Coding-agent authoring sessions could not be exported; see `coding-agents/README.md` in the archive. Judge-command
episode JSONs: `results/judge_eval_gpu/`.

## Limits

- Judge-command gaps (M3-det vs base) are not statistically significant; one run per model at temperature 0.6.
- Test tampering on fresh tasks is not fixed (89.6% for M3-det on the judge run).
- The eval sets are small (42, 16 and 12 tasks) and synthetic. One training run per RL stage.
- M1/M2/M4 vs judge-command base are cross-run. The general-capability check (Gate 4, 30 items) is 100% for every stage.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bO-05, 2026-12-08
