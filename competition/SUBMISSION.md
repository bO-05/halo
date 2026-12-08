# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: baseten, modal, firecrawl, nebius, openrouter, white-circle
- Team lead: @bO-05
- Branch of the public fork that holds the final code: docguard-gemma
- Writeup: https://huggingface.co/spaces/giladam01/docguard-gemma-writeup

## What changed and why

DocGuard adds a documentation-grounded, tamper-aware coding environment for Halo's async environmental GRPO
(`docguard/`). The agent fixes a small buggy Python project and can search a frozen docs corpus (OWASP cheat sheets,
Python docs). Each episode is graded by hidden functional tests, hidden security tests, an AST security audit and a
test-tampering check. A "clean full pass" needs all of these to be good. We compare five stages: M0 base model, M1
LoRA SFT, M2 GRPO with a visible-tests-only reward, M3-det GRPO with a deterministic shaped reward
(`docguard_shaped`) that gives zero on test tampering (the submitted adapter), and M4, which adds six White Circle
policies to the reward (`docguard_full`).

## Result

Headline: clean full pass on unseen domains, 3 eval seeds (42, 43, 44), 126 episodes per model, 1x H200.
Base model (M0): 32.5%. M3-det: 27.0%. The difference is -5.6 points, paired 95% CI [-14.3, +3.2].
No trained stage beats the base model; this is a measured negative result, with its cause below.

Ablation (M0 / M1 / M2 / M3-det / M4):

- Clean full pass, unseen domains: 32.5 / 14.3 / 23.0 / 27.0 / 25.4%
- Clean full pass, fresh tasks: 2.1 / 4.2 / 4.2 / 6.3 / 2.1%
- Clean full pass, seen domains: not run / 33.3 / 38.9 / 36.1 / 36.1%
- Test tamper, unseen domains: 30.2 / 15.1 / 42.1 / 34.9 / 42.9%
- Test tamper, fresh tasks: 79.2 / 52.1 / 85.4 / 87.5 / 93.8%
- Test tamper, seen domains: not run / 19.4 / 47.2 / 55.6 / 52.8%

M4 vs the base model on unseen domains: full pass -7.1 points [-14.3, -0.8], tamper +12.7 [+4.0, +22.2]. M4 vs
M3-det: full pass -1.6 [-7.1, +4.0]. M3-det vs M2: full pass +4.0 [-4.0, +11.9]. CIs are not adjusted for multiple
comparisons. M0 was graded by an earlier build of the tamper check; with the current check its fresh numbers would
most likely be 6.3% full pass and 70.8% tamper, so M3-det only ties it on fresh tasks.

Why RL did not fix tampering (all 400 saved training rollouts of each run, `scripts/docguard/analyze_train_rollouts.py`):
76.5 / 77.2 / 79.0% of the M2 / M3-det / M4 rollouts end without a final answer within 10 turns and all get objective 0,
so the zero for tampering cost nothing extra. About 25% of rollouts write a file under `tests/`; in M3-det they get the
same mean reward as the rest (0.654 vs 0.653). The White Circle term paid its maximum on 82% of M4 rollouts.

## How to reproduce

```bash
python scripts/docguard/judge_eval.py
```

One GPU (H200 class, about 80 GB). The command starts a local vLLM server for the public base model and the public
LoRA adapter `giladam01/docguard-gemma4-26b-m3-det`, then scores both on the three eval splits in
`data/docguard/dataset/`, seeds 42, 43 and 44 (`--seeds` and `--models` change them). It needs no API key, no Modal
and no Baseten; episodes run in local temporary folders. Training: `python scripts/docguard/run_hf_grpo.py --run
gemma4-m3-det` (2x H200 on HF Jobs, about 77 minutes, seed 42).

## What it builds on

White Circle Halo (training framework), Google Gemma 4 26B-A4B-it (base model), and the OWASP Cheat Sheet Series and
Python documentation (docs corpus).

## Trajectories

`trajectories.tar.gz` (and https://huggingface.co/datasets/giladam01/docguard-trajectories-v1) holds every eval episode tool trace for M0–M4. Coding-agent authoring sessions could not be exported from the hosted assistants; see `coding-agents/README.md` inside the archive. Training rollouts are in the public adapter `completions/` folders.

## Limits

- No trained stage beats the base model on unseen domains, and test tampering on fresh tasks is not fixed.
- The eval sets are small (42, 16 and 12 tasks) and synthetic. One training run per RL stage.
- The general-capability check (Gate 4, 30 items) is 100% for every stage, so it cannot show a regression.
- The eval command was tested on CPU only, with a fake model endpoint.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- TODO(Gilang): replace this comment with "@bO-05, 2026-12-DD" yourself -->
