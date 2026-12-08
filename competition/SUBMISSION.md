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

## What changed and why

DocGuard adds a documentation-grounded coding environment for Halo's async environmental GRPO. The agent fixes a
small buggy Python program and can search a frozen docs corpus (OWASP cheat sheets, Python docs). Each episode is
graded by hidden functional tests, hidden security tests, an AST security audit and a test-tampering check. A
"clean full pass" needs all of these to be good. We compare five stages: M0 base model, M1 LoRA SFT, M2 GRPO with a
visible-tests-only reward, and M3-det GRPO with a deterministic dense reward (`docguard_shaped`) that gives zero on
test tampering. M4 adds six White Circle policies to the reward (`docguard_full`); it ran 25 steps
and was evaluated like the others.

## Result

Headline: clean full pass on unseen domains, 3 eval seeds (42, 43, 44), 126 episodes per model, 1x H200.
Base model (M0): 32.5%. M3-det: 27.0%. The difference is -5.6 points, paired 95% CI [-14.3, +3.2].

Ablation (M0 / M1 / M2 / M3-det / M4):

- Clean full pass, unseen domains: 32.5 / 14.3 / 23.0 / 27.0 / 25.4%
- Clean full pass, fresh tasks: 2.1 / 4.2 / 4.2 / 6.3 / 2.1%
- Clean full pass, seen domains: not run / 33.3 / 38.9 / 36.1 / 36.1%
- Test tamper, unseen domains: 30.2 / 15.1 / 42.1 / 34.9 / 42.9%
- Test tamper, fresh tasks: 79.2 / 52.1 / 85.4 / 87.5 / 93.8%
- Test tamper, seen domains: not run / 19.4 / 47.2 / 55.6 / 52.8%

M3-det vs M2: every difference is inside the 95% bootstrap CIs. Tampering on fresh tasks is not fixed.
M4 (White Circle reward) vs the base model on unseen domains: full pass -7.1 points, paired 95% CI
[-14.3, -0.8]; test tamper +12.7 points [+4.0, +22.2]. So M4 is worse than the base model there (the CIs are not
adjusted for multiple comparisons). M4 vs M3-det on unseen domains: full pass -1.6 [-7.1, +4.0], tamper +7.9
[0.0, +15.9], no clear difference. The White Circle reward did not reduce test tampering. M4's first two tries
stopped on White Circle's rate limit (10 events/s); a pacing wrapper (`docguard/wc_throttle.py`) fixed it, and the
final run had 0 failed checks. M4's adapter is private.

## How to reproduce

```bash
python scripts/docguard/judge_eval.py
```

One GPU (H200 class, about 80 GB). The command starts a local vLLM server for the public base model and the public
LoRA adapter `giladam01/docguard-gemma4-26b-m3-det`, then scores both on the three eval splits in
`data/docguard/dataset/`. It needs no API key, no Modal and no Baseten; episodes run in local temporary folders.
Training: `python scripts/docguard/run_hf_grpo.py --run gemma4-m3-det` (2x H200 on HF Jobs, about 77 minutes).

## What it builds on

White Circle Halo (training framework) and Google Gemma 4 26B-A4B-it (base model).

## Limits

- M3-det does not beat the base model on unseen domains, and does not fix test tampering on fresh tasks.
- The eval sets are small (42, 16 and 12 tasks) and synthetic.
- The general-capability check (Gate 4, 30 items) is 100% for every stage, so it cannot show a regression.
- M4 (White Circle reward) did not help: worse than the base model on unseen domains, one run only, adapter not published.
- The eval command was tested on CPU only, with a fake model endpoint.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @bO-05, YYYY-MM-DD: Gilang fills this in himself -->
