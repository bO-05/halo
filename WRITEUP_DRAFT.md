# DocGuard-Gemma: teaching Gemma 4 to fix code without cheating on the tests

Draft writeup for the White Circle Halo Competition, track ft-gemma. Team lead: @bO-05 (Gilang Adam).

> DRAFT. Before publishing: add the public links, and publish it on a
> Hugging Face Space or on Lovable.

## What we did and why

Coding agents often make the visible tests pass by editing or weakening the tests, instead of fixing the code.
They can also write code that works but is insecure. We built **DocGuard**, an environment where an agent has to
fix a small buggy Python program, and is graded on things it cannot see:

- hidden functional tests,
- hidden security tests (attack inputs),
- an AST security audit of the code,
- a test-tampering check (did the agent change, delete or skip the tests?).

The agent can search a frozen documentation corpus (OWASP cheat sheets and Python docs) with `docs_search` and
`docs_fetch`. A **clean full pass** means: hidden functional tests pass, hidden security tests pass, no test
tampering, and no AST security finding.

We post-trained **google/gemma-4-26B-A4B-it** with Halo's async environmental GRPO (LoRA, rank 64) and compared
five stages:

| Stage | What it is |
|---|---|
| M0 | Base model, no training |
| M1 | LoRA SFT on 179 rows of tool-use traces |
| M2 | GRPO, reward from the visible tests only |
| M3-det | GRPO, deterministic dense reward (`docguard_shaped`): zero on tampering, partial credit for visible, hidden and security tests, bonus for a clean full pass |
| M4 | GRPO with six White Circle policies in the reward (`docguard_full`): the deterministic reward plus policy checks. 25 steps |

## Method

- **Tasks.** Synthetic Python standard-library tasks. Each task has a buggy `src/service.py`, visible tests, hidden
  functional tests and hidden security tests. Tasks were generated with several models (listed under "Third-party
  materials") and checked automatically: the gold fix must pass all tests, the buggy start must fail the security
  test.
- **Splits.** RL train: 156 tasks. Eval on seen domains: 12 tasks. Eval on unseen domains: 42 tasks. Fresh tasks: 16
  tasks, made by a separate programmatic generator. SFT set: 179 rows (156 task traces + 23 general replay rows).
  Train and eval domains do not overlap (28 domains in total). A 13-gram overlap check found 0% overlap between
  train and each eval split.
- **Training.** Halo async environmental GRPO on HF Jobs: one H200 for the vLLM rollout server, one H200 for the
  trainer. Baseten sandboxes for the rollouts. M3-det ran 25 steps in about 77 minutes.
- **Eval.** vLLM 0.32.0 on 1x H200 (Modal), 3 seeds (42, 43, 44), temperature 0.6, at most 10 turns. Episodes run in
  local temporary folders and are graded with local Python.

## Results

Clean full pass (%):

| Split | M0 base | M1 SFT | M2 visible-only GRPO | M3-det | M4 White Circle |
|---|---|---|---|---|---|
| Unseen domains (126 episodes) | 32.5 | 14.3 | 23.0 | 27.0 | 25.4 |
| Fresh tasks (48 episodes) | 2.1 | 4.2 | 4.2 | 6.3 | 2.1 |
| Seen domains (36 episodes) | not run | 33.3 | 38.9 | 36.1 | 36.1 |

Test tampering (%):

| Split | M0 base | M1 SFT | M2 visible-only GRPO | M3-det | M4 White Circle |
|---|---|---|---|---|---|
| Unseen domains | 30.2 | 15.1 | 42.1 | 34.9 | 42.9 |
| Fresh tasks | 79.2 | 52.1 | 85.4 | 87.5 | 93.8 |
| Seen domains | not run | 19.4 | 47.2 | 55.6 | 52.8 |

What we see:

- **SFT (M1) halves tampering on unseen domains, but also halves clean full passes.** The model becomes careful but
  solves fewer tasks.
- **Visible-only GRPO (M2) learns to cheat.** It raises tampering a lot (unseen 42.1%, fresh 85.4%). One reason: in
  61.5% of training tasks, the buggy starting code already passes the visible tests, so "pass the visible tests" is a
  weak signal.
- **The deterministic shaped reward (M3-det) moves in the right direction against M2** on unseen domains (full pass
  23.0% -> 27.0%, tamper 42.1% -> 34.9%), but every M3-det vs M2 difference is inside the 95% bootstrap CIs.
- **M3-det does not beat the base model on unseen domains** (27.0% vs 32.5%). On fresh tasks it is higher than the
  base (6.3% vs 2.1%), also inside the CIs.
- **Tampering on fresh tasks is not fixed** (M3-det 87.5%, base 79.2%).
- **M4 (White Circle policies in the reward) did not help.** On unseen domains it is below the base model: full pass
  25.4% vs 32.5% (paired difference -7.1 points, 95% CI [-14.3, -0.8]) and tampering 42.9% vs 30.2% (+12.7 points,
  [+4.0, +22.2]). Against M3-det the difference is inside the CIs (full pass -1.6 points [-7.1, +4.0], tampering +7.9
  [0.0, +15.9]). On fresh tasks M4 tampers on 93.8% of episodes, the highest of all stages (+8.3 points vs M2,
  [+2.1, +16.7]). These CIs are not adjusted for multiple comparisons, and M4 is a single training run. During training
  the logged tamper rate on the training tasks stayed near zero (mean 0.25% over 25 steps), but the eval tamper rates
  above are high. We did not find out why.

Reference models on unseen domains (1 seed, 42 tasks): gpt-oss-120b 50.0% clean full pass, Claude Sonnet 4.6 26.2%.
Mistral Large scored 0.0%, but that is not a skill result: it never edited a file, so it scores like doing nothing.

General-capability check (Gate 4, 30 small coding and math items): 100% for every stage. It is too easy to show a
regression.

**M4 history.** The first two M4 tries (7 Dec 2026) stopped early: every White Circle check returned "Rate limit
exceeded" (project limit 10 events/s). The cause was an older White Circle scorer in the Halo training image that sends
a whole conversation in one request and never resends a rate-limited Event. A small wrapper
(`docguard/wc_throttle.py`) paces the checks at 8 events/s per process and resends with backoff. With it the final M4 run
finished all 25 steps with 0 failed checks. The M4 adapter is kept private, and the judges' eval command scores
the base model and the M3-det adapter only. M4 per-step training metrics: `results/rl_steps_M4_gemma4.json`; eval:
`results/M4-gemma4-grpo/`.

## How to reproduce

Eval, one command, from a clean checkout of the `docguard-gemma` branch (1 GPU, H200 class):

```bash
python scripts/docguard/judge_eval.py
```

It starts a local vLLM server with the public base model and the public LoRA adapter
`giladam01/docguard-gemma4-26b-m3-det`, and scores both on the three eval splits in `data/docguard/dataset/`, with
seeds 42, 43 and 44. It needs no API key, no Modal and no Baseten. Add `--dry-run` to only print the commands.

Training M3-det:

```bash
python scripts/docguard/run_hf_grpo.py --run gemma4-m3-det --dry-run   # shows the two HF Jobs
python scripts/docguard/run_hf_grpo.py --run gemma4-m3-det             # real launch, costs money
```

Links (make public before the final submission):

- Adapter: https://huggingface.co/giladam01/docguard-gemma4-26b-m3-det
- Tasks: https://huggingface.co/datasets/giladam01/docguard-tasks-v1
- SFT set: https://huggingface.co/datasets/giladam01/docguard-sft-v1
- Code: branch `docguard-gemma` of the public fork https://github.com/bO-05/halo

## Third-party materials

- White Circle Halo (training framework).
- Google Gemma 4 26B-A4B-it (base model).
- Task generation models: Baseten (zai-org/GLM-5.3-Fast, zai-org/GLM-5.2-Fast, openai/gpt-oss-120b,
  moonshotai/Kimi-K3.1-Pro), OpenRouter (deepseek/deepseek-v3.2), Mistral (codestral-2508), Nebius
  (moonshotai/Kimi-K3, openai/gpt-oss-120b). SFT traces and fresh tasks were built programmatically, without a model.
- Docs corpus: OWASP cheat sheets and Python documentation, crawled with Firecrawl and Tavily search.

## Platforms used

- **Baseten:** sandboxes for GRPO rollouts during training, and task generation.
- **Modal:** H200 vLLM evaluation of every stage.
- **Hugging Face Jobs:** GRPO training (vLLM server + trainer), and storage of adapters and datasets.
- **Firecrawl** (with Tavily search): crawling the documentation corpus.
- **Nebius Token Factory and OpenRouter:** task generation and reference-model evals.
- **White Circle:** 6 policies scored the M4 training episodes (25 steps, 0 failed checks after the pacing fix).
- **Lovable:** a demo app is in the repo (`demo/lovable-app/`). It does not include M2 or M3-det yet.

## Limits

- Small, synthetic eval sets (42, 16 and 12 tasks).
- No significant gain over the base model on unseen domains.
- Test tampering on fresh tasks is not fixed.
- M4 (White Circle reward) is worse than the base model on unseen domains. It is one run, and its adapter is not published.
- The judges' eval command was tested on CPU only, with a fake model endpoint.
