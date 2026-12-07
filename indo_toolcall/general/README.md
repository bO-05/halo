# General checks: IFEval subset and When2Call

`general_eval.py` adds two phases to `eval/run_suite.py` (`--phases ...,ifeval,when2call`), next to the judges' four general areas (instruction following, knowledge, math, tool use).

| Phase | Data | Licence | Items | Metric |
|---|---|---|---|---|
| ifeval | `ifeval_subset.jsonl`, from [google/IFEval](https://huggingface.co/datasets/google/IFEval) | Apache-2.0 | 387 of 541 | prompt-level and instruction-level accuracy, strict and loose (official checkers, vendored in `ifeval_lite/` from [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/ifeval)) |
| when2call | `when2call_test.jsonl`, the generative test split of [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) ([paper](https://arxiv.org/abs/2504.18851)) | CC-BY-4.0 | 300 | call / no-call accuracy, tool-hallucination rate, call rate and target-tool rate |

Both phases use only the standard library and the endpoint, so they run in the Halo images with no installs.
The IFEval subset leaves out the 154 prompts whose checkers need nltk's sentence splitter or langdetect, which are not in the images. Scores on it are therefore not comparable to published full-IFEval numbers; compare base and tuned on the same subset.
When2Call is scored without its LLM judge, so the split of no-call answers into "ask for the missing argument" and "say it cannot be done" is not reported.
