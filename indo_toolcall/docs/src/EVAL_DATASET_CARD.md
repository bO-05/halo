---
license: apache-2.0
language: [id, en]
tags: [tool-calling, evaluation, indonesian, synthetic, halo, white-circle-halo-competition]
---
# indo-toolcall-heval

Held-out evaluation for [giladam01/qwen3-4b-indo-toolcall-lora](https://huggingface.co/giladam01/qwen3-4b-indo-toolcall-lora) (White Circle Halo Competition, `ft-hf`). 406 items: `id_single` 220, `id_multi` 60, `id_abstain` 24, `en` 66, `general` 36.
Each item has a system prompt with today's date, a user prompt, the offered tools (8 eval-only tools such as `book_train`, `get_prayer_times`, `track_package`, `convert_units`, `web_search` plus tools shared with training), and the expected calls
(gold computed by code in `idkit/rules.py`; `~x` means "normalised value contains x"). Scoring: `idkit/score.py` (task success = right tools, right arguments, right order, no spurious call; abstain items need text and no call).
* `eval_v1.jsonl`: the frozen file all reported numbers use. `eval_fresh_seed777.jsonl`: a fresh set from the same generator (`heval/build_eval.py --seed 777`).
* Also here: `regression/` (MMLU 300 questions in 19 subjects, GSM8K 150, 24 fixed prompts), BFCL is used from its original release.
* Caveats: synthetic, same rule code as the training gold, hand-written templates; not a measure of real-world accuracy (see the model card). The generator was edited once after `eval_v1` was written (English date options), so `build_eval.py --seed 2027` reproduces 337/406 items byte-identically, not all.
Run it: `bash indo_toolcall/eval/run_eval.sh` in https://github.com/bO-05/halo (branch `work`).
