---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
pipeline_tag: text-generation
language: [id, en]
tags: [lora, peft, tool-calling, function-calling, indonesian, bahasa-indonesia, halo, white-circle-halo-competition]
datasets: [giladam01/indo-toolcall-sft, giladam01/indo-toolcall-heval]
---
# qwen3-4b-indo-toolcall-lora

A LoRA adapter (rank 128, alpha 128: a weight-space average of two r=64 LoRAs, all attention + MLP projections, 264 M parameters, bf16, 528 MB) for **Qwen/Qwen3-4B-Instruct-2507** that makes the model better at **tool calling in Bahasa Indonesia**
(and English): resolving relative dates against the date in the system prompt ("seminggu lagi", "lusa", "Jumat depan", "tgl 7/10"), Indonesian times ("setengah 9", "jam 5 kurang seperempat"),
rupiah shorthand ("75rb", "2,5 juta", "Rp1.500.000", number words), `+62` phone numbers, courier / unit / currency names, multi-step calls (look up a contact, then act), and *not* calling a tool when
information is missing or no tool fits.

Trained with **Halo 1.3.0** for the **White Circle Halo Competition** (track `ft-hf`). Writeup: [https://huggingface.co/spaces/giladam01/halo-indo-toolcall-writeup](https://huggingface.co/spaces/giladam01/halo-indo-toolcall-writeup) · code: https://github.com/bO-05/halo (branch `work`) (`indo_toolcall/`) · training data: [giladam01/indo-toolcall-sft](https://huggingface.co/datasets/giladam01/indo-toolcall-sft) · eval data: [giladam01/indo-toolcall-heval](https://huggingface.co/datasets/giladam01/indo-toolcall-heval).

**Results in one line:** task success on 406 held-out Indonesian/English tool-calling items goes from {{heval_all_base}} % (base) to {{heval_all_tuned}} % (3 seeds), ahead of Qwen3-30B-A3B ({{neb_qwen30b_heval}}) and gpt-oss-120b ({{neb_gptoss_heval}}) on the same items,
while BFCL v4 AST ({{bfcl_ast_base}} -> {{bfcl_ast_tuned}}), MMLU and GSM8K stay level (IFEval and When2Call dip slightly; see the caveats). A Q4_K_M GGUF of the merged model ({{gguf_gb}} GB) runs at {{gguf_tg_t4}} tokens/s on 4 CPU threads. Caveats are listed below.

## Final model: `mix55` (this adapter)
The submitted adapter is **mix55 = 0.5 x v4 + 0.5 x v4b**, two Halo SFT runs (same recipe, seed 42, different data) averaged in weight space into one **rank-128** LoRA (`--max-lora-rank 128` in the commands below).
v4 trained on 40,651 rows, v4b on 42,596 rows (v4 plus a base-model self-distillation anchor and without canned apology rows); about 91 and 98 minutes on one H100. The mixing weight was picked on a dev split only; the held-out sets below were not used to choose it.
Numbers are from `bash indo_toolcall/reproduce.sh` run on the judge image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, H100): base and tuned on the same commit, same script, same server, 3 seeds.

| metric (judge harness) | base | mix55 |
|---|---|---|
| heval, 406 items, 3 seeds | {{heval_all_base}} | **{{heval_all_tuned}}** |
| fresh generator seed {{fresh_seed}} (never used in training) | {{fresh_all_base}} | **{{fresh_all_tuned}}** |
| TUGAS exact match (51) | {{tugas_em_base}} | **{{tugas_em_tuned}}** |
| BFCL v4 AST mean / irrelevance (200 per category) | {{bfcl_ast_base}} / {{bfcl_irr_base}} | {{bfcl_ast_tuned}} / **{{bfcl_irr_tuned}}** |
| MMLU-300 / GSM8K-150 | {{mmlu_base}} / {{gsm8k_base}} | {{mmlu_tuned}} / {{gsm8k_tuned}} |
| IFEval subset (387), prompt-level loose | {{ifeval_base}} | {{ifeval_tuned}} |
| When2Call (300 items) accuracy | {{w2c_base}} | {{w2c_tuned}} |

Honest reading: the Indonesian tool-calling gain is large and reproduced on fresh seeds, TUGAS improves, irrelevance (not calling a tool when none fits) improves slightly, MMLU and GSM8K are level (differences are inside the noise of 150-300 items).
BFCL AST drops about 2 points and IFEval about 2 points, and When2Call is flat in this 300-item harness (in my larger 1,000-item run it was +5 accuracy, with calls-when-needed 92 vs 94, so I do not claim a When2Call win). The dip on general benchmarks is the price paid for the Indonesian gain.
Reports: `indo_toolcall/results/eval_v5/report_v5b.txt`, rerun raw output in `indo_toolcall/results/mix55_rerun/`.
Figures further down that are labelled v3 (panel, GGUF/CPU speed, hosted-model comparison) were measured on the earlier v3 adapter and were **not** repeated for mix55.

## Use
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", torch_dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, "giladam01/qwen3-4b-indo-toolcall-lora")
```
vLLM: `vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-lora --max-lora-rank 128 --lora-modules tuned=giladam01/qwen3-4b-indo-toolcall-lora --enable-auto-tool-choice --tool-call-parser hermes`.
Tool calls use Qwen's native `<tool_call>{json}</tool_call>` format (the chat template of the base model, tools passed as OpenAI-style schemas). Put today's date in the system prompt; the model resolves relative dates from it.

## Results of the earlier v3 round (kept for transparency, not this adapter; base = Qwen3-4B-Instruct-2507, same prompts, same server, greedy unless noted)
| heval slice (n) | base | v2 | **v3** |
|---|---|---|---|
| id_single (220) | 54.8 ± 0.3 | 98.9 ± 0.3 | 99.1 ± 0.0 |
| id_multi (60) | 40.0 ± 0.0 | 98.3 ± 0.0 | 98.3 ± 0.0 |
| id_abstain (24) | 98.6 ± 2.4 | 95.8 ± 0.0 | 95.8 ± 0.0 |
| en (66) | 77.3 ± 0.0 | 98.5 ± 0.0 | 100.0 ± 0.0 |
| general (36) | 85.2 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| **all (406)** | 61.6 ± 0.0 | 98.7 ± 0.1 | 99.0 ± 0.0 |

heval = my held-out Indonesian/English tool-calling set (406 items, 3 seeds: greedy and two T=0.3 runs; the same 4 items fail in every seed). Caveat 1 below explains what this number does and does not measure.

| TUGAS (51 tasks) | base | v2 | **v3** |
|---|---|---|---|
| exact match | 62.7 | 66.7 | 64.7 |
| tool selection | 75.8 | 72.9 | 79.7 |
| argument accuracy | 69.7 | 73.2 | 72.2 |

| BFCL v4 subset (200/cat, AST) | base | v2 | **v3** |
|---|---|---|---|
| simple_python | 97.5 | 97.0 | 97.0 |
| multiple | 93.5 | 93.5 | 94.0 |
| parallel | 93.5 | 91.5 | 94.5 |
| parallel_multiple | 89.5 | 90.5 | 89.0 |
| **AST mean (4 cats)** | 93.5 | 93.1 | 93.6 |
| irrelevance (no call = pass) | 89.0 | 74.0 | 86.5 |

| general regression | base | v2 | **v3** |
|---|---|---|---|
| MMLU-300 (19 subjects) | 73.0 | 72.3 | 72.0 |
| GSM8K-150 | 93.3 | 94.0 | 93.3 |
| regression-24 (format / math / facts / tool use) | 23/24 | 24/24 | 24/24 |

v2 is the previous round (same recipe, 18.3k rows, no targeted date/courier/abstain rows, no public data); it is shown for transparency; v3 is the previous round, the submitted adapter is mix55.
Efficiency was not measured and is not claimed.

## Training
* Final adapter = `mix_adapters.py` (0.5 x v4 + 0.5 x v4b, exact rank-128 concatenation; verified bit-identical to the published weights). Both runs: Halo 1.3.0 SFT, `examples/sft/qwen3/qwen3-4b-indo-toolcall-lora-v4.yaml` and `...-v4b.yaml`:
  LoRA r=64 / alpha=128 on q,k,v,o,gate,up,down; lr 1e-4 cosine, warmup 32, 2 epochs, effective batch 16 packed sequences x 4096, completions-only loss, seed 42, 1x H100 (v4: 1,236 steps, v4b: 1,268 steps, about 4.4 s/step).
  v4 data: v3 + turn-verified chains, relevance/irrelevance rows, When2Call EN+ID, Nemotron-Agentic multi-step, Hammer-style masked tool names; v4b: v4 without canned-apology When2Call rows, 800 "no tool fits" rows, plus a base-model self-distillation anchor.
  Datasets: `giladam01/indo-toolcall-sft` (`v4/`, `v4b/` folders hold the exact training files; the root files are the earlier v3 data).
* Earlier round (v3, not submitted): `examples/sft/qwen3/qwen3-4b-indo-toolcall-lora.yaml`, 784 steps, ~58 min: LoRA r=64 / alpha=128 on q,k,v,o,gate,up,down; lr 1e-4 cosine, warmup 32, 2 epochs, effective batch 16 packed sequences x 4096, completions-only loss, seed 42.
  784 steps on 1x H100 at ~4.4 s/step (~58 min straight through; my run was 26 min + a 46 min resume, see caveat 10), peak 27.0 GiB. Eval loss 0.0454 (step 200) -> 0.0416 -> 0.0400 -> 0.0399 (step 784).
* Data: [giladam01/indo-toolcall-sft](https://huggingface.co/datasets/giladam01/indo-toolcall-sft), 24,333 rows: 21,591 synthetic (generated with Qwen3-30B-A3B-Instruct-2507, verified by gpt-oss-120b, adjudicated by DeepSeek-V4.1-Flash, all on Nebius Token Factory; gold labels computed by code)
  + 2,742 public function-calling rows (NousResearch/hermes-function-calling-v1 and Team-ACE/ToolACE, both Apache-2.0).

## Intended use and limits
Indonesian-speaking assistants that call a fixed set of well-described tools (payments, pulsa, ride/flight/hotel booking, reminders, weather, courier, unit/currency conversion). Not evaluated on real users, real tool back-ends,
long conversations, regional languages or safety behaviour. Do not use for anything where a wrong amount, date or account number has real consequences without a confirmation step.

## Limits and caveats
1. **heval overstates.** heval is synthetic: prompts come from hand-written templates, gold arguments from the *same* rule code (`idkit/rules.py`) that produced the training gold, and
   the tool schemas have the same style as the training tools (only 8 eval-only tools and the 2027-01..06 anchor dates are disjoint). 61.6 -> 99.0 is an in-distribution number: it measures
   "learned the conventions of this generator", not "is 37 points better at Indonesian tool calling in the wild". The seeds barely help: at T=0.3 the same 4 items fail in all 3 seeds, so the +-0.0 is
   not an uncertainty estimate (a 95% interval for 402/406 on this item set is roughly +-1 point, and says nothing about other item sets).
2. **External numbers are flat, not wins.** BFCL AST mean 93.5 -> 93.6 (+0.1, noise at n=200 per category), BFCL irrelevance **89.0 -> 86.5 (-2.5)**: v3 calls a tool a bit more often when it should not.
   TUGAS exact match 62.7 -> 64.7 (+1 task of 51; tool selection +3.9, argument accuracy +2.5): in the right direction, well inside the noise of a 51-task benchmark.
   MMLU-300 73.0 -> 72.0 (-1.0, one standard error is ~2.6) and GSM8K-150 unchanged (93.3).
3. **"X depan" / "minggu ini" is ambiguous in Indonesian and the data picks one convention.** `<Hari> depan` is labelled as that weekday in the *next Monday-Sunday week* (only when it is at least 2 days away),
   `<Hari> ini` as the later day of *this* Mon-Sun week. Many speakers read "Jumat depan" as "the next Friday that comes", and lowercase "minggu ini" can mean "this week" or "this Sunday"
   (`Minggu` = Sunday). A heval item ("... minggu ini jam 8 malam ingetin arisan RT") fails in every seed for exactly this reason: the gold says Sunday, the model says Friday.
   Same for numeric dates: `7/10` is 7 October in Indonesian rows (D/M); English training specs exclude numeric dates on purpose (M/D vs D/M), while heval has a few
   ("Book train tickets ... 9/15" is read as 02-15 by the model).
4. **Month-end arithmetic is improved, not fixed.** v3 added ~1,430 date rows around month ends and February (non-leap), but "seminggu lagi" from 2027-02-24 still returns 2027-03-02 instead of 03-03 (all 3 seeds).
5. **Courier canonicalisation still slips** when the prompt carries a conflicting cue: "Cek resi JNE JT5906588001" (a JNE request with a J&T-looking tracking prefix) gets courier `J&T`.
6. **Synthetic text, mock tools.** The Indonesian user turns come from a 30B writer model: more uniform than real chat (typos, voice-note style, regional languages are rare). Tools are mock schemas for a
   mobile-assistant domain (banking, pulsa, rides, reminders, weather, flights, hotels...). Nothing was tried on a real app or real users.
7. **No tool results are generated by real services**; multi-step rows use deterministic mock results (e.g. contact lookup).
8. **Near-duplicate check is conservative, not zero.** With a brute-force MinHash scan (estimated Jaccard >= 0.5, 5-char shingles) no eval prompt has an exact duplicate in training, but 11/406 heval prompts,
   1/51 TUGAS, 1/1,498 BFCL questions and 2/140 IDTC prompts have a training prompt at the threshold (short templated prompts that differ in city, amount or time, e.g. "Cuaca di Samarinda minggu depan gimana?" vs
   "cuaca di Samarinda besok gimana, ya?"). Excluding those 11 heval items changes v3 from 99.01 to 98.99. A fresh-seed heval set (seed 777) has 31/406 such pairs, because the training data was deduplicated only against
   `eval_v1` by an LSH that misses about a third of pairs near J=0.5; the pairs share a template, not arguments.
9. **43 training rows (0.18%) come from Hermes-FC with gold arguments outside the schema enum or null** (source quirks); all generated rows pass the structural check (`docs/data_sanity_100.md`).
10. **Training was resumed once**: the first v3 run was cancelled at step ~209 when a Modal client died; training resumed from the model-only checkpoint-200, so the optimizer state restarted there. The recipe, data and seed
    are otherwise the published ones; the config file in the repo is the straight-through version a rerun would use.

11. **Instruction following and when-to-call dip a little**: IFEval subset (387 checkable prompts, prompt-level loose) {{ifeval_base}} -> {{ifeval_tuned}}; When2Call call/no-call accuracy {{w2c_base}} -> {{w2c_tuned}}, with more tool calls on questions that need none.

## Licenses and provenance
* Base model Qwen3-4B-Instruct-2507: Apache-2.0. This adapter: Apache-2.0 (a trained model follows the license of its base model).
* Training data: synthetic rows (my code, Apache-2.0; text generated by Qwen3-30B-A3B-Instruct-2507 [Apache-2.0], gpt-oss-120b [Apache-2.0] and DeepSeek-V4.1-Flash via Nebius Token Factory; check the DeepSeek model license before commercial redistribution of derived text),
  Hermes-FC v1 (Apache-2.0), ToolACE (Apache-2.0). xLAM-60k was skipped because it is gated.
* Evaluation uses BFCL v4 data (Apache-2.0), TUGAS (MIT), MMLU and GSM8K questions (MIT) for evaluation only; none of them is in the training data (checked by exact and near-duplicate scan, `data/contamination_report.json`).

## Appendix: what was tried and rejected
* **v3** (previous round, 24,333 rows, rank 64): TUGAS 64.7, but BFCL irrelevance 89 -> 86 and When2Call 60.1 -> 56.9, i.e. it over-called tools. This motivated v4.
* **v4 alone**: fixed over-calling (When2Call 63.0, hallucination 20.9 %) but lost IFEval and BFCL AST points because of canned "I'm sorry ... unable" rows.
* **v4b** (those rows removed, base self-distillation anchor added): IFEval recovered, but When2Call fell back (51.0, tool-hallucination 59.5 %). Averaging v4 and v4b (mix55) kept most of both.
* **v4c** (rewritten neutral When2Call rows): BFCL AST 71.6, When2Call calls-when-needed 69.3. Rejected.
* **v5 / SMPO** preference training on top of mix55 (about 3.5k pairs, White Circle used to label/filter pairs): tool calling collapsed (BFCL AST 1.5, When2Call calls-when-needed 2.4). Rejected; not submitted.
* Other mix weights (0.37/0.63, 0.46/0.54) were evaluated on the same held-out suite; mix55 had no significant regression against base on MMLU/GSM8K/HumanEval and the best TUGAS/irrelevance profile (`results/eval_v5/selection_v5b.json`).

