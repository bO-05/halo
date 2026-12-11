# Getting the arguments right: Indonesian tool calling for a 4B model with Halo

*White Circle Halo Competition · track `ft-hf` · partner tracks: Nebius Token Factory, Modal, White Circle, Lovable · team lead: @bO-05*
*Interactive version: [https://halo-indo-toolcall.lovable.app](https://halo-indo-toolcall.lovable.app)*
*Model: [giladam01/qwen3-4b-indo-toolcall-lora](https://huggingface.co/giladam01/qwen3-4b-indo-toolcall-lora) · data: [giladam01/indo-toolcall-sft](https://huggingface.co/datasets/giladam01/indo-toolcall-sft) · eval: [giladam01/indo-toolcall-heval](https://huggingface.co/datasets/giladam01/indo-toolcall-heval) · code: https://github.com/bO-05/halo (branch `work`) (`indo_toolcall/`)*

## TL;DR
"Ingetin aku Jumat depan jam setengah 9 buat bayar listrik 75rb." Qwen3-4B-Instruct-2507 usually picks the right tool for a request like this and then gets the arguments wrong: the date is a day off at a month end,
"setengah 9" becomes 09:30, "75rb" becomes 75. I trained LoRA adapters with Halo SFT ({{train_minutes}} min in total on one H100, two runs averaged) on {{train_rows}} conversations whose gold arguments are computed by code, not written by an LLM.

* **Task success on 406 held-out Indonesian/English tool-calling items: {{heval_all_base}} % -> {{heval_all_tuned}} %** (3 seeds). Indonesian single calls {{heval_id_single_base}} -> {{heval_id_single_tuned}}, multi-step calls {{heval_id_multi_base}} -> {{heval_id_multi_tuned}}.
  On fresh items drawn from the generator with a seed nobody had used ({{fresh_seed}}): {{fresh_all_base}} -> {{fresh_all_tuned}}.
* **Larger hosted models on the same items** (one greedy run each): Qwen3-30B-A3B {{neb_qwen30b_heval}}, gpt-oss-120b {{neb_gptoss_heval}}, DeepSeek-V4.1-Flash {{neb_deepseek_heval}}.
* **Blind LLM judges lean the same way.** Five judges that never see the gold answer or which model wrote what, each pair judged in both A/B orders: the adapter is preferred {{panel_tuned_win}} % of the time, the base model {{panel_base_win}} %, tie {{panel_tie}} % ({{panel_n}} items); {{panel_judges_for}} of 5 judges favour the adapter.
* **General skills mostly hold.** BFCL v4 AST {{bfcl_ast_base}} -> {{bfcl_ast_tuned}}, TUGAS exact match {{tugas_em_base}} -> {{tugas_em_tuned}}, MMLU-300 {{mmlu_base}} -> {{mmlu_tuned}}, GSM8K-150 {{gsm8k_base}} -> {{gsm8k_tuned}}.
  Two checks move the wrong way and are tracked in Limits: an IFEval subset ({{ifeval_base}} -> {{ifeval_tuned}}, prompt-level loose) and When2Call ({{w2c_base}} -> {{w2c_tuned}}).
* **It runs on a laptop.** The merged Q4_K_M GGUF is {{gguf_gb}} GB and generates {{gguf_tg_t4}} tokens/s on 4 CPU threads with llama.cpp, no GPU.
* **One command reruns all of it** in the official Halo vLLM image with no tokens and no installs: `bash indo_toolcall/reproduce.sh` ({{rerun_minutes}} min on one H100).

The held-out set comes from my own generator, so the headline gain is partly "learned this generator's conventions"; that, BFCL irrelevance and the cases that still fail are in [Limits](#limits-and-honest-caveats).

## Final model: `mix55` (what is submitted)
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

## What I did and why
Small models used as phone assistants in Indonesia need to turn "ingetin aku Jumat depan jam setengah 9 buat bayar listrik 75rb" into `create_reminder(date="2027-02-26", time="08:30")`. The failure is rarely the choice of tool; it is the argument:
a date that is off by one at a month end, a time read as 09:30, 75rb read as 75, a courier name that does not match the enum. These are *checkable by code*, so I made code the source of truth.

## Method
1. **Specs in code.** A seeded sampler picks tools, an anchor date ("today", put in the system prompt) and the user's intent, and computes the gold arguments with plain `datetime` arithmetic and normalisers (`idkit/rules.py`).
2. **An LLM only writes the user's words.** `Qwen3-30B-A3B-Instruct-2507` (Nebius Token Factory) writes the user turn around required phrases ("Jumat depan", "setengah 9", "75rb") in five registers (formal, casual, slang, code-mixed, English). It never produces tool arguments.
3. **Three filters.** A deterministic verifier (phrases verbatim, no stray numbers or dates, filler-word filter); `gpt-oss-120b` solves each row with the tools and must agree with the code gold; if it disagrees, `DeepSeek-V4.1-Flash` judges whether the code gold is right.
4. **v2 -> v3 rounds driven by errors.** v1 over-used fillers ("dong" in 31% of rows): v2 rewrote them (every tracked filler now 0.0%). v2's evaluation exposed date arithmetic at month ends, courier names, a spurious tool call on a kurs-trend question,
   and (on BFCL) a 15-point drop in irrelevance detection. v3 added 3,334 targeted rows (month-end/February dates, canonical courier names, unit names, "use the calculator when there is one", abstain-near-domain), removed `calculate` from the offered tools of
   no-tool arithmetic rows (it had been teaching the model not to call it) and mixed in 2,742 public Hermes-FC / ToolACE rows (11.3%, Apache-2.0) to keep general function-calling behaviour.
5. **Training.** Halo 1.3.0 SFT, LoRA r=64 on all linear layers, 2 epochs, lr 1e-4, completions-only, packing, seed 42, 784 steps on one H100 (`examples/sft/qwen3/qwen3-4b-indo-toolcall-lora.yaml`).
6. **Evaluation (one command, 3 seeds).** `bash indo_toolcall/eval/run_eval.sh` serves base and adapter side by side and scores heval (406 items, gold by code, eval-only tools and anchor dates), TUGAS (51 Indonesian agent tasks, third party),
   a BFCL v4 subset (4 AST categories + irrelevance, 200 each) and a general check (MMLU-300, GSM8K-150, 24 fixed prompts).
7. **Contamination.** Exact + MinHash dedupe against heval, IDTC, TUGAS and every BFCL question before export; disjoint tool names and anchor dates; a post-hoc brute-force scan (0 exact duplicates; a handful of template-level near pairs, listed below).

## Results
base = Qwen3-4B-Instruct-2507, v3 = the previous round's adapter (the submitted adapter is mix55, see above), v2 = my previous round (shown for transparency). Same server, same prompts; greedy except heval seeds 1-2 (T=0.3).

| heval slice (n) | base | v2 | **v3** |
|---|---|---|---|
| id_single (220) | 54.8 ± 0.3 | 98.9 ± 0.3 | 99.1 ± 0.0 |
| id_multi (60) | 40.0 ± 0.0 | 98.3 ± 0.0 | 98.3 ± 0.0 |
| id_abstain (24) | 98.6 ± 2.4 | 95.8 ± 0.0 | 95.8 ± 0.0 |
| en (66) | 77.3 ± 0.0 | 98.5 ± 0.0 | 100.0 ± 0.0 |
| general (36) | 85.2 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| **all (406)** | 61.6 ± 0.0 | 98.7 ± 0.1 | 99.0 ± 0.0 |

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

Per-item outputs for all three models are in `indo_toolcall/results/eval_v4/`. Efficiency (tokens, latency, calls per task) was not measured and is not claimed.

## Larger models on the same suite
One greedy run per hosted model (Nebius Token Factory and OpenRouter), same prompts and scorer; responses are cached in `results/reference_models/` so the table can be checked without keys.
heval uses this project's own conventions (date formats, `+62`/`08` phone rules, courier names), which the adapter was trained on and the hosted models only see through the tool descriptions, so read the heval column as "how well each model follows these tool specs", not as overall ability.

| model | heval all | heval id_single | heval id_multi | TUGAS EM | BFCL AST mean | BFCL irrelevance |
|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | {{heval_all_base}} | {{heval_id_single_base}} | {{heval_id_multi_base}} | {{tugas_em_base}} | {{bfcl_ast_base}} | {{bfcl_irr_base}} |
| **+ this adapter** | **{{heval_all_tuned}}** | **{{heval_id_single_tuned}}** | **{{heval_id_multi_tuned}}** | {{tugas_em_tuned}} | {{bfcl_ast_tuned}} | {{bfcl_irr_tuned}} |
| GPT-4.1-mini | 94.8 | 93.6 | 93.3 | 52.9 | 91.5 | 83.5 |
| Qwen3-235B-A22B-Instruct-2507 | 91.4 | 91.4 | 85.0 | 66.7 | 95.0 | 84.5 |
| Gemini 3.8 Flash | 89.2 | 85.0 | 96.7 | 88.2 | not run | not run |
| DeepSeek-V4.1-Flash | 88.9 | 84.5 | 93.3 | 68.6 | 85.9 | 72.0 |
| GPT-4o-mini | 84.5 | 82.3 | 76.7 | 60.8 | 89.9 | 80.5 |
| gpt-oss-120b | 82.8 | 80.9 | 70.0 | 49.0 | 44.6 (one call per turn on this endpoint) | 76.5 |
| Qwen3-30B-A3B-Instruct-2507 | 76.1 | 68.2 | 73.3 | 72.5 | 88.2 | 86.0 |

TUGAS is where larger models still win (Gemini 3.8 Flash 88.2, Qwen3-30B-A3B 72.5 against the adapter's {{tugas_em_tuned}}); its tasks reward chaining helper tools, which my data does not teach (see Error analysis).

## Runs on a laptop
The merged model converts to GGUF with llama.cpp (`indo_toolcall/gguf/build_gguf.sh`). Q4_K_M is {{gguf_gb}} GB; on a 4-thread CPU it reads prompts at {{gguf_pp_t4}} tokens/s and generates {{gguf_tg_t4}} tokens/s (2 threads: {{gguf_tg_t2}}), enough for one tool call in a few seconds.

## Error analysis (what is still wrong)
**heval, v3: 4 of 406 items, the same 4 in every seed.**
| item | v3 output | gold | why |
|---|---|---|---|
| "Jadwal sholat di Denpasar seminggu lagi" (today = 2027-02-24) | date `2027-03-02` | `2027-03-03` | month-end arithmetic on a non-leap February is still wrong despite ~1,400 targeted rows |
| "Cek resi JNE JT5906588001 dong" | courier `J&T` | `JNE` | the tracking prefix `JT` overrides the stated courier |
| "...lusa. Terus minggu ini jam 8 malam ingetin arisan RT dong" | reminder `2027-02-26` (Friday) | `2027-02-28` (Sunday) | "minggu ini" = this week or this Sunday; the gold picks Sunday |
| "Kurs dolar hari ini gimana trennya, naik apa turun?" | `web_search(...)` | no call | a tool exists that *could* answer; the right behaviour is to say no live trend is available (v2 called `get_stock_price` here) |

**TUGAS, v3: 18 of 51 tasks not exact** (10 missing tool, 5 bad args, 2 no call, 1 wrong tool). The pattern is not arithmetic any more (v2 skipped `hitung` for balance arithmetic; v3 calls it, no-tool-call 7 -> 2) but *chaining*:
`wa-booking-meja`, `wa-booking-karaoke`, `wa-booking-ulang-tahun` and `wa-owner-jual-tanggal` expect `parse_tanggal` before `cek_booking` / `laporan_penjualan`, and `wa-owner-vs-target`, `wa-owner-konversi-leads`, `wa-owner-omzet-banding-persen`
expect a final `hitung`. My data teaches the model to resolve dates itself from the system prompt; TUGAS rewards calling a date tool when one is offered. That mismatch is my hypothesis, not something I tested.

**BFCL, v3:** irrelevance 27/200 false calls, e.g. `restaurant_finder(cuisine="pizza", location="Boston")` for a request that no offered function can serve, `calculate_water_needs(...)`, `sentiment_analysis_twitter(...)`;
parallel_multiple loses 22/200 (89.0, base 89.5). The v2 -> v3 gain on irrelevance (74.0 -> 86.5) comes from the abstain-near-domain rows and the public text-answer rows, but it did not recover to the base model's 89.0.

## Limits and honest caveats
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

11. **Instruction following and when-to-call dip a little.** On a checkable 387-prompt IFEval subset (prompt-level loose) the adapter scores {{ifeval_tuned}} against {{ifeval_base}}, and on When2Call (300 items, call/no-call accuracy) {{w2c_tuned}} against {{w2c_base}}, with more tool calls on questions that need none. The training data has few free-form formatting instructions and few "no tool fits" cases outside the Indonesian domain.
12. **The LLM judge panel is weak evidence.** The judges do not do date arithmetic: on items where the rule checker separates the two models they side with the checker {{panel_checker_agree}} % of the time, and Qwen3-30B-A3B (which also wrote the training prompts) prefers the base model.

## Cost
| platform | what | cost |
|---|---|---|
| Nebius Token Factory | 92,110 calls: Qwen3-30B-A3B writer 0.88 + rewrite 0.52, gpt-oss-120b checker 11.41, DeepSeek-V4.1-Flash judge 5.11 | **$17.91** (ledger, `results/nebius_spend_ledger.jsonl`) |
| Modal | v2 and v3 training on H100 (2,762 s + 26 min cancelled + 2,733 s resumed, $4.29/h), L40S vLLM evals ($1.95/h), one failed relaunch and one eval that timed out without saving (about $3.6 wasted) | **about $14.6** (wall-clock x list price, `results/spend_log.jsonl`; the Modal dashboard is authoritative) |
| Hugging Face | Hub hosting | $0 |

**Update for the final model (v4 / v4b / mix55 round):** Nebius ledger total about $29.5 over 166,862 calls (`data/spend_ledger.jsonl`); Modal about $80 in total (sum of my per-job estimates, including the rejected v4c and SMPO runs, failed relaunches and the full-suite evals of every candidate); one H100 SFT run is about $7. The table above is the earlier v3 round.

## Platforms used
* **Halo 1.3.0** (public `hopper-1.3.0` image) for all SFT: `scripts/training/sft.py`-equivalent through `whitehalo.sft` on Modal.
* **Modal**: 1x H100 for training (deployed app + `.spawn()` so a dying client cannot cancel it; checkpoints committed to a volume every 180 s), L40S for vLLM evaluation. About 3.0 H100-hours in total (0.85 h of it an evaluation run that timed out and saved nothing) and about 0.7 L40S-hours.
* **Nebius Token Factory**: all synthetic data generation, verification and judging (3 models, 92k calls, $17.91). Spend is capped in code (`gen/nebius.py` ledger, hard stop).
* **Lovable**: the interactive writeup and benchmark explorer (https://halo-indo-toolcall.lovable.app): results chart and filterable table, candidate/ablation explorer, side-by-side tool-call trace viewer with real heval items. Static site; every number and trace is copied from the result files in this repo.
* **Hugging Face Hub**: model, dataset and eval repos, plus a static Space mirror of this writeup (https://huggingface.co/spaces/giladam01/halo-indo-toolcall-writeup).
* **White Circle API**: used as a policy check on model outputs (tool-call safety/faithfulness flag rates, base vs tuned) and to label/filter preference pairs for the rejected SMPO run. It does not shape the submitted weights, and the judge-facing eval (`reproduce.sh`) needs no token.
* Not used: OpenRouter for the final model, Firecrawl, Baseten.

## Reproduce
Evaluation, in the official Halo vLLM image, no tokens and no installs (measured: {{rerun_minutes}} min on one H100, of which the 3-seed suite is 11 min and fresh items 4 min):
```bash
docker run --gpus all --rm -v "$PWD":/repo -w /repo --entrypoint bash \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 indo_toolcall/reproduce.sh --fresh-seed 1234
```
`reproduce.sh` scores base vs adapter on the whole suite (heval x 3 seeds, TUGAS, BFCL subset, MMLU, GSM8K, IFEval subset, When2Call), then builds fresh heval items from the seed you pass and scores those. `--adapter <dir>` points it at a local checkpoint.
Outside that image it falls back to plain transformers (`hf_server.py`, tested in `hopper-1.3.0`; correct but several times slower).

Training:
```bash
bash competition/setup.sh                                       # private copy of Halo (organisers' script)
hf download giladam01/indo-toolcall-sft --repo-type dataset --local-dir indo_toolcall/data/final_v3
hf download giladam01/indo-toolcall-sft --repo-type dataset --include 'v4/*' 'v4b/*' --local-dir indo_toolcall/data/hf && mkdir -p indo_toolcall/data/final_v4 indo_toolcall/data/final_v4b && cp indo_toolcall/data/hf/v4/* indo_toolcall/data/final_v4/ && cp indo_toolcall/data/hf/v4b/* indo_toolcall/data/final_v4b/
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/training/sft.py examples/sft/qwen3/qwen3-4b-indo-toolcall-lora-v4.yaml    # 1x H100, ~91 min
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/training/sft.py examples/sft/qwen3/qwen3-4b-indo-toolcall-lora-v4b.yaml   # 1x H100, ~98 min
python3 indo_toolcall/mix_adapters.py checkpoints/sft-qwen3-4b-indo-toolcall-lora-v4/checkpoint-1236 checkpoints/sft-qwen3-4b-indo-toolcall-lora-v4b/checkpoint-1268 checkpoints/mix55 0.5 0.5
bash indo_toolcall/reproduce.sh --adapter checkpoints/mix55
```
Laptop build: `LLAMA_CPP=~/llama.cpp bash indo_toolcall/gguf/build_gguf.sh <adapter> gguf_out`.

## Third-party material
Qwen3-4B-Instruct-2507 (Apache-2.0) · NousResearch/hermes-function-calling-v1 (Apache-2.0) · Team-ACE/ToolACE (Apache-2.0) · Berkeley Function Calling Leaderboard v4 data (Apache-2.0, evaluation only) ·
TUGAS benchmark by Ade Fiqri Tjikoa (MIT, evaluation only; vendored under `third_party/`) · MMLU and GSM8K questions (MIT, evaluation only) · generator models Qwen3-30B-A3B-Instruct-2507, gpt-oss-120b, DeepSeek-V4.1-Flash via Nebius Token Factory.

## What I would do next
Re-deduplicate against several fresh heval seeds and retrain; add TUGAS-style "call the date/arithmetic tool when it is offered" rows with *different* tool names (not TUGAS's); evaluate on real Indonesian chat logs and a real tool backend;
measure the cost of the small irrelevance regression with a larger sample; try a straight-through run without the resume.

## Appendix: what was tried and rejected
* **v3** (previous round, 24,333 rows, rank 64): TUGAS 64.7, but BFCL irrelevance 89 -> 86 and When2Call 60.1 -> 56.9, i.e. it over-called tools. This motivated v4.
* **v4 alone**: fixed over-calling (When2Call 63.0, hallucination 20.9 %) but lost IFEval and BFCL AST points because of canned "I'm sorry ... unable" rows.
* **v4b** (those rows removed, base self-distillation anchor added): IFEval recovered, but When2Call fell back (51.0, tool-hallucination 59.5 %). Averaging v4 and v4b (mix55) kept most of both.
* **v4c** (rewritten neutral When2Call rows): BFCL AST 71.6, When2Call calls-when-needed 69.3. Rejected.
* **v5 / SMPO** preference training on top of mix55 (about 3.5k pairs, White Circle used to label/filter pairs): tool calling collapsed (BFCL AST 1.5, When2Call calls-when-needed 2.4). Rejected; not submitted.
* Other mix weights (0.37/0.63, 0.46/0.54) were evaluated on the same held-out suite; mix55 had no significant regression against base on MMLU/GSM8K/HumanEval and the best TUGAS/irrelevance profile (`results/eval_v5/selection_v5b.json`).
