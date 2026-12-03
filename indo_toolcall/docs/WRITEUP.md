# Teaching a 4B model to call tools in Bahasa Indonesia with Halo

*White Circle Halo Competition · track `ft-hf` · partner tracks: Nebius Token Factory, Modal, Lovable · team lead: @<github-handle>*
*Model: [giladam01/qwen3-4b-indo-toolcall-lora](https://huggingface.co/giladam01/qwen3-4b-indo-toolcall-lora) · data: [giladam01/indo-toolcall-sft](https://huggingface.co/datasets/giladam01/indo-toolcall-sft) · eval: [giladam01/indo-toolcall-heval](https://huggingface.co/datasets/giladam01/indo-toolcall-heval) · code: <GITHUB_FORK_URL> (`indo_toolcall/`)*

## TL;DR
Qwen3-4B-Instruct-2507 is decent at English function calling and surprisingly sloppy at the Indonesian details that make a tool call *correct*: "seminggu lagi" from the 24th of February, "setengah 9", "75rb", "+62 812…", "Jumat depan",
"JNT" meaning J&T. I trained a LoRA adapter with Halo on 24k mostly synthetic conversations whose gold tool arguments are computed by code, not by an LLM.
On my held-out Indonesian/English tool-calling set the task success goes **61.6 % -> 99.0 %**. That number is in-distribution and I do not claim it generalises: on the external benchmarks the adapter is **flat**
(BFCL AST mean 93.5 -> 93.6, TUGAS exact match 62.7 -> 64.7 on 51 tasks), it is a little **worse at declining** (BFCL irrelevance 89.0 -> 86.5) and 1 point lower on MMLU-300. The rest of this page is the method, the full tables, the errors, the bill, and everything I would check first if I were a judge.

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
base = Qwen3-4B-Instruct-2507, v3 = the submitted adapter, v2 = my previous round (shown for transparency). Same server, same prompts; greedy except heval seeds 1-2 (T=0.3).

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

## Cost
| platform | what | cost |
|---|---|---|
| Nebius Token Factory | 92,110 calls: Qwen3-30B-A3B writer 0.88 + rewrite 0.52, gpt-oss-120b checker 11.41, DeepSeek-V4.1-Flash judge 5.11 | **$17.91** (ledger, `results/nebius_spend_ledger.jsonl`) |
| Modal | v2 and v3 training on H100 (2,762 s + 26 min cancelled + 2,733 s resumed, $4.29/h), L40S vLLM evals ($1.95/h), one failed relaunch and one eval that timed out without saving (about $3.6 wasted) | **about $14.6** (wall-clock x list price, `results/spend_log.jsonl`; the Modal dashboard is authoritative) |
| Hugging Face | Hub hosting | $0 |
Total about $32.5 for two full data/training/evaluation rounds. Training one adapter costs about $4 of H100 time; the data costs about $18, of which 64% is the gpt-oss-120b checker.

## Platforms used
* **Halo 1.3.0** (public `hopper-1.3.0` image) for all SFT: `scripts/training/sft.py`-equivalent through `whitehalo.sft` on Modal.
* **Modal**: 1x H100 for training (deployed app + `.spawn()` so a dying client cannot cancel it; checkpoints committed to a volume every 180 s), L40S for vLLM evaluation. About 3.0 H100-hours in total (0.85 h of it an evaluation run that timed out and saved nothing) and about 0.7 L40S-hours.
* **Nebius Token Factory**: all synthetic data generation, verification and judging (3 models, 92k calls, $17.91). Spend is capped in code (`gen/nebius.py` ledger, hard stop).
* **Lovable**: <PLANNED: writeup/demo page; delete this line and the `lovable` partner track if no Lovable project is published>.
* **Hugging Face Hub**: model, dataset and eval repos.
* Not used: White Circle reward, OpenRouter, Firecrawl, Baseten.

## Reproduce
```bash
bash competition/setup.sh                                       # private copy of Halo (organisers' script)
hf download giladam01/indo-toolcall-sft --repo-type dataset --local-dir indo_toolcall/data/final_v3
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-indo-toolcall-lora.yaml   # 1x H100
bash indo_toolcall/eval/run_eval.sh --adapter checkpoints/sft-qwen3-4b-indo-toolcall-lora/checkpoint-784
```
Fresh eval items: `python indo_toolcall/heval/build_eval.py --seed 1234 --out fresh.jsonl` then `run_eval.sh --eval-data fresh.jsonl`.

## Third-party material
Qwen3-4B-Instruct-2507 (Apache-2.0) · NousResearch/hermes-function-calling-v1 (Apache-2.0) · Team-ACE/ToolACE (Apache-2.0) · Berkeley Function Calling Leaderboard v4 data (Apache-2.0, evaluation only) ·
TUGAS benchmark by Ade Fiqri Tjikoa (MIT, evaluation only; vendored under `third_party/`) · MMLU and GSM8K questions (MIT, evaluation only) · generator models Qwen3-30B-A3B-Instruct-2507, gpt-oss-120b, DeepSeek-V4.1-Flash via Nebius Token Factory.

## What I would do next
Re-deduplicate against several fresh heval seeds and retrain; add TUGAS-style "call the date/arithmetic tool when it is offered" rows with *different* tool names (not TUGAS's); evaluate on real Indonesian chat logs and a real tool backend;
measure the cost of the small irrelevance regression with a larger sample; try a straight-through run without the resume.
