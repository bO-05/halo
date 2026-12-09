---
license: apache-2.0
language: [id, en]
task_categories: [text-generation]
tags: [tool-calling, function-calling, indonesian, bahasa-indonesia, synthetic, halo, white-circle-halo-competition]
size_categories: [10K<n<100K]
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
---
# indo-toolcall-sft

Training data for [giladam01/qwen3-4b-indo-toolcall-lora](https://huggingface.co/giladam01/qwen3-4b-indo-toolcall-lora), made for the **White Circle Halo Competition** (track `ft-hf`; partner tracks Nebius Token Factory, Modal, Lovable).
24,333 train + 245 validation conversations, 71% Indonesian, 29% English. Writeup: [https://huggingface.co/spaces/giladam01/halo-indo-toolcall-writeup](https://huggingface.co/spaces/giladam01/halo-indo-toolcall-writeup). Code that generated it: https://github.com/bO-05/halo/tree/work/indo_toolcall/gen.

## Format
JSONL, Halo SFT (`conversation_field: prompt`, `tools_field: tools`): `prompt` = OpenAI-style messages (system, user, assistant with `tool_calls`, optional `tool` results; `tool_calls[].function.arguments` is **JSON text**),
`tools` = JSON text of the tool schemas offered in that row, `meta` = {lang, register, kind, tags, anchor date, writer, verdict, sid, seed, license/source for public rows}.

## Composition (train)
| part | rows | how |
|---|---|---|
| Indonesian single call | 12,234 | synthetic |
| Indonesian multi-call (dependent lookup -> action, or independent requests) | 3,063 | synthetic |
| Indonesian no-tool / abstain (missing info, chit-chat, *near* a tool domain) | 1,972 | synthetic |
| English single / multi / no-tool | 2,634 / 886 / 296 | synthetic |
| English general tool use (anti-regression) | 506 | synthetic |
| public function calling | 2,742 | Hermes-FC v1 (1,063), ToolACE (1,679); both Apache-2.0 |

Registers (synthetic rows): formal, casual, slang, code-mixed Indonesian/English, English. 26 mock tools for the mobile-assistant domain (payments, pulsa, e-wallet, rides, flights, hotels, food, reminders, alarms, calendar, weather,
news, translation, notes, calculator, courier pickup / shipping cost, unit conversion, exchange rate); 8 further tools exist **only in the eval** (`book_train`, `get_prayer_times`, `track_package`, `get_stock_price`, `convert_units`, `get_local_time`, `send_email`, `web_search`).
Anchor ("today") dates: 2025-01..2026-12 and 2027-07..2028-06; the eval uses 2027-01..06.
v3 targeted rows (tags `v3:*`, 3,334 in train): relative dates across month ends and February (1,420), courier canonical names (641), tool use for simple arithmetic / lookups (518), unit names (399), abstain-near-domain (356).

## How it was made
1. **Specs, in code, seeded** (`gen/specs.py`, `gen/specs_v3.py`, `idkit/rules.py`): tool(s), anchor date and **gold arguments computed by deterministic code** (real `datetime` arithmetic; rupiah / time / phone surface forms and their canonical values).
2. **Writer** `Qwen/Qwen3-30B-A3B-Instruct-2507` (Nebius Token Factory) writes only the user turn around phrases that must appear verbatim (and the reply of no-tool rows). It never writes tool arguments.
3. **Deterministic verifier** (phrases verbatim, no stray numbers/dates/times, language, filler-word filter), then **checker** `openai/gpt-oss-120b` solves the row with the tools; agreement with the code gold keeps the row
   (17,681 of the 24,581 exported rows) and a disagreement goes to the **judge** `deepseek-ai/DeepSeek-V4.1-Flash-1017`, which decides whether the code gold is right (4,128 rows); the 2,772 public rows are not model-checked.
4. v2 rewrote user turns that over-used fillers ("dong" in 31% of v1 rows, "plis", "sih", "Bapak/Ibu", ...); every tracked filler is now 0.0% of synthetic rows. `meta.rewritten` / `salvage-strip` mark those rows.
5. Public rows: `gen/public_convert.py` converts single-turn Hermes-FC and ToolACE conversations (schema type fixes such as dict -> object, names cleaned to `[A-Za-z0-9_-]`, calls stored as `tool_calls`; 1,309 rows have parallel calls, 81 ToolACE rows are text / clarification answers). The user text is not edited.
6. Dedupe and export: `gen/dedupe_and_export.py`.

## Contamination / dedupe report
* Exact + near-duplicate removal against the eval sets before export: 171 exact-in-train, 148 near-in-train (J >= 0.8), **12 near-eval** (J >= 0.5) dropped; plus 3 rows that used eval-only tool names (`web_search`/`send_email`-type, from public data) removed afterwards.
* Eval sets checked: heval (406), IDTC (140 prompts), TUGAS (51), all BFCL v4 question files (1,498), MMLU-300, GSM8K-150. Independent post-hoc brute-force scan (`gen/contamination_check.py`, all train rows, estimated Jaccard >= 0.5):
  **0 exact duplicates anywhere**; near-threshold pairs: heval 11/406, TUGAS 1/51, BFCL 1/1,498, IDTC 2/140, MMLU 0, GSM8K 0 (`data/contamination_report.json`). They are short templated prompts that differ in city / amount / time. Removing the 11 heval items changes v3's score 99.01 -> 98.99.
* Disjointness by construction: 0 eval-only tool names and 0 TUGAS tool names in the training tool lists (checked on every row); disjoint anchor-date ranges.
* A fresh heval set built with another seed (`heval/eval_fresh_seed777.jsonl`) has 31/406 prompts near-threshold with training rows (template overlap; arguments differ). This is reported rather than hidden.

## Data review (what a judge would do)
`docs/data_sanity_100.md` lists 100 random rows (seed 7) with a structural verdict. Structural check on **all** rows: every generated row passes (tool offered, arguments valid JSON, required keys, types, enums, real calendar dates);
43 public Hermes-FC rows (0.18%) have gold arguments outside the schema enum or null. Relative-date check: 3,395 date arguments in single-call rows tagged today / tomorrow / dayafter / week match anchor + offset, 0 mismatches.
From reading the 100: arguments match the user text in every Indonesian/English row; recurring weaknesses are template-like phrasing and repeated near-identical abstain prompts ("gimana cara transfer antar bank BCA ke BRI" appears twice in 100 rows), the odd writer typo ("to long" for "tolong"), and many
anchor dates in the past relative to today (they are simulated "today" dates).

## Limitations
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

## Licenses
Dataset: Apache-2.0. Synthetic text generated with Qwen3-30B-A3B-Instruct-2507 (Apache-2.0), gpt-oss-120b (Apache-2.0) and DeepSeek-V4.1-Flash (see its model license) on Nebius Token Factory. Public rows: NousResearch/hermes-function-calling-v1 (Apache-2.0), Team-ACE/ToolACE (Apache-2.0); each public row carries `meta.source` and `meta.license`.
Mock names, phone numbers, account numbers and amounts are randomly generated; there is no real personal data.

## Update: v4 and v4b training files
The folders `v4/` and `v4b/` contain the exact `train.jsonl` / `validation.jsonl` used for the two SFT runs whose weight average is the final adapter (v4: 40,651 rows, v4b: 42,596 rows), with their `dedupe_report.json`. The root files are the earlier v3 data (24,333 rows). New sources in v4: turn-verified synthetic chains, relevance/irrelevance and "no tool fits" rows (Nebius-generated, gpt-oss-120b-checked), When2Call train split (EN + Indonesian translation), Nemotron-Agentic-v1 multi-step rows, and (v4b) base-model self-distillation answers on Tulu-3 persona instruction prompts. Released for the White Circle Halo Competition (track `ft-hf`); the dataset is public and ungated.
