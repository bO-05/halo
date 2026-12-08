# indo_toolcall — Indonesian (+English) tool calling for Qwen3-4B-Instruct-2507, post-trained with Halo

White Circle Halo Competition, track **ft-hf**. **Submitted adapter: `mix55` = 0.5 x v4 + 0.5 x v4b (two SFT runs averaged into one rank-128 LoRA, `mix_adapters.py`).** Judge-image numbers: `results/mix55_rerun/`, full held-out table: `results/eval_v5/report_v5b.txt`; the writeup appendix lists what was rejected (v4c, SMPO). The v3 material below is the earlier round.
Everything for the submission lives under `indo_toolcall/`, plus the Halo
configs `examples/sft/qwen3/qwen3-4b-indo-toolcall-lora-v4.yaml` and `-v4b.yaml` (v3: `qwen3-4b-indo-toolcall-lora.yaml`) and the manifest `competition/submission.yaml` + `competition/SUBMISSION.md`.
Model: `giladam01/qwen3-4b-indo-toolcall-lora` · training data: `giladam01/indo-toolcall-sft` · eval data: `giladam01/indo-toolcall-heval`
(names are the Hub repos; they must be public and ungated for the submission).

## One-command eval (base vs tuned, 3 seeds)

```bash
bash indo_toolcall/eval/run_eval.sh                      # base model vs the published adapter, whole suite, prints the table
bash indo_toolcall/eval/run_eval.sh --adapter ./adapter --out eval_runs/mine      # a local adapter folder
bash indo_toolcall/eval/run_eval.sh --eval-data indo_toolcall/heval/eval_fresh_seed777.jsonl   # fresh heval items (see below)
bash indo_toolcall/eval/run_eval.sh --limit 5 --seeds 0  # 2-minute smoke test
```
* 1 GPU, no tokens, no installs beyond what the Halo image has. The model and the public adapter are downloaded from the Hub.
* Backend: `vllm serve` if `vllm` is on PATH (~10 min per model on an L40S: measured 580 s per model incl. 141 s start-up, and the
  two models share one server here), otherwise `eval/hf_server.py`, a micro-batching transformers+peft server (the Halo training image
  ships no vLLM). The vLLM path produced every number in the writeup; the HF-server path is smoke-tested on CPU with a tiny model only.
* One server serves `base` and `tuned` (vLLM `--enable-lora`, or the same weights with the adapter disabled), so base and tuned see the same sampler.
* What it scores (per model; `eval/run_suite.py`, aggregated by `eval/compare.py`):

| suite | what | items |
|---|---|---|
| heval | Indonesian/English tool calling, gold computed by code, 3 seeds (seed 0 greedy; seeds 1,2 T=0.3) | 406 |
| TUGAS v0.1.10 | third-party Indonesian agent benchmark (MIT), vendored in `third_party/` | 51 |
| BFCL v4 subset | simple_python / multiple / parallel / parallel_multiple (AST match) + irrelevance | 5 x 200 |
| general check | MMLU (19 subjects), GSM8K, 24 fixed instruction / math / tool-use prompts | 300 + 150 + 24 |

Fresh items: `python indo_toolcall/heval/build_eval.py --seed N --out fresh.jsonl` builds a new 406-item set from the same generator
(eval-only tools, eval-only anchor dates 2027-01..06); `heval/eval_fresh_seed777.jsonl` is one such set. Caveat: `build_eval.py --seed 2027` reproduces
the 337 Indonesian-multi/single/abstain + part of the English items of the frozen `heval/eval_v1.jsonl` exactly, but the generator was edited once after
eval_v1 was written (English dates), so 69 English/general items differ. `eval_v1.jsonl` is the frozen file the reported numbers use.

## Reproduce

```text
0. setup            bash competition/setup.sh            (private copy + public fork + GitHub app; Gilang's step)
1. data             hf download giladam01/indo-toolcall-sft --repo-type dataset --include 'v4/*' 'v4b/*' --local-dir indo_toolcall/data/hf   (then copy v4/ and v4b/ to indo_toolcall/data/final_v4 and final_v4b)
                    (or regenerate: see "Data pipeline" below; needs NEBIUS_API_KEY in the environment, ~$18 of Token Factory)
2. train (Halo)     python3 scripts/training/sft.py examples/sft/qwen3/qwen3-4b-indo-toolcall-lora-v4.yaml    (1 x H100, 1,236 steps, ~91 min, seed 42)
                    python3 scripts/training/sft.py examples/sft/qwen3/qwen3-4b-indo-toolcall-lora-v4b.yaml   (1 x H100, 1,268 steps, ~98 min, seed 42)
                    python3 indo_toolcall/mix_adapters.py <v4 checkpoint-1236> <v4b checkpoint-1268> checkpoints/mix55 0.5 0.5
   or on Modal      modal deploy indo_toolcall/modal/app_train.py && python indo_toolcall/modal/spawn_train.py    (no secrets; always spawn/--detach)
3. eval             bash indo_toolcall/eval/run_eval.sh --adapter checkpoints/mix55
4. checks           python indo_toolcall/gen/contamination_check.py --train <train.jsonl> --extra indo_toolcall/heval/eval_fresh_seed777.jsonl
                    python indo_toolcall/gen/sanity_check.py --train <train.jsonl> --out indo_toolcall/docs/data_sanity_100.md
```

## Layout

| path | what |
|---|---|
| `gen/` | data pipeline: `specs.py`, `specs_v3.py` (seeded specs, gold by code), `generate.py` (writer -> verifier -> checker -> judge, Nebius), `rewrite.py`/`salvage.py`/`strip_tics.py`/`tics.py` (v2 filler cleanup), `public_convert.py` (Hermes-FC/ToolACE), `build_v2.py`/`build_v3.py`, `dedupe_and_export.py`, `contamination_check.py`, `sanity_check.py`, `nebius.py` (client + spend ledger; key from env only) |
| `idkit/` | `rules.py` (date / time / amount / phone surface forms and their canonical values), `tools.py` (mock tool schemas; eval-only vs train-only tools), `score.py` (heval scorer) |
| `heval/` | held-out eval: `build_eval.py` (generator), `run_eval.py` (multi-turn runner with mock tools), `eval_v1.jsonl` (frozen), `eval_fresh_seed777.jsonl`, `regression/` (MMLU-300, GSM8K-150, 24 prompts) |
| `bfcl/` | BFCL v4 data (Apache-2.0) + AST evaluator `bfcl_eval.py`; `idtc/` = my 70-item hand-written dev set |
| `third_party/tugas-benchmark/` | TUGAS 0.1.10 (MIT, github.com/adefiqri12/tugas-benchmark @ 3834c91): `src/` and `eval/datasets/` only |
| `eval/` | `run_eval.sh` (one command), `run_suite.py`, `compare.py`, `errors.py`, `hf_server.py`, `tugas_trace.py` |
| `modal/` | Modal launch scripts (training, eval); `eval_inner_*` are the in-container harness that produced `results/eval_v4` |
| `results/` | raw eval outputs of base / v2 / v3 (`eval_v4/`), `compare.json`, training curves, spend ledgers |
| `docs/` | model card, dataset cards, writeup, X post draft, 100-row data review, checklist |

## Data pipeline (what produced `indo-toolcall-sft`)
1. `specs*.py`: seeded specs = tool(s) + anchor date + **gold arguments computed by code** (`idkit/rules.py`) + phrases the writer must include.
2. Writer `Qwen/Qwen3-30B-A3B-Instruct-2507` (Nebius Token Factory) writes only the user turn (and the assistant reply of no-tool rows).
3. Deterministic verifier (phrases verbatim, no stray numbers/dates, tic filter) -> checker `openai/gpt-oss-120b` solves the row with the tools; agreement keeps it ->
   on disagreement `deepseek-ai/DeepSeek-V4.1-Flash-1017` judges whether the code gold is right.
4. v2: rewrite of filler-heavy rows (`rewrite.py`, `salvage.py`); v3: targeted rows (`specs_v3.py`, `generate.py --mix v3boost --seed 11 --start 200000`),
   2,742 public rows (`public_convert.py`), `build_v3.py` (dedupe vs heval / IDTC / TUGAS / BFCL, export).
Specs are seeded; LLM sampling is not, so regenerating gives the same specs and gold but different surface text. The Hub dataset is the canonical copy.
The raw intermediate files (candidates/kept, ~600 MB) and the exact historical CLI lines of the first rounds are not archived in this repo (only seeds in each row's `meta`).

## Secrets
None in this repo. `NEBIUS_API_KEY` and `HF_TOKEN` are read from the environment only. Modal needs no secrets here.
