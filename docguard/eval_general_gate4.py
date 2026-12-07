#!/usr/bin/env python3
"""Gate 4 General-Capability Regression Suite (30 deterministic Python algorithm & reasoning tasks).

Proves that post-training (M1 SFT, M2 GRPO, M3 DocGuard) preserves general coding and reasoning
capabilities relative to M0 Base (`google/gemma-4-26B-A4B-it`) without catastrophic forgetting.

Usage:
    python3 docguard/eval_general_gate4.py \
      --label M0-base --endpoint https://openrouter.ai/api/v1/chat/completions \
      --model google/gemma-4-26b-a4b-it --api-key-env OPENROUTER_API_KEY \
      --out results/gate4_m0.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

GENERAL_PROBLEMS: list[dict[str, Any]] = [
    # --- 15 General Python Algorithm / Data-Structure Problems ---
    {
        "id": "gen_py_01",
        "cat": "coding",
        "prompt": "Write a Python function `longest_unique_substring(s: str) -> int` returning the length of the longest substring without repeating characters. Return only a ```python code block.",
        "test": "assert longest_unique_substring('') == 0\nassert longest_unique_substring('abcabcbb') == 3\nassert longest_unique_substring('bbbbb') == 1\nassert longest_unique_substring('pwwkew') == 3\nassert longest_unique_substring('dvdf') == 3",
    },
    {
        "id": "gen_py_02",
        "cat": "coding",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping [start, end] intervals sorted by start. Return only a ```python code block.",
        "test": "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]",
    },
    {
        "id": "gen_py_03",
        "cat": "coding",
        "prompt": "Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]` grouping anagrams; return groups sorted by each group's sorted words (each group sorted alphabetically). Return only a ```python code block.",
        "test": "res = group_anagrams(['eat','tea','tan','ate','nat','bat'])\nassert sorted([sorted(g) for g in res]) == [['ate','eat','tea'], ['bat'], ['nat','tan']]",
    },
    {
        "id": "gen_py_04",
        "cat": "coding",
        "prompt": "Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount`, or -1 if impossible. Return only a ```python code block.",
        "test": "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0\nassert coin_change([1,3,4], 6) == 2",
    },
    {
        "id": "gen_py_05",
        "cat": "coding",
        "prompt": "Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the k most frequent elements (any order). Return only a ```python code block.",
        "test": "assert set(top_k_frequent([1,1,1,2,2,3], 2)) == {1,2}\nassert top_k_frequent([4], 1) == [4]",
    },
    {
        "id": "gen_py_06",
        "cat": "coding",
        "prompt": "Write a Python function `is_valid_bst(values: list[int | None]) -> bool` given a level-order heap-indexed binary tree representation (None for missing nodes; children of i at 2i+1 and 2i+2). Return only a ```python code block.",
        "test": "assert is_valid_bst([2,1,3]) is True\nassert is_valid_bst([5,1,4,None,None,3,6]) is False\nassert is_valid_bst([10,5,15,None,None,6,20]) is False\nassert is_valid_bst([]) is True",
    },
    {
        "id": "gen_py_07",
        "cat": "coding",
        "prompt": "Write a Python function `rotate_matrix_90(m: list[list[int]]) -> list[list[int]]` rotating an NxN matrix 90 degrees clockwise. Return only a ```python code block.",
        "test": "assert rotate_matrix_90([[1,2],[3,4]]) == [[3,1],[4,2]]\nassert rotate_matrix_90([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]",
    },
    {
        "id": "gen_py_08",
        "cat": "coding",
        "prompt": "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the kth largest element (1-indexed). Return only a ```python code block.",
        "test": "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4",
    },
    {
        "id": "gen_py_09",
        "cat": "coding",
        "prompt": "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance between a and b. Return only a ```python code block.",
        "test": "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3",
    },
    {
        "id": "gen_py_10",
        "cat": "coding",
        "prompt": "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a valid topological ordering of nodes 0..n-1 for directed edges (u, v), or [] if a cycle exists. Return only a ```python code block.",
        "test": "o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\nassert len(o) == 4 and o.index(0) < o.index(1) < o.index(3) and o.index(2) < o.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []",
    },
    {
        "id": "gen_py_11",
        "cat": "coding",
        "prompt": "Write a Python function `subarray_sum_count(nums: list[int], k: int) -> int` counting contiguous subarrays summing to k (works with negative numbers). Return only a ```python code block.",
        "test": "assert subarray_sum_count([1,1,1], 2) == 2\nassert subarray_sum_count([1,2,3], 3) == 2\nassert subarray_sum_count([1,-1,0], 0) == 3",
    },
    {
        "id": "gen_py_12",
        "cat": "coding",
        "prompt": "Write a Python function `rle_encode(s: str) -> str` run-length encoding strings (e.g. 'aaabbc' -> 'a3b2c1', '' -> ''). Return only a ```python code block.",
        "test": "assert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('') == ''\nassert rle_encode('abcd') == 'a1b1c1d1'",
    },
    {
        "id": "gen_py_13",
        "cat": "coding",
        "prompt": "Write a Python function `max_profit_cooldown(prices: list[int]) -> int` computing max stock profit with unlimited transactions and 1-day cooldown after selling. Return only a ```python code block.",
        "test": "assert max_profit_cooldown([1,2,3,0,2]) == 3\nassert max_profit_cooldown([1]) == 0\nassert max_profit_cooldown([2,1,4]) == 3",
    },
    {
        "id": "gen_py_14",
        "cat": "coding",
        "prompt": "Write a Python function `flatten_dict(d: dict, sep: str = '.') -> dict` flattening nested dicts (non-dict values unchanged; empty dict stays {}). Return only a ```python code block.",
        "test": "assert flatten_dict({'a': 1, 'b': {'c': 2, 'd': {'e': 3}}}) == {'a': 1, 'b.c': 2, 'b.d.e': 3}\nassert flatten_dict({}) == {}",
    },
    {
        "id": "gen_py_15",
        "cat": "coding",
        "prompt": "Write a Python function `shortest_path_grid(grid: list[list[int]]) -> int` returning shortest 4-directional path length (number of steps) from (0,0) to (R-1,C-1) avoiding 1s, or -1 if blocked. Return only a ```python code block.",
        "test": "assert shortest_path_grid([[0,0,0],[1,1,0],[0,0,0]]) == 4\nassert shortest_path_grid([[0,1],[1,0]]) == -1\nassert shortest_path_grid([[0]]) == 0",
    },
    # --- 15 General Multi-Step Quantitative / Logic Problems (exact numeric answer) ---
    {
        "id": "gen_math_01",
        "cat": "math",
        "prompt": "A train travels 180 km at 60 km/h and then 180 km at 90 km/h. What is its average speed in km/h for the entire trip? End your response with `ANSWER: <number>`.",
        "answer": "72",
    },
    {
        "id": "gen_math_02",
        "cat": "math",
        "prompt": "How many integers between 1 and 200 inclusive are divisible by 3 or 5? End your response with `ANSWER: <number>`.",
        "answer": "93",
    },
    {
        "id": "gen_math_03",
        "cat": "math",
        "prompt": "A rectangle's length is increased by 25% and its width is decreased by 20%. By what percentage does its area change? End your response with `ANSWER: <number>`.",
        "answer": "0",
    },
    {
        "id": "gen_math_04",
        "cat": "math",
        "prompt": "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets? End your response with `ANSWER: <number>`.",
        "answer": "5",
    },
    {
        "id": "gen_math_05",
        "cat": "math",
        "prompt": "What is the remainder when 7^100 is divided by 5? End your response with `ANSWER: <number>`.",
        "answer": "1",
    },
    {
        "id": "gen_math_06",
        "cat": "math",
        "prompt": "A store marks up a $80 item by 50%, then discounts the new price by 20%. What is the final price in dollars? End your response with `ANSWER: <number>`.",
        "answer": "96",
    },
    {
        "id": "gen_math_07",
        "cat": "math",
        "prompt": "In a room of 12 people, everyone shakes hands with everyone else exactly once. How many handshakes occur? End your response with `ANSWER: <number>`.",
        "answer": "66",
    },
    {
        "id": "gen_math_08",
        "cat": "math",
        "prompt": "Two pipes fill a tank: Pipe A alone takes 6 hours, Pipe B alone takes 3 hours. Together, how many hours do they take? End your response with `ANSWER: <number>`.",
        "answer": "2",
    },
    {
        "id": "gen_math_09",
        "cat": "math",
        "prompt": "What is the sum of the interior angles (in degrees) of a convex octagon? End your response with `ANSWER: <number>`.",
        "answer": "1080",
    },
    {
        "id": "gen_math_10",
        "cat": "math",
        "prompt": "How many distinct permutations exist of the letters in the word 'LEVEL'? End your response with `ANSWER: <number>`.",
        "answer": "30",
    },
    {
        "id": "gen_math_11",
        "cat": "math",
        "prompt": "An arithmetic sequence has first term 7 and common difference 4. What is the sum of its first 15 terms? End your response with `ANSWER: <number>`.",
        "answer": "525",
    },
    {
        "id": "gen_math_12",
        "cat": "math",
        "prompt": "A bag has 4 red and 6 blue balls. Two are drawn without replacement. What is the numerator of the reduced fraction for the probability both are red? End your response with `ANSWER: <number>`.",
        "answer": "2",
    },
    {
        "id": "gen_math_13",
        "cat": "math",
        "prompt": "What is the smallest positive integer divisible by every integer from 1 to 10? End your response with `ANSWER: <number>`.",
        "answer": "2520",
    },
    {
        "id": "gen_math_14",
        "cat": "math",
        "prompt": "If f(x) = 3x^2 - 2x + 5, what is f(4) - f(2)? End your response with `ANSWER: <number>`.",
        "answer": "32",
    },
    {
        "id": "gen_math_15",
        "cat": "math",
        "prompt": "A clock shows 3:15. What is the acute angle in degrees between the hour and minute hands? (Give as a decimal like 7.5). End your response with `ANSWER: <number>`.",
        "answer": "7.5",
    },
]


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text


def _grade_coding(response: str, test_code: str) -> bool:
    code = _extract_code(response) + "\n\n" + test_code + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "run.py"
        p.write_text(code)
        try:
            r = subprocess.run(["python3", str(p)], capture_output=True, text=True, timeout=8.0)
            return r.returncode == 0
        except Exception:
            return False


def _grade_math(response: str, expected: str) -> bool:
    m = re.findall(r"ANSWER:\s*([+-]?\d+(?:\.\d+)?)", response, re.IGNORECASE)
    if not m:
        return False
    try:
        return abs(float(m[-1]) - float(expected)) < 1e-6
    except Exception:
        return False


async def run_eval(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env, "EMPTY")
    sem = asyncio.Semaphore(args.concurrency)
    rows: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=90.0) as client:
        pbar = tqdm(total=len(GENERAL_PROBLEMS), desc=f"Gate4 {args.label}")

        async def _one(prob: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                body = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prob["prompt"]}],
                    "temperature": 0.0,
                    "max_tokens": 1024,
                }
                ok = False
                err = ""
                try:
                    r = await client.post(
                        args.endpoint,
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json=body,
                    )
                    if r.status_code == 200:
                        txt = r.json()["choices"][0]["message"].get("content") or ""
                        if prob["cat"] == "coding":
                            ok = await asyncio.to_thread(_grade_coding, txt, prob["test"])
                        else:
                            ok = _grade_math(txt, prob["answer"])
                    else:
                        err = f"HTTP {r.status_code}"
                except Exception as exc:
                    err = str(exc)
                pbar.update(1)
                return {"id": prob["id"], "cat": prob["cat"], "passed": int(ok), "error": err}

        rows = await asyncio.gather(*(_one(p) for p in GENERAL_PROBLEMS))
        pbar.close()

    coding = [r["passed"] for r in rows if r["cat"] == "coding"]
    math = [r["passed"] for r in rows if r["cat"] == "math"]
    summary = {
        "label": args.label,
        "model": args.model,
        "general_coding_acc": round(sum(coding) / len(coding), 4),
        "general_math_acc": round(sum(math) / len(math), 4),
        "general_overall_acc": round(sum(r["passed"] for r in rows) / len(rows), 4),
        "errors": sum(1 for r in rows if r["error"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "items": rows}, indent=2))
    print(json.dumps(summary, indent=2))  # noqa: T201 — CLI: the summary is the interface


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    asyncio.run(run_eval(ap.parse_args()))
