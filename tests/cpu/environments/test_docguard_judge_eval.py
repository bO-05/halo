"""CPU checks for the judges' eval command (``scripts/docguard/judge_eval.py``) and the competition manifest.

The judges run ``finetune.eval_command`` from ``competition/submission.yaml`` on a clean checkout with only public
models and data. These tests check, without a GPU and without any key, that the command exists, that its dry run
plans the base model and the adapter on the three eval splits with seeds 42, 43 and 44, and that the manifest parses
and names that command."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest
import yaml

from tests.common.repo import REPO_ROOT

JUDGE_EVAL = REPO_ROOT / "scripts" / "docguard" / "judge_eval.py"
MANIFEST = REPO_ROOT / "competition" / "submission.yaml"


def _load_judge_eval():
    spec = importlib.util.spec_from_file_location("judge_eval", JUDGE_EVAL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_judge_eval_dry_run_plans_base_and_adapter():
    proc = subprocess.run(
        [sys.executable, str(JUDGE_EVAL), "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    assert "vllm serve google/gemma-4-26B-A4B-it" in out
    assert "--lora-modules" in out
    for split in ("eval_unseen", "fresh_eval", "eval_seen"):
        assert f"M0-base-{split}" in out
        assert f"M3-det-adapter-{split}" in out
    assert "--seeds 42 43 44" in out
    assert "checks passed" in out


def test_judge_eval_vllm_flags_match_modal_eval():
    judge = _load_judge_eval()
    modal_src = (REPO_ROOT / "scripts" / "docguard" / "run_modal_eval.py").read_text()
    for flag in judge.VLLM_GEMMA4_FLAGS:
        if flag.startswith("--"):
            assert f'"{flag}"' in modal_src, flag


def test_manifest_points_to_judge_eval():
    manifest = yaml.safe_load(MANIFEST.read_text())
    assert manifest["track"] == "ft-gemma"
    assert manifest["finetune"]["eval_command"] == "python3 scripts/docguard/judge_eval.py"
    assert manifest["run"]["command"] == "python3 scripts/docguard/judge_eval.py"
    assert JUDGE_EVAL.exists()
    assert manifest["final_review"] is False
    assert isinstance(manifest["result"]["baseline"], float)
    assert isinstance(manifest["result"]["value"], float)
    assert manifest["result"]["repeats"] >= 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
