"""DocGuard's White Circle throttle pins Halo's per-process Event pacer below the project limit."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("whitecircle")

from docguard.wc_throttle import _events, install_whitecircle_throttle  # noqa: E402
from halo.rewards.samples import ScoringSample  # noqa: E402
from halo.rewards.scorers import whitecircle as wc_scorer  # noqa: E402
from halo.rewards.terms import View  # noqa: E402


def test_throttle_is_a_noop_without_a_key(monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    assert install_whitecircle_throttle() is None


def test_throttle_caps_the_pacer_and_survives_a_header(monkeypatch):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-test-throttle-key")
    monkeypatch.setattr(wc_scorer, "_pacers", {})
    assert install_whitecircle_throttle(max_events_per_s=8) == 8
    pacer = wc_scorer._resolve_pacer("us", "wc-test-throttle-key")
    assert pacer._limit == 8
    header = SimpleNamespace(limit=10, remaining=9, reset=1.0, window=1.0)
    for _ in range(10):  # clean windows would climb the limit back to the header's 10 without the cap
        pacer._last_clean_window = None
        pacer.observe(SimpleNamespace(rate_limit=header, results=[]), rate_limited=False, ok_count=1)
    assert pacer._limit == 8
    assert install_whitecircle_throttle(max_events_per_s=8) == 8  # idempotent


def test_throttle_off_switch(monkeypatch):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-test-throttle-key")
    monkeypatch.setenv("DOCGUARD_WC_MAX_EVENTS_PER_S", "0")
    assert install_whitecircle_throttle() is None


def test_old_scorer_gets_paced_score_one(monkeypatch):
    """The training image's scorer has no pacer: score_one is replaced, once."""
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-test-throttle-key")
    monkeypatch.delattr(wc_scorer, "_resolve_pacer")
    original = wc_scorer.WhiteCircleScorer.score_one
    monkeypatch.setattr(wc_scorer.WhiteCircleScorer, "score_one", original)
    monkeypatch.setattr(wc_scorer.WhiteCircleScorer, "_docguard_cap", None, raising=False)
    assert install_whitecircle_throttle(max_events_per_s=8) == 8
    patched = wc_scorer.WhiteCircleScorer.score_one
    assert patched is not original
    assert install_whitecircle_throttle(max_events_per_s=8) == 8
    assert wc_scorer.WhiteCircleScorer.score_one is patched


def test_paced_events_mark_model_tool_calls_as_assistant():
    call = {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "tests/t.py"}'}}
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "fix it"}],
        completion=[
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "name": "write_file", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ],
    )
    events, policy_ids = _events(wc_scorer, sample, View.FULL)
    assert [e.type for e in events] == ["message", "tool", "tool", "message"]
    assert events[1].role == "assistant"
    assert policy_ids == ["e1", "e3"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
