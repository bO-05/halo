"""DocGuard's White Circle throttle pins Halo's per-process Event pacer below the project limit."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("whitecircle")

from docguard.wc_throttle import install_whitecircle_throttle  # noqa: E402
from halo.rewards.scorers import whitecircle as wc_scorer  # noqa: E402

pytestmark = pytest.mark.cpu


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
