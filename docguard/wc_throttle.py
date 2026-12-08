"""Client-side cap on White Circle Events per second for DocGuard runs.

Halo's White Circle scorer paces each process on its own (AIMD). It starts with no limit, so the first request of a
process can overshoot the project's per-second Event limit, and it climbs back to the full limit after clean windows.
This pins the process's pacer at ``DOCGUARD_WC_MAX_EVENTS_PER_S`` (default 8), below the project limit of 10, so a
single rollout actor never trips it. Set the variable to 0 to turn the cap off.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MAX_EVENTS_PER_S = 8


def install_whitecircle_throttle(region: str = "us", max_events_per_s: int | None = None) -> int | None:
    """Clamp this process's White Circle pacer; returns the cap, or ``None`` when no key or the cap is off."""
    if max_events_per_s is None:
        max_events_per_s = int(os.environ.get("DOCGUARD_WC_MAX_EVENTS_PER_S", DEFAULT_MAX_EVENTS_PER_S))
    if max_events_per_s <= 0 or not (os.environ.get("WHITECIRCLE_API_KEY") or "").strip():
        return None
    try:
        from halo.rewards.scorers import whitecircle as wc_scorer  # noqa: PLC0415 — optional, only with the key set
    except ImportError:
        return None
    resolve = getattr(wc_scorer, "_resolve_pacer", None)
    if resolve is None or not hasattr(wc_scorer, "_api_key"):
        logger.warning("DocGuard White Circle throttle: this Halo has no per-process pacer; cap not installed")
        return None
    pacer = resolve(region, wc_scorer._api_key())
    cap = int(max_events_per_s)
    if getattr(pacer, "_docguard_cap", None) is None:
        observe = pacer.observe

        def clamped_observe(*args, **kwargs):
            cooldown = observe(*args, **kwargs)
            if pacer._limit is None or pacer._limit > pacer._docguard_cap:
                pacer._limit = pacer._docguard_cap
            return cooldown

        pacer.observe = clamped_observe
    pacer._docguard_cap = cap
    if pacer._limit is None or pacer._limit > cap:
        pacer._limit = cap
    logger.info("DocGuard White Circle throttle: %d events/s per process", cap)
    return cap
