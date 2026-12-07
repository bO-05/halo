#!/usr/bin/env python3
"""Halo environmental GRPO entrypoint wrapper registering `docguard_swe` before launching Halo."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root (containing `docguard/`) is on sys.path for both trainer ranks and Ray actors.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import docguard.env  # noqa: F401, E402  (registers "docguard_swe" in Halo's environment registry)
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
