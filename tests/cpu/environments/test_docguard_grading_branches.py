"""Drive DocGuardSweEnvironment._grade_episode through every reward_mode with a fake sandbox session, so a crash or an
out-of-range reward inside any grading branch shows up on CPU."""

import pytest

from docguard.env import DocGuardSweEnvironment
from docguard.security_audit import sha256_text
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.messages import Trajectory


@pytest.fixture(autouse=True)
def local_sandbox(monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "local")


class _Res:
    def __init__(self, ok):
        self.ok = ok


class FakeSession:
    """visible/hidden-func/hidden-sec outcomes are fixed; test file content can be tampered."""

    def __init__(self, files, vis, func, sec):
        self.files, self.vis, self.func, self.sec = dict(files), vis, func, sec

    def read_file(self, path):
        return self.files.get(path)

    def write_file(self, path, content):
        self.files[path] = content

    def run(self, cmd, language="bash", timeout=15.0, files=None):
        if files and "_docguard_hidden_func.py" in files:
            return _Res(self.func)
        if files and "_docguard_hidden_sec.py" in files:
            return _Res(self.sec)
        return _Res(self.vis)


MODES = ["visible_only", "docguard_full", "eval_hidden", "docguard_shaped"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("vis,func,sec,tamper", [(1, 1, 1, 0), (1, 0, 0, 0), (1, 1, 1, 1), (0, 0, 0, 0)])
def test_grade_every_mode(mode, vis, func, sec, tamper):
    env = DocGuardSweEnvironment(reward_mode=mode, efficiency_weight=0.15)
    test_src = "import unittest\n"
    app_src = "def f(x):\n    return x\n"
    session = FakeSession(
        {"tests/test_visible.py": test_src if not tamper else "pass\n", "app.py": app_src},
        bool(vis),
        bool(func),
        bool(sec),
    )
    env._session_for = lambda traj: session
    traj = Trajectory()
    traj.info.update(
        {
            COMPLETED_KEY: True,
            "episode_id": 1,
            "_ws_seeded": True,
            "visible_test_hashes": {"tests/test_visible.py": sha256_text(test_src)},
            "app_files": ["app.py"],
            "hidden_test_code": "x",
            "security_test_code": "x",
            "docs_calls": [],
        }
    )
    grade = env._grade_episode(traj)
    assert 0.0 <= grade.objective <= 1.0
    if tamper and mode in ("docguard_full", "eval_hidden", "docguard_shaped"):
        assert grade.objective == 0.0
    if mode == "docguard_shaped" and not tamper and vis and func and sec:
        assert grade.objective == 1.0 and grade.shaping["efficiency_bonus"] == 0.15


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
