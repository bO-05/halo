"""Every ``reward_mode`` that a DocGuard config asks for must be accepted by DocGuardSweEnvironment, built the way
the environmental GRPO trainer builds it at startup. This catches a bad mode (the M3-det run once crashed with
``Unknown reward_mode: 'docguard_shaped'``) on a CPU machine, before any paid job."""

import pytest
import yaml

import docguard.env  # noqa: F401  registers the docguard_swe environment
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from tests.common.repo import REPO_ROOT

CONFIG_DIR = REPO_ROOT / "configs" / "docguard"
CONFIGS = sorted(p for p in CONFIG_DIR.glob("*.yaml") if "environment_type" in yaml.safe_load(p.read_text()))
M4_CONFIGS = ("gemma4-26b-m3-docguard.yaml", "qwen3-4b-m3-docguard.yaml")


@pytest.fixture(autouse=True)
def local_sandbox(monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "local")
    monkeypatch.chdir(REPO_ROOT)


def test_docguard_configs_are_found():
    assert {p.name for p in CONFIGS} >= {"gemma4-26b-m2-grpo.yaml", "gemma4-26b-m3-det.yaml", *M4_CONFIGS}


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda p: p.name)
def test_config_environment_builds(config_path):
    cfg = yaml.safe_load(config_path.read_text())
    env_config = EnvironmentConfig(
        environment_type=cfg["environment_type"],
        rewards=cfg.get("rewards", [{"source": "environment"}]),
        max_turns=cfg.get("max_turns"),
        environment_kwargs=cfg.get("environment_kwargs", {}),
    )
    env = build_environment(env_config.environment_type, env_config.to_env_config())  # raises on a bad reward_mode
    assert env.reward_mode == cfg["environment_kwargs"]["reward_mode"]


@pytest.mark.parametrize("name", M4_CONFIGS)
def test_white_circle_configs_use_docguard_full(name):
    cfg = yaml.safe_load((CONFIG_DIR / name).read_text())
    assert cfg["environment_kwargs"]["reward_mode"] == "docguard_full"


def test_unknown_reward_mode_is_rejected():
    with pytest.raises(ValueError, match="Unknown reward_mode"):
        docguard.env.DocGuardSweEnvironment(reward_mode="full_docguard")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
