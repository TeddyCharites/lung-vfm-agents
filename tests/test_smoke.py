import importlib
from pathlib import Path

import pytest

from lungvfm.config import load_settings


@pytest.mark.parametrize(
    "name",
    ["io", "preprocess", "models", "verify", "rag", "agents", "mcp_server", "api", "ui"],
)
def test_subpackages_import(name):
    importlib.import_module(f"lungvfm.{name}")


def test_defaults_from_yaml():
    settings = load_settings(env_file=None, environ={"DEVICE": "cpu"})
    assert settings.data_dir == Path.home() / "datasets"
    assert settings.storage_dir == Path.home() / "lung-vfm-storage"
    assert settings.demo_mode is False
    assert settings.gemini_api_key is None


def test_precedence_environ_over_dotenv_over_yaml(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("DATA_DIR=/from/dotenv\nSTORAGE_DIR=/from/dotenv\nDEMO_MODE=1\n")

    settings = load_settings(
        env_file=env_file,
        environ={"DATA_DIR": "/from/environ", "STORAGE_DIR": "", "DEVICE": "cpu"},
    )

    assert settings.data_dir == Path("/from/environ")
    assert settings.storage_dir == Path("/from/dotenv")  # empty value is ignored
    assert settings.demo_mode is True


def test_secrets_are_masked():
    settings = load_settings(env_file=None, environ={"GEMINI_API_KEY": "abc123", "DEVICE": "cpu"})
    assert "abc123" not in repr(settings)


@pytest.mark.parametrize("name", ["DATA_DIR", "STORAGE_DIR"])
@pytest.mark.parametrize("value", ["data/storage", "./out"])
def test_relative_paths_rejected_even_when_mnt_allowed(name, value):
    environ = {name: value, "ALLOW_MNT_PATHS": "1", "DEVICE": "cpu"}
    with pytest.raises(ValueError, match=f"{name} must be an absolute path"):
        load_settings(env_file=None, environ=environ)


@pytest.mark.parametrize("name", ["DATA_DIR", "STORAGE_DIR"])
@pytest.mark.parametrize("value", ["/mnt/c/data", "/mnt", "/tmp/../mnt/e/data"])
@pytest.mark.parametrize("allow", ["", "0"])
def test_mnt_paths_rejected_by_default(name, value, allow):
    environ = {name: value, "ALLOW_MNT_PATHS": allow, "DEVICE": "cpu"}
    with pytest.raises(ValueError, match="ALLOW_MNT_PATHS=1"):
        load_settings(env_file=None, environ=environ)


def test_mnt_paths_allowed_when_enabled():
    environ = {"DATA_DIR": "/mnt/e/data", "ALLOW_MNT_PATHS": "1", "DEVICE": "cpu"}
    assert load_settings(env_file=None, environ=environ).data_dir == Path("/mnt/e/data")


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:0", "cuda:12"])
def test_valid_devices(device):
    assert load_settings(env_file=None, environ={"DEVICE": device}).device == device


@pytest.mark.parametrize("device", ["gpu", "CUDA", "cuda:", "cuda:x", "cpu "])
def test_invalid_device_rejected(device):
    with pytest.raises(ValueError, match="Invalid DEVICE"):
        load_settings(env_file=None, environ={"DEVICE": device})
