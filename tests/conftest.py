import pytest

from lungvfm.config import load_settings
from lungvfm.synthetic import make_synthetic_ct


@pytest.fixture
def settings(tmp_path):
    environ = {
        "STORAGE_DIR": str(tmp_path),
        "DATA_DIR": str(tmp_path / "data"),  # never pick up real weights
        "DEVICE": "cpu",
        "LLM_MODE": "fake",
    }
    return load_settings(env_file=None, environ=environ)


@pytest.fixture
def synthetic_ct(settings):
    return make_synthetic_ct(settings.storage_dir / "demo", seed=0)
