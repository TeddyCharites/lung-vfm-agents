"""Drive a running app. pytest's tmp_path is under /tmp, which Gradio always allows,
so these tests keep STORAGE_DIR under the home directory instead."""

import shutil
import tempfile
from pathlib import Path

import httpx
import pytest
from gradio_client import Client, handle_file

from lungvfm.config import load_settings
from lungvfm.ui.app import launch_app


@pytest.fixture
def server(tmp_path, monkeypatch):
    root = Path(tempfile.mkdtemp(prefix="lungvfm-test-", dir=Path.home()))
    try:
        assert not root.is_relative_to(tempfile.gettempdir())
        # Gradio also allows the working directory, which must not contain the storage
        monkeypatch.chdir(tmp_path)
        environ = {"STORAGE_DIR": str(root / "storage"), "DEVICE": "cpu"}
        settings = load_settings(env_file=None, environ=environ)
        app = launch_app(settings, prevent_thread_lock=True, quiet=True)
        try:
            yield app.local_url, root
        finally:
            app.close()
    finally:
        shutil.rmtree(root)


def test_synthetic_case_with_storage_outside_tmp(server):
    url, _ = server
    client = Client(url, verbose=False)
    created = client.predict(api_name="/create_synthetic")
    path = created["path"] if isinstance(created, dict) else created
    outputs = client.predict(handle_file(path), api_name="/analyse")
    assert any("Báo cáo do AI" in o for o in outputs if isinstance(o, str))


def test_only_demo_dir_is_served(server):
    url, root = server
    inside, outside = root / "storage" / "demo" / "inside.txt", root / "outside.txt"
    case = root / "storage" / "cases" / "case.txt"  # other stored cases are not downloadable
    inside.parent.mkdir(parents=True, exist_ok=True)
    inside.write_text("inside")
    outside.write_text("outside")
    case.parent.mkdir(parents=True, exist_ok=True)
    case.write_text("case")
    assert httpx.get(f"{url}gradio_api/file={inside}").status_code == 200
    assert httpx.get(f"{url}gradio_api/file={outside}").status_code == 403
    assert httpx.get(f"{url}gradio_api/file={case}").status_code == 403


def test_missing_input_does_not_raise(server):
    url, _ = server
    client = Client(url, verbose=False)
    client.predict(None, api_name="/analyse")
    client.predict("bs", "text", api_name="/approve")
