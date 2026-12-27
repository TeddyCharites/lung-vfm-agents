import pytest
from fastapi.testclient import TestClient

from lungvfm.api.main import create_api
from lungvfm.db import AgentTrace, FindingRow, ModelRun, Report, Study
from lungvfm.service import persistent_runner

APPROVE = {"approved": True, "reviewer": "bs-test"}


@pytest.fixture
def runner(settings):
    return persistent_runner(settings)


@pytest.fixture
def client(settings, runner):
    return TestClient(create_api(settings, runner))


def upload(client, path):
    with open(path, "rb") as handle:
        return client.post("/studies", files={"file": ("Nguyen Van A.nii.gz", handle)})


def test_upload_run_review_and_records(client, runner, settings, synthetic_ct):
    study_id = upload(client, synthetic_ct).json()["study_id"]
    assert client.get(f"/studies/{study_id}").status_code == 404  # not analysed yet
    assert client.post(f"/studies/{study_id}/run", json={}).json()["status"] == "awaiting_review"
    assert client.get(f"/studies/{study_id}").json()["n_findings"] == 3
    assert len(client.get(f"/studies/{study_id}/findings").json()["findings"]) == 3
    assert "nháp" in client.get(f"/studies/{study_id}/report").json()["text"]
    assert client.post(f"/studies/{study_id}/chat", json={"question": "Nốt?"}).json()["answer"]
    assert client.post(f"/studies/{study_id}/report/approve", json=APPROVE).status_code == 200
    assert client.post(f"/studies/{study_id}/report/approve", json=APPROVE).status_code == 409
    assert client.post(f"/studies/{study_id}/run", json={}).status_code == 409

    db = runner.database
    assert db.rows(Study, study_id)[0].status == "approved"
    assert len(db.rows(FindingRow, study_id)) == 3
    assert {r.tool for r in db.rows(ModelRun, study_id)} >= {"detect_nodules"}
    assert all(r.model_version for r in db.rows(ModelRun, study_id))
    assert db.rows(Report, study_id)[0].reviewer == "bs-test"
    assert {t.agent for t in db.rows(AgentTrace, study_id)} >= {"writer", "critic", "qa"}
    stored = b"".join(p.read_bytes() for p in settings.storage_dir.glob("*.db"))
    assert b"Nguyen" not in stored

    # a new process sees the same case
    again = TestClient(create_api(settings, persistent_runner(settings)))
    assert again.get(f"/studies/{study_id}/report").json()["status"] == "approved"


@pytest.mark.parametrize("study_id", ["CT-00000000", "..%2F..", "CT-XYZ"])
def test_unknown_studies_are_404(client, study_id):
    assert client.get(f"/studies/{study_id}").status_code == 404
    assert client.post(f"/studies/{study_id}/run", json={}).status_code == 404


def test_bad_uploads_and_configs_are_refused(client, tmp_path, synthetic_ct):
    bad = tmp_path / "x.nii.gz"
    bad.write_bytes(b"not an image")
    assert upload(client, bad).status_code == 400
    assert client.post("/studies", files={"file": ("a.txt", b"x")}).status_code == 400
    study_id = upload(client, synthetic_ct).json()["study_id"]
    assert client.post(f"/studies/{study_id}/run", json={"agents": "swarm"}).status_code == 422
    assert client.post("/experiments").status_code == 501


def test_credentials_are_required_once_set(settings, runner):
    from pydantic import SecretStr

    protected = settings.model_copy(update={"gradio_user": "u", "gradio_password": SecretStr("p")})
    client = TestClient(create_api(protected, runner))
    assert client.get("/studies/CT-00000000").status_code == 401
    assert client.get("/studies/CT-00000000", auth=("u", "wrong")).status_code == 401
    assert client.get("/studies/CT-00000000", auth=("u", "p")).status_code == 404
