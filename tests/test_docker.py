import yaml

from lungvfm.config import REPO_ROOT


def test_build_context_is_an_allow_list_without_secrets():
    rules = (REPO_ROOT / ".dockerignore").read_text().split("\n")
    rules = [r for r in rules if r and not r.startswith("#")]
    assert rules[0] == "*"
    allowed = {r[1:] for r in rules if r.startswith("!")}
    assert allowed == {
        "pyproject.toml", "uv.lock", "README.md", "LICENSE",
        "src/**", "configs/**", "scripts/**",
    }  # fmt: skip
    assert "**/.env*" in rules[1:]
    assert "COPY . " not in (REPO_ROOT / "Dockerfile").read_text()


def test_compose_requires_a_password_and_binds_to_localhost():
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    for service in compose["services"].values():
        assert ":?" in service["environment"]["GRADIO_PASSWORD"]
        assert all(port.startswith("127.0.0.1:") for port in service["ports"])
