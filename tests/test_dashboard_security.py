from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_dashboard_has_no_password_login_gate():
    source = (ROOT / "dashboard" / "app.py").read_text()

    assert "require_dashboard_login" not in source
    assert "dashboard_login" not in source
    assert "XAI_IDS_DASHBOARD_PASSWORD_HASH" not in source


def test_docker_dashboard_does_not_require_a_password_hash():
    compose = (ROOT / "docker-compose.yml").read_text()

    assert "XAI_IDS_DASHBOARD_PASSWORD_HASH" not in compose
    assert "server.address=0.0.0.0" in compose
