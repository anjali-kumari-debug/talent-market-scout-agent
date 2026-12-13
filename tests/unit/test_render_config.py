"""The Render blueprint must start the app correctly and never hold secret values."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SECRET_KEYS = {"ANTHROPIC_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"}


def _service() -> dict:
    data = yaml.safe_load((ROOT / "render.yaml").read_text())
    (svc,) = data["services"]
    return svc


def test_render_starts_streamlit_on_render_port():
    svc = _service()
    assert svc["type"] == "web"
    start = svc["startCommand"]
    assert "streamlit run app.py" in start
    assert "--server.port $PORT" in start and "--server.address 0.0.0.0" in start
    assert svc["healthCheckPath"] == "/_stcore/health"


def test_render_secrets_are_prompted_not_stored():
    env = {e["key"]: e for e in _service()["envVars"]}
    assert SECRET_KEYS <= env.keys()
    for key in SECRET_KEYS:
        assert env[key].get("sync") is False and "value" not in env[key], key
