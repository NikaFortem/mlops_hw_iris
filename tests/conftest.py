import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from tests.make_test_model import build  # noqa: E402


@pytest.fixture(scope="session")
def model_path(tmp_path_factory) -> str:
    """Real model if IRIS_MODEL_PATH points to it (CI), otherwise a stand-in."""
    real = os.getenv("IRIS_MODEL_PATH")
    if real and Path(real).exists():
        return real
    path = tmp_path_factory.mktemp("model") / "iris.onnx"
    build(str(path))
    return str(path)


def make_settings(model_path: str, **overrides) -> Settings:
    base = Settings.from_env()
    values = {**base.__dict__, "model_name": "iris", "model_path": model_path,
              "model_version": "1", **overrides}
    return Settings(**values)


def wait_ready(client: TestClient, timeout: float = 10) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if client.get("/v2/health/ready").status_code == 200:
            return
        time.sleep(0.05)
    raise AssertionError("model did not become ready")


@pytest.fixture()
def client(model_path):
    with TestClient(create_app(make_settings(model_path))) as c:
        wait_ready(c)
        yield c


@pytest.fixture()
def signature(client):
    return client.get("/v2/models/iris").json()


def valid_request(signature: dict, batch: int = 1) -> dict:
    inputs = []
    for spec in signature["inputs"]:
        shape = [batch if d == -1 and i == 0 else (1 if d == -1 else d) for i, d in enumerate(spec["shape"])]
        n = 1
        for d in shape:
            n *= d
        inputs.append({"name": spec["name"], "datatype": spec["datatype"], "shape": shape,
                       "data": [0.5] * n})
    return {"inputs": inputs}
