import copy
import json
import math
import random
import socket
import threading

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import ROOT, make_settings, valid_request, wait_ready


# ---------------- health & metadata ----------------

def test_health(client):
    assert client.get("/v2/health/live").json() == {"live": True}
    assert client.get("/v2/health/ready").json() == {"ready": True}
    assert client.get("/v2/models/iris/ready").json()["ready"] is True


def test_server_metadata(client):
    body = client.get("/v2").json()
    assert {"name", "version", "extensions"} <= body.keys()


def test_repository_index(client):
    assert client.post("/v2/repository/index").json() == [
        {"name": "iris", "version": "1", "state": "READY", "reason": ""}
    ]


def test_model_metadata(signature):
    assert signature["name"] == "iris"
    assert signature["versions"] == ["1"]
    assert signature["platform"] == "onnx"
    spec = signature["inputs"][0]
    assert spec["datatype"] == "FP32"
    assert spec["shape"][-1] == 4
    assert signature["outputs"][0]["shape"][-1] == 3


def test_unknown_model_and_version(client, signature):
    assert client.get("/v2/models/nope").status_code == 404
    assert client.get("/v2/models/iris/versions/2").status_code == 404
    assert client.get("/v2/models/iris/versions/1").status_code == 200
    r = client.post("/v2/models/nope/infer", json=valid_request(signature))
    assert r.status_code == 404 and "error" in r.json()


# ---------------- inference ----------------

def test_infer_example_request(client):
    req = json.loads((ROOT / "examples" / "request.json").read_text())
    r = client.post("/v2/models/iris/infer", json=req)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_name"] == "iris" and body["model_version"] == "1"
    out = body["outputs"][0]
    assert out["datatype"] == "FP32" and out["shape"] == [1, 3]
    probs = out["data"]
    assert math.isclose(sum(probs), 1.0, abs_tol=1e-3)
    assert probs.index(max(probs)) == 2  # the example is a virginica flower


def test_infer_with_version_id_and_output_filter(client, signature):
    req = valid_request(signature)
    req["id"] = "abc"
    req["outputs"] = [{"name": signature["outputs"][0]["name"]}]
    r = client.post("/v2/models/iris/versions/1/infer", json=req)
    assert r.status_code == 200
    assert r.json()["id"] == "abc"


def test_nested_data_is_accepted(client, signature):
    req = valid_request(signature)
    spec = signature["inputs"][0]
    req["inputs"][0]["data"] = [[0.1, 0.2, 0.3, 0.4]]
    req["inputs"][0]["shape"] = [1, 4] if spec["shape"][0] in (-1, 1) else spec["shape"]
    assert client.post("/v2/models/iris/infer", json=req).status_code == 200


def test_batch(client, signature):
    if signature["inputs"][0]["shape"][0] != -1:
        pytest.skip("model has a fixed batch size")
    r = client.post("/v2/models/iris/infer", json=valid_request(signature, batch=5))
    assert r.status_code == 200
    assert r.json()["outputs"][0]["shape"] == [5, 3]
    r = client.post("/v2/models/iris/infer", json=valid_request(signature, batch=10_000))
    assert r.status_code == 400


def _mutations(signature):
    good = valid_request(signature)
    name = good["inputs"][0]["name"]

    def m(fn):
        req = copy.deepcopy(good)
        fn(req)
        return req

    def set_in(key, value):
        return lambda r: r["inputs"][0].__setitem__(key, value)

    return {
        "not an object": [1, 2, 3],
        "no inputs": {},
        "empty inputs": {"inputs": []},
        "inputs not list": {"inputs": {"name": name}},
        "input not object": {"inputs": ["x"]},
        "unknown name": m(set_in("name", "bogus")),
        "name not string": m(set_in("name", 5)),
        "duplicate input": m(lambda r: r["inputs"].append(copy.deepcopy(r["inputs"][0]))),
        "wrong datatype": m(set_in("datatype", "INT64")),
        "missing datatype": m(lambda r: r["inputs"][0].pop("datatype")),
        "BYTES datatype": m(set_in("datatype", "BYTES")),
        "shape rank": m(set_in("shape", [4])),
        "shape wrong features": m(set_in("shape", [1, 5])),
        "shape negative": m(set_in("shape", [-1, 4])),
        "shape zero": m(set_in("shape", [0, 4])),
        "shape float": m(set_in("shape", [1.0, 4])),
        "shape bool": m(set_in("shape", [True, 4])),
        "shape huge": m(set_in("shape", [10**12, 4])),
        "shape string": m(set_in("shape", "1,4")),
        "missing shape": m(lambda r: r["inputs"][0].pop("shape")),
        "too few values": m(set_in("data", [1.0, 2.0, 3.0])),
        "too many values": m(set_in("data", [1.0] * 5)),
        "missing data": m(lambda r: r["inputs"][0].pop("data")),
        "data not list": m(set_in("data", "1,2,3,4")),
        "data null": m(set_in("data", None)),
        "string value": m(set_in("data", [1.0, "2", 3.0, 4.0])),
        "null value": m(set_in("data", [1.0, None, 3.0, 4.0])),
        "bool value": m(set_in("data", [1.0, True, 3.0, 4.0])),
        "object value": m(set_in("data", [1.0, {}, 3.0, 4.0])),
        "overflow value": m(set_in("data", [1.0, 1e300, 3.0, 4.0])),
        "huge int": m(set_in("data", [1.0, 10**400, 3.0, 4.0])),
        "ragged nested": m(set_in("data", [[1.0, 2.0], [3.0]])),
        "id not string": m(lambda r: r.__setitem__("id", 7)),
        "parameters not object": m(lambda r: r.__setitem__("parameters", [])),
        "binary data": m(set_in("parameters", {"binary_data_size": 16})),
        "unknown output": m(lambda r: r.__setitem__("outputs", [{"name": "bogus"}])),
        "outputs not list": m(lambda r: r.__setitem__("outputs", "x")),
        "feature key without store": m(lambda r: r.__setitem__("parameters", {"feature_key": "k"})),
    }


def test_invalid_requests_get_400(client, signature):
    for label, req in _mutations(signature).items():
        r = client.post("/v2/models/iris/infer", json=req)
        assert r.status_code == 400, f"{label}: {r.status_code} {r.text}"
        assert isinstance(r.json().get("error"), str), label


@pytest.mark.parametrize("raw", [
    b"", b"{", b"not json", b'{"inputs": [{"data": [NaN]}]}', b"[" * 100_000 + b"]" * 100_000,
    b'{"inputs": [{"name": "input", "datatype": "FP32", "shape": [1, 4], "data": [NaN, 1, 2, 3]}]}',
    b'{"inputs": [{"name": "input", "datatype": "FP32", "shape": [1, 4], "data": [Infinity, 1, 2, 3]}]}',
    "\udcff".encode("utf-8", "surrogatepass"),
])
def test_garbage_bodies(client, raw):
    r = client.post("/v2/models/iris/infer", content=raw, headers={"content-type": "application/json"})
    assert r.status_code in (400, 413), r.text
    assert "error" in r.json()


def test_body_too_large(client):
    r = client.post("/v2/models/iris/infer", content=b"[" + b"1," * 600_000 + b"1]",
                    headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_random_fuzz_never_500(client, signature):
    rnd = random.Random(42)
    values = [None, True, False, 0, -1, 1, 2**63, -(2**63) - 1, 1e308, -0.0, 0.5, "", "x", "FP32",
              [], [1], [[1]], {}, {"a": 1}, [None] * 4, [1.0] * 4, [-1, 4], [1, 4], [2, 4]]
    keys = ["name", "datatype", "shape", "data", "parameters", "extra"]
    base = valid_request(signature)
    for _ in range(600):
        req = copy.deepcopy(base)
        for _ in range(rnd.randint(1, 3)):
            target = rnd.choice(["top", "input"])
            if target == "top":
                req[rnd.choice(["inputs", "outputs", "id", "parameters", "junk"])] = rnd.choice(values)
            elif isinstance(req.get("inputs"), list) and req["inputs"] and isinstance(req["inputs"][0], dict):
                req["inputs"][0][rnd.choice(keys)] = rnd.choice(values)
        r = client.post("/v2/models/iris/infer", json=req)
        assert r.status_code in (200, 400, 404, 413), (req, r.status_code, r.text)
        assert r.headers["content-type"].startswith("application/json")


# ---------------- lifecycle & config ----------------

def test_not_ready_while_model_missing(tmp_path):
    with TestClient(create_app(make_settings(str(tmp_path / "missing.onnx")))) as c:
        assert c.get("/v2/health/live").status_code == 200
        r = c.get("/v2/health/ready")
        assert r.status_code == 503 and r.json()["ready"] is False
        assert c.get("/v2/models/iris").status_code == 503


def test_corrupted_model_is_not_ready(tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"definitely not onnx")
    with TestClient(create_app(make_settings(str(bad)))) as c:
        assert c.get("/v2/health/ready").status_code == 503


def test_model_name_and_version_come_from_settings(model_path):
    with TestClient(create_app(make_settings(model_path, model_name="iris-v2", model_version="2"))) as c:
        wait_ready(c)
        meta = c.get("/v2/models/iris-v2").json()
        assert meta["name"] == "iris-v2" and meta["versions"] == ["2"]
        assert c.get("/v2/models/iris").status_code == 404


# ---------------- feature store (HW2 extra) ----------------

class FakeRedis:
    """Minimal RESP server: AUTH <password>, GET <key>."""

    def __init__(self, password: str):
        self.password, self.data = password, {}
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            conn, _ = self.sock.accept()
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        f = conn.makefile("rb")
        authed = False
        while True:
            line = f.readline()
            if not line:
                return
            n = int(line[1:])
            args = []
            for _ in range(n):
                size = int(f.readline()[1:])
                args.append(f.read(size + 2)[:-2].decode())
            cmd = args[0].upper()
            if cmd == "AUTH":
                authed = args[-1] == self.password
                conn.sendall(b"+OK\r\n" if authed else b"-WRONGPASS invalid password\r\n")
            elif not authed:
                conn.sendall(b"-NOAUTH Authentication required.\r\n")
            elif cmd == "GET":
                v = self.data.get(args[1])
                conn.sendall(b"$-1\r\n" if v is None else f"${len(v)}\r\n{v}\r\n".encode())


def test_feature_store(model_path, signature, tmp_path):
    redis = FakeRedis("s3cret")
    settings = make_settings(model_path, redis_host="127.0.0.1", redis_port=redis.port,
                             redis_password="s3cret")
    with TestClient(create_app(settings)) as c:
        wait_ready(c)
        req = {"parameters": {"feature_key": "flower:1"}}

        assert c.post("/v2/models/iris/infer", json=req).status_code == 404  # no key, no inputs

        # No key yet, but the request carries inputs: they are used (grader's "before").
        with_inputs = {
            "inputs": [{"name": signature["inputs"][0]["name"], "datatype": "FP32",
                        "shape": [1, 4], "data": [-1.0, 0.9, -1.3, -1.3]}],
            "parameters": {"feature_key": "flower:1"},
        }
        r = c.post("/v2/models/iris/infer", json=with_inputs).json()
        assert r["parameters"]["features_source"] == "request"
        before = r["outputs"][0]["data"]

        # The key appears (grader's mutate): Redis features win over the inputs.
        redis.data["flower:1"] = json.dumps([1.0, 0.0, 1.0, 1.1])  # virginica-like
        r = c.post("/v2/models/iris/infer", json=with_inputs).json()
        assert r["parameters"]["features_source"] == "redis"
        after = r["outputs"][0]["data"]
        assert before.index(max(before)) == 0 and after.index(max(after)) == 2

        redis.data["flower:1"] = json.dumps([-1.0, 0.9, -1.3, -1.3])  # setosa-like
        a = c.post("/v2/models/iris/infer", json=req).json()["outputs"][0]["data"]
        assert a == before  # same features from Redis or from inputs -> same output

        redis.data["flower:1"] = "[1, 2]"
        assert c.post("/v2/models/iris/infer", json=req).status_code == 422

    # Password rotated in the mounted Secret file: picked up without a restart.
    redis.data["flower:1"] = json.dumps([1.0, 0.0, 1.0, 1.1])
    pw_file = tmp_path / "redis-password"
    pw_file.write_text("old\n")
    rotating = make_settings(model_path, redis_host="127.0.0.1", redis_port=redis.port,
                             redis_password="", redis_password_file=str(pw_file))
    with TestClient(create_app(rotating)) as c:
        wait_ready(c)
        assert c.post("/v2/models/iris/infer", json=req).status_code == 503  # wrong password
        pw_file.write_text("s3cret\n")
        assert c.post("/v2/models/iris/infer", json=req).status_code == 200

    wrong = make_settings(model_path, redis_host="127.0.0.1", redis_port=redis.port, redis_password="nope")
    with TestClient(create_app(wrong)) as c:
        wait_ready(c)
        r = c.post("/v2/models/iris/infer", json={"parameters": {"feature_key": "flower:1"}})
        assert r.status_code == 503


def test_download_uses_fallback_and_skips_existing(tmp_path, model_path, monkeypatch):
    from app import download
    from app.model import sha256_of

    dest = tmp_path / "pvc" / "iris.onnx"
    monkeypatch.setenv("MODEL_URL", "http://127.0.0.1:9/iris.onnx")  # nothing listens there
    monkeypatch.setenv("MODEL_PATH", str(dest))
    monkeypatch.setenv("MODEL_SHA256", sha256_of(model_path))
    monkeypatch.setenv("FALLBACK_PATH", model_path)
    assert download.main() == 0 and dest.exists()
    mtime = dest.stat().st_mtime_ns
    assert download.main() == 0 and dest.stat().st_mtime_ns == mtime  # no second download
