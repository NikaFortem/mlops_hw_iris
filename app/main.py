"""HTTP server implementing the KServe Open Inference Protocol (v2, REST).

Endpoints (https://github.com/kserve/open-inference-protocol):
    GET  /v2/health/live
    GET  /v2/health/ready
    GET  /v2
    POST /v2/repository/index        (model repository extension)
    GET  /v2/models/{model_name}[/versions/{model_version}]
    GET  /v2/models/{model_name}[/versions/{model_version}]/ready
    POST /v2/models/{model_name}[/versions/{model_version}]/infer
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .features import FeatureStoreError, RedisFeatureStore
from .model import ModelLoadError, OnnxModel
from .validation import RequestError, parse_infer_request

log = logging.getLogger("iris_oip")

ERROR_SCHEMA = {"type": "object", "properties": {"error": {"type": "string"}}, "required": ["error"]}
TENSOR_SCHEMA = {
    "type": "object",
    "required": ["name", "datatype", "shape", "data"],
    "properties": {
        "name": {"type": "string"},
        "datatype": {"type": "string"},
        "shape": {"type": "array", "items": {"type": "integer"}},
        "data": {"type": "array"},
        "parameters": {"type": "object"},
    },
}
INFER_REQUEST_SCHEMA = {
    "type": "object",
    "required": ["inputs"],
    "properties": {
        "id": {"type": "string"},
        "parameters": {"type": "object"},
        "inputs": {"type": "array", "items": TENSOR_SCHEMA},
        "outputs": {
            "type": "array",
            "items": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}},
        },
    },
}
ERROR_RESPONSES = {
    code: {"description": desc, "content": {"application/json": {"schema": ERROR_SCHEMA}}}
    for code, desc in [(400, "Invalid request"), (404, "Unknown model or version"),
                       (413, "Request body too large"), (503, "Model is not ready")]
}


class ModelHolder:
    """Loads the model in a background thread so /v2/health/live answers at once
    and /v2/health/ready turns 200 only after the model is loaded and warmed up."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: OnnxModel | None = None
        self.error: str | None = None
        self.fatal = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._load_loop, name="model-loader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _load_loop(self) -> None:
        s = self.settings
        started = time.monotonic()
        while not self._stop.is_set():
            try:
                model = OnnxModel(s.model_path)
                model.warmup()
                self.model, self.error = model, None
                log.info("model loaded: name=%s version=%s path=%s sha256=%s",
                         s.model_name, s.model_version, s.model_path, model.sha256)
                return
            except FileNotFoundError:
                self.error = f"model file not found: {s.model_path}"
            except ModelLoadError as exc:
                self.error = str(exc)
            except Exception as exc:  # warmup failed etc.
                self.error = f"model warmup failed: {exc}"
            log.warning("%s; retrying", self.error)
            if s.model_wait_seconds > 0 and time.monotonic() - started > s.model_wait_seconds:
                self.fatal = True  # liveness goes 503 -> the container is restarted
                log.error("giving up loading the model after %.0fs", s.model_wait_seconds)
                return
            self._stop.wait(2.0)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    holder = ModelHolder(settings)
    store = (
        RedisFeatureStore(settings.redis_host, settings.redis_port, settings.redis_db,
                          settings.redis_username, settings.redis_password,
                          settings.redis_timeout, settings.feature_key_prefix,
                          settings.redis_password_file)
        if settings.redis_host else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        holder.start()
        yield
        holder.stop()
        holder.model = None

    app = FastAPI(
        title="Iris classifier (Open Inference Protocol v2)",
        version=settings.server_version,
        lifespan=lifespan,
    )
    app.state.holder = holder
    app.state.settings = settings

    # ---------- error rendering: always {"error": "..."} ----------
    @app.exception_handler(RequestError)
    async def _request_error(_: Request, exc: RequestError):
        return _error(exc.status, exc.message)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        return _error(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        return _error(400, "invalid request")

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return _error(500, "internal server error")

    # ---------- access log (no request bodies: they may hold user data) ----------
    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("request failed")
            response = _error(500, "internal server error")
        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["x-request-id"] = rid
        if not request.url.path.startswith("/v2/health"):
            log.info("request_id=%s method=%s path=%s status=%s duration_ms=%.2f model_version=%s",
                     rid, request.method, request.url.path, response.status_code,
                     duration_ms, settings.model_version)
        return response

    # ---------- helpers ----------
    def resolve(model_name: str, model_version: str | None) -> OnnxModel:
        if model_name != settings.model_name:
            raise RequestError(f"model '{model_name}' not found", 404)
        if model_version is not None and model_version != settings.model_version:
            raise RequestError(f"version '{model_version}' of model '{model_name}' not found", 404)
        if holder.model is None:
            raise RequestError("model is not ready", 503)
        return holder.model

    def metadata(model: OnnxModel) -> dict:
        return {
            "name": settings.model_name,
            "versions": [settings.model_version],
            "platform": "onnx",
            "inputs": [s.to_metadata() for s in model.inputs],
            "outputs": [s.to_metadata() for s in model.outputs],
        }

    async def read_json(request: Request) -> Any:
        limit = settings.max_body_bytes
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    raise RequestError(f"request body exceeds {limit} bytes", 413)
            except ValueError:
                raise RequestError("invalid Content-Length header")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > limit:
                raise RequestError(f"request body exceeds {limit} bytes", 413)
        if not body:
            raise RequestError("request body is empty")
        try:
            return json.loads(body)
        except (ValueError, RecursionError, UnicodeDecodeError):
            raise RequestError("request body is not valid JSON")

    def infer_sync(model: OnnxModel, body: Any) -> dict:
        params = body.get("parameters") if isinstance(body, dict) else None
        feature_key = params.get("feature_key") if isinstance(params, dict) else None
        parsed = parse_infer_request(body, model.inputs, model.outputs, settings.max_batch,
                                     allow_missing_inputs=feature_key is not None)
        response_params: dict[str, Any] = {}

        if feature_key is not None:
            if not isinstance(feature_key, str) or not feature_key or len(feature_key) > 256:
                raise RequestError("'parameters.feature_key' must be a non-empty string")
            if store is None:
                raise RequestError("feature store is not configured")
            if len(model.inputs) != 1 or len(model.inputs[0].shape) != 2 or model.inputs[0].shape[1] == -1:
                raise RequestError("feature store lookup needs a model with one [batch, features] input")
            spec = model.inputs[0]
            try:
                values = store.features(feature_key, spec.shape[1])
            except FeatureStoreError as exc:
                # No features stored under this key yet: answer from the request's
                # own inputs if it has them, otherwise report the missing key.
                if exc.status == 404 and spec.name in parsed.feeds:
                    values = None
                else:
                    raise RequestError(exc.message, exc.status)
            if values is not None:
                parsed.feeds = {spec.name: np.asarray([values], dtype=spec.dtype)}
                response_params = {"feature_key": feature_key, "features_source": "redis",
                                   "features": values}
            else:
                response_params = {"feature_key": feature_key, "features_source": "request"}

        try:
            results = model.run(parsed.feeds, parsed.output_names)
        except Exception as exc:
            log.exception("inference failed")
            raise RequestError(f"inference failed: {type(exc).__name__}", 500)

        specs = {o.name: o for o in model.outputs}
        outputs = []
        for name, arr in results.items():
            outputs.append({
                "name": name,
                "datatype": specs[name].datatype,
                "shape": list(arr.shape),
                "data": arr.reshape(-1).tolist(),
            })
        resp: dict[str, Any] = {
            "model_name": settings.model_name,
            "model_version": settings.model_version,
            "outputs": outputs,
        }
        if parsed.id is not None:
            resp["id"] = parsed.id
        if response_params:
            resp["parameters"] = response_params
        return resp

    # ---------- health ----------
    @app.get("/v2/health/live")
    def live():
        if holder.fatal:
            return JSONResponse(status_code=503, content={"live": False, "error": holder.error})
        return {"live": True}

    @app.get("/v2/health/ready")
    def ready():
        if holder.model is None:
            return JSONResponse(status_code=503, content={"ready": False, "error": holder.error or "loading"})
        return {"ready": True}

    @app.get("/v2")
    def server_metadata():
        return {"name": settings.server_name, "version": settings.server_version,
                "extensions": ["model_repository"]}

    # KServe model repository extension: lets a client discover the model name
    # without knowing it in advance.
    @app.post("/v2/repository/index")
    def repository_index():
        is_ready = holder.model is not None
        return [{
            "name": settings.model_name,
            "version": settings.model_version,
            "state": "READY" if is_ready else "UNAVAILABLE",
            "reason": "" if is_ready else (holder.error or "loading"),
        }]

    # ---------- model metadata / readiness ----------
    @app.get("/v2/models/{model_name}", responses=ERROR_RESPONSES)
    def model_metadata(model_name: str):
        return metadata(resolve(model_name, None))

    @app.get("/v2/models/{model_name}/versions/{model_version}", responses=ERROR_RESPONSES)
    def model_version_metadata(model_name: str, model_version: str):
        return metadata(resolve(model_name, model_version))

    @app.get("/v2/models/{model_name}/ready", responses=ERROR_RESPONSES)
    def model_ready(model_name: str):
        resolve(model_name, None)
        return {"name": settings.model_name, "ready": True}

    @app.get("/v2/models/{model_name}/versions/{model_version}/ready", responses=ERROR_RESPONSES)
    def model_version_ready(model_name: str, model_version: str):
        resolve(model_name, model_version)
        return {"name": settings.model_name, "ready": True}

    # ---------- inference ----------
    infer_openapi = {"requestBody": {"required": True,
                                     "content": {"application/json": {"schema": INFER_REQUEST_SCHEMA}}}}

    @app.post("/v2/models/{model_name}/infer", responses=ERROR_RESPONSES, openapi_extra=infer_openapi)
    async def infer(model_name: str, request: Request):
        model = resolve(model_name, None)
        body = await read_json(request)
        return await run_in_threadpool(infer_sync, model, body)

    @app.post("/v2/models/{model_name}/versions/{model_version}/infer",
              responses=ERROR_RESPONSES, openapi_extra=infer_openapi)
    async def infer_version(model_name: str, model_version: str, request: Request):
        model = resolve(model_name, model_version)
        body = await read_json(request)
        return await run_in_threadpool(infer_sync, model, body)

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
