"""SwiftParcel ETA service (Part A).

Run from the project root:
    ETA_MODEL=data/eta_v1.joblib uvicorn --app-dir partA eta_app:app --port 8000

Structure follows the lecture's rest_app.py: the model is loaded once at import,
inputs are validated with pydantic, inference errors become a generic 500.
"""
import logging
import os
import time
import uuid
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import (CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram,
                               disable_created_metrics, generate_latest)
from pydantic import BaseModel, Field, model_validator

log = logging.getLogger("eta_app")


def _resolve(path):
    # relative paths are tried from the working directory, then next to this file, then one level up
    p = Path(path)
    for candidate in (p, Path(__file__).parent / p, Path(__file__).parent.parent / p):
        if candidate.exists():
            return candidate
    return p


MODEL_PATH = _resolve(os.getenv("ETA_MODEL", "data/eta_v1.joblib"))
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURES = bundle["feature_columns"]
MODEL_VERSION = bundle["version"]

disable_created_metrics()
registry = CollectorRegistry()
REQUESTS = Counter("eta_requests", "Requests by path and status code", ["path", "status"],
                   registry=registry)
LATENCY = Histogram("eta_request_latency_seconds", "Request latency in seconds", registry=registry,
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.08, 0.1, 0.25, 0.5, 1.0, 2.5))


class Delivery(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: more than 20 stops over more than 150 km")
        return self


class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(min_length=1, max_length=500)


app = FastAPI(title="SwiftParcel ETA service")


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    rid = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = rid
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error, request_id=%s", rid)
        response = JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)
    response.headers["X-Request-ID"] = rid
    if request.url.path != "/metrics":
        route = request.scope.get("route")
        path = route.path if route is not None else "unmatched"
        REQUESTS.labels(path=path, status=str(response.status_code)).inc()
        LATENCY.observe(time.perf_counter() - start)
    return response


@app.exception_handler(RequestValidationError)
async def validation_failed(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "body", "msg": e["msg"]}
               for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_failed", "details": details,
                                                  "request_id": request.state.request_id})


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    # plain def: FastAPI runs it in a thread pool, so the CPU-bound predict does not block the event loop
    rid = request.state.request_id
    try:
        X = pd.DataFrame([d.model_dump() for d in req.instances])[FEATURES]
        minutes = model.predict(X)
    except Exception:
        log.exception("inference failed, request_id=%s", rid)
        return JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)
    return {"predictions": [round(float(m), 1) for m in minutes],
            "model_version": MODEL_VERSION, "request_id": rid}
