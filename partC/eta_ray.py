"""Ray Serve sticky canary for the ETA models (Part C).

build(weight, extra_work_ms) returns the application. To run it by hand from the project root:
    import ray, sys; from ray import serve; sys.path.insert(0, "partC"); import eta_ray
    ray.init(num_cpus=2); serve.start(http_options={"host": "127.0.0.1", "port": 8100})
    serve.run(eta_ray.build(weight=0.1), name="eta", route_prefix="/")

The deployment and router structure follow the lecture's Ray Serve canary example; the
random split is replaced by a stable hash of the customer id so that each customer is sticky.
"""
import hashlib
import socket
import time
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header
from pydantic import BaseModel, Field, model_validator
from ray import serve

ROOT = Path(__file__).resolve().parent.parent
CPU_PER_REPLICA = 0.25        # router 1 + prod 2 + candidate up to 3 = 6 replicas = 1.5 CPUs
SALT = "eta-canary-v2"        # a new experiment gets a new salt, so its buckets are independent


def bucket(customer_id: str) -> float:
    """Stable position of a customer in [0, 1), the same in every process and after restarts."""
    digest = hashlib.sha256(f"{SALT}:{customer_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def _bundle(version):
    p = Path(f"data/eta_{version}.joblib")
    return str((p if p.exists() else ROOT / p).resolve())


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


class RoutedRequest(BaseModel):
    customer_id: str = Field(min_length=1, max_length=200)
    instances: List[Delivery] = Field(min_length=1, max_length=500)


@serve.deployment(ray_actor_options={"num_cpus": CPU_PER_REPLICA}, max_ongoing_requests=16,
                  health_check_period_s=5)
class EtaModel:
    def __init__(self, path, extra_work_ms=0.0):
        bundle = joblib.load(path)                 # once per replica
        self.model = bundle["model"]
        self.features = bundle["feature_columns"]
        self.version = bundle["version"]
        self.extra_s = extra_work_ms / 1000
        try:
            self.served_by = serve.get_replica_context().replica_id.unique_id
        except Exception:
            self.served_by = socket.gethostname()

    async def __call__(self, rows):
        if self.extra_s:
            time.sleep(self.extra_s)               # blocking stand-in for a bigger model, as in the lecture
        minutes = self.model.predict(pd.DataFrame(rows)[self.features])
        return {"predictions": [round(float(m), 1) for m in minutes], "model_version": self.version,
                "served_by": self.served_by}


api = FastAPI(title="SwiftParcel ETA canary router")


@serve.deployment(ray_actor_options={"num_cpus": CPU_PER_REPLICA})
@serve.ingress(api)
class Router:
    def __init__(self, prod, candidate, weight):
        self.prod = prod
        self.candidate = candidate
        self.weight = weight

    @api.get("/healthz")
    def healthz(self):
        return {"status": "ok", "weight": self.weight}

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: RoutedRequest, x_beta: Optional[str] = Header(default=None)):
        to_candidate = x_beta == "1" or bucket(req.customer_id) < self.weight
        handle = self.candidate if to_candidate else self.prod
        out = await handle.remote([d.model_dump() for d in req.instances])
        return {**out, "arm": "v2" if to_candidate else "v1"}


def build(weight=0.1, extra_work_ms=0.0):
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be between 0 and 1")
    prod = EtaModel.options(name="EtaProd", num_replicas=2).bind(_bundle("v1"), extra_work_ms)
    candidate = EtaModel.options(
        name="EtaCandidate",
        autoscaling_config={"min_replicas": 1, "initial_replicas": 1, "max_replicas": 3,
                            "target_ongoing_requests": 2, "upscale_delay_s": 5,
                            "downscale_delay_s": 60}).bind(_bundle("v2"), extra_work_ms)
    return Router.bind(prod, candidate, weight)


if __name__ == "__main__":
    # keep the app running for manual tests and the smoke test: python partC/eta_ray.py --weight 0.1
    import argparse
    import ray
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", type=float, default=0.1)
    ap.add_argument("--extra-work-ms", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": a.port})
    serve.run(build(a.weight, a.extra_work_ms), name="eta", route_prefix="/")
    print(f"serving on http://127.0.0.1:{a.port}/v1/models/eta:predict (weight {a.weight}), Ctrl+C to stop", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        serve.delete("eta")
        ray.shutdown()
