"""Release-gate smoke test (Part D). Exit code 0 means every check passed, 1 means at least one failed.

    python partD/smoke_eta.py --url http://127.0.0.1:8000 --expect-version v1 --max-p95-ms 80

Works against the Part A service and the Part C Ray router. It sends a customer_id, which Part A
ignores and Part C needs. --beta adds the header X-Beta: 1, so the Ray router answers with the candidate.
Idea taken from the lecture's smoke_test.py: health, version, latency, a 422, then model-sanity checks.
"""
import argparse
import math
import sys
import time

import numpy as np
import requests

BASE_ROW = {"distance_km": 20.0, "n_stops": 6, "hour": 14, "weekday": 2,
            "traffic_index": 0.4, "rain": 0, "weight_kg": 8.0}


def row(**overrides):
    return {**BASE_ROW, **overrides}


class Smoke:
    def __init__(self, url, headers, timeout=5.0):
        base = url.rstrip("/")
        self.base = base.split("/v1/models/")[0] if "/v1/models/" in base else base
        self.predict_url = f"{self.base}/v1/models/eta:predict"
        self.s = requests.Session()
        self.s.headers.update(headers)
        self.timeout = timeout
        self.results = []

    def post(self, rows):
        return self.s.post(self.predict_url, json={"customer_id": "smoke-test", "instances": rows},
                           timeout=self.timeout)

    def predict(self, rows):
        r = self.post(rows)
        r.raise_for_status()
        return r.json()

    def check(self, name, fn):
        try:
            ok, detail = fn()
        except Exception as e:                       # a crash or timeout counts as a failed check
            ok, detail = False, f"{type(e).__name__}: {e}"
        self.results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base URL of the service, e.g. http://127.0.0.1:8000")
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--n", type=int, default=30, help="single-row requests for the latency check")
    ap.add_argument("--beta", action="store_true", help="send X-Beta: 1 (Ray router: force the candidate)")
    a = ap.parse_args()
    t = Smoke(a.url, {"X-Beta": "1"} if a.beta else {})
    print(f"Smoke test of {t.predict_url}, expecting version {a.expect_version}, p95 <= {a.max_p95_ms} ms")

    def health():
        r = t.s.get(f"{t.base}/healthz", timeout=t.timeout)
        return r.status_code == 200 and r.json().get("status") == "ok", f"HTTP {r.status_code} {r.text[:80]}"

    def version():
        got = t.predict([row()])["model_version"]
        return got == a.expect_version, f"model_version {got}"

    def latency():
        times = []
        for i in range(a.n):
            t0 = time.perf_counter()
            r = t.post([row(hour=i % 24)])
            times.append((time.perf_counter() - t0) * 1000)
            if r.status_code != 200:
                return False, f"request {i} returned HTTP {r.status_code}"
        p95 = float(np.percentile(times, 95))
        return p95 <= a.max_p95_ms, f"{a.n} requests, p95 {p95:.1f} ms"

    def batch_consistency():
        rows = [row(distance_km=d) for d in (5, 40, 15, 90, 25)]
        batch = t.predict(rows)["predictions"]
        single = [t.predict([r])["predictions"][0] for r in rows]
        return batch == single, f"batch {batch} vs one by one {single}"

    def plausible():
        rows = [row(distance_km=d, n_stops=n, hour=h, traffic_index=tr)
                for d in (3, 25, 120) for n in (1, 12) for h in (3, 8) for tr in (0.0, 0.9)]
        preds = t.predict(rows)["predictions"]
        ok = len(preds) == len(rows) and all(math.isfinite(p) and 0 < p < 1000 for p in preds)
        return ok, f"{len(preds)} predictions between {min(preds)} and {max(preds)} min"

    def distance_monotone():
        preds = t.predict([row(distance_km=d) for d in (2, 10, 30, 60, 120)])["predictions"]
        return all(b >= a for a, b in zip(preds, preds[1:])), f"2 to 120 km gives {preds}"

    def traffic_monotone():
        preds = t.predict([row(hour=8, traffic_index=x) for x in (0.0, 0.5, 1.0)])["predictions"]
        return all(b >= a for a, b in zip(preds, preds[1:])), f"traffic 0, 0.5, 1 gives {preds}"

    def invalid_is_422():
        r = t.post([row(n_stops=0)])
        return r.status_code == 422, f"n_stops=0 returned HTTP {r.status_code}"

    def infeasible_is_422():
        r = t.post([row(distance_km=200, n_stops=30)])
        return r.status_code == 422 and "infeasible" in r.text, f"200 km with 30 stops returned HTTP {r.status_code}"

    t.check("health", health)
    t.check("model version", version)
    t.check("latency", latency)
    t.check("batch equals one-by-one", batch_consistency)
    t.check("sanity: plausible range", plausible)
    t.check("sanity: longer distance is not faster", distance_monotone)
    t.check("sanity: more traffic is not faster", traffic_monotone)
    t.check("invalid input returns 422", invalid_is_422)
    t.check("infeasible delivery returns 422", infeasible_is_422)
    passed = sum(t.results)
    print(f"{passed}/{len(t.results)} checks passed -> {'PASS' if passed == len(t.results) else 'FAIL'}")
    return 0 if passed == len(t.results) else 1


if __name__ == "__main__":
    sys.exit(main())
