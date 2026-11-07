"""Deploy eta_ray on a 2-CPU Ray and check the sticky canary. Run from the project root:
    python partC/verify_ray.py | tee partC/verify_output.txt
"""
import time

import ray
import requests
from ray import serve

import eta_ray

BASE = "http://127.0.0.1:8100"
URL = f"{BASE}/v1/models/eta:predict"
APP = "eta"
ROW = {"distance_km": 18.0, "n_stops": 5, "hour": 8, "weekday": 1,
       "traffic_index": 0.4, "rain": 0, "weight_kg": 6.0}


def deploy(weight):
    serve.run(eta_ray.build(weight=weight), name=APP, route_prefix="/")
    for _ in range(120):
        try:
            if requests.get(f"{BASE}/healthz", timeout=2).json().get("weight") == weight:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("app did not become ready")


def call(session, cid, headers=None):
    r = session.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=headers, timeout=30)
    r.raise_for_status()
    body = r.json()
    return body["arm"], body["model_version"], body["served_by"]


def arms(session, ids, served=None):
    out = {}
    for cid in ids:
        arm, _, who = call(session, cid)
        out[cid] = arm
        if served is not None:
            served.setdefault(arm, set()).add(who)
    return out


def replicas():
    deps = serve.status().applications[APP].deployments
    return {name: dict(d.replica_states) for name, d in deps.items()}


def main():
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": 8100})
    s = requests.Session()
    ids = [f"customer-{i:04d}" for i in range(1000)]

    deploy(0.2)
    print(f"Ray cluster CPUs: {ray.cluster_resources().get('CPU')}")
    print(f"replicas after deploy: {replicas()}")
    reserved = ray.cluster_resources()["CPU"] - ray.available_resources().get("CPU", 0.0)
    print(f"CPUs reserved by replicas: {reserved:.2f} of 2 "
          f"(at most {6 * eta_ray.CPU_PER_REPLICA:.2f} with 3 candidate replicas)")

    served_first = {}
    first = arms(s, ids, served_first)
    share = sum(a == "v2" for a in first.values()) / len(ids)
    print(f"\n(a) {len(ids)} customers, weight 0.2: {sum(a == 'v2' for a in first.values())} on v2, share {share:.3f} "
          f"(one standard error is {(0.2 * 0.8 / len(ids)) ** 0.5:.3f})")
    assert abs(share - 0.2) <= 0.04, share
    print("    PASS: share within 0.2 +/- 0.04")

    sample = ids[:200]
    second = arms(s, sample)
    changed = [c for c in sample if second[c] != first[c]]
    print(f"\n(b) second call for {len(sample)} customers: {len(changed)} changed arm")
    assert not changed, changed[:5]
    print("    PASS: every customer got the same arm again")

    serve.delete(APP)
    time.sleep(3)
    deploy(0.2)
    served_third = {}
    third = arms(s, sample, served_third)
    changed = [c for c in sample if third[c] != first[c]]
    print(f"\n(c) after deleting and redeploying the identical app: {len(changed)} of {len(sample)} changed arm")
    print(f"    v1 replicas before {sorted(served_first['v1'])}")
    print(f"    v1 replicas after  {sorted(served_third['v1'])}")
    assert not changed, changed[:5]
    assert not served_first["v1"] & served_third["v1"], "the replicas were not replaced"
    print("    PASS: new replicas, same assignment")

    deploy(0.5)
    after = arms(s, ids)
    moved_back = [c for c in ids if first[c] == "v2" and after[c] == "v1"]
    moved_up = [c for c in ids if first[c] == "v1" and after[c] == "v2"]
    new_share = sum(a == "v2" for a in after.values()) / len(ids)
    print(f"\n(d) weight 0.2 -> 0.5: share now {new_share:.3f}, {len(moved_up)} moved v1 -> v2, "
          f"{len(moved_back)} moved v2 -> v1")
    assert not moved_back, moved_back[:5]
    print("    PASS: nobody on the candidate went back to prod")

    on_prod = [c for c in ids if after[c] == "v1"][:50]
    forced = [call(s, c, headers={"X-Beta": "1"}) for c in on_prod]
    print(f"\n(e) X-Beta: 1 for {len(on_prod)} customers normally on v1: "
          f"{sum(a == 'v2' for a, _, _ in forced)} answered by arm v2, versions {sorted({v for _, v, _ in forced})}")
    assert len(on_prod) == 50 and all(a == "v2" and v == "v2" for a, v, _ in forced)
    unforced = [call(s, c)[0] for c in on_prod]
    assert all(a == "v1" for a in unforced)
    print("    PASS: header override forces the candidate, and only for that request")

    print("\nALL CHECKS PASSED", flush=True)
    serve.delete(APP)
    time.sleep(2)
    ray.shutdown()


if __name__ == "__main__":
    main()
