"""MLflow registry, promotion gate and shadow comparison for the ETA models (Part B).

Run from the project root. The Registry needs a database, so set this in every shell:
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    python partB/eta_mlflow.py register
    python partB/eta_mlflow.py gate
    mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
    python partB/eta_mlflow.py shadow

The pyfunc wrapper follows the lecture's ChurnPyfunc pattern.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

MODEL_NAME = "eta-model"
ROOT = Path(__file__).resolve().parent.parent
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
EPS = 1e-9   # so that a value exactly on a threshold is treated as on it, despite float rounding


class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a joblib bundle and returns eta_minutes and model_version."""

    def load_context(self, context):
        import joblib
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.features = bundle["feature_columns"]
        self.version = bundle["version"]

    def predict(self, context, model_input, params=None):
        X = model_input[self.features].astype("float64")
        minutes = np.round(self.model.predict(X), 1)
        return pd.DataFrame({"eta_minutes": minutes, "model_version": self.version})


def _eta_data():
    try:
        import eta_data
    except ImportError:
        sys.path.insert(0, str(ROOT))
        import eta_data
    return eta_data


def _tracking():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return mlflow.MlflowClient()


def _bundle_path(version):
    p = Path(f"data/eta_{version}.joblib")
    return p if p.exists() else ROOT / p


def register():
    """Log both bundles as pyfunc models, register them as eta-model and set the aliases."""
    import joblib
    import sklearn
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema

    client = _tracking()
    eta_data = _eta_data()
    features = eta_data.FEATURES
    signature = ModelSignature(
        inputs=Schema([ColSpec("double", f) for f in features]),
        outputs=Schema([ColSpec("double", "eta_minutes"), ColSpec("string", "model_version")]))
    example = eta_data.make_data(2, seed=5)[features].astype("float64")
    requirements = [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
                    f"pandas=={pd.__version__}", f"numpy=={np.__version__}",
                    f"joblib=={joblib.__version__}"]
    registered = {}
    for version, alias in (("v1", "prod"), ("v2", "candidate")):
        path = _bundle_path(version)
        with mlflow.start_run(run_name=f"eta-{version}"):
            mlflow.log_params({"bundle_version": version,
                               "model_class": type(joblib.load(path)["model"]).__name__})
            info = mlflow.pyfunc.log_model(
                name="model", python_model=EtaPyfunc(), artifacts={"bundle": str(path)},
                signature=signature, input_example=example, pip_requirements=requirements,
                code_paths=[__file__], registered_model_name=MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, alias, info.registered_model_version)
        registered[version] = {"version": int(info.registered_model_version), "alias": alias}
    print_registry(client)
    return registered


def print_registry(client=None):
    client = client or _tracking()
    aliases = client.get_registered_model(MODEL_NAME).aliases
    by_version = {}
    for alias, version in aliases.items():
        by_version.setdefault(str(version), []).append(alias)
    print(f"Registered model {MODEL_NAME}")
    print(f"{'version':>7}  {'alias':<10}  run_id")
    for mv in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        print(f"{mv.version:>7}  {', '.join(by_version.get(str(mv.version), [])) or '-':<10}  {mv.run_id}")


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure promotion rule. prod and cand are dicts with mae, mae_rush, mae_rain and p95_ms.
    Slice regression is relative: the candidate's slice MAE may be at most (1 + max) times prod's."""
    gain = (prod["mae"] - cand["mae"]) / prod["mae"] if prod["mae"] > 0 else float("-inf")
    criteria = {
        "mae_gain": bool(gain >= min_rel_gain - EPS),
        "p95_latency": bool(cand["p95_ms"] <= max_p95_ms + EPS),
        "rush_slice": bool(cand["mae_rush"] <= prod["mae_rush"] * (1 + max_slice_regression) + EPS),
        "rain_slice": bool(cand["mae_rain"] <= prod["mae_rain"] * (1 + max_slice_regression) + EPS),
    }
    return {"criteria": criteria, "promote": all(criteria.values())}


def evaluate(model, fresh, features, n_timing=200):
    """MAE overall and on the rush-hour and rain slices, plus p95 of single-row predictions."""
    X = fresh[features].astype("float64")                # the signature declares doubles
    pred = model.predict(X)["eta_minutes"].to_numpy()
    err = np.abs(pred - fresh["eta_minutes"].to_numpy())
    rush = fresh["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (fresh["rain"] == 1).to_numpy()
    for i in range(10):                                   # warm-up, not timed
        model.predict(X.iloc[[i]])
    times = []
    for i in range(n_timing):
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        model.predict(row)
        times.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()),
            "mae_rain": float(err[rain].mean()), "p95_ms": float(np.percentile(times, 95))}


def promotion_gate(**thresholds):
    """Evaluate prod and candidate on fresh data and apply decide()."""
    _tracking()
    eta_data = _eta_data()
    fresh = eta_data.make_data(2000, seed=99)
    prod = evaluate(mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod"), fresh, eta_data.FEATURES)
    cand = evaluate(mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@candidate"), fresh, eta_data.FEATURES)
    return {"prod": prod, "candidate": cand, **decide(prod, cand, **thresholds)}


def print_gate(result, thresholds):
    print(f"Thresholds: {thresholds or 'defaults (min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05)'}")
    print(f"{'metric':<10} {'prod':>9} {'candidate':>10}")
    for k in ("mae", "mae_rush", "mae_rain", "p95_ms"):
        print(f"{k:<10} {result['prod'][k]:>9.3f} {result['candidate'][k]:>10.3f}")
    gain = (result["prod"]["mae"] - result["candidate"]["mae"]) / result["prod"]["mae"]
    print(f"relative MAE gain: {gain:.3f}")
    print(f"criteria: {result['criteria']}")
    print(f"promote: {result['promote']}\n")


def shadow(prod_url="http://127.0.0.1:5101/invocations", cand_url="http://127.0.0.1:5102/invocations", n=200):
    """Send the same n single-row requests to both servers and compare."""
    import requests
    eta_data = _eta_data()
    fresh_path = Path("data/eta_fresh.csv")
    rows = pd.read_csv(fresh_path if fresh_path.exists() else ROOT / fresh_path)[eta_data.FEATURES].astype("float64")
    rows = rows.head(n).to_dict(orient="records")
    sessions = {"prod": requests.Session(), "candidate": requests.Session()}
    urls = {"prod": prod_url, "candidate": cand_url}
    for name in urls:                                     # warm-up, not counted
        sessions[name].post(urls[name], json={"dataframe_records": rows[:1]}, timeout=30).raise_for_status()
    preds = {"prod": [], "candidate": []}
    latency = {"prod": [], "candidate": []}
    versions = {"prod": set(), "candidate": set()}
    for row in rows:
        for name in urls:
            t0 = time.perf_counter()
            r = sessions[name].post(urls[name], json={"dataframe_records": [row]}, timeout=30)
            latency[name].append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            out = r.json()["predictions"][0]
            preds[name].append(out["eta_minutes"])
            versions[name].add(out["model_version"])
    diff = np.abs(np.array(preds["prod"]) - np.array(preds["candidate"]))
    result = {"requests": n, "mean_abs_diff_min": float(diff.mean()),
              "pct_diff_over_10_min": float((diff > 10).mean() * 100),
              "p95_ms_prod": float(np.percentile(latency["prod"], 95)),
              "p95_ms_candidate": float(np.percentile(latency["candidate"], 95)),
              "versions_prod": sorted(versions["prod"]), "versions_candidate": sorted(versions["candidate"])}
    print(f"Shadow comparison on {n} identical single-row requests from data/eta_fresh.csv")
    print(f"prod      {prod_url}  model_version {result['versions_prod']}  p95 {result['p95_ms_prod']:.1f} ms")
    print(f"candidate {cand_url}  model_version {result['versions_candidate']}  p95 {result['p95_ms_candidate']:.1f} ms")
    print(f"mean absolute difference: {result['mean_abs_diff_min']:.2f} min")
    print(f"requests differing by more than 10 min: {result['pct_diff_over_10_min']:.1f} %")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    sub.add_parser("registry")
    sub.add_parser("gate")
    sh = sub.add_parser("shadow")
    sh.add_argument("--prod-url", default="http://127.0.0.1:5101/invocations")
    sh.add_argument("--cand-url", default="http://127.0.0.1:5102/invocations")
    sh.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    elif a.cmd == "registry":
        print_registry()
    elif a.cmd == "gate":
        for t in ({}, {"min_rel_gain": 0.60}):
            print_gate(promotion_gate(**t), t)
    else:
        shadow(a.prod_url, a.cand_url, a.n)
