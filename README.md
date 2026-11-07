# DA3408 AI Operations — Module 4 Assignment 5

**Prabhav Gupta DA24B018**

SwiftParcel ETA service. Two models guess how many minutes a delivery will take. v1 is a simple model and v2 is a better one. This assignment serves them in four ways.

## What each part does

- Part A: a web service made with FastAPI. It checks the input, counts the requests and has tests. It also has a load test.
- Part B: MLflow. It saves both models, decides if v2 is good enough, and compares both models on the same requests.
- Part C: Ray Serve. It sends a small share of customers to v2. Each customer always gets the same model.
- Part D: a smoke test. It checks a running service and says pass or fail.

## Files

- `eta_data.py` — makes the data and the two models, given in the course GitHub repo
- `load_test.py` — the load test program, given in the course GitHub repo
- `requirements.txt` — Python packages
- `partA/eta_app.py` — the web service
- `partA/test_eta_app.py` — tests for the web service
- `partA/mutation_check.py` — breaks a copy of the service in 7 ways, to check that the tests find the mistakes
- `partA/loadtest_results.json` and `partA/loadtest_results_2workers.json` — load test results
- `partB/eta_mlflow.py` — saves the models, the gate and the shadow test
- `partB/test_gate.py` — tests for the gate rule
- `partB/gate_output.txt` and `partB/shadow_output.txt` — results of the gate and the shadow test
- `partC/eta_ray.py` — the Ray Serve canary
- `partC/verify_ray.py` — five checks for the canary
- `partC/verify_output.txt` — the result of the five checks
- `partD/smoke_eta.py` — the smoke test
- `partD/smoke_*.txt` — results of five smoke test runs

## How the code works

Part A:

- The service loads the model one time, when it starts.
- It checks every input: the ranges of the seven values, a batch of 1 to 500 rows, and one more rule. A trip over 150 km with more than 20 stops is not possible, so it gets a 422 error.
- Every answer has an `X-Request-ID` header. The service uses the id from the client, or makes a new one.
- It counts the requests and measures their time. You can read this at `/metrics`. Requests to `/metrics` are not counted.
- If the model fails, the user gets a plain 500 error with only the request id.
- `test_eta_app.py` has 14 test functions, which make 21 test cases. They check a good request, the order of the results, bad input, the long trip rule, the batch limits, the request id, the metrics, the 500 error and the health check.
- `mutation_check.py` breaks a copy of the service in 7 ways, one at a time, and runs the tests each time. Every change must make a test fail.

Part B:

- `eta_mlflow.py` puts each model in an MLflow wrapper that returns `eta_minutes` and `model_version`.
- `register` saves both models as `eta-model`. Version 1 gets the alias `prod` and version 2 gets the alias `candidate`.
- `decide()` is the gate rule. It says yes only when four things are true: the MAE is at least 3 percent better, the p95 time is at most 10 ms, and the rush hour part and the rain part are not more than 5 percent worse than prod.
- `gate` tests both models on fresh data and times 200 single requests. It runs two times, once with the normal limits and once with a stricter limit.
- `shadow` sends the same 200 requests to both servers and compares the answers.

Part C:

- The router gives each customer a number from 0 to 1, made from the customer id with SHA-256. If the number is below the weight, the customer goes to v2. So a customer always gets the same model.
- The header `X-Beta: 1` sends a request to v2.
- Prod has 2 copies. The v2 model starts with 1 copy and can grow to 3. Each copy reserves 0.25 CPU, so the app fits in 2 CPUs.
- `verify_ray.py` checks five things: the share of customers on v2, that customers stay on the same model, that this is also true after a new deploy, that a higher weight never moves a customer back to v1, and that the header works.

Part D:

- `smoke_eta.py` runs 9 checks: health, the model version, the p95 time of 30 requests, that a batch gives the same answers as single requests, that the answers are in a sensible range, that a longer distance is not faster, that more traffic is not faster, and a 422 error for bad input and for an impossible trip.
- The files in `partD` show what happened. v2 passes 9 of 9 checks. v2 with the wrong version fails 1 check. v1 fails the sensible range check, because it gives an ETA of minus 9.7 minutes. The Ray canary passes 9 of 9 with the header, and fails the same range check without it, because the test customer goes to v1.

## Setup

Python 3.10 or newer is needed. I used Python 3.12.

```bash
conda create -n a5 python=3.12 -y
conda activate a5
pip install -r requirements.txt
```

Make the data and the two models:

```bash
python eta_data.py
```

Make the small file that the load test uses:

```bash
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
```

These commands make a `data` folder. The `data` folder is not in the zip. Run every command from the assignment folder.

## Run Part A

service, in its own terminal:

```bash
ETA_MODEL=data/eta_v1.joblib uvicorn --app-dir partA eta_app:app --port 8000
```

tests, in a second terminal:

```bash
pytest partA
```

mutation check:

```bash
python partA/mutation_check.py
```

warm up before the load test:

```bash
python load_test.py --url http://127.0.0.1:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 2
```

load test:

```bash
python load_test.py --url http://127.0.0.1:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_results.json
```

cost of one row with batch size 1:

```bash
python load_test.py --url http://127.0.0.1:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 1
```

cost of one row with batch size 100:

```bash
python load_test.py --url http://127.0.0.1:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 100
```

For two workers, stop the service with Ctrl+C and start it again like this:

```bash
ETA_MODEL=data/eta_v1.joblib uvicorn --app-dir partA eta_app:app --port 8000 --workers 2
```

Then run the warm up and the load test again, with `--out partA/loadtest_results_2workers.json`.

## Run Part B

Part B needs a database for the model registry. Run this line in every terminal that you use for Part B:

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
```

tests:

```bash
pytest partB
```

register both models:

```bash
python partB/eta_mlflow.py register
```

gate:

```bash
python partB/eta_mlflow.py gate | tee partB/gate_output.txt
```

prod server, in its own terminal:

```bash
mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local
```

candidate server, in its own terminal:

```bash
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
```

shadow test, in a third terminal, when both servers are ready:

```bash
python partB/eta_mlflow.py shadow | tee partB/shadow_output.txt
```

## Run Part C

The check starts Ray with 2 CPUs and stops it at the end. It takes one to two minutes.

```bash
python partC/verify_ray.py | tee partC/verify_output.txt
```

To keep the canary running by yourself, in its own terminal:

```bash
python partC/eta_ray.py --weight 0.1
```

It listens on port 8100 until you press Ctrl+C. If Ray is stuck, run this:

```bash
ray stop --force
```

## Run Part D

The smoke test needs a running service. Start one with v2, in its own terminal:

```bash
ETA_MODEL=data/eta_v2.joblib uvicorn --app-dir partA eta_app:app --port 8001
```

smoke test that must pass:

```bash
python partD/smoke_eta.py --url http://127.0.0.1:8001 --expect-version v2
```

smoke test that must fail, because the version is wrong:

```bash
python partD/smoke_eta.py --url http://127.0.0.1:8001 --expect-version v1
```

smoke test of the Ray canary, when it runs on port 8100:

```bash
python partD/smoke_eta.py --url http://127.0.0.1:8100 --expect-version v2 --beta
```

The test runs 9 checks. The exit code is 0 when all checks pass and 1 when one check fails. To see it, type `echo $?` right after the command.

## Run all the tests

```bash
pytest partA partB
```

This runs 32 test cases.

## How to read the results

- `partA/loadtest_results.json` has one line of numbers for each number of clients. The numbers are requests, requests per second and the p50, p95 and p99 times.
- `partB/gate_output.txt` shows the gate for the default limits and for a stricter limit. It ends with `promote: True` or `promote: False`.
- `partB/shadow_output.txt` shows how much the two models differ on the same 200 requests.
- `partC/verify_output.txt` shows the evidence for the five canary checks. It ends with `ALL CHECKS PASSED`.
- `partD/smoke_*.txt` show the nine checks. Each check starts with `[PASS]` or `[FAIL]`.

## Notes

- Start each server in its own terminal. Stop it with Ctrl+C.
- The speed numbers change from run to run, often by 20 to 30 percent.
- The models, `mlflow.db` and `mlruns` are made by the commands above. They are not in the zip.

## AI usage

Claude helped me write the code files, draft this README and the report, and fix errors. I ran every command on my own computer, and the results are from my own runs.

This repo will be made public once the deadline is over.
