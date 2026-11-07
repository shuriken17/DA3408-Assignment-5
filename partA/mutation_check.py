"""Checks that the Part A tests fail when the app is broken.

Run from the project root: python partA/mutation_check.py
It works on a temporary copy, so partA/eta_app.py is never changed.
"""
import os, shutil, subprocess, sys, tempfile

SRC = open("partA/eta_app.py").read()
MUTATIONS = [
    ("cross-field rule removed", "if self.distance_km > 150 and self.n_stops > 20:", "if False:"),
    ("batch limit raised to 1000", "max_length=500", "max_length=1000"),
    ("request id not echoed", 'request.headers.get("x-request-id") or ', ""),
    ("predictions not rounded", "round(float(m), 1)", "float(m)"),
    ("/metrics counted as traffic", 'if request.url.path != "/metrics":', "if True:"),
    ("500 leaks the exception type", 'return JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)\n    return',
     'return JSONResponse({"error": "internal_error", "request_id": rid, "why": "RuntimeError"}, status_code=500)\n    return'),
    ("output order reversed", "[round(float(m), 1) for m in minutes]", "[round(float(m), 1) for m in minutes][::-1]"),
]

work = tempfile.mkdtemp()
shutil.copytree("data", os.path.join(work, "data"))
shutil.copytree("partA", os.path.join(work, "partA"), ignore=shutil.ignore_patterns("__pycache__"))
target = os.path.join(work, "partA", "eta_app.py")

def run_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "partA", "-q", "-p", "no:warnings"],
                       cwd=work, capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if " passed" in l or " failed" in l][-1]
    return r.returncode, last

code, last = run_tests()
print(f"unchanged app: {last}")
assert code == 0, "the tests must pass on the unchanged app"
caught = 0
for name, old, new in MUTATIONS:
    assert SRC.count(old) >= 1, f"pattern not found for: {name}"
    open(target, "w").write(SRC.replace(old, new, 1))
    code, last = run_tests()
    caught += code != 0
    print(f"{name:32s} -> {'tests FAILED (bug caught)' if code else 'tests passed (bug MISSED)'}: {last}")
shutil.rmtree(work)
print(f"{caught} of {len(MUTATIONS)} deliberate bugs caught")
