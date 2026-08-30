import json
import subprocess
import sys
import time
import urllib.request
from urllib.error import URLError

PORT = 8049
BASE = f"http://127.0.0.1:{PORT}"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=3) as r:
        return json.loads(r.read().decode())


def post(path):
    req = urllib.request.Request(BASE + path, method="POST")
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read().decode())


proc = subprocess.Popen([
    sys.executable, "-m", "uvicorn", "backend.main:app",
    "--host", "127.0.0.1", "--port", str(PORT)
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

try:
    for _ in range(150):
        try:
            get("/api/snapshot")
            break
        except URLError:
            time.sleep(0.2)
    else:
        raise RuntimeError("server did not start")

    normal = get("/api/snapshot")
    assert normal["line"]["stations"] == 42

    demo = post("/api/scenario/demo")
    assert demo["mode"] == "demo"
    h = get("/api/horizon")
    assert h["station_id"] == 29
    assert len(h["points"]) >= 6
    assert len(h["downstream"]) >= 2
    assert h["counterfactual"]["label"]

    post("/api/scenario/sensor_gap")
    gap = get("/api/horizon")
    assert gap["abstain"] is True
    assert gap["confidence"] <= 60

    post("/api/scenario/normal")
    val = get("/api/validation")
    assert 0 < val["metrics"]["precision"] < 1
    assert 0 < val["metrics"]["recall"] < 1
    biz = get("/api/business-case")
    assert biz["outputs"]["estimated_payback_months"] > 0

    print("FlowTwin smoke test: PASS")
    print("- 42-station snapshot: PASS")
    print("- deterministic demo source ST29: PASS")
    print("- ripple forecast + counterfactual: PASS")
    print("- sensor-gap abstention: PASS")
    print("- validation + business case endpoints: PASS")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
