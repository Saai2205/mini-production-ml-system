"""Latency profiling of a running API, plus in-process batch throughput.

Start the API first, then:  python -m serving.benchmark --requests 500
"""
import argparse
import json
import time

import joblib
import numpy as np
import requests

from src.data_pipeline import DATA_PATH, FEATURES, ROOT, clean, load_data, split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--requests", type=int, default=500)
    p.add_argument("--data", default=str(DATA_PATH))
    args = p.parse_args()

    X_test, _ = split(clean(load_data(args.data)))["test"]
    payloads = X_test[FEATURES].head(args.requests).to_dict(orient="records")
    session = requests.Session()
    health = session.get(f"{args.url}/health", timeout=10).json()
    if not health["model_loaded"]:
        raise SystemExit("API is in degraded mode; train the model and restart it.")
    for body in payloads[:10]:  # warm-up
        session.post(f"{args.url}/predict", json=body, timeout=10)

    latencies, errors = [], 0
    started = time.perf_counter()
    for i in range(args.requests):
        t0 = time.perf_counter()
        r = session.post(f"{args.url}/predict", json=payloads[i % len(payloads)], timeout=10)
        latencies.append((time.perf_counter() - t0) * 1000)
        errors += r.status_code != 200 or r.json()["degraded"]
    elapsed = time.perf_counter() - started

    pipeline = joblib.load(ROOT / "artifacts" / "model.joblib")["pipeline"]
    t0 = time.perf_counter()
    pipeline.predict_proba(X_test)
    batch_rate = len(X_test) / (time.perf_counter() - t0)

    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    report = {"requests": args.requests, "errors": int(errors),
              "p50_ms": round(float(p50), 2), "p95_ms": round(float(p95), 2),
              "p99_ms": round(float(p99), 2),
              "api_requests_per_sec": round(args.requests / elapsed, 1),
              "batch_records_per_sec": round(batch_rate, 1)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
