"""Empirical profiling: API latency percentiles, concurrent throughput,
batch records/sec and robustness checks. Needs the API running (see README)."""
import argparse
import json
import platform
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import joblib
import numpy as np

from src.data_pipeline import (ARTIFACT_DIR, DATA_PATH, apply_scaler,
                               load_and_clean, temporal_split)

RAW_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def sample_payloads(data_path: Path, n: int, seed: int = 0) -> list[dict]:
    # Real test-period rows, so latency is measured on realistic payloads.
    df, _ = load_and_clean(data_path)
    _, _, test = temporal_split(df)
    return test.sample(n, random_state=seed)[RAW_COLS].to_dict(orient="records")


def summarise(lat_ms: list[float]) -> dict:
    a = np.array(lat_ms)
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()),
            "max_ms": float(a.max())}


def timed_post(client, url, payload):
    t0 = time.perf_counter()
    r = client.post(f"{url}/predict", json=payload)
    return (time.perf_counter() - t0) * 1000, r.status_code


def sequential_latency(client, url, payloads, warmup=50) -> dict:
    # Warm-up is excluded: the first calls pay connection setup and lazy init,
    # which would distort the tail percentiles.
    for p in payloads[:warmup]:
        timed_post(client, url, p)
    results = [timed_post(client, url, p) for p in payloads]
    out = summarise([r[0] for r in results])
    out.update(requests=len(results), errors=sum(r[1] != 200 for r in results))
    return out


def concurrent_load(client, url, payloads, workers=8) -> dict:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda p: timed_post(client, url, p), payloads))
    wall = time.perf_counter() - t0
    out = summarise([r[0] for r in results])
    out.update(workers=workers, requests=len(results), errors=sum(r[1] != 200 for r in results),
               requests_per_sec=len(results) / wall)
    return out


def batch_throughput(data_path: Path, artifact_dir: Path, repeats=5) -> dict:
    meta = json.loads((artifact_dir / "model_meta.json").read_text())
    scaler = joblib.load(artifact_dir / "scaler.joblib")
    model = joblib.load(artifact_dir / "model.joblib")
    df, _ = load_and_clean(data_path)
    _, _, test = temporal_split(df)
    X = test[meta["feature_order"]]
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(apply_scaler(X, scaler))  # vectorised, whole partition at once
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"records": len(X), "median_seconds": med, "records_per_sec": len(X) / med}


def robustness(client, url, base: dict) -> list[dict]:
    def with_(**kw):
        return {**base, **kw}

    missing = {k: v for k, v in base.items() if k != "V7"}
    json_cases = [
        ("valid payload", base, 200),
        ("missing field V7", missing, 422),
        ("null value V3", with_(V3=None), 422),
        ("string Amount", with_(Amount="abc"), 422),
        ("negative Amount", with_(Amount=-5), 422),
        ("Amount beyond sanity bound", with_(Amount=10_000_000), 422),
        ("extreme Amount within bound", with_(Amount=900_000), 200),
        ("extreme PCA value V1=1e6", with_(V1=1e6), 200),
        ("unknown field", with_(extra_col=1), 422),
        ("empty object", {}, 422),
    ]
    raw_cases = [
        ("malformed JSON", b'{"V1": ', 422),
        ("NaN literal", json.dumps(base).replace(str(base["V1"]), "NaN", 1).encode(), 422),
    ]
    rows = []
    for name, body, expected in json_cases:
        code = client.post(f"{url}/predict", json=body).status_code
        rows.append({"case": name, "expected": expected, "actual": code, "pass": code == expected})
    for name, raw, expected in raw_cases:
        code = client.post(f"{url}/predict", content=raw,
                           headers={"Content-Type": "application/json"}).status_code
        rows.append({"case": name, "expected": expected, "actual": code, "pass": code == expected})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()

    client = httpx.Client(timeout=10.0)
    try:
        client.get(f"{args.url}/health").raise_for_status()
    except Exception as exc:
        raise SystemExit(f"API not reachable at {args.url} ({exc}). "
                         "Start it with: uvicorn src.serving.app:app --port 8000")

    payloads = sample_payloads(args.data, args.n)
    report = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "api_sequential": sequential_latency(client, args.url, payloads),
        "api_concurrent": concurrent_load(client, args.url, payloads),
        "batch": batch_throughput(args.data, args.artifacts),
        "robustness": robustness(client, args.url, payloads[0]),
    }
    args.out.mkdir(exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
