"""Drift report: PSI and KS per feature, score drift, fraud-rate drift, and a
simulated shift that proves the detector actually fires."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import ks_2samp

from src.data_pipeline import (ARTIFACT_DIR, DATA_PATH, apply_scaler,
                               load_and_clean, temporal_split)

RAW_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
PSI_WARN, PSI_ALERT = 0.10, 0.25   # conventional PSI bands
# KS is judged on its statistic, not its p-value: with ~40k rows per window
# the p-value is ~0 for even trivial shifts and carries no signal.
KS_ALERT = 0.10


def psi(expected, actual, bins: int = 10) -> float:
    # Bin edges come from the reference (training) data only, so the
    # comparison window never influences its own baseline.
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)  # avoid log(0)
    return float(np.sum((a - e) * np.log(a / e)))


def band(value: float) -> str:
    return "alert" if value >= PSI_ALERT else "warn" if value >= PSI_WARN else "ok"


def run(path: Path, artifact_dir: Path, out: Path) -> dict:
    df, _ = load_and_clean(path)
    train, val, test = temporal_split(df)

    features = []
    for col in RAW_COLS:
        p_val, p_test = psi(train[col], val[col]), psi(train[col], test[col])
        ks = float(ks_2samp(train[col], test[col]).statistic)
        features.append({"feature": col, "psi_val": p_val, "psi_test": p_test,
                         "ks_test": ks, "status": band(max(p_val, p_test))})
    features.sort(key=lambda r: r["psi_test"], reverse=True)

    meta = json.loads((artifact_dir / "model_meta.json").read_text())
    scaler = joblib.load(artifact_dir / "scaler.joblib")
    model = joblib.load(artifact_dir / "model.joblib")

    def scores(part):
        return model.predict_proba(apply_scaler(part[meta["feature_order"]], scaler))[:, 1]

    s_train, s_val, s_test = scores(train), scores(val), scores(test)
    score_drift = {"psi_val": psi(s_train, s_val), "psi_test": psi(s_train, s_test)}

    # Same detector on deliberately shifted data: shows what an alert looks like.
    shifted = test.copy()
    shifted["Amount"] = shifted["Amount"] * 3
    shifted["V14"] = shifted["V14"] - 1.5
    simulated = {"Amount_x3_psi": psi(train["Amount"], shifted["Amount"]),
                 "V14_shift_psi": psi(train["V14"], shifted["V14"]),
                 "score_psi": psi(s_train, scores(shifted))}

    audit = json.loads((artifact_dir / "split_audit.json").read_text())
    report = {
        "thresholds": {"psi_warn": PSI_WARN, "psi_alert": PSI_ALERT, "ks_statistic_alert": KS_ALERT},
        "fraud_rate": {k: audit[f"{k}_fraud_rate"] for k in ("train", "val", "test")},
        "score_drift": score_drift,
        "features": features,
        "features_in_alert": [r["feature"] for r in features if r["status"] == "alert"],
        "features_in_warn": [r["feature"] for r in features if r["status"] == "warn"],
        "simulated_shift": simulated,
    }
    out.mkdir(exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    a = ap.parse_args()
    r = run(a.data, a.artifacts, a.out)
    print("fraud rate:", r["fraud_rate"])
    print("score drift:", {k: round(v, 4) for k, v in r["score_drift"].items()})
    print("alert:", r["features_in_alert"], "| warn:", r["features_in_warn"])
    print("top 8 by PSI (test):")
    for row in r["features"][:8]:
        print(f"  {row['feature']:<8} psi_val={row['psi_val']:.3f} psi_test={row['psi_test']:.3f} "
              f"ks={row['ks_test']:.3f} {row['status']}")
    print("simulated:", {k: round(v, 3) for k, v in r["simulated_shift"].items()})
