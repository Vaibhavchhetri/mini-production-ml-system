"""Fit the baseline and LightGBM, pick thresholds on validation, export artifacts."""
import itertools
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.data_pipeline import ARTIFACT_DIR, DATA_PATH, build_datasets
from src.evaluate import COST_FN, COST_FP, metrics, select_threshold

SEED = 42
NUM_LEAVES = [7, 15]


def fit_lgbm(X_tr, y_tr, X_val, y_val, weight: float, num_leaves: int):
    model = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=num_leaves,
        min_child_samples=50, reg_lambda=5.0,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        scale_pos_weight=weight, random_state=SEED, n_jobs=-1, verbose=-1,
        # Only PR-AUC is tracked. With the default logloss also active, the
        # weighted training makes validation logloss worsen almost immediately
        # and stops boosting long before PR-AUC has converged.
        metric="average_precision",
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
    return model


def train(path: Path = DATA_PATH, artifact_dir: Path = ARTIFACT_DIR) -> dict:
    parts, audit = build_datasets(path, artifact_dir)
    X_tr, y_tr = parts["train"]
    X_val, y_val = parts["val"]

    n_pos = int(y_tr.sum())
    full_weight = (len(y_tr) - n_pos) / n_pos

    baseline = LogisticRegression(class_weight="balanced", max_iter=1000,
                                  random_state=SEED).fit(X_tr, y_tr)

    # Small grid on validation only. The full class ratio (~540x) can make a
    # tree ensemble chase the few positives, so milder weights are included.
    weights = {"none": 1.0, "sqrt": float(np.sqrt(full_weight)), "full": full_weight}
    tuning, best = [], None
    for (wname, w), leaves in itertools.product(weights.items(), NUM_LEAVES):
        m = fit_lgbm(X_tr, y_tr, X_val, y_val, w, leaves)
        ap = float(average_precision_score(y_val, m.predict_proba(X_val)[:, 1]))
        tuning.append({"weight": wname, "scale_pos_weight": w, "num_leaves": leaves,
                       "val_pr_auc": ap, "best_iteration": int(m.best_iteration_ or 0)})
        if best is None or ap > best[0]:
            best = (ap, m, w, leaves)
    _, model, spw, leaves = best

    p_base = baseline.predict_proba(X_val)[:, 1]
    p_gbm = model.predict_proba(X_val)[:, 1]
    t_base, t_gbm = select_threshold(y_val, p_base), select_threshold(y_val, p_gbm)

    val_report = {"baseline_logreg": metrics(y_val, p_base, t_base),
                  "lightgbm": metrics(y_val, p_gbm, t_gbm),
                  "lightgbm_tuning": tuning}

    artifact_dir.mkdir(exist_ok=True)
    joblib.dump(baseline, artifact_dir / "baseline.joblib")
    joblib.dump(model, artifact_dir / "model.joblib")
    meta = {
        "threshold": t_gbm,
        "baseline_threshold": t_base,
        # Serving falls back to this prior if scoring ever fails.
        "train_fraud_rate": audit["train_fraud_rate"],
        "scale_pos_weight": spw, "num_leaves": leaves,
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "cost_fn": COST_FN, "cost_fp": COST_FP,
        "feature_order": list(X_tr.columns),
    }
    (artifact_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (artifact_dir / "val_metrics.json").write_text(json.dumps(val_report, indent=2))
    return val_report


if __name__ == "__main__":
    report = train()
    for row in report["lightgbm_tuning"]:
        print(row)
    print(json.dumps({k: v for k, v in report.items() if k != "lightgbm_tuning"}, indent=2))
