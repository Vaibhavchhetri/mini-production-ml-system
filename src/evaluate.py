"""Metrics, cost-based threshold selection and the one-shot test-set report."""
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)

matplotlib.use("Agg")  # no display needed; figures are written to disk
import matplotlib.pyplot as plt  # noqa: E402

REPORT_DIR = Path("reports")
# Assumption, stated in the report: missing a fraud costs far more than a
# manual review of a legitimate transaction. Change here and rerun to see
# how the operating point moves.
COST_FN, COST_FP = 20.0, 1.0
MIN_PRECISION = 0.90


def recall_at_precision(y, p, min_precision=MIN_PRECISION) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def select_threshold(y, p, c_fn=COST_FN, c_fp=COST_FP) -> float:
    # Derive tp/fp/fn from the PR curve instead of looping over thresholds;
    # the last PR point has no threshold, so it is dropped.
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    n_pos = float(np.sum(y))
    tp = rec * n_pos
    fp = np.where(prec > 0, tp / np.maximum(prec, 1e-12) - tp, 0.0)
    fn = n_pos - tp
    return float(thr[np.argmin(fn * c_fn + fp * c_fp)])


def metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        f"recall_at_precision_{MIN_PRECISION:.2f}": recall_at_precision(y, p),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "expected_cost": float(fn * COST_FN + fp * COST_FP),
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "prevalence_pr_auc_floor": float(y.mean()),
    }


def bootstrap_pr_auc(y, p, n=300, seed=0) -> tuple[float, float]:
    # With only ~50 test positives a single PR-AUC is noisy, so report an interval.
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def plot_report(y, probs: dict, thresholds: dict, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, p in probs.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax[0].plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax[0].axhline(np.mean(y), ls="--", c="grey", label="no-skill (prevalence)")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    ax[0].legend()
    main = list(probs)[-1]
    cm = confusion_matrix(y, (probs[main] >= thresholds[main]).astype(int), labels=[0, 1])
    ax[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, f"{v:,}", ha="center", va="center")
    ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["legit", "fraud"],
              yticklabels=["legit", "fraud"], xlabel="Predicted", ylabel="Actual",
              title=f"{main} confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_test_report(path=None, artifact_dir=Path("artifacts"), report_dir=REPORT_DIR):
    from src.data_pipeline import DATA_PATH, build_datasets

    # Test data is touched here and only here; thresholds come from validation.
    parts, _ = build_datasets(path or DATA_PATH, artifact_dir, save=False)
    X_te, y_te = parts["test"]
    meta = json.loads((artifact_dir / "model_meta.json").read_text())
    models = {"baseline_logreg": joblib.load(artifact_dir / "baseline.joblib"),
              "lightgbm": joblib.load(artifact_dir / "model.joblib")}
    thr = {"baseline_logreg": meta["baseline_threshold"], "lightgbm": meta["threshold"]}

    probs = {k: m.predict_proba(X_te)[:, 1] for k, m in models.items()}
    out = {k: metrics(y_te, probs[k], thr[k]) for k in models}
    lo, hi = bootstrap_pr_auc(y_te, probs["lightgbm"])
    out["lightgbm"]["pr_auc_ci95"] = [lo, hi]

    report_dir.mkdir(exist_ok=True)
    (report_dir / "test_metrics.json").write_text(json.dumps(out, indent=2))
    plot_report(y_te, probs, thr, report_dir / "test_report.png")
    return out


if __name__ == "__main__":
    print(json.dumps(run_test_report(), indent=2))
