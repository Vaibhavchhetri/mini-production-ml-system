# Mini Production ML System: Credit Card Fraud Detection

End-to-end fraud scoring system: leak-free temporal split, class-weighted
LightGBM with a logistic-regression baseline, a validated FastAPI service,
latency/throughput profiling and a PSI/KS drift monitor.

Data: [Kaggle mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284,807 transactions, 0.17% fraud). Python 3.11.

## Setup (Windows PowerShell; use `source .venv/bin/activate` on macOS/Linux)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run order (always from the project root)

```powershell
python -m src.fetch_data       # downloads data/creditcard.csv via kagglehub (needs internet)
python -m src.train            # fits models, picks thresholds on validation, writes artifacts/
python -m src.evaluate         # one-shot test report -> reports/test_metrics.json, test_report.png
python -m src.monitor          # drift report -> reports/drift_report.json
python -m pytest -q tests      # API contract and fallback tests
```

If the Kaggle download is blocked, place `creditcard.csv` in `data/` manually.
Do not rerun `train` after benchmarking; the benchmark describes the saved model.

## Serve and benchmark

```powershell
uvicorn src.serving.app:app --port 8000          # terminal 1
python -m src.serving.benchmark                  # terminal 2 -> reports/benchmark.json
```

Example request (`curl.exe`, since `curl` is an alias in PowerShell):

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@examples/sample_request.json"
curl.exe http://127.0.0.1:8000/health
```

Interactive docs: http://127.0.0.1:8000/docs

## Design notes

- **Split:** duplicates removed, rows sorted by `Time`, 70/15/15 chronological cut.
  Thresholds and hyperparameters are chosen on validation; the test set is used once.
- **Leakage safeguards:** the `Amount` scaler is fitted on train only and reused,
  unchanged, by validation, test and the API. `Time` is used for ordering and
  dropped from the features.
- **Imbalance:** class-weighted loss (`scale_pos_weight`) and a cost-based
  threshold (missed fraud = 20x a false alarm); no oversampling.
- **Failure handling:** invalid payloads get HTTP 422; if scoring fails the API
  returns the training fraud rate with `fallback_used: true` and never flags fraud;
  `/health` returns 503 if the model could not be loaded.

## Layout

```
src/            data_pipeline.py  fetch_data.py  train.py  evaluate.py  monitor.py
src/serving/    app.py  schemas.py  benchmark.py
tests/          test_api.py
artifacts/      scaler, models, thresholds (generated)
reports/        metrics, figures, benchmark and drift reports (generated)
examples/       sample_request.json
```
