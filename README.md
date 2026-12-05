# Mini Production ML System: Credit Card Fraud Detection

Real-time fraud scoring on the ULB / Kaggle credit card dataset (284,807 transactions).

## Setup (Python 3.12 or newer)
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/fetch_data.py       # or place creditcard.csv in data/
```

## Train and evaluate
```bash
python -m src.train             # add --tune for the Random Forest search
python -m src.evaluate          # test metrics and plots in reports/
```

## Serve
```bash
uvicorn serving.app:app --port 8000
curl http://127.0.0.1:8000/health
```
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"Time":0,"V1":0,"V2":0,"V3":0,"V4":0,"V5":0,"V6":0,"V7":0,"V8":0,"V9":0,"V10":0,"V11":0,"V12":0,"V13":0,"V14":0,"V15":0,"V16":0,"V17":0,"V18":0,"V19":0,"V20":0,"V21":0,"V22":0,"V23":0,"V24":0,"V25":0,"V26":0,"V27":0,"V28":0,"Amount":149.62}'
```
Interactive docs: http://127.0.0.1:8000/docs

## Benchmark (with the API running, in a second terminal)
```bash
python -m serving.benchmark --requests 500
```

## Test
```bash
pytest -q
```

## Design
- Exact duplicates are removed before a stratified 70/15/15 split (seed 42).
- The scaler is inside the model pipeline and is fitted on training data only.
- Imbalance is handled with class weights and a threshold chosen on validation F1.
- The model with the best validation F1 is exported; test data plays no part in selection.

## Edge cases and fallback
| Situation | Behaviour |
|---|---|
| Missing, null, text, NaN, infinite or unknown field; negative amount | HTTP 422 with field-level errors |
| Extreme but finite numbers | Scored normally |
| Model fails to load or score | `degraded: true`; amounts above the limit go to `review`, others are approved |

The limit is the training 99th percentile of `Amount`, or 1000 if no model loaded.
The fallback favours availability and will miss low-value fraud while degraded.

## Artifacts and data
The trained model files and `creditcard.csv` (Kaggle `mlg-ulb/creditcardfraud`) are not stored
in this repository. `python data/fetch_data.py` gets the data and `python -m src.train` creates
`artifacts/model.joblib` and `artifacts/scaler.joblib`. Run training before starting the API;
without a model it serves in degraded mode. Only load joblib files you created yourself.

## Limitations
The split is random and stratified, not time-ordered. The data covers only two days.
