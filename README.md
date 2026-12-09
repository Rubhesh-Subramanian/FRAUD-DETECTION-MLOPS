# Fraud Detection: from notebook to production

![CI](https://github.com/USERNAME/fraud-detection-mlops/actions/workflows/ci.yml/badge.svg)

A card-fraud model taken all the way to a deployable service. It trains and compares models, picks an alert threshold by **pounds saved** rather than accuracy, serves predictions through a validated API in Docker, and monitors for data drift.

**Stack:** Python · scikit-learn · FastAPI · Pydantic · Docker · MLflow (optional) · pytest · GitHub Actions
**Data:** [Credit Card Fraud dataset](https://www.openml.org/d/1597) (284,807 transactions, 0.17% fraud), via OpenML

## Decisions that matter
| Decision | Why |
|---|---|
| **PR-AUC, not accuracy** | With 0.17% fraud, predicting "never fraud" scores 99.8% accuracy and catches nothing. PR-AUC measures how well the model ranks the rare positives. |
| **Time-based split** | Training on earlier transactions and testing on later ones matches production. A random split leaks future patterns and overstates performance. |
| **Separate validation period** | Model choice and threshold are tuned on validation. The test period is touched once. |
| **Cost-based threshold** | Each alert costs £5 of analyst time; each missed fraud costs its amount. The threshold minimises the total, and the assumptions are explicit constants that can be challenged. |
| **Drift monitoring** | The Population Stability Index (PSI) compares live feature distributions with the training data and flags features above 0.25. |

## Results
On a synthetic run (CI), the metrics are written to `artifacts/metrics.json`:

| | Value |
|---|---|
| Selected model | logistic regression (best validation PR-AUC of 3 candidates) |
| Test PR-AUC | 0.83 |
| Recall at 80% precision | 0.79 |
| Frauds caught | 41 of 52, from 59 alerts |
| Cost without model → with model | £5,816 → £1,192 |

To train on the real dataset, run `python -m fraud.train --data openml`, then replace this table with your numbers.

## Run it
```bash
pip install -e ".[dev]"
python -m fraud.train --data openml        # or --data synthetic for a quick run
uvicorn fraud.serve:app --port 8000
```
```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/score -H "Content-Type: application/json" -d @examples/transaction.json
# {"fraud_probability": 0.0012, "alert": false, "threshold": 0.42, "model_version": "20261209..."}
```
Docker:
```bash
python -m fraud.train --data synthetic && docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

## API
| Endpoint | Purpose |
|---|---|
| `GET /health` | Model loaded, and which version |
| `POST /score` | Score one transaction |
| `POST /score/batch` | Score up to 1,000 transactions |

The request schema is generated from the model's feature list, so the API and model can't drift apart. Missing fields or negative amounts return `422`.

## Drift check
```python
from fraud.monitor import drift_report
drift_report(reference_df, last_week_df)   # feature | psi | stable / watch / drift
```

## Deploying to AWS
The container runs as-is on **AWS App Runner** or **ECS Fargate**. Push the image to ECR and point the service at port 8000, with `/health` as the health check. Store `artifacts/` in S3, and rebuild the image when a newly trained model passes the CI checks.

## Tests
`pytest -q` covers the leakage-free split, cost maths, threshold selection, a full training run, PSI drift detection, and API success and validation paths.

## What I'd do next
- Calibrate probabilities (isotonic) so scores can be read as real risk
- Add SHAP explanations to each alert for analysts
- Schedule retraining when the drift report flags several features
