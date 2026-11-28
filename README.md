# Erythemato-Squamous Disease Classification

Classifies six erythemato-squamous skin diseases from 12 clinical and 22
histopathological attributes (UCI Dermatology dataset, 366 patients).

> Research demo only. It is not a medical device and must not be used for diagnosis.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Dinesh5331/Erythemato-Squamous)

## Workflow: dataset to results

| Step | Where | What happens |
|---|---|---|
| Load and validate | `src/data.py` | Reads `dermatology.data`, checks the schema, treats `?` and age 0 as missing |
| Split | `src/data.py` | Stratified 80/20 (292 train, 74 test), seed 42 |
| Preprocess | `src/train.py`, `src/features.py` | Median imputation, drop features correlated above 0.9, scaling, SMOTE |
| Compare | `src/train.py` | Five models, 5-fold cross-validation on the training split |
| Evaluate | `reports/` | The selected model is scored once on the test split |
| Gate | `src/train.py` | Build fails if test macro F1 is below 0.90 |
| Serve | `app/` | Web form and REST API |

## Results

| Model | CV macro F1 |
|---|---|
| **Random forest (selected)** | **0.981** |
| SVM (linear) | 0.977 |
| Logistic regression | 0.970 |
| KNN | 0.954 |
| Decision tree | 0.934 |

Random forest on the test split: accuracy **0.959**, macro F1 **0.954**,
ROC AUC (one-vs-rest) **0.998**. Most errors are between seborrheic dermatitis
and pityriasis rosea.

## Differences from the original notebooks

- SMOTE, imputation, feature dropping and scaling are fitted inside each
  cross-validation fold. The notebooks ran SMOTE before cross-validation, which
  let synthetic copies reach the validation folds and inflated the score
  (random forest: 0.994 that way).
- The model is chosen by cross-validation, not by comparing test scores.
- Hyperparameters still come from the notebook grid searches, which used the
  SMOTE-resampled training set.
- `train_dataset.xls` and `test_dataset.xls` are CSV files despite their
  extension. They and `best_model.pkl` are kept as the original artifacts; the
  pipeline does not use `best_model.pkl`.

## Run

Python 3.11:

```bash
pip install -r requirements-dev.txt
python -m src.train          # models/, reports/, MLflow runs in mlflow.db
python -m pytest -q
uvicorn app.main:app         # http://localhost:8000  (API docs at /docs)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Docker:

```bash
docker build -t erythemato .
docker run -p 8000:8000 erythemato
```

## MLOps

- **Experiment tracking:** MLflow logs every candidate and the selected model's
  reports. Set `MLFLOW_TRACKING_URI` to use a shared server.
- **CI/CD:** `.github/workflows/mlops.yml` trains, applies the quality gate,
  runs tests, builds and smoke-tests the image, and publishes it to GitHub
  Container Registry on `main`.
- **Versioning:** `GET /model` reports the model type, training time, commit,
  library version and test metrics.
- **Deployment:** `render.yaml` describes a free Render web service that
  redeploys after the checks pass.
- **Not included:** data drift monitoring and a hosted model registry.

## Data

UCI Dermatology Database (N. Ilter and H. A. Guvenir). See `dermatology.names`.
