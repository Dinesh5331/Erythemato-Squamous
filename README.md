# Erythemato-Squamous Disease Classification

[![mlops](https://github.com/Dinesh5331/Erythemato-Squamous/actions/workflows/mlops.yml/badge.svg)](https://github.com/Dinesh5331/Erythemato-Squamous/actions/workflows/mlops.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Machine learning pipeline, web app and REST API that classify six
erythemato-squamous skin diseases. These diseases share erythema and scaling,
so they are hard to tell apart without a biopsy.

> Research demo only. It is not a medical device and must not be used for diagnosis.

## Dataset

[UCI Dermatology Database](dermatology.names) (N. Ilter and H. A. Guvenir):
366 patients with 12 clinical attributes (including age) and 22 histopathological
attributes. Findings are graded 0 to 3; family history is 0 or 1.

| Class | Disease | Patients |
|---|---|---|
| 1 | Psoriasis | 112 |
| 2 | Seborrheic dermatitis | 61 |
| 3 | Lichen planus | 72 |
| 4 | Pityriasis rosea | 49 |
| 5 | Chronic dermatitis | 52 |
| 6 | Pityriasis rubra pilaris | 20 |

## Workflow: dataset to results

```mermaid
flowchart LR
    A[dermatology.data] --> B[Validate] --> C[80/20 split]
    C --> D[5-fold CV<br>five models] --> E[Test best model] --> F{Macro F1 >= 0.90?}
    F -- yes --> G[Save model] --> H[Web app and API]
    F -- no --> I[Build fails]
```

| Step | Where | What happens |
|---|---|---|
| Load and validate | `src/data.py` | Checks the schema; treats `?` and age 0 as missing |
| Split | `src/data.py` | Stratified 80/20 (292 train, 74 test), seed 42 |
| Preprocess | `src/train.py`, `src/features.py` | Median imputation, drop features correlated above 0.9, scaling, SMOTE |
| Compare | `src/train.py` | Five models, 5-fold cross-validation on the training split |
| Evaluate | `reports/` (generated) | Metrics, classification report and confusion matrix for the selected model |
| Gate | `src/train.py` | No model is saved if test macro F1 is below 0.90 |
| Serve | `app/` | Web form and REST API |

## Results

| Model | CV macro F1 |
|---|---|
| **Random forest (selected)** | **0.981** |
| SVM (linear) | 0.977 |
| Logistic regression | 0.970 |
| KNN | 0.954 |
| Decision tree | 0.934 |

Random forest on the 74 test patients: accuracy **0.959**, macro F1 **0.954**,
ROC AUC (one-vs-rest) **0.998**. Most errors are between seborrheic dermatitis
and pityriasis rosea.

Five features are dropped as highly correlated: melanin incontinence,
vacuolisation of the basal layer, saw-tooth retes, perifollicular parakeratosis
and band-like infiltrate. The API still accepts all 34 attributes.

## Quick start

### Docker

```bash
git clone https://github.com/Dinesh5331/Erythemato-Squamous.git
cd Erythemato-Squamous
docker build -t erythemato .
docker run -p 8000:8000 erythemato
```

Open <http://localhost:8000>. The model is trained while the image builds.

### Local (Python 3.11)

```bash
pip install -r requirements-dev.txt
python -m src.train          # writes models/, reports/ and mlflow.db
python -m pytest -q
uvicorn app.main:app         # http://localhost:8000
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## API

Interactive documentation is at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web form |
| GET | `/health` | Service status |
| GET | `/model` | Model type, training time, commit, library version, test metrics, feature list |
| POST | `/predict` | Classify one patient |

`/predict` needs every attribute listed by `/model`; only `age` may be `null` or
left out. Unknown fields and out-of-range values return 422.

<details>
<summary>Example request (first patient in the dataset)</summary>

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "erythema": 2, "scaling": 2, "definite_borders": 0, "itching": 3,
    "koebner_phenomenon": 0, "polygonal_papules": 0, "follicular_papules": 0,
    "oral_mucosal_involvement": 0, "knee_and_elbow_involvement": 1,
    "scalp_involvement": 0, "family_history": 0, "melanin_incontinence": 0,
    "eosinophils_in_infiltrate": 0, "PNL_infiltrate": 0,
    "fibrosis_papillary_dermis": 0, "exocytosis": 3, "acanthosis": 2,
    "hyperkeratosis": 0, "parakeratosis": 0, "clubbing_rete_ridges": 0,
    "elongation_rete_ridges": 0, "thinning_suprapapillary_epidermis": 0,
    "spongiform_pustule": 0, "munro_microabcess": 0, "focal_hypergranulosis": 0,
    "disappearance_granular_layer": 0, "vacuolisation_basal_layer": 0,
    "spongiosis": 3, "saw_tooth_retes": 0, "follicular_horn_plug": 0,
    "perifollicular_parakeratosis": 0, "inflammatory_mononuclear_infiltrate": 1,
    "band_like_infiltrate": 0, "age": 55
  }'
```

Response (this patient may be in the training split, so it shows the format, not
the accuracy):

```json
{
  "class_id": 2,
  "disease": "Seborrheic dermatitis",
  "probabilities": {
    "Seborrheic dermatitis": 0.95,
    "Chronic dermatitis": 0.025,
    "Pityriasis rosea": 0.01,
    "Pityriasis rubra pilaris": 0.01,
    "Psoriasis": 0.0025,
    "Lichen planus": 0.0025
  },
  "disclaimer": "Research demo only. Not a medical diagnosis."
}
```

</details>

## MLOps

- **Experiment tracking:** MLflow logs every candidate and the selected model's
  reports. Set `MLFLOW_TRACKING_URI` to use a shared server.
- **CI/CD:** [the workflow](.github/workflows/mlops.yml) trains, applies the
  quality gate, runs tests, builds and smoke-tests the image, and publishes it to
  GitHub Container Registry on `main`.
- **Versioning:** each model records its training time, commit and library
  version, shown by `/model`.
- **Not included:** data drift monitoring and a hosted model registry.

## Deployment

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Dinesh5331/Erythemato-Squamous)

`render.yaml` describes a free Render web service that redeploys after the CI
checks pass. The button needs a Render account.

## Project structure

```text
src/                  data loading, preprocessing, training
app/                  FastAPI service and web form
tests/                data and API tests
.github/workflows/    CI/CD pipeline
Dockerfile            builds, trains and serves
render.yaml           Render deployment
dermatology.data      dataset
dermatology.names     dataset documentation
```

## Notes on method

The pipeline replaces the earlier exploratory notebooks, which are not part of
this repository.

- SMOTE, imputation, feature dropping and scaling are fitted inside each
  cross-validation fold. The notebooks ran SMOTE before cross-validation, which
  let synthetic copies reach the validation folds and inflated the score
  (random forest: 0.994 that way).
- The model is chosen by cross-validation, not by comparing test scores.
- Hyperparameters still come from the notebook grid searches, which used the
  SMOTE-resampled training set.
- The test split is small (74 patients), so treat the test scores as estimates.

## License

Code is released under the [MIT License](LICENSE). The dataset belongs to its
original authors.
