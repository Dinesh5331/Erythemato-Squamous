"""Data and model checks. The API tests need a trained model (python -m src.train)."""
import pandas as pd
import pytest

from src.data import FEATURES, ROOT, load_raw, split, validate


def test_raw_data_shape():
    df = load_raw()
    assert df.shape == (366, 35)
    assert df["age"].isna().sum() == 9  # eight "?" plus one 0


def test_validation_rejects_bad_grade():
    df = load_raw()
    df.loc[0, "erythema"] = 7
    with pytest.raises(ValueError):
        validate(df)


def test_split_is_stratified_and_repeatable():
    X_train, X_test, _, y_test = split(load_raw())
    assert (len(X_train), len(X_test)) == (292, 74)
    assert y_test.value_counts().sort_index().tolist() == [23, 12, 15, 10, 10, 4]
    assert X_test.index.equals(split(load_raw())[1].index)


@pytest.fixture(scope="module")
def client():
    if not (ROOT / "models" / "model.joblib").exists():
        pytest.fail("train the model first: python -m src.train")
    from fastapi.testclient import TestClient

    from app.main import app
    return TestClient(app)


def _patient(row: pd.Series) -> dict:
    return {f: None if pd.isna(row[f]) else int(row[f]) for f in FEATURES}


def test_health_and_page(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "Classifier" in client.get("/").text


def test_predictions_on_test_split(client):
    _, X_test, _, y_test = split(load_raw())
    hits = sum(
        client.post("/predict", json=_patient(row)).json()["class_id"] == label
        for (_, row), label in zip(X_test.iterrows(), y_test)
    )
    assert hits / len(y_test) >= 0.90


def test_missing_age_is_accepted(client):
    patient = {f: 0 for f in FEATURES} | {"age": None}
    assert client.post("/predict", json=patient).status_code == 200


@pytest.mark.parametrize("change", [{"erythema": 9}, {"family_history": 2}, {"unknown": 1}])
def test_invalid_input_rejected(client, change):
    patient = {f: 0 for f in FEATURES} | {"age": 30} | change
    assert client.post("/predict", json=patient).status_code == 422
