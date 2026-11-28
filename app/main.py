"""Prediction API and web form."""
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import ConfigDict, Field, create_model

from src.data import CLASSES, FEATURES, ROOT

bundle = joblib.load(ROOT / "models" / "model.joblib")
pipeline, metadata = bundle["pipeline"], bundle["metadata"]


def _field(name: str):
    if name == "age":
        return (Optional[int], Field(None, ge=1, le=120))
    return (int, Field(..., ge=0, le=1 if name == "family_history" else 3))


Patient = create_model(
    "Patient",
    __config__=ConfigDict(extra="forbid"),
    **{name: _field(name) for name in FEATURES},
)

app = FastAPI(title="Erythemato-Squamous Disease Classifier", version="1.0.0")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "model": metadata["model"]}


@app.get("/model")
def model_info():
    return {**metadata, "features": FEATURES}


@app.post("/predict")
def predict(patient: Patient):  # type: ignore[valid-type]
    row = pd.DataFrame([patient.model_dump()], columns=FEATURES).astype(float)
    proba = pipeline.predict_proba(row)[0]
    ranked = sorted(zip(pipeline.classes_, proba), key=lambda p: -p[1])
    top = int(ranked[0][0])
    return {
        "class_id": top,
        "disease": CLASSES[top],
        "probabilities": {CLASSES[int(c)]: round(float(p), 4) for c, p in ranked},
        "disclaimer": "Research demo only. Not a medical diagnosis.",
    }
