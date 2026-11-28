"""Load, validate and split the UCI Dermatology dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "dermatology.data"
SEED = 42
TARGET = "class"

FEATURES = [
    "erythema", "scaling", "definite_borders", "itching", "koebner_phenomenon",
    "polygonal_papules", "follicular_papules", "oral_mucosal_involvement",
    "knee_and_elbow_involvement", "scalp_involvement", "family_history",
    "melanin_incontinence", "eosinophils_in_infiltrate", "PNL_infiltrate",
    "fibrosis_papillary_dermis", "exocytosis", "acanthosis", "hyperkeratosis",
    "parakeratosis", "clubbing_rete_ridges", "elongation_rete_ridges",
    "thinning_suprapapillary_epidermis", "spongiform_pustule", "munro_microabcess",
    "focal_hypergranulosis", "disappearance_granular_layer",
    "vacuolisation_basal_layer", "spongiosis", "saw_tooth_retes",
    "follicular_horn_plug", "perifollicular_parakeratosis",
    "inflammatory_mononuclear_infiltrate", "band_like_infiltrate", "age",
]

CLASSES = {
    1: "Psoriasis",
    2: "Seborrheic dermatitis",
    3: "Lichen planus",
    4: "Pityriasis rosea",
    5: "Chronic dermatitis",
    6: "Pityriasis rubra pilaris",
}


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=FEATURES + [TARGET], na_values="?")
    df["age"] = df["age"].replace(0, np.nan)  # age 0 is a missing value
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail fast when the data does not match the documented schema."""
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    graded = [f for f in FEATURES if f not in ("age", "family_history")]
    if not df[graded].isin([0, 1, 2, 3]).all().all():
        raise ValueError("graded features must be integers 0-3")
    if not df["family_history"].isin([0, 1]).all():
        raise ValueError("family_history must be 0 or 1")
    if not df["age"].dropna().between(1, 120).all():
        raise ValueError("age out of range")
    if not df[TARGET].isin(list(CLASSES)).all():
        raise ValueError("unknown class label")


def split(df: pd.DataFrame):
    """Stratified 80/20 split, the same one the original notebook used."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=SEED, stratify=df[TARGET]
    )
