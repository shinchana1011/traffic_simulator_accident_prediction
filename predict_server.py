# predict_service.py
import os
import joblib
import json
import numpy as np
import pandas as pd
from typing import Dict, Any

# Paths — update if your files are elsewhere
MODEL_PATH = os.path.join(os.getcwd(), "model.joblib")           # downloaded model.joblib
TARGET_ENCODERS_PATH = os.path.join(os.getcwd(), "target_encoders.joblib")  # optional
PREPROCESSOR_PATH = os.path.join(os.getcwd(), "preprocessor")   # optional (folder) - skipped if not present

# Fallback encoding for 'weather' if no encoder present.
WEATHER_MAP = {
    "clear": 0,
    "cloudy": 1,
    "rain": 2,
    "snow": 3,
    "fog": 4,
    "storm": 5
}

_loaded = {"model": None, "target_encoders": None, "preprocessor": None}


def load_artifacts():
    """Try to load model.joblib, target_encoders.joblib and preprocessor if available."""
    if _loaded["model"] is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"model.joblib not found at {MODEL_PATH}. Place it there.")
        _loaded["model"] = joblib.load(MODEL_PATH)
    if _loaded["target_encoders"] is None and os.path.exists(TARGET_ENCODERS_PATH):
        _loaded["target_encoders"] = joblib.load(TARGET_ENCODERS_PATH)
    # preprocessor may be saved in a directory or file; we try to load `preprocessor` if present as joblib
    if _loaded["preprocessor"] is None and os.path.exists(PREPROCESSOR_PATH + ".joblib"):
        _loaded["preprocessor"] = joblib.load(PREPROCESSOR_PATH + ".joblib")


def _to_dataframe(input_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert input dict to DataFrame and apply basic preprocessing if needed.
    Expected numeric fields: avgSpeed, avgHeadway, density
    Expected categorical: weather
    """
    df = pd.DataFrame([input_data])

    # Keep expected columns (handle case-insensitive keys)
    expected = ["avgSpeed", "avgHeadway", "density", "weather"]
    for col in expected:
        if col not in df.columns:
            df[col] = np.nan

    # If preprocessor loaded, use it (it expects the same column order the training used).
    if _loaded.get("preprocessor"):
        # If preprocessor is a sklearn transformer expect it to accept DataFrame
        return pd.DataFrame(_loaded["preprocessor"].transform(df[expected]), columns=expected)

    # Basic fallback preprocessing:
    # - numeric -> floats, fillna with median-like defaults
    df["avgSpeed"] = pd.to_numeric(df["avgSpeed"], errors="coerce").fillna(0.0)
    df["avgHeadway"] = pd.to_numeric(df["avgHeadway"], errors="coerce").fillna(0.0)
    df["density"] = pd.to_numeric(df["density"], errors="coerce").fillna(0.0)

    # - weather -> ordinal mapping (fallback)
    def encode_weather(w):
        if pd.isna(w):
            return WEATHER_MAP.get("clear")
        w = str(w).strip().lower()
        return WEATHER_MAP.get(w, max(WEATHER_MAP.values()) + 1)  # unknown -> new bucket

    df["weather"] = df["weather"].apply(encode_weather).astype(int)

    return df[expected]


def predict(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns prediction and probability.
    Response example:
    {
      "prediction": 0,
      "probability": 0.12
    }
    """
    load_artifacts()
    model = _loaded["model"]
    if model is None:
        raise RuntimeError("Model not loaded")

    df = _to_dataframe(input_data)

    # Models saved by AutoTrain often expect the preprocessor outside so we may need to pass raw df depending on artifact.
    # Try predict_proba first; if fails, call predict.
    try:
        proba = model.predict_proba(df)
        prob_accident = float(proba[0][1])  # prob of class 1
    except Exception:
        # model does not support predict_proba or expects different format
        pred = model.predict(df)
        prob_accident = float(pred[0])
    try:
        pred = int(model.predict(df)[0])
    except Exception:
        # if predict failed fallback to threshold on prob
        pred = 1 if prob_accident >= 0.5 else 0

    return {"prediction": pred, "probability": prob_accident, "input": input_data}


def explain(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Provide a simple rule-based explanation for the accident prediction.
    For deeper explainability use shap or LIME on the saved model locally.
    """
    res = predict(input_data)
    pred = res["prediction"]
    p = res["probability"]

    reasons = []
    # Quick heuristics for explanation
    if input_data.get("avgSpeed", 0) >= 80:
        reasons.append("High speed")
    if input_data.get("avgHeadway", 999) <= 1.0:
        reasons.append("Low headway (close following distance)")
    if input_data.get("density", 0) >= 100:
        reasons.append("High traffic density (congestion)")
    w = str(input_data.get("weather", "")).lower()
    if w in ("rain", "snow", "storm", "fog"):
        reasons.append(f"Adverse weather: {w}")

    if not reasons:
        reasons = ["No significant risk signals detected; model predicts low risk."]

    explanation = {
        "prediction": pred,
        "probability": res["probability"],
        "reasons": reasons
    }
    return explanation


# Quick local test
if __name__ == "__main__":
    example = {"avgSpeed": 35, "avgHeadway": 1.8, "density": 45, "weather": "rain"}
    print("Predict:", predict(example))
    print("Explain:", explain(example))
