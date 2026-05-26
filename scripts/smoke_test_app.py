"""Smoke test do caminho de inferência do app Streamlit, sem subir o servidor.

Simula um clique no app:
1. Carrega artefatos (modelo, preprocessor, explainer)
2. Monta um paciente com os defaults
3. Transforma + prediz + roda SHAP
4. Imprime resultado
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import shap

from src.defaults import DEFAULTS
from src.features import NUMERIC_COLS, CATEGORICAL_COLS


def main():
    print("Carregando artefatos...")
    xgb = joblib.load(ROOT / "models" / "xgb_tuned.pkl")
    xgb_cal = joblib.load(ROOT / "models" / "xgb_calibrated.pkl")
    preprocessor = joblib.load(ROOT / "models" / "preprocessor_tree.pkl")
    explainer = shap.TreeExplainer(xgb)

    print("\nPaciente de teste (alto risco): histórico de 5 internações prévias, idoso")
    patient = dict(DEFAULTS)
    patient["age_ordinal"] = 75.0
    patient["number_inpatient"] = 5
    patient["number_emergency"] = 3
    patient["number_diagnoses"] = 9

    X = pd.DataFrame([patient])[NUMERIC_COLS + CATEGORICAL_COLS]
    Xt = preprocessor.transform(X)

    prob = float(xgb_cal.predict_proba(Xt)[0, 1])
    score_raw = float(xgb.predict_proba(Xt)[0, 1])
    print(f"  Probabilidade calibrada: {prob*100:.2f}%")
    print(f"  Score bruto: {score_raw*100:.2f}%")

    shap_values = explainer.shap_values(Xt)
    print(f"  SHAP shape: {shap_values.shape}")
    print(f"  Top 3 contribuições:")
    feature_names = list(preprocessor.get_feature_names_out())
    contrib = list(zip(feature_names, shap_values[0]))
    contrib.sort(key=lambda x: -abs(x[1]))
    for name, val in contrib[:3]:
        print(f"    {name}: {val:+.3f}")

    print("\nPaciente de baixo risco: jovem, sem histórico")
    patient2 = dict(DEFAULTS)
    patient2["age_ordinal"] = 25.0
    patient2["number_inpatient"] = 0
    patient2["number_emergency"] = 0

    X2 = pd.DataFrame([patient2])[NUMERIC_COLS + CATEGORICAL_COLS]
    Xt2 = preprocessor.transform(X2)
    prob2 = float(xgb_cal.predict_proba(Xt2)[0, 1])
    print(f"  Probabilidade calibrada: {prob2*100:.2f}%")

    assert prob > prob2, "Paciente de alto risco deveria ter prob maior!"
    print("\nSmoke test OK.")


if __name__ == "__main__":
    main()
