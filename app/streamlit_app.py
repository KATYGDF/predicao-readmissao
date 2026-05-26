"""Demo Streamlit — Predição de readmissão hospitalar em 30 dias.

Permite inserir características de um paciente e obter:
- Probabilidade calibrada de readmissão
- Explicação SHAP local (waterfall) dos fatores que aumentaram/diminuíram o risco
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

from src.defaults import DEFAULTS, CHOICES
from src.features import NUMERIC_COLS, CATEGORICAL_COLS

# ---------------------------------------------------------------------------
# Configuração da página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Risco de Readmissão Hospitalar",
    page_icon="🏥",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    xgb = joblib.load(ROOT / "models" / "xgb_tuned.pkl")
    xgb_cal = joblib.load(ROOT / "models" / "xgb_calibrated.pkl")
    preprocessor = joblib.load(ROOT / "models" / "preprocessor_tree.pkl")
    explainer = shap.TreeExplainer(xgb)
    return xgb, xgb_cal, preprocessor, explainer


xgb, xgb_cal, preprocessor, explainer = load_artifacts()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏥 Predição de Readmissão Hospitalar em 30 dias")
st.markdown(
    "Modelo XGBoost calibrado, treinado em ~100k internações de pacientes diabéticos "
    "(UCI, 1999–2008). Demo educacional — **não deve ser usado para decisão clínica real**."
)


# ---------------------------------------------------------------------------
# Sidebar — entrada do paciente
# ---------------------------------------------------------------------------
st.sidebar.header("Características do paciente")
st.sidebar.caption("Campos não preenchidos usam valores típicos do treino.")

with st.sidebar:
    st.subheader("Demografia")
    age = st.selectbox(
        "Faixa etária",
        options=[5, 15, 25, 35, 45, 55, 65, 75, 85, 95],
        format_func=lambda x: f"[{x-5}-{x+5})",
        index=6,
    )
    gender = st.selectbox("Gênero", ["Female", "Male"], index=0)
    race = st.selectbox("Raça", CHOICES["race"], index=CHOICES["race"].index("Caucasian"))

    st.subheader("Internação atual")
    time_in_hospital = st.slider("Dias internado", 1, 14, int(DEFAULTS["time_in_hospital"]))
    num_medications = st.slider("Nº de medicações", 1, 60, int(DEFAULTS["num_medications"]))
    num_lab_procedures = st.slider("Nº de exames", 1, 100, int(DEFAULTS["num_lab_procedures"]))
    num_procedures = st.slider("Nº de procedimentos", 0, 6, int(DEFAULTS["num_procedures"]))
    number_diagnoses = st.slider("Nº de diagnósticos", 1, 16, int(DEFAULTS["number_diagnoses"]))

    st.subheader("Histórico de utilização (último ano)")
    number_inpatient = st.slider(
        "Internações prévias",
        0, 10, int(DEFAULTS["number_inpatient"]),
        help="Preditor mais forte segundo o modelo.",
    )
    number_emergency = st.slider("Visitas à emergência", 0, 10, int(DEFAULTS["number_emergency"]))
    number_outpatient = st.slider("Consultas ambulatoriais", 0, 10, int(DEFAULTS["number_outpatient"]))

    st.subheader("Diagnóstico e exames")
    diag_1_group = st.selectbox("Diagnóstico primário", CHOICES["diag_1_group"],
                                index=CHOICES["diag_1_group"].index("Circulatory"))
    A1Cresult = st.selectbox(
        "Resultado A1C",
        ["NotMeasured", ">7", ">8", "Norm"],
        index=0,
        help="'NotMeasured' = exame não foi pedido. Medir A1C tipicamente reduz risco.",
    )
    insulin = st.selectbox("Insulina", ["No", "Steady", "Up", "Down"], index=0)
    change = st.selectbox("Houve mudança de medicação?", ["No", "Ch"], index=0)
    diabetesMed = st.selectbox("Em uso de antidiabético?", ["Yes", "No"], index=0)


# ---------------------------------------------------------------------------
# Montar registro do paciente
# ---------------------------------------------------------------------------
patient = dict(DEFAULTS)
patient.update({
    "age_ordinal": float(age),
    "gender": gender,
    "race": race,
    "time_in_hospital": time_in_hospital,
    "num_medications": num_medications,
    "num_lab_procedures": num_lab_procedures,
    "num_procedures": num_procedures,
    "number_diagnoses": number_diagnoses,
    "number_inpatient": number_inpatient,
    "number_emergency": number_emergency,
    "number_outpatient": number_outpatient,
    "diag_1_group": diag_1_group,
    "A1Cresult": A1Cresult,
    "insulin": insulin,
    "change": change,
    "diabetesMed": diabetesMed,
})

X_input = pd.DataFrame([patient])[NUMERIC_COLS + CATEGORICAL_COLS]
X_transformed = preprocessor.transform(X_input)

# ---------------------------------------------------------------------------
# Predição + visualização
# ---------------------------------------------------------------------------
prob = float(xgb_cal.predict_proba(X_transformed)[0, 1])
score_raw = float(xgb.predict_proba(X_transformed)[0, 1])  # para SHAP

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Risco previsto")
    if prob < 0.10:
        color, label = "#2E8B57", "Baixo"
    elif prob < 0.25:
        color, label = "#DAA520", "Moderado"
    else:
        color, label = "#C0392B", "Alto"

    st.markdown(
        f"""
        <div style="background:{color};padding:24px;border-radius:12px;text-align:center;color:white;">
          <div style="font-size:14px;opacity:0.9;">Probabilidade de readmissão &lt;30d</div>
          <div style="font-size:48px;font-weight:700;line-height:1.1;">{prob*100:.1f}%</div>
          <div style="font-size:18px;">Risco: <b>{label}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"Taxa média populacional: 11,4%")
    st.caption("Modelo: XGBoost calibrado (Platt). ROC-AUC test: 0,67 · PR-AUC: 0,23.")

with col2:
    st.subheader("Por que esse risco?")
    st.caption(
        "Barras vermelhas empurram o risco *para cima*; azuis empurram para baixo. "
        "Tamanho = força do efeito."
    )

    feature_names = preprocessor.get_feature_names_out()
    shap_values = explainer.shap_values(X_transformed)[0]
    expected_value = explainer.expected_value

    explanation = shap.Explanation(
        values=shap_values,
        base_values=expected_value,
        data=X_transformed[0],
        feature_names=list(feature_names),
    )

    fig = plt.figure(figsize=(8, 5))
    shap.plots.waterfall(explanation, max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Rodapé com informações
# ---------------------------------------------------------------------------
st.divider()
with st.expander("ℹ️ Sobre este projeto"):
    st.markdown(
        """
        **Dataset:** Diabetes 130-US hospitals (UCI), 1999–2008 — 101.766 internações.

        **Pipeline:**
        1. Limpeza (drop de óbitos, agrupamento ICD-9, idade ordinal)
        2. ColumnTransformer: StandardScaler + OneHotEncoder
        3. Split por paciente (sem vazamento) 70/15/15
        4. XGBoost tunado com Optuna (40 trials)
        5. Calibração com Platt scaling

        **Métricas (test set):** ROC-AUC = 0,67 · PR-AUC = 0,23 · Brier = 0,096 · Precision@10% = 27%

        **Limitações importantes:**
        - Dados de 1999–2008, hospitais dos EUA, código ICD-9 (não generaliza para o Brasil/SUS).
        - População restrita a pacientes diabéticos.
        - Faltam variáveis sociais (renda, suporte familiar, transporte) que predizem reinternação.
        - **Projeto educacional.** Não usar para decisão clínica.

        Código: [github.com/seu-usuario/readmission-prediction](https://github.com)
        """
    )
