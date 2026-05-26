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
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# CSS customizado — paleta azul + tipografia clean
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
  :root {
    --blue-50:  #EFF6FF;
    --blue-100: #DBEAFE;
    --blue-200: #BFDBFE;
    --blue-500: #3B82F6;
    --blue-600: #2563EB;
    --blue-700: #1D4ED8;
    --blue-900: #1E3A8A;
    --slate-50: #F8FAFC;
    --slate-200: #E2E8F0;
    --slate-500: #64748B;
    --slate-700: #334155;
    --slate-900: #0F172A;
    --risk-low:  #10B981;
    --risk-mid:  #F59E0B;
    --risk-high: #EF4444;
  }

  /* Esconder menu padrão e footer */
  #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden;}

  /* Conteúdo principal — mais respiro no topo */
  .block-container {padding-top: 1.5rem !important; max-width: 1280px;}

  /* Hero header */
  .hero {
    background: linear-gradient(135deg, var(--blue-700) 0%, var(--blue-900) 100%);
    color: white;
    padding: 32px 36px;
    border-radius: 16px;
    box-shadow: 0 10px 25px -10px rgba(30, 58, 138, 0.4);
    margin-bottom: 24px;
  }
  .hero h1 {
    font-size: 32px;
    font-weight: 700;
    margin: 0 0 8px 0;
    color: white;
    letter-spacing: -0.02em;
  }
  .hero p {
    font-size: 15px;
    opacity: 0.92;
    margin: 0;
    max-width: 780px;
    line-height: 1.55;
  }
  .hero .badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    backdrop-filter: blur(8px);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 12px;
  }

  /* Cards */
  .card {
    background: white;
    border: 1px solid var(--slate-200);
    border-radius: 14px;
    padding: 24px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    height: 100%;
  }
  .card-title {
    font-size: 13px;
    font-weight: 600;
    color: var(--slate-500);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin: 0 0 16px 0;
  }

  /* Card de risco — semáforo */
  .risk-card {
    border-radius: 16px;
    padding: 28px;
    color: white;
    box-shadow: 0 8px 20px -8px rgba(0,0,0,0.25);
    position: relative;
    overflow: hidden;
  }
  .risk-card::before {
    content: "";
    position: absolute;
    top: -40px; right: -40px;
    width: 140px; height: 140px;
    background: rgba(255,255,255,0.08);
    border-radius: 50%;
  }
  .risk-label {
    font-size: 12px;
    font-weight: 600;
    opacity: 0.88;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 8px;
  }
  .risk-value {
    font-size: 56px;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.03em;
    margin-bottom: 6px;
  }
  .risk-class {
    font-size: 18px;
    font-weight: 600;
    opacity: 0.95;
  }
  .risk-pop {
    font-size: 13px;
    opacity: 0.85;
    margin-top: 18px;
    padding-top: 14px;
    border-top: 1px solid rgba(255,255,255,0.25);
  }

  /* Métricas inferiores */
  .metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-top: 16px;
  }
  .metric-tile {
    background: var(--blue-50);
    border: 1px solid var(--blue-100);
    border-radius: 12px;
    padding: 16px;
  }
  .metric-label {
    font-size: 12px;
    color: var(--blue-700);
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 4px;
  }
  .metric-value {
    font-size: 22px;
    font-weight: 700;
    color: var(--slate-900);
    line-height: 1.1;
  }
  .metric-help {
    font-size: 11px;
    color: var(--slate-500);
    margin-top: 4px;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: var(--slate-50);
    border-right: 1px solid var(--slate-200);
  }
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3 {
    color: var(--blue-900);
    font-size: 14px !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 18px !important;
    margin-bottom: 8px !important;
    padding-bottom: 6px;
    border-bottom: 2px solid var(--blue-200);
  }

  /* Sliders em azul */
  div[data-baseweb="slider"] [data-testid="stSliderTickBar"] {background: var(--blue-100);}
  div[data-baseweb="slider"] [role="slider"] {background: var(--blue-600) !important;}

  /* Sub-header das seções principais */
  h2.section-title {
    font-size: 18px;
    color: var(--slate-900);
    font-weight: 700;
    margin: 28px 0 14px 0;
    padding-left: 12px;
    border-left: 4px solid var(--blue-600);
  }

  /* Disclaimer chip */
  .chip-warn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #FEF3C7;
    color: #92400E;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin-top: 12px;
  }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Carregamento de artefatos (cache)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    xgb = joblib.load(ROOT / "models" / "xgb_tuned.pkl")
    xgb_cal = joblib.load(ROOT / "models" / "xgb_calibrated.pkl")
    preprocessor = joblib.load(ROOT / "models" / "preprocessor_tree.pkl")
    explainer = shap.TreeExplainer(xgb)
    return xgb, xgb_cal, preprocessor, explainer


xgb, xgb_cal, preprocessor, explainer = load_artifacts()


# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <span class="badge">🏥 Demo · Healthcare ML</span>
      <h1>Predição de Readmissão Hospitalar em 30 dias</h1>
      <p>Modelo XGBoost calibrado, treinado em ~100 mil internações de pacientes
      diabéticos (UCI, 1999–2008). Ajuste os parâmetros na barra lateral para
      calcular o risco e ver a explicação SHAP local.</p>
      <span class="chip-warn">⚠️ Projeto educacional — não usar em decisão clínica real</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar — entrada do paciente
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="font-size:18px;font-weight:700;color:#1E3A8A;margin-bottom:4px;">'
        '👤 Características do paciente</div>'
        '<div style="font-size:12px;color:#64748B;margin-bottom:8px;">'
        'Campos não preenchidos usam valores típicos do treino.</div>',
        unsafe_allow_html=True,
    )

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

    st.subheader("Histórico (último ano)")
    number_inpatient = st.slider(
        "Internações prévias",
        0, 10, int(DEFAULTS["number_inpatient"]),
        help="Preditor mais forte segundo o modelo.",
    )
    number_emergency = st.slider("Visitas à emergência", 0, 10, int(DEFAULTS["number_emergency"]))
    number_outpatient = st.slider("Consultas ambulatoriais", 0, 10, int(DEFAULTS["number_outpatient"]))

    st.subheader("Diagnóstico e exames")
    diag_1_group = st.selectbox(
        "Diagnóstico primário", CHOICES["diag_1_group"],
        index=CHOICES["diag_1_group"].index("Circulatory"),
    )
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

prob = float(xgb_cal.predict_proba(X_transformed)[0, 1])
score_raw = float(xgb.predict_proba(X_transformed)[0, 1])

# Determinar cor/label do risco
if prob < 0.10:
    risk_color, risk_label, risk_gradient = (
        "var(--risk-low)", "Baixo",
        "linear-gradient(135deg, #10B981 0%, #047857 100%)",
    )
elif prob < 0.25:
    risk_color, risk_label, risk_gradient = (
        "var(--risk-mid)", "Moderado",
        "linear-gradient(135deg, #F59E0B 0%, #B45309 100%)",
    )
else:
    risk_color, risk_label, risk_gradient = (
        "var(--risk-high)", "Alto",
        "linear-gradient(135deg, #EF4444 0%, #B91C1C 100%)",
    )


# ---------------------------------------------------------------------------
# Layout principal
# ---------------------------------------------------------------------------
st.markdown('<h2 class="section-title">Resultado da predição</h2>', unsafe_allow_html=True)

col_risk, col_shap = st.columns([1, 2], gap="large")

with col_risk:
    st.markdown(
        f"""
        <div class="risk-card" style="background:{risk_gradient};">
          <div class="risk-label">Probabilidade de readmissão &lt;30 dias</div>
          <div class="risk-value">{prob*100:.1f}%</div>
          <div class="risk-class">Risco: {risk_label}</div>
          <div class="risk-pop">Taxa média na população: 11,4%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Card auxiliar com info do modelo
    st.markdown(
        """
        <div class="card" style="margin-top:14px;">
          <div class="card-title">📊 Modelo</div>
          <div style="font-size:14px;color:var(--slate-700);line-height:1.7;">
            <b>XGBoost calibrado</b> (Platt scaling)<br>
            ROC-AUC: <b>0,67</b> · PR-AUC: <b>0,23</b><br>
            Brier: <b>0,096</b> · Precision@10%: <b>27%</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_shap:
    st.markdown(
        """
        <div class="card">
          <div class="card-title">🔍 Por que esse risco? — explicação SHAP local</div>
          <div style="font-size:13px;color:var(--slate-500);margin-bottom:14px;">
            Barras vermelhas empurram o risco <i>para cima</i>; azuis empurram para baixo.
            Tamanho = força do efeito sobre a probabilidade.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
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

    fig = plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(explanation, max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Faixa de métricas do projeto
# ---------------------------------------------------------------------------
st.markdown('<h2 class="section-title">Sobre o modelo</h2>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="metric-grid">
      <div class="metric-tile">
        <div class="metric-label">Dataset</div>
        <div class="metric-value">101.766</div>
        <div class="metric-help">internações · 71.518 pacientes</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Features</div>
        <div class="metric-value">142</div>
        <div class="metric-help">após one-hot encoding</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">PR-AUC (test)</div>
        <div class="metric-value">0,228</div>
        <div class="metric-help">2× a taxa base (0,114)</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Lift @ 10%</div>
        <div class="metric-value">2,5×</div>
        <div class="metric-help">precisão vs. seleção aleatória</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Expander de detalhes
# ---------------------------------------------------------------------------
with st.expander("ℹ️ Pipeline, limitações e referências"):
    st.markdown(
        """
        **Dataset:** [Diabetes 130-US hospitals (UCI)](https://archive.ics.uci.edu/dataset/296/) — 1999–2008.

        **Pipeline:**
        1. Limpeza (drop de óbitos, agrupamento ICD-9 em 10 categorias clínicas, idade ordinal)
        2. `ColumnTransformer`: StandardScaler + OneHotEncoder
        3. Split por paciente (`StratifiedGroupKFold`) — sem vazamento — 70/15/15
        4. XGBoost tunado com Optuna (40 trials, maximizando PR-AUC na validação)
        5. Calibração via Platt scaling (`FrozenEstimator` + `CalibratedClassifierCV`)

        **Limitações:**
        - Dados de 1999–2008, ICD-9 (mundo hoje usa ICD-10), hospitais norte-americanos
        - População restrita a pacientes diabéticos
        - Faltam variáveis sociais (renda, suporte familiar, transporte)
        - Ceiling de performance conhecido (~0,67 ROC-AUC, alinhado a Strack et al. 2014)

        **Código:** [github.com/KATYGDF/predicao-readmissao](https://github.com/KATYGDF/predicao-readmissao)
        """
    )
