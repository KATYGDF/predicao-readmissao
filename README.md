# Predição de Readmissão Hospitalar em 30 dias

> Modelo de machine learning para prever risco de readmissão hospitalar não-planejada em até 30 dias após a alta, usando dados de pacientes diabéticos. Pipeline completo: EDA → pré-processamento → modelagem (XGBoost + Optuna) → calibração → interpretabilidade (SHAP) → demo Streamlit.

**👉 [Acesse a demo ao vivo](https://predicao-readmissao-hospitalar.streamlit.app/)**

[![Demo](https://img.shields.io/badge/🚀_Demo_ao_vivo-Streamlit-254061?style=for-the-badge)](https://predicao-readmissao-hospitalar.streamlit.app/)

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2-red)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.57-FF4B4B)](https://streamlit.io/)

---

## 🎯 Problema

Readmissões hospitalares em até 30 dias são indicador-chave de qualidade assistencial e geram alto custo para sistemas de saúde. Identificar pacientes de alto risco *antes da alta* permite intervenções direcionadas (acompanhamento ambulatorial, ajuste de medicação, educação em saúde) que reduzem reinternações evitáveis.

Este projeto constrói um modelo de classificação binária que estima a probabilidade de readmissão em 30 dias a partir de variáveis disponíveis no momento da alta hospitalar.

## 📊 Dados

- **Fonte:** [Diabetes 130-US hospitals (UCI ML Repository)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- **Período:** 1999–2008
- **Registros brutos:** 101.766 internações de **71.518 pacientes únicos**
- **Após limpeza:** 99.340 internações (descartadas altas por óbito/hospice e gênero inválido)
- **Features:** 50 originais → 142 após one-hot encoding
- **Alvo:** `<30 dias` (1) vs. `≥30 dias ou não readmitido` (0) — **classe positiva: 11,4%**

## 🧪 Abordagem

1. **EDA** ([01_eda.ipynb](notebooks/01_eda.ipynb)) — distribuição do alvo, missing patterns, taxa por subgrupo clínico
2. **Pré-processamento** ([02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb)) — agrupamento ICD-9 em 10 categorias clínicas, idade ordinal, exames não medidos como sinal categórico, **split por paciente** (StratifiedGroupKFold) para evitar vazamento
3. **Modelagem** ([03_modeling.ipynb](notebooks/03_modeling.ipynb)) — baseline ingênuo → Logistic Regression → XGBoost default → XGBoost tunado com Optuna (40 trials maximizando PR-AUC na validação)
4. **Calibração** — Platt scaling em modelo congelado (`FrozenEstimator`) para produzir probabilidades confiáveis
5. **Interpretabilidade** ([04_interpretability.ipynb](notebooks/04_interpretability.ipynb)) — SHAP global + local + análise de erros + métricas estratificadas por subgrupo

## 📈 Resultados (test set, n=14.191)

| Modelo | ROC-AUC | PR-AUC | Brier | Recall@10% | Precision@10% |
|---|---:|---:|---:|---:|---:|
| Naïve (taxa base) | 0,500 | 0,114 | 0,101 | 9,3% | 10,6% |
| Logistic Regression | 0,662 | 0,219 | 0,225 | 23,6% | 26,9% |
| XGBoost (default) | 0,664 | 0,226 | 0,212 | 24,1% | 27,5% |
| **XGBoost (Optuna)** | **0,666** | **0,228** | 0,217 | 23,7% | 27,0% |
| **XGBoost (calibrado)** ⭐ | **0,666** | **0,228** | **0,096** | 23,7% | 27,0% |

**Leitura operacional:** focando nos **10% pacientes de maior risco**, o modelo captura ~24% de todos os futuros readmitidos com **precision de 27%** (vs. 11% da taxa base) — **lift operacional de 2,5×**.

A calibração reduz o Brier score em **56%** (0,217 → 0,096) sem perda em discriminação — essencial para um cenário clínico onde a probabilidade absoluta importa.

### Curva de calibração e PR/ROC

![Calibration](reports/figures/05_calibration.png)
![PR and ROC curves](reports/figures/06_pr_roc_curves.png)

## 🔍 Interpretabilidade — o que dirige o modelo

![SHAP beeswarm](reports/figures/08_shap_beeswarm.png)

**Top drivers (SHAP global):**

| Rank | Feature | Efeito clínico |
|---|---|---|
| 1 | `number_inpatient` | Mais internações no último ano → muito maior risco (driver dominante) |
| 2 | `discharge_disposition_id_1` | Alta para casa → protege contra readmissão |
| 3 | `number_diagnoses` | Mais diagnósticos = mais complexidade = mais risco |
| 4 | `age_ordinal` | Idade alta empurra risco para cima |
| 5 | `time_in_hospital` | Internações mais longas indicam casos mais graves |
| 6 | `diag_1_group_Circulatory` | Diagnóstico circulatório aumenta risco |

**Análise de erros:** o modelo é forte em pacientes com histórico (TP médio = 3,1 internações prévias), mas falha em pacientes na *primeira reinternação* (FN médio = 0,58 internações prévias) — limitação esperada dado que o histórico é o sinal mais forte disponível no dataset.

## 🚀 Demo interativa

Aplicação Streamlit permite inserir características de um paciente e receber:
- Probabilidade calibrada de readmissão em 30 dias (com classificação Baixo/Moderado/Alto)
- **Explicação SHAP local** — waterfall mostrando quais fatores empurraram o risco para cima/baixo neste paciente específico

```bash
streamlit run app/streamlit_app.py
```

**🚀 Demo online:** **https://predicao-readmissao-hospitalar.streamlit.app/**

## 🛠️ Como executar localmente

```bash
git clone https://github.com/<seu-usuario>/readmission-prediction.git
cd readmission-prediction

python -m venv .venv
.\.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt

# 1. Baixar dataset (~3 MB do UCI)
python -m src.data

# 2. Rodar notebooks em ordem (01 → 02 → 03 → 04)
jupyter lab notebooks/

# 3. Rodar a demo
streamlit run app/streamlit_app.py
```

## 📁 Estrutura

```
readmission-prediction/
├── data/
│   ├── raw/                            # diabetic_data.csv (não versionado)
│   └── processed/                      # parquets + matrices.npz
├── notebooks/
│   ├── 01_eda.ipynb                    # análise exploratória
│   ├── 02_preprocessing.ipynb          # pipeline de limpeza
│   ├── 03_modeling.ipynb               # baseline → XGBoost + Optuna → calibração
│   └── 04_interpretability.ipynb       # SHAP + erros + fairness
├── src/
│   ├── data.py                         # download/load do UCI
│   ├── features.py                     # clean(), preprocessor, group split
│   ├── evaluate.py                     # PR-AUC, Brier, recall@k, precision@k
│   └── defaults.py                     # gerado: defaults para a demo
├── scripts/                            # validação + smoke tests
├── models/                             # *.pkl serializados
├── app/streamlit_app.py                # demo interativa
└── reports/
    ├── metrics.csv
    └── figures/                        # 10 figuras geradas pelos notebooks
```

## ⚠️ Limitações honestas

- **Dados de 1999–2008** de hospitais norte-americanos — protocolos clínicos e codificação ICD-9 estão desatualizados (mundo hoje usa ICD-10).
- **População restrita a pacientes diabéticos** — não generaliza para readmissões em geral.
- **Faltam variáveis sociais** (renda, suporte familiar, acesso a transporte, distância da residência ao hospital) que são preditores fortes de readmissão na literatura.
- **Ceiling de desempenho conhecido:** ROC-AUC ~0,67 está no patamar do paper de referência (Strack et al., 2014). O dataset não contém sinais suficientes para empurrar muito mais — modelos mais elaborados (DeepSurv, LSTM em sequências) não melhoraram substancialmente nesse benchmark.
- **Não deve ser usado para decisão clínica real.** Projeto educacional/de portfólio.

## 📚 Referências

- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 2014, 781670. [DOI](https://doi.org/10.1155/2014/781670)
- Lundberg, S. M. & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS.
- Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD.

## 📄 Licença

MIT
