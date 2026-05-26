"""Feature engineering e pipeline de pré-processamento.

Aplica as decisões tomadas no EDA (notebooks/01_eda.ipynb):
- Drop de colunas com missing massivo ou sem sinal clínico
- Filtro de altas por óbito (não podem readmitir)
- Agrupamento de códigos ICD-9 em categorias clínicas
- Idade ordinal
- Flags + valores categóricos para exames laboratoriais
- One-hot encoding das demais categóricas
- Split por paciente (group split) estratificado por target
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Constantes / mapeamentos
# ---------------------------------------------------------------------------

# Altas por óbito ou hospice — paciente não pode ser readmitido.
DEATH_DISCHARGE_IDS = {11, 13, 14, 19, 20, 21}

# Colunas que não contribuem ou têm missing inviável.
DROP_COLS = [
    "weight",          # ~97% missing
    "payer_code",      # ~40% missing, sem sinal clínico claro
    "encounter_id",    # identificador
    "patient_nbr",     # identificador (mantido só para group split)
    "readmitted",      # texto original do alvo
]

AGE_ORDINAL = {
    "[0-10)": 5,
    "[10-20)": 15,
    "[20-30)": 25,
    "[30-40)": 35,
    "[40-50)": 45,
    "[50-60)": 55,
    "[60-70)": 65,
    "[70-80)": 75,
    "[80-90)": 85,
    "[90-100)": 95,
}

NUMERIC_COLS = [
    "age_ordinal",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

CATEGORICAL_COLS = [
    "race",
    "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "medical_specialty",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
    "max_glu_serum",
    "A1Cresult",
    "metformin",
    "insulin",
    "change",
    "diabetesMed",
]


# ---------------------------------------------------------------------------
# Funções de limpeza / engenharia
# ---------------------------------------------------------------------------

def icd9_to_group(code) -> str:
    """Agrupa código ICD-9 em ~10 categorias clínicas (Strack et al., 2014)."""
    if pd.isna(code):
        return "Missing"
    s = str(code)
    if s.startswith(("V", "E")):
        return "Other"
    try:
        num = float(s)
    except ValueError:
        return "Other"
    n = int(num)
    if 390 <= num <= 459 or n == 785:
        return "Circulatory"
    if 460 <= num <= 519 or n == 786:
        return "Respiratory"
    if 520 <= num <= 579 or n == 787:
        return "Digestive"
    if 250 <= num < 251:
        return "Diabetes"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or n == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica todas as decisões de limpeza e engenharia em uma cópia do df.

    Espera o df com coluna `target` (binária) já criada por make_binary_target.
    Retorna o df pronto para entrar no ColumnTransformer.
    """
    out = df.copy()

    # 1. Remover gênero inválido (n=3)
    out = out[out["gender"] != "Unknown/Invalid"].copy()

    # 2. Remover altas por óbito/hospice
    out = out[~out["discharge_disposition_id"].isin(DEATH_DISCHARGE_IDS)].copy()

    # 3. Idade ordinal
    out["age_ordinal"] = out["age"].map(AGE_ORDINAL).astype(float)

    # 4. Agrupar ICD-9
    for col in ["diag_1", "diag_2", "diag_3"]:
        out[f"{col}_group"] = out[col].apply(icd9_to_group)

    # 5. Tratar missing em exames como categoria "NotMeasured"
    for col in ["max_glu_serum", "A1Cresult"]:
        out[col] = out[col].fillna("NotMeasured")

    # 6. Outras categóricas: missing → "Unknown"
    for col in ["race", "medical_specialty"]:
        out[col] = out[col].fillna("Unknown")

    # 7. Cappar long tail de internações prévias
    out["number_inpatient"] = out["number_inpatient"].clip(upper=10)
    out["number_emergency"] = out["number_emergency"].clip(upper=10)
    out["number_outpatient"] = out["number_outpatient"].clip(upper=10)

    # 8. IDs categóricos como string (são códigos, não números ordinais)
    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        out[col] = out[col].astype(str)

    # 9. Manter apenas colunas que vamos usar (+ patient_nbr para split, + target)
    keep = NUMERIC_COLS + CATEGORICAL_COLS + ["patient_nbr", "target"]
    out = out[keep].copy()

    return out


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Constrói o ColumnTransformer.

    Args:
        scale_numeric: se True aplica StandardScaler nas numéricas
            (necessário para regressão logística, dispensável para XGBoost).
    """
    numeric_pipe = Pipeline([("scaler", StandardScaler())]) if scale_numeric else "passthrough"

    categorical_pipe = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        min_frequency=20,  # categorias raríssimas viram "infrequent"
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def group_train_test_split(
    df: pd.DataFrame,
    target_col: str = "target",
    group_col: str = "patient_nbr",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split estratificado por target *e* agrupado por paciente.

    Garante que nenhum paciente apareça em mais de um conjunto.
    Estratificação aproximada via StratifiedGroupKFold.

    Returns:
        dict com chaves 'train', 'val', 'test' apontando para DataFrames.
    """
    # Primeiro corte: separar test
    n_test_folds = max(2, int(round(1 / test_size)))
    sgkf = StratifiedGroupKFold(n_splits=n_test_folds, shuffle=True, random_state=random_state)
    train_val_idx, test_idx = next(sgkf.split(df, df[target_col], df[group_col]))
    df_trainval = df.iloc[train_val_idx].copy()
    df_test = df.iloc[test_idx].copy()

    # Segundo corte: separar val do train
    val_frac_of_trainval = val_size / (1 - test_size)
    n_val_folds = max(2, int(round(1 / val_frac_of_trainval)))
    sgkf2 = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=random_state)
    train_idx, val_idx = next(
        sgkf2.split(df_trainval, df_trainval[target_col], df_trainval[group_col])
    )
    df_train = df_trainval.iloc[train_idx].copy()
    df_val = df_trainval.iloc[val_idx].copy()

    # Verificação: sem vazamento de paciente
    train_pat = set(df_train[group_col])
    val_pat = set(df_val[group_col])
    test_pat = set(df_test[group_col])
    assert not (train_pat & val_pat), "vazamento train/val"
    assert not (train_pat & test_pat), "vazamento train/test"
    assert not (val_pat & test_pat), "vazamento val/test"

    return {"train": df_train, "val": df_val, "test": df_test}


def split_xy(df: pd.DataFrame, target_col: str = "target") -> tuple[pd.DataFrame, pd.Series]:
    """Separa features (X) e alvo (y), descartando o id do paciente."""
    y = df[target_col]
    X = df.drop(columns=[target_col, "patient_nbr"])
    return X, y
