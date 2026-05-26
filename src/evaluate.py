"""Funções de avaliação para o problema de readmissão hospitalar.

Foco em métricas adequadas para classe desbalanceada (~11%) e contexto clínico:
- PR-AUC (primária)
- ROC-AUC (referência)
- Brier score (calibração)
- Recall@k (utilidade operacional)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def recall_at_k(y_true, y_score, k: float = 0.10) -> float:
    """Recall entre os top-k% de maior risco.

    Pergunta clínica: "se eu acompanhar os 10% mais arriscados,
    quantos dos que realmente readmitiram eu capturo?"
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    threshold_idx = max(1, int(n * k))
    top_k_idx = np.argsort(-y_score)[:threshold_idx]
    return y_true[top_k_idx].sum() / y_true.sum()


def precision_at_k(y_true, y_score, k: float = 0.10) -> float:
    """Precisão entre os top-k%."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    threshold_idx = max(1, int(n * k))
    top_k_idx = np.argsort(-y_score)[:threshold_idx]
    return y_true[top_k_idx].mean()


def evaluate(name: str, y_true, y_score) -> dict:
    """Calcula todas as métricas relevantes de uma vez."""
    return {
        "model": name,
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "brier": brier_score_loss(y_true, y_score),
        "recall@10%": recall_at_k(y_true, y_score, 0.10),
        "precision@10%": precision_at_k(y_true, y_score, 0.10),
        "recall@20%": recall_at_k(y_true, y_score, 0.20),
    }


def metrics_table(results: list[dict]) -> pd.DataFrame:
    """Monta tabela comparativa formatada."""
    df = pd.DataFrame(results).set_index("model")
    return df.round(4)
