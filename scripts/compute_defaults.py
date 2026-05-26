"""Calcula valores padrão (moda/mediana) do conjunto de treino para usar como
defaults na demo Streamlit. Salva em src/defaults.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features import NUMERIC_COLS, CATEGORICAL_COLS

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
df = pd.read_parquet(PROCESSED / "train.parquet")

defaults = {}
for col in NUMERIC_COLS:
    defaults[col] = float(df[col].median())
for col in CATEGORICAL_COLS:
    defaults[col] = str(df[col].mode().iloc[0])

# Valores únicos das categóricas (para popular dropdowns)
choices = {col: sorted(df[col].astype(str).unique().tolist()) for col in CATEGORICAL_COLS}

out_path = Path(__file__).resolve().parents[1] / "src" / "defaults.py"
with open(out_path, "w", encoding="utf-8") as f:
    f.write('"""Valores padrão e opções de dropdown extraídos do treino."""\n\n')
    f.write(f"DEFAULTS = {defaults!r}\n\n")
    f.write(f"CHOICES = {choices!r}\n")

print(f"Salvo em {out_path}")
print("\nDefaults:")
for k, v in defaults.items():
    print(f"  {k}: {v}")
