"""Validação rápida do load do dataset."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load, make_binary_target

df = load()
print(f"Shape: {df.shape}")
print(f"Colunas: {len(df.columns)}")
print()
print("Distribuição readmitted:")
print(df["readmitted"].value_counts())
print()
df2 = make_binary_target(df)
rate = df2["target"].mean() * 100
print(f"Taxa de readmissão em 30 dias: {rate:.2f}%")
print(f"Total de positivos: {df2['target'].sum():,}")
print()
print("Missing por coluna (top 10):")
missing = df.isna().sum().sort_values(ascending=False)
print(missing[missing > 0].head(10))
