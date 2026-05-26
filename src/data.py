"""Download e carregamento do dataset Diabetes 130-US hospitals (UCI)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_FILE = RAW_DIR / "diabetic_data.csv"
IDS_FILE = RAW_DIR / "IDS_mapping.csv"

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
LOCAL_ZIP = RAW_DIR / "uci_diabetes.zip"


def download(verify_ssl: bool = True) -> Path:
    """Baixa o ZIP do UCI e extrai diabetic_data.csv em data/raw/.

    Se a verificação SSL falhar (problema comum em ambientes Windows/Anaconda),
    tenta novamente com verify=False emitindo um aviso.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_FILE.exists():
        print(f"[skip] Dataset já existe em {RAW_FILE}")
        return RAW_FILE

    # Se já temos o ZIP local, pula download.
    if LOCAL_ZIP.exists():
        print(f"[skip] ZIP já presente em {LOCAL_ZIP}, apenas extraindo.")
        raw_bytes = LOCAL_ZIP.read_bytes()
    else:
        print(f"Baixando {UCI_ZIP_URL} ...")
        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            resp = requests.get(UCI_ZIP_URL, headers=headers, timeout=120, verify=verify_ssl)
            resp.raise_for_status()
        except requests.exceptions.SSLError:
            print("[aviso] Falha SSL — tentando novamente sem verificação (ambiente local).")
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            resp = requests.get(UCI_ZIP_URL, headers=headers, timeout=120, verify=False)
            resp.raise_for_status()
        raw_bytes = resp.content
        LOCAL_ZIP.write_bytes(raw_bytes)

    print(f"Download OK ({len(raw_bytes) / 1024:.0f} KB). Extraindo...")
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as outer:
        names = outer.namelist()
        # Alguns mirrors aninham um segundo ZIP; tratar ambos os casos.
        inner_zip_name = next((n for n in names if n.lower().endswith(".zip")), None)
        if inner_zip_name is not None:
            with outer.open(inner_zip_name) as inner_fp:
                inner_bytes = inner_fp.read()
            zf = zipfile.ZipFile(io.BytesIO(inner_bytes))
        else:
            zf = outer

        with zf:
            for member in zf.namelist():
                base = Path(member).name
                if base.lower() == "diabetic_data.csv":
                    with zf.open(member) as src, open(RAW_FILE, "wb") as dst:
                        dst.write(src.read())
                elif base.lower() == "ids_mapping.csv":
                    with zf.open(member) as src, open(IDS_FILE, "wb") as dst:
                        dst.write(src.read())

    if not RAW_FILE.exists():
        raise RuntimeError("diabetic_data.csv não encontrado no ZIP do UCI.")

    print(f"Salvo em {RAW_FILE}")
    return RAW_FILE


def load() -> pd.DataFrame:
    """Carrega o dataset bruto. Faz download se necessário."""
    if not RAW_FILE.exists():
        download()
    df = pd.read_csv(RAW_FILE, na_values=["?"])
    return df


def make_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Recodifica `readmitted` para alvo binário: 1 se <30 dias, 0 caso contrário."""
    out = df.copy()
    out["target"] = (out["readmitted"] == "<30").astype(int)
    return out


if __name__ == "__main__":
    path = download()
    df = load()
    print(f"\nShape: {df.shape}")
    print(f"Colunas: {list(df.columns)}")
    print(f"\nDistribuição readmitted:\n{df['readmitted'].value_counts()}")
