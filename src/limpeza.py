"""Reproduz a preparação da base de aluguel por cidade.

Execute na raiz do repositório com ``python src/limpeza.py``.
Os arquivos de saída existentes só são preservados ou substituídos quando
coincidem exatamente com a reprodução; divergências interrompem o processo.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DATA_PATH = PROCESSED_DIR / "alugueis_br_limpos_iqr.csv"
REPORT_PATH = PROCESSED_DIR / "relatorio_limpeza_alugueis.csv"
DATA_COLUMNS = [
    "mes", "bairro", "transacao", "mediana_m2", "p25_m2", "p75_m2",
    "anuncios_ativos_media_dia", "novos_anuncios", "dias_no_mercado_medio", "cidade",
]
REPORT_COLUMNS = [
    "arquivo(s)", "cidade", "registros_originais_aluguel",
    "valores_ausentes_mediana_m2", "valores_invalidos_mediana_m2",
    "outliers_iqr_removidos", "percentis_incoerentes_removidos",
    "q1_mediana_m2", "q3_mediana_m2", "limite_inferior_iqr_m2",
    "limite_superior_iqr_m2", "duplicatas_exatas_removidas",
    "registros_restantes", "bairros_restantes", "meses_restantes",
]


def read_raw_csv(path: Path) -> pd.DataFrame:
    """Lê CSV com ou sem a linha inicial de metadados da fonte."""
    with path.open("r", encoding="utf-8-sig") as file:
        first_line = file.readline()
    skiprows = 1 if first_line.lstrip().startswith("#") else 0
    return pd.read_csv(path, encoding="utf-8-sig", skiprows=skiprows)


def build_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_files = sorted(RAW_DIR.glob("*.csv"))
    if not raw_files:
        raise FileNotFoundError(f"Nenhum CSV encontrado em {RAW_DIR}")

    cleaned_cities: list[pd.DataFrame] = []
    report_rows: list[dict] = []
    for path in raw_files:
        data = read_raw_csv(path)
        required = {"mes", "bairro", "transacao", "mediana_m2"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"{path.name} não contém colunas obrigatórias: {sorted(missing)}")

        data = data.loc[data["transacao"].astype("string").str.strip().str.lower().eq("aluguel")].copy()
        for column in data.select_dtypes(include=["object", "string"]).columns:
            data[column] = data[column].astype("string").str.strip()
        data["mediana_m2"] = pd.to_numeric(data["mediana_m2"], errors="coerce")
        original_count = len(data)
        missing_count = int(data["mediana_m2"].isna().sum())
        invalid_count = int((data["mediana_m2"].notna() & data["mediana_m2"].le(0)).sum())
        data = data.dropna(subset=["mediana_m2"])
        data = data.loc[data["mediana_m2"].gt(0)].copy()

        q1 = float(data["mediana_m2"].quantile(0.25))
        q3 = float(data["mediana_m2"].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = data["mediana_m2"].lt(lower) | data["mediana_m2"].gt(upper)
        outlier_count = int(outlier_mask.sum())
        data = data.loc[~outlier_mask].copy()

        city = path.stem.removeprefix("guru-dados-")
        data["cidade"] = city
        absent_columns = set(DATA_COLUMNS) - set(data.columns)
        if absent_columns:
            raise ValueError(f"{path.name} não contém colunas finais: {sorted(absent_columns)}")
        data = data[DATA_COLUMNS]
        cleaned_cities.append(data)

        report_rows.append({
            "arquivo(s)": path.name,
            "cidade": city,
            "registros_originais_aluguel": original_count,
            "valores_ausentes_mediana_m2": missing_count,
            "valores_invalidos_mediana_m2": invalid_count,
            "outliers_iqr_removidos": outlier_count,
            "percentis_incoerentes_removidos": 0,
            "q1_mediana_m2": q1,
            "q3_mediana_m2": q3,
            "limite_inferior_iqr_m2": lower,
            "limite_superior_iqr_m2": upper,
            "duplicatas_exatas_removidas": 0,
            "registros_restantes": len(data),
            "bairros_restantes": data["bairro"].nunique(),
            "meses_restantes": data["mes"].nunique(),
        })

    return (
        pd.concat(cleaned_cities, ignore_index=True)[DATA_COLUMNS]
        .sort_values(["cidade", "mes", "bairro"], kind="stable")
        .reset_index(drop=True),
        pd.DataFrame(report_rows, columns=REPORT_COLUMNS),
    )


def same_csv_contents(expected: pd.DataFrame, path: Path) -> bool:
    if not path.exists():
        return False
    try:
        current = pd.read_csv(path, encoding="utf-8-sig")
        if list(current.columns) != list(expected.columns) or len(current) != len(expected):
            return False
        # CSV round-trips can change integer-looking floats into integers; compare
        # normalized values while retaining row order and exact numerical values.
        left = expected.copy()
        right = current.copy()
        for column in left.columns:
            if pd.api.types.is_numeric_dtype(left[column]):
                left[column] = pd.to_numeric(left[column], errors="raise").astype("float64")
                right[column] = pd.to_numeric(right[column], errors="raise").astype("float64")
            else:
                left[column] = left[column].astype("string")
                right[column] = right[column].astype("string")
        return left.equals(right)
    except (OSError, ValueError, TypeError, pd.errors.ParserError):
        return False


def write_or_verify(frame: pd.DataFrame, path: Path) -> bool:
    """Preserve identical output; refuse to overwrite a divergent existing file."""
    if path.exists():
        if same_csv_contents(frame, path):
            print(f"Reprodução idêntica: {path.relative_to(ROOT)}")
            return True
        print(f"DIVERGÊNCIA: {path.relative_to(ROOT)} não corresponde à reprodução.")
        return False
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Arquivo gerado: {path.relative_to(ROOT)}")
    return True


def main() -> int:
    print("Preparando dados de aluguel…")
    data, report = build_outputs()
    print(f"Registros após limpeza: {len(data):,}".replace(",", "."))
    if len(data) != 17_816:
        print("ERRO: a contagem final difere dos 17.816 registros esperados.")
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    existing_outputs = ((data, DATA_PATH), (report, REPORT_PATH))
    divergent = [path for frame, path in existing_outputs
                 if path.exists() and not same_csv_contents(frame, path)]
    if divergent:
        for path in divergent:
            print(f"DIVERGÊNCIA: {path.relative_to(ROOT)} não corresponde à reprodução.")
        print("Nenhum arquivo foi sobrescrito ou parcialmente gerado; investigue antes de continuar.")
        return 1

    data_ok = write_or_verify(data, DATA_PATH)
    report_ok = write_or_verify(report, REPORT_PATH)
    if not (data_ok and report_ok):
        print("Nenhum arquivo divergente foi sobrescrito; investigue antes de continuar.")
        return 1
    print("Limpeza concluída; base e relatório conferidos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
