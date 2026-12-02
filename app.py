"""Interface Streamlit para estimativas de aluguel por m²."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "alugueis_br_limpos_iqr.csv"
MODEL_PATH = ROOT_DIR / "models" / "estimador_aluguel.joblib"

EXPECTED_FEATURES = ["cidade", "bairro", "ano", "mes_seno", "mes_cosseno"]
REQUIRED_COLUMNS = {"mes", "cidade", "bairro", "mediana_m2"}
CITY_NAMES = {
    "belem-pa": "Belém",
    "belo-horizonte-mg": "Belo Horizonte",
    "campo-grande-ms": "Campo Grande",
    "cuiaba-mt": "Cuiabá",
    "curitiba-pr": "Curitiba",
    "florianopolis-sc": "Florianópolis",
    "fortaleza-ce": "Fortaleza",
    "goiania-go": "Goiânia",
    "joao-pessoa-pb": "João Pessoa",
    "porto-alegre-rs": "Porto Alegre",
    "recife-pe": "Recife",
    "salvador-ba": "Salvador",
    "sao-paulo-sp": "São Paulo",
}


@st.cache_data(show_spinner="Carregando bairros e períodos disponíveis…")
def load_data(path: str) -> pd.DataFrame:
    """Carrega a base processada sem alterá-la."""
    data = pd.read_csv(path, encoding="utf-8-sig", dtype={"mes": "string"})
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"A base não contém as colunas necessárias: {', '.join(sorted(missing))}.")
    data["mes"] = data["mes"].astype("string").str.slice(0, 7)
    data["cidade"] = data["cidade"].astype("string").str.strip()
    data["bairro"] = data["bairro"].astype("string").str.strip()
    if data[["mes", "cidade", "bairro"]].isna().any().any():
        raise ValueError("A base possui mês, cidade ou bairro ausente em registros usados pela interface.")
    return data


@st.cache_resource(show_spinner="Carregando o modelo salvo…")
def load_artifact(path: str) -> dict:
    """Carrega e valida o artefato existente; não treina nem altera o modelo."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("O artefato do modelo não possui o formato esperado.")
    if "modelo" not in artifact or not hasattr(artifact["modelo"], "predict"):
        raise ValueError("O artefato não contém um pipeline de previsão válido.")
    if artifact.get("alvo") != "mediana_m2":
        raise ValueError("O modelo salvo não estima a variável mediana_m2.")
    if artifact.get("features") != EXPECTED_FEATURES:
        raise ValueError("As variáveis do artefato não correspondem ao esquema esperado pela aplicação.")
    periodo_teste = artifact.get("periodo_teste")
    if not isinstance(periodo_teste, dict) or not {"inicio", "fim"}.issubset(periodo_teste):
        raise ValueError("O artefato não informa o intervalo temporal de teste do modelo.")
    return artifact


def build_model_input(
    city: str,
    neighborhood: str,
    estimate_month: str,
    area_m2: Real,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Monta uma linha com as entradas exatas do pipeline.

    A área é validada aqui, mas deliberadamente não entra no DataFrame do modelo.
    """
    if isinstance(area_m2, bool) or not isinstance(area_m2, Real):
        raise ValueError("Informe uma área numérica em metros quadrados.")
    if not math.isfinite(float(area_m2)) or float(area_m2) <= 0:
        raise ValueError("A área deve ser um número maior que zero.")
    if not city or not neighborhood:
        raise ValueError("Selecione uma cidade e um bairro disponíveis.")

    try:
        month_date = pd.to_datetime(estimate_month, format="%Y-%m", errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Não foi possível determinar o mês da estimativa.") from exc

    month_number = int(month_date.month)
    values = {
        "cidade": city,
        "bairro": neighborhood,
        "ano": float(month_date.year),
        "mes_seno": float(np.sin(2 * np.pi * month_number / 12)),
        "mes_cosseno": float(np.cos(2 * np.pi * month_number / 12)),
    }
    model_features = features or EXPECTED_FEATURES
    if model_features != EXPECTED_FEATURES:
        raise ValueError("A ordem ou a estrutura das variáveis do modelo é incompatível.")
    return pd.DataFrame([[values[column] for column in model_features]], columns=model_features)


def round_currency(value: Real | Decimal) -> Decimal:
    """Arredonda valores monetários para centavos com regra comercial."""
    try:
        decimal_value = Decimal(str(value))
        if not decimal_value.is_finite():
            raise ValueError("O valor monetário precisa ser finito.")
        return decimal_value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except Exception as exc:
        raise ValueError("Não foi possível arredondar o valor monetário.") from exc


def calculate_display_estimates(predicted_per_m2: Real, area_m2: Real) -> tuple[Decimal, Decimal]:
    """Calcula o total a partir do mesmo valor por m² mostrado na interface."""
    rate_display = round_currency(predicted_per_m2)
    area = Decimal(str(area_m2))
    if not area.is_finite() or area <= 0:
        raise ValueError("A área deve ser um número maior que zero.")
    monthly_display = round_currency(rate_display * area)
    return rate_display, monthly_display


def historical_records_before(
    data: pd.DataFrame,
    city: str,
    neighborhood: str,
    last_complete_month: str,
) -> pd.DataFrame:
    """Retorna observações da combinação até o último mês completo informado."""
    try:
        cutoff_period = pd.Period(last_complete_month, freq="M")
    except (TypeError, ValueError) as exc:
        raise ValueError("O último mês completo precisa estar no formato AAAA-MM.") from exc

    row_periods = pd.to_datetime(
        data["mes"].astype("string").str.slice(0, 7),
        format="%Y-%m",
        errors="coerce",
    ).dt.to_period("M")
    mask = (
        data["cidade"].astype(str).eq(city)
        & data["bairro"].astype(str).eq(neighborhood)
        & row_periods.le(cutoff_period)
    )
    history = data.loc[mask].copy()
    history["mediana_m2"] = pd.to_numeric(history["mediana_m2"], errors="coerce")
    history = history.dropna(subset=["mediana_m2"])
    history["_periodo"] = row_periods.loc[history.index]
    return history.sort_values("_periodo").drop(columns="_periodo")


def get_city_mae(artifact: dict, city: str) -> float | None:
    """Obtém o MAE de teste registrado para uma cidade, quando disponível."""
    for metrics in artifact.get("metricas_teste_por_cidade", []):
        if metrics.get("cidade") == city:
            try:
                value = float(metrics["MAE"])
            except (KeyError, TypeError, ValueError):
                return None
            return value if math.isfinite(value) else None
    return None


def find_last_complete_month(
    data: pd.DataFrame,
    end_month: str,
    total_coverage_threshold: float = 0.80,
    city_coverage_threshold: float = 0.50,
    comparison_months: int = 3,
) -> str | None:
    """Infere o mês completo mais recente por cobertura total e por cidade.

    Um mês precisa conter todas as cidades observadas no período de comparação,
    ao menos 80% da mediana do volume total dos três meses anteriores e, para
    cada cidade, ao menos 50% da mediana de seus registros nesses meses.
    """
    monthly = data[["mes", "cidade"]].dropna().copy()
    monthly["mes"] = monthly["mes"].astype(str).str.slice(0, 7)
    city_month_counts = monthly.groupby(["mes", "cidade"]).size().unstack(fill_value=0)
    months = sorted(city_month_counts.index.tolist())
    if not months:
        return None

    eligible = [month for month in months if month <= end_month]
    for month in reversed(eligible):
        month_position = months.index(month)
        if month_position < comparison_months:
            continue
        previous_months = months[month_position - comparison_months:month_position]
        expected = [
            (pd.Period(month, freq="M") - offset).strftime("%Y-%m")
            for offset in range(comparison_months, 0, -1)
        ]
        if previous_months != expected:
            continue

        previous_counts = city_month_counts.loc[previous_months]
        previous_total_median = float(previous_counts.sum(axis=1).median())
        current_counts = city_month_counts.loc[month]
        if previous_total_median <= 0:
            continue
        if float(current_counts.sum()) < total_coverage_threshold * previous_total_median:
            continue

        previous_city_medians = previous_counts.median(axis=0)
        cities_with_history = previous_city_medians[previous_city_medians > 0].index
        if len(cities_with_history) == 0 or (current_counts.loc[cities_with_history] <= 0).any():
            continue
        city_thresholds = previous_city_medians.loc[cities_with_history] * city_coverage_threshold
        if (current_counts.loc[cities_with_history] < city_thresholds).any():
            continue
        return month
    return None


def create_history_figure(
    history_records: pd.DataFrame,
    reference_month: str,
    model_estimate: float,
    neighborhood: str,
    max_points: int = 12,
):
    """Mostra medianas, média móvel histórica e estimativa do mês seguinte."""
    chart_history = history_records.copy()
    if not chart_history.empty:
        chart_history["mediana_m2"] = chart_history["mediana_m2"].astype(float)
        chart_history["media_movel_3m"] = chart_history["mediana_m2"].rolling(
            window=3, min_periods=3
        ).mean()
        chart_history = chart_history.tail(max_points)

    figure, axis = plt.subplots(figsize=(8.5, 3.8))
    if not chart_history.empty:
        history_dates = pd.to_datetime(chart_history["mes"].astype(str) + "-01")
        history_values = chart_history["mediana_m2"].astype(float)
        axis.plot(
            history_dates,
            history_values,
            color="#2563a6",
            marker="o",
            linewidth=2,
            markersize=5,
            label="Mediana mensal observada",
        )
        axis.plot(
            history_dates,
            chart_history["media_movel_3m"],
            color="#2e8b57",
            linestyle="--",
            linewidth=2,
            marker=".",
            markersize=6,
            label="Média móvel (3 meses)",
        )
        axis.scatter(
            history_dates.iloc[-1],
            history_values.iloc[-1],
            s=85,
            color="#123b5d",
            edgecolor="white",
            linewidth=1,
            zorder=4,
            label="Último valor histórico",
        )

    reference_date = pd.to_datetime(f"{reference_month}-01")
    axis.scatter(
        reference_date,
        model_estimate,
        s=150,
        marker="*",
        color="#e67e22",
        edgecolor="#8a4b08",
        linewidth=0.7,
        zorder=5,
        label="Estimativa Random Forest",
    )
    tick_dates = list(pd.to_datetime(chart_history["mes"].astype(str) + "-01"))
    tick_dates.append(reference_date)
    axis.set_xticks(tick_dates)
    axis.set_xticklabels([date.strftime("%Y-%m") for date in tick_dates], rotation=35, ha="right")
    axis.set_title(f"Histórico e estimativa — {neighborhood}")
    axis.set_xlabel("Mês")
    axis.set_ylabel("Valor por m² (R$)")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, loc="best")
    figure.tight_layout()
    return figure


def format_month_pt(month: str) -> str:
    """Formata AAAA-MM com o nome do mês em português."""
    month_date = pd.to_datetime(month, format="%Y-%m", errors="raise")
    month_names = [
        "janeiro", "fevereiro", "março", "abril", "maio", "junho",
        "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
    ]
    return f"{month_names[month_date.month - 1]} de {month_date.year}"


def format_brl(value: Real | Decimal) -> str:
    """Formata um valor no padrão monetário brasileiro, arredondado a centavos."""
    rounded = round_currency(value)
    return f"R$ {rounded:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


st.set_page_config(page_title="Estimador de Aluguel", page_icon="🏠", layout="centered")
st.markdown(
    """
    <style>
      .block-container {max-width: 820px; padding-top: 2.2rem; padding-bottom: 3rem;}
      .intro {color: #52616b; font-size: 1.05rem; margin-top: -0.35rem;}
      .small-note {color: #5c6870; font-size: .91rem; line-height: 1.55;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Estimador de Aluguel")
st.markdown(
    '<p class="intro">Consulte uma estimativa de aluguel por metro quadrado para cidades e bairros '
    "brasileiros. Informe a localização e a área do imóvel para obter uma estimativa mensal baseada "
    "em dados históricos de mercado. O resultado não representa uma avaliação individual do imóvel.</p>",
    unsafe_allow_html=True,
)

try:
    data = load_data(str(DATA_PATH))
    artifact = load_artifact(str(MODEL_PATH))
except FileNotFoundError as exc:
    st.error(f"Arquivo necessário não encontrado: {exc.filename or exc}.")
    st.stop()
except Exception as exc:
    st.error(f"Não foi possível preparar o estimador: {exc}")
    st.stop()

last_complete_month = find_last_complete_month(data, str(data["mes"].astype(str).max()))
if last_complete_month is None:
    st.error("Não foi possível identificar um mês completo na base; a estimativa não pode ser calculada.")
    st.stop()
estimate_month = (pd.Period(last_complete_month, freq="M") + 1).strftime("%Y-%m")
city_options = sorted(data["cidade"].dropna().astype(str).unique())
if not city_options:
    st.error("A base não contém cidades disponíveis para consulta.")
    st.stop()

st.subheader("Dados para a estimativa")

selected_city = st.selectbox(
    "Cidade",
    options=city_options,
    format_func=lambda value: CITY_NAMES.get(value, value.replace("-", " ").title()),
    help="As cidades são obtidas diretamente da base processada.",
)

city_history = data.loc[
    data["cidade"].astype(str).eq(selected_city)
    & data["mes"].astype(str).le(last_complete_month)
].copy()
latest_month_neighborhoods = set(
    city_history.loc[city_history["mes"].astype(str).eq(last_complete_month), "bairro"]
    .dropna().astype(str)
)
latest_by_neighborhood = city_history.groupby("bairro")["mes"].max().astype(str).to_dict()
neighborhood_options = sorted(
    city_history["bairro"].dropna().astype(str).unique(),
    key=lambda neighborhood: (
        neighborhood not in latest_month_neighborhoods,
        -int(latest_by_neighborhood[neighborhood].replace("-", "")),
        neighborhood.casefold(),
    ),
)

if not neighborhood_options:
    st.warning("Não há bairros dessa cidade com histórico utilizável até o último mês completo.")
    st.stop()

selected_neighborhood = st.selectbox(
    "Bairro",
    options=neighborhood_options,
    help="Bairros com registro no último mês completo aparecem primeiro; os demais têm histórico anterior.",
)

neighborhood_history = historical_records_before(
    city_history, selected_city, selected_neighborhood, last_complete_month
)
if neighborhood_history.empty:
    st.warning("Não há histórico utilizável para essa combinação de cidade e bairro.")
    st.stop()
if selected_neighborhood not in latest_month_neighborhoods:
    last_neighborhood_month = str(neighborhood_history.iloc[-1]["mes"])
    st.info(
        f"Este bairro não tem registro em {format_month_pt(last_complete_month)}. "
        f"A referência histórica mais recente é de {format_month_pt(last_neighborhood_month)}; "
        "os dados deste bairro são mais antigos."
    )
area_m2 = st.number_input(
    "Área do imóvel (m²)",
    min_value=0.1,
    value=70.0,
    step=5.0,
    format="%.2f",
    help="A área só multiplica a estimativa por m²; ela não é uma variável do modelo.",
)

training_end = str(artifact["periodo_treinamento"]["fim"])
training_data = data.loc[data["mes"].astype(str).le(training_end)]
known_city_neighborhoods = set(
    zip(training_data["cidade"].astype(str), training_data["bairro"].astype(str))
)
unknown_neighborhood = (selected_city, selected_neighborhood) not in known_city_neighborhoods
if unknown_neighborhood:
    st.warning(
        "Esta combinação de cidade e bairro não apareceu no treinamento. "
        "O pipeline consegue processá-la, porém não aprendeu esse padrão conjunto."
    )

if st.button("Calcular estimativa", type="primary", use_container_width=True):
    try:
        model_input = build_model_input(
            selected_city,
            selected_neighborhood,
            estimate_month,
            area_m2,
            artifact["features"],
        )
        estimate_per_m2 = float(artifact["modelo"].predict(model_input)[0])
        if not math.isfinite(estimate_per_m2) or estimate_per_m2 <= 0:
            raise ValueError("O modelo não retornou um valor positivo e finito por metro quadrado.")
        estimate_per_m2_display, monthly_estimate = calculate_display_estimates(
            estimate_per_m2, area_m2
        )
        if estimate_per_m2_display <= 0:
            raise ValueError("A previsão é inferior a R$ 0,01 por m² e não pode ser exibida como estimativa positiva.")
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Não foi possível calcular a estimativa: {exc}")
    except Exception as exc:
        st.error(f"Ocorreu um erro ao executar o pipeline salvo: {exc}")
    else:
        history_records = neighborhood_history
        historical = history_records.iloc[-1]
        city_mae = get_city_mae(artifact, selected_city)

        st.divider()
        st.subheader(f"Estimativa para {format_month_pt(estimate_month)}")
        st.caption("Previsão produzida pelo Random Forest salvo no projeto.")
        with st.container(border=True):
            col_monthly, col_per_m2, col_mae = st.columns([1.2, 1, 1])
            with col_monthly:
                st.metric("Aluguel mensal estimado", format_brl(monthly_estimate))
            with col_per_m2:
                st.metric("Estimativa por m²", f"{format_brl(estimate_per_m2_display)}/m²")
            with col_mae:
                mae_label = f"{format_brl(city_mae)}/m²" if city_mae is not None else "Indisponível"
                st.metric("MAE absoluto médio na avaliação (cidade)", mae_label)
        st.caption(
            "O MAE resume o erro médio absoluto observado para esta cidade no conjunto de teste. "
            "É uma referência de desempenho médio, não uma margem de erro garantida nem um intervalo de confiança."
        )

        result_details = st.columns(3)
        result_details[0].write(f"**Cidade**\n\n{CITY_NAMES.get(selected_city, selected_city)}")
        result_details[1].write(f"**Bairro**\n\n{selected_neighborhood}")
        area_label = f"{float(area_m2):,.2f} m²".replace(",", "_").replace(".", ",").replace("_", ".")
        result_details[2].write(f"**Área informada**\n\n{area_label}")
        st.write(f"**Período da estimativa:** {format_month_pt(estimate_month)}")
        st.caption(
            "O aluguel mensal ilustrativo é uma multiplicação matemática da estimativa por m² "
            "pela área informada; não é uma avaliação individual do imóvel."
        )

        st.subheader("Referência histórica")
        historical_month = str(historical["mes"])[:7]
        historical_rate, historical_total = calculate_display_estimates(
            float(historical["mediana_m2"]), area_m2
        )
        with st.container(border=True):
            historic_rate_col, historic_total_col = st.columns(2)
            with historic_rate_col:
                st.metric("Último valor observado por m²", f"{format_brl(historical_rate)}/m²")
            with historic_total_col:
                st.metric("Valor para a área informada", format_brl(historical_total))
            st.write(f"**Mês e ano da observação:** {format_month_pt(historical_month)}")
        st.caption(
            "Esta referência é o último valor histórico disponível até o último mês completo. "
            "Serve apenas para comparação e não é uma previsão produzida pelo Random Forest."
        )

        figure = create_history_figure(
            history_records,
            estimate_month,
            estimate_per_m2,
            selected_neighborhood,
        )
        st.pyplot(figure)
        plt.close(figure)
        st.caption(
            "O gráfico mostra até os 12 registros históricos mais recentes até o último mês completo. "
            "A estrela representa a estimativa do Random Forest para o mês seguinte, não um valor observado."
        )

st.divider()
st.markdown(
    "**Limitações**  \n"
    "A estimativa utiliza medianas históricas agregadas por cidade, bairro e mês e não representa "
    "uma avaliação individualizada. O modelo não considera número de quartos, banheiros, vagas, "
    "estado de conservação nem a localização específica dentro do bairro. A área é usada somente "
    "para multiplicar o valor estimado por m²; ela não foi aprendida pelo modelo. A precisão pode "
    "variar entre cidades e bairros, e o desempenho observado não garante a precisão para um imóvel específico."
)
