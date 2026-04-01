"""
metrics_engine.py
-----------------
Funciones de consulta sobre el DataFrame en formato long.
Cada función recibe el df ya preparado (post melt + dropna).
"""

import logging
import pandas as pd
import numpy as np
from utils import normalize_country

logger = logging.getLogger(__name__)

# Orden cronológico correcto (L8W_ROLL = más antigua, L0W_ROLL = más reciente)
WEEK_ORDER = [f"L{i}W_ROLL" for i in range(8, -1, -1)]
WEEK_LABEL = {f"L{i}W_ROLL": f"Semana -{i}" for i in range(8, -1, -1)}
WEEK_LABEL["L0W_ROLL"] = "Semana actual"


def get_top_zones(df: pd.DataFrame, metric: str, country: str = None, top_n: int = 5) -> pd.DataFrame:
    """Top N zonas por valor actual (L0W_ROLL) para una métrica dada."""
    country = normalize_country(country)

    filtered = df[df["WEEK"] == "L0W_ROLL"]
    filtered = filtered[filtered["METRIC"].str.contains(metric, case=False, na=False, regex=False)]
    if country:
        filtered = filtered[filtered["COUNTRY"] == country]

    return (
        filtered
        .sort_values("VALUE", ascending=False)
        .drop_duplicates(subset=["COUNTRY", "CITY", "ZONE"])
        .head(top_n)[["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "VALUE"]]
        .reset_index(drop=True)
    )


def get_trend(df: pd.DataFrame, metric: str, zone: str) -> pd.DataFrame:
    """
    Evolución semanal de una métrica en una zona específica.
    Retorna una fila por semana en orden cronológico (L8W_ROLL → L0W_ROLL).
    """
    df_filtered = df[
        (df["METRIC"].str.contains(metric, case=False, na=False, regex=False)) &
        (df["ZONE"].str.lower() == zone.lower())
    ]

    if df_filtered.empty:
        return df_filtered

    # Colapsar duplicados (zonas que aparecen dos veces en el raw) tomando la media
    df_agg = df_filtered.groupby("WEEK", as_index=False)["VALUE"].mean()

    # Orden cronológico correcto
    week_rank = {w: i for i, w in enumerate(WEEK_ORDER)}
    df_agg["_rank"] = df_agg["WEEK"].map(week_rank)
    df_agg = df_agg.sort_values("_rank").drop(columns="_rank")
    df_agg["SEMANA"] = df_agg["WEEK"].map(WEEK_LABEL)
    df_agg["VALUE"]  = df_agg["VALUE"].round(4)

    return df_agg[["SEMANA", "WEEK", "VALUE"]].reset_index(drop=True)


def compare_zone_types(df: pd.DataFrame, metric: str, country: str = None) -> pd.DataFrame:
    """Compara el promedio de una métrica entre Wealthy y Non Wealthy."""
    country = normalize_country(country)

    filtered = df[df["WEEK"] == "L0W_ROLL"]
    filtered = filtered[filtered["METRIC"].str.contains(metric, case=False, na=False, regex=False)]
    if country:
        filtered = filtered[filtered["COUNTRY"] == country]

    n_null = filtered["VALUE"].isna().sum()
    if n_null > 0:
        logger.warning(f"{n_null} NaN omitidos del promedio para {metric}")

    comparison = (
        filtered
        .groupby("ZONE_TYPE")["VALUE"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "PROMEDIO", "count": "N_ZONAS"})
        .sort_values("PROMEDIO", ascending=False)
    )
    comparison["PROMEDIO"] = comparison["PROMEDIO"].round(4)
    return comparison


def get_aggregation(df: pd.DataFrame, metric: str, group_by: str = "COUNTRY") -> pd.DataFrame:
    """
    Promedio de una métrica agrupado por dimensión (país, tipo, ciudad).
    group_by: 'COUNTRY' | 'CITY' | 'ZONE_TYPE' | 'ZONE_PRIORITIZATION'
    """
    valid_groups = {"COUNTRY", "CITY", "ZONE_TYPE", "ZONE_PRIORITIZATION"}
    if group_by not in valid_groups:
        group_by = "COUNTRY"

    filtered = df[df["WEEK"] == "L0W_ROLL"]
    filtered = filtered[filtered["METRIC"].str.contains(metric, case=False, na=False, regex=False)]

    result = (
        filtered
        .groupby(group_by)["VALUE"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "PROMEDIO", "count": "N_ZONAS"})
        .sort_values("PROMEDIO", ascending=False)
    )
    result["PROMEDIO"] = result["PROMEDIO"].round(4)
    return result


def get_multivariable(
    df: pd.DataFrame,
    metric_high: str,
    metric_low: str,
    country: str = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Zonas con valor alto en metric_high Y bajo en metric_low simultáneamente.
    Usa la mediana como umbral (robusto ante outliers como Lead Penetration en Ecuador).
    """
    country = normalize_country(country)
    latest = df[df["WEEK"] == "L0W_ROLL"].copy()
    if country:
        latest = latest[latest["COUNTRY"] == country]

    df_high = (
        latest[latest["METRIC"].str.contains(metric_high, case=False, na=False, regex=False)]
        [["COUNTRY", "CITY", "ZONE", "VALUE"]]
        .drop_duplicates(subset=["COUNTRY", "CITY", "ZONE"])
        .rename(columns={"VALUE": "VAL_HIGH"})
    )
    df_low = (
        latest[latest["METRIC"].str.contains(metric_low, case=False, na=False, regex=False)]
        [["COUNTRY", "CITY", "ZONE", "VALUE"]]
        .drop_duplicates(subset=["COUNTRY", "CITY", "ZONE"])
        .rename(columns={"VALUE": "VAL_LOW"})
    )

    merged = df_high.merge(df_low, on=["COUNTRY", "CITY", "ZONE"], how="inner")
    if merged.empty:
        return merged

    thr_high = merged["VAL_HIGH"].median()
    thr_low  = merged["VAL_LOW"].median()

    result = (
        merged[
            (merged["VAL_HIGH"] > thr_high) &
            (merged["VAL_LOW"]  < thr_low)
        ]
        .sort_values("VAL_HIGH", ascending=False)
        .head(top_n)
        .rename(columns={"VAL_HIGH": metric_high[:25], "VAL_LOW": metric_low[:25]})
        .reset_index(drop=True)
    )
    return result
