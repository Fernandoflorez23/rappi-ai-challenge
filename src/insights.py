"""
insights.py
-----------
Motor de insights automáticos. Analiza el dataset completo y genera
hallazgos en 5 categorías: anomalías, tendencias, benchmarking,
correlaciones y oportunidades.

Uso:
    from insights import generate_report
    report_md = generate_report(df)
"""

import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)

# Semanas en orden cronológico
WEEK_ORDER = [f"L{i}W_ROLL" for i in range(8, -1, -1)]

# Métricas donde MAYOR = MEJOR
HIGHER_IS_BETTER = {
    "Lead Penetration", "Perfect Orders", "Gross Profit UE",
    "% PRO Users Who Breakeven", "% Restaurants Sessions With Optimal Assortment",
    "Non-Pro PTC > OP", "Pro Adoption (Last Week Status)",
    "MLTV Top Verticals Adoption", "Restaurants SS > ATC CVR",
    "Restaurants SST > SS CVR", "Retail SST > SS CVR", "Turbo Adoption",
}
# Métricas donde MENOR = MEJOR
LOWER_IS_BETTER = {"Restaurants Markdowns / GMV"}


@dataclass
class Insight:
    category:       str          # anomaly | trend | benchmark | correlation | opportunity
    severity:       str          # critical | high | medium | low
    title:          str
    finding:        str
    impact:         str
    recommendation: str
    data:           dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _latest(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["WEEK"] == "L0W_ROLL"].copy()

def _wow_change(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Week-over-week change para una métrica: (L0W - L1W) / |L1W|."""
    l0 = df[df["WEEK"] == "L0W_ROLL"][["COUNTRY","CITY","ZONE","ZONE_TYPE","METRIC","VALUE"]].rename(columns={"VALUE":"V0"})
    l1 = df[df["WEEK"] == "L1W_ROLL"][["COUNTRY","CITY","ZONE","METRIC","VALUE"]].rename(columns={"VALUE":"V1"})
    merged = l0.merge(l1, on=["COUNTRY","CITY","ZONE","METRIC"])
    merged["WOW"] = (merged["V0"] - merged["V1"]) / merged["V1"].abs().replace(0, np.nan)
    return merged[merged["METRIC"] == metric]


# ─────────────────────────────────────────────────────────────────────────────
# 1. ANOMALÍAS — cambios >10% semana a semana
# ─────────────────────────────────────────────────────────────────────────────

def detect_anomalies(df: pd.DataFrame, threshold: float = 0.10) -> list[Insight]:
    insights = []

    for metric in df["METRIC"].unique():
        wow = _wow_change(df, metric)
        if wow.empty:
            continue

        wow["ABS_WOW"] = wow["WOW"].abs()
        is_hib = metric in HIGHER_IS_BETTER
        is_lib = metric in LOWER_IS_BETTER

        # Deterioro
        if is_hib:
            bad = wow[wow["WOW"] < -threshold].nlargest(5, "ABS_WOW")
        elif is_lib:
            bad = wow[wow["WOW"] > threshold].nlargest(5, "ABS_WOW")
        else:
            bad = wow[wow["WOW"] < -threshold].nlargest(5, "ABS_WOW")

        if not bad.empty:
            avg = bad["WOW"].mean()
            severity = "critical" if abs(avg) > 0.25 else "high"
            zones_str = ", ".join(
                f"{r.ZONE} ({r.COUNTRY}, {r.WOW:.1%})" for r in bad.itertuples()
            )
            insights.append(Insight(
                category="anomaly", severity=severity,
                title=f"Deterioro brusco en {metric}",
                finding=f"{len(bad)} zona(s) cayeron más del {threshold:.0%} en una semana. Casos: {zones_str}.",
                impact=f"Caída promedio de {avg:.1%}. Puede indicar un problema operacional agudo.",
                recommendation="Revisar inmediatamente estas zonas. Verificar incidentes de cobertura, logística o cambios de pricing.",
                data={"zones": bad[["COUNTRY","CITY","ZONE","V0","WOW"]].round(4).to_dict("records")},
            ))

        # Mejora (para documentar también)
        if is_hib:
            good = wow[wow["WOW"] > threshold].nlargest(3, "ABS_WOW")
        elif is_lib:
            good = wow[wow["WOW"] < -threshold].nlargest(3, "ABS_WOW")
        else:
            good = pd.DataFrame()

        if not good.empty:
            zones_str = ", ".join(f"{r.ZONE} ({r.COUNTRY}, +{r.WOW:.1%})" for r in good.itertuples())
            insights.append(Insight(
                category="anomaly", severity="low",
                title=f"Mejora notable en {metric}",
                finding=f"{len(good)} zona(s) mejoraron más del {threshold:.0%}. Casos: {zones_str}.",
                impact="Oportunidad de identificar qué acción generó la mejora para replicarla.",
                recommendation="Investigar qué cambió en estas zonas (promo, operación, repartidores) y documentar para escalar.",
                data={},
            ))

    return insights[:10]


# ─────────────────────────────────────────────────────────────────────────────
# 2. TENDENCIAS PREOCUPANTES — deterioro 3+ semanas consecutivas
# ─────────────────────────────────────────────────────────────────────────────

def detect_trends(df: pd.DataFrame, min_weeks: int = 3) -> list[Insight]:
    insights = []
    recent_weeks = WEEK_ORDER[-5:]  # últimas 5 semanas

    def count_decline(row, metric: str) -> int:
        vals = [row.get(w) for w in recent_weeks if not pd.isna(row.get(w))]
        if len(vals) < 2:
            return 0
        count = 0
        for i in range(len(vals) - 1, 0, -1):
            improving = vals[i] > vals[i - 1]
            if metric in HIGHER_IS_BETTER and not improving:
                count += 1
            elif metric in LOWER_IS_BETTER and improving:
                count += 1
            else:
                break
        return count

    for metric in df["METRIC"].unique():
        sub = df[df["METRIC"] == metric]
        pivot = sub.pivot_table(
            index=["COUNTRY","CITY","ZONE","ZONE_TYPE"],
            columns="WEEK", values="VALUE", aggfunc="mean"
        ).reset_index()

        for w in recent_weeks:
            if w not in pivot.columns:
                pivot[w] = np.nan

        pivot["DECLINE_WEEKS"] = pivot.apply(lambda r: count_decline(r, metric), axis=1)
        declining = pivot[pivot["DECLINE_WEEKS"] >= min_weeks].nlargest(10, "DECLINE_WEEKS")

        if declining.empty:
            continue

        top5 = declining.head(5)
        zones_str = ", ".join(
            f"{r.ZONE} ({r.COUNTRY}, {int(r.DECLINE_WEEKS)}w)" for r in top5.itertuples()
        )
        severity = "critical" if len(declining) > 10 else "high"
        insights.append(Insight(
            category="trend", severity=severity,
            title=f"Tendencia negativa sostenida en {metric}",
            finding=f"{len(declining)} zona(s) llevan {min_weeks}+ semanas deteriorando en {metric}. Ejemplos: {zones_str}.",
            impact="Una tendencia sostenida indica un problema estructural. Sin intervención el deterioro continuará.",
            recommendation=f"Priorizar revisión en zonas afectadas. Cruzar con datos de órdenes para evaluar impacto en volumen.",
            data={"zones": top5[["COUNTRY","CITY","ZONE","DECLINE_WEEKS"]].to_dict("records")},
        ))

    return sorted(insights, key=lambda x: {"critical":0,"high":1,"medium":2,"low":3}[x.severity])[:6]


# ─────────────────────────────────────────────────────────────────────────────
# 3. BENCHMARKING — zonas muy por debajo de sus pares (mismo país + tipo)
# ─────────────────────────────────────────────────────────────────────────────

def detect_benchmarking(df: pd.DataFrame) -> list[Insight]:
    insights = []
    latest = _latest(df)

    for metric in df["METRIC"].unique():
        sub = latest[latest["METRIC"] == metric][
            ["COUNTRY","CITY","ZONE","ZONE_TYPE","VALUE"]
        ].dropna(subset=["VALUE"])

        if sub.empty:
            continue

        sub = sub.copy()
        sub["GROUP_MEDIAN"] = sub.groupby(["COUNTRY","ZONE_TYPE"])["VALUE"].transform("median")
        sub["GROUP_P25"]    = sub.groupby(["COUNTRY","ZONE_TYPE"])["VALUE"].transform(lambda x: x.quantile(0.25))

        if metric in HIGHER_IS_BETTER:
            laggards = sub[sub["VALUE"] < sub["GROUP_P25"]].copy()
        else:
            laggards = sub[sub["VALUE"] > sub["GROUP_P25"]].copy()

        laggards["GAP"] = (laggards["VALUE"] - laggards["GROUP_MEDIAN"]).abs()
        top3 = laggards.nlargest(3, "GAP")

        if len(top3) >= 2:
            zones_str = "; ".join(
                f"{r.ZONE} ({r.COUNTRY}, val={r.VALUE:.3f} vs mediana={r.GROUP_MEDIAN:.3f})"
                for r in top3.itertuples()
            )
            insights.append(Insight(
                category="benchmark", severity="medium",
                title=f"Zonas rezagadas en {metric} vs sus pares",
                finding=f"{len(laggards)} zona(s) están por debajo del percentil 25 de su grupo en {metric}. Críticas: {zones_str}.",
                impact="Estas zonas tienen potencial de mejora claro si se identifican las causas del gap.",
                recommendation="Comparar prácticas entre zonas de bajo y alto rendimiento del mismo país y tipo. Replicar mejores prácticas.",
                data={"zones": top3[["COUNTRY","CITY","ZONE","VALUE","GROUP_MEDIAN"]].round(4).to_dict("records")},
            ))

    return insights[:5]


# ─────────────────────────────────────────────────────────────────────────────
# 4. CORRELACIONES — relaciones fuertes entre métricas
# ─────────────────────────────────────────────────────────────────────────────

def detect_correlations(df: pd.DataFrame) -> list[Insight]:
    insights = []
    latest = _latest(df)

    pivot = latest.pivot_table(
        index=["COUNTRY","CITY","ZONE"],
        columns="METRIC", values="VALUE", aggfunc="mean"
    ).dropna(how="all")

    if pivot.shape[1] < 2:
        return []

    corr = pivot.corr(method="pearson", numeric_only=True)
    seen = set()

    for m1 in corr.columns:
        for m2 in corr.columns:
            if m1 >= m2:
                continue
            key = (m1, m2)
            if key in seen:
                continue
            seen.add(key)
            r = corr.loc[m1, m2]
            if pd.isna(r) or abs(r) < 0.55:
                continue

            direction = "positiva" if r > 0 else "negativa"
            if r > 0 and m1 in HIGHER_IS_BETTER and m2 in HIGHER_IS_BETTER:
                note = "Mejorar una tiende a impulsar la otra — intervenciones tienen efecto multiplicador."
            elif r < 0:
                note = "Hay un trade-off entre estas métricas que merece análisis estratégico."
            else:
                note = "Relación estadística significativa."

            insights.append(Insight(
                category="correlation", severity="low",
                title=f"Correlación {direction} fuerte: {m1[:30]} ↔ {m2[:30]}",
                finding=f"Correlación de Pearson = {r:.2f} entre '{m1}' y '{m2}' a nivel de zona.",
                impact=note,
                recommendation="Usar esta correlación para priorizar intervenciones con mayor ROI.",
                data={"metric1": m1, "metric2": m2, "r": round(r, 3)},
            ))

    return sorted(insights, key=lambda x: abs(x.data.get("r", 0)), reverse=True)[:5]


# ─────────────────────────────────────────────────────────────────────────────
# 5. OPORTUNIDADES — alto volumen de órdenes + métricas bajas = ROI alto
# ─────────────────────────────────────────────────────────────────────────────

def detect_opportunities(df: pd.DataFrame) -> list[Insight]:
    insights = []
    latest = _latest(df)

    # Dataset de órdenes (METRIC == "Orders" si existe, si no usamos volume proxy)
    orders_df = df[(df["METRIC"] == "Orders") & (df["WEEK"] == "L0W_ROLL")].copy()
    if orders_df.empty:
        return []

    top_zones_by_orders = (
        orders_df
        .sort_values("VALUE", ascending=False)
        .drop_duplicates(subset=["COUNTRY","CITY","ZONE"])
        .head(60)[["COUNTRY","CITY","ZONE","VALUE"]]
        .rename(columns={"VALUE":"ORDERS"})
    )

    key_metrics = ["Perfect Orders", "Non-Pro PTC > OP", "Lead Penetration"]
    for metric in key_metrics:
        sub = latest[latest["METRIC"] == metric][["COUNTRY","CITY","ZONE","VALUE"]].dropna()
        if sub.empty:
            continue

        overall_median = sub["VALUE"].median()
        merged = top_zones_by_orders.merge(sub, on=["COUNTRY","CITY","ZONE"], how="inner")
        low_perf = merged[merged["VALUE"] < overall_median].nlargest(5, "ORDERS")

        if low_perf.empty:
            continue

        zones_str = "; ".join(
            f"{r.ZONE} ({r.COUNTRY}, {r.ORDERS:,.0f} órdenes, {metric}={r.VALUE:.3f})"
            for r in low_perf.head(3).itertuples()
        )
        insights.append(Insight(
            category="opportunity", severity="high",
            title=f"Alto volumen + bajo {metric}: oportunidad de impacto",
            finding=f"Zonas con muchas órdenes pero {metric} bajo la mediana ({overall_median:.3f}): {zones_str}.",
            impact="Son zonas donde una pequeña mejora tiene un gran impacto por el volumen que manejan.",
            recommendation=f"Priorizar intervenciones focalizadas en {metric} en estas zonas. El ROI esperado es alto.",
            data={"zones": low_perf.to_dict("records"), "median": overall_median},
        ))

    return insights


# ─────────────────────────────────────────────────────────────────────────────
# GENERADOR PRINCIPAL DE REPORTE
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_insights(df: pd.DataFrame) -> list[Insight]:
    """Corre todos los detectores y retorna lista ordenada por severidad."""
    all_insights: list[Insight] = []
    all_insights.extend(detect_anomalies(df))
    all_insights.extend(detect_trends(df))
    all_insights.extend(detect_benchmarking(df))
    all_insights.extend(detect_correlations(df))
    all_insights.extend(detect_opportunities(df))

    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    return sorted(all_insights, key=lambda x: order[x.severity])


def generate_report(df: pd.DataFrame) -> str:
    """
    Genera el reporte ejecutivo completo en formato Markdown.
    Listo para guardar como .md o renderizar en Streamlit con st.markdown().
    """
    insights = generate_all_insights(df)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    sev_count = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for ins in insights:
        sev_count[ins.severity] += 1

    cat_icons = {
        "anomaly":     "⚠️",
        "trend":       "📉",
        "benchmark":   "🔍",
        "correlation": "🔗",
        "opportunity": "💡",
    }

    lines = [
        f"# 🛵 Rappi — Reporte Ejecutivo de Operaciones",
        f"**Generado:** {now}  |  **Insights totales:** {len(insights)}  |  "
        f"🔴 Críticos: {sev_count['critical']}  🟠 Altos: {sev_count['high']}  "
        f"🟡 Medios: {sev_count['medium']}  🟢 Bajos: {sev_count['low']}",
        "",
        "---",
        "",
        "## Resumen Ejecutivo — Top hallazgos críticos",
        "",
    ]

    # Top 5 hallazgos más severos
    top5 = [i for i in insights if i.severity in ("critical", "high")][:5]
    for n, ins in enumerate(top5, 1):
        icon = cat_icons.get(ins.category, "📌")
        lines.append(f"**{n}. {icon} {ins.title}**")
        lines.append(f"> {ins.finding}")
        lines.append("")

    if not top5:
        lines.append("*No se detectaron hallazgos críticos o altos en este período.*")
        lines.append("")

    # Detalle por categoría
    categories_order = ["anomaly", "trend", "benchmark", "correlation", "opportunity"]
    cat_names = {
        "anomaly":     "Anomalías (cambios bruscos WoW)",
        "trend":       "Tendencias preocupantes (3+ semanas)",
        "benchmark":   "Benchmarking (zonas rezagadas)",
        "correlation": "Correlaciones entre métricas",
        "opportunity": "Oportunidades de alto impacto",
    }

    lines += ["---", "", "## Detalle por categoría", ""]

    for cat in categories_order:
        cat_insights = [i for i in insights if i.category == cat]
        if not cat_insights:
            continue
        icon = cat_icons.get(cat, "📌")
        lines.append(f"### {icon} {cat_names[cat]}")
        lines.append("")
        for ins in cat_insights:
            sev_badge = {"critical":"🔴","high":"🟠","medium":"🟡","low":"🟢"}.get(ins.severity,"⚪")
            lines.append(f"#### {sev_badge} {ins.title}")
            lines.append(f"**Finding:** {ins.finding}")
            lines.append("")
            lines.append(f"**Impacto:** {ins.impact}")
            lines.append("")
            lines.append(f"**Recomendación:** {ins.recommendation}")
            lines.append("")

    lines += [
        "---",
        "",
        "*Reporte generado automáticamente por el sistema de IA de Rappi Operations Intelligence.*",
    ]

    return "\n".join(lines)
"""
insights.py
-----------
Motor de insights automáticos. Analiza el dataset completo y genera
hallazgos en 5 categorías: anomalías, tendencias, benchmarking,
correlaciones y oportunidades.

Uso:
    from insights import generate_report
    report_md = generate_report(df)
"""

import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)

# Semanas en orden cronológico
WEEK_ORDER = [f"L{i}W_ROLL" for i in range(8, -1, -1)]

# Métricas donde MAYOR = MEJOR
HIGHER_IS_BETTER = {
    "Lead Penetration", "Perfect Orders", "Gross Profit UE",
    "% PRO Users Who Breakeven", "% Restaurants Sessions With Optimal Assortment",
    "Non-Pro PTC > OP", "Pro Adoption (Last Week Status)",
    "MLTV Top Verticals Adoption", "Restaurants SS > ATC CVR",
    "Restaurants SST > SS CVR", "Retail SST > SS CVR", "Turbo Adoption",
}
# Métricas donde MENOR = MEJOR
LOWER_IS_BETTER = {"Restaurants Markdowns / GMV"}


@dataclass
class Insight:
    category:       str          # anomaly | trend | benchmark | correlation | opportunity
    severity:       str          # critical | high | medium | low
    title:          str
    finding:        str
    impact:         str
    recommendation: str
    data:           dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _latest(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["WEEK"] == "L0W_ROLL"].copy()

def _wow_change(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Week-over-week change para una métrica: (L0W - L1W) / |L1W|."""
    l0 = df[df["WEEK"] == "L0W_ROLL"][["COUNTRY","CITY","ZONE","ZONE_TYPE","METRIC","VALUE"]].rename(columns={"VALUE":"V0"})
    l1 = df[df["WEEK"] == "L1W_ROLL"][["COUNTRY","CITY","ZONE","METRIC","VALUE"]].rename(columns={"VALUE":"V1"})
    merged = l0.merge(l1, on=["COUNTRY","CITY","ZONE","METRIC"])
    merged["WOW"] = (merged["V0"] - merged["V1"]) / merged["V1"].abs().replace(0, np.nan)
    return merged[merged["METRIC"] == metric]


# ─────────────────────────────────────────────────────────────────────────────
# 1. ANOMALÍAS — cambios >10% semana a semana
# ─────────────────────────────────────────────────────────────────────────────

def detect_anomalies(df: pd.DataFrame, threshold: float = 0.10) -> list[Insight]:
    insights = []

    for metric in df["METRIC"].unique():
        wow = _wow_change(df, metric)
        if wow.empty:
            continue

        wow["ABS_WOW"] = wow["WOW"].abs()
        is_hib = metric in HIGHER_IS_BETTER
        is_lib = metric in LOWER_IS_BETTER

        # Deterioro
        if is_hib:
            bad = wow[wow["WOW"] < -threshold].nlargest(5, "ABS_WOW")
        elif is_lib:
            bad = wow[wow["WOW"] > threshold].nlargest(5, "ABS_WOW")
        else:
            bad = wow[wow["WOW"] < -threshold].nlargest(5, "ABS_WOW")

        if not bad.empty:
            avg = bad["WOW"].mean()
            severity = "critical" if abs(avg) > 0.25 else "high"
            zones_str = ", ".join(
                f"{r.ZONE} ({r.COUNTRY}, {r.WOW:.1%})" for r in bad.itertuples()
            )
            insights.append(Insight(
                category="anomaly", severity=severity,
                title=f"Deterioro brusco en {metric}",
                finding=f"{len(bad)} zona(s) cayeron más del {threshold:.0%} en una semana. Casos: {zones_str}.",
                impact=f"Caída promedio de {avg:.1%}. Puede indicar un problema operacional agudo.",
                recommendation="Revisar inmediatamente estas zonas. Verificar incidentes de cobertura, logística o cambios de pricing.",
                data={"zones": bad[["COUNTRY","CITY","ZONE","V0","WOW"]].round(4).to_dict("records")},
            ))

        # Mejora (para documentar también)
        if is_hib:
            good = wow[wow["WOW"] > threshold].nlargest(3, "ABS_WOW")
        elif is_lib:
            good = wow[wow["WOW"] < -threshold].nlargest(3, "ABS_WOW")
        else:
            good = pd.DataFrame()

        if not good.empty:
            zones_str = ", ".join(f"{r.ZONE} ({r.COUNTRY}, +{r.WOW:.1%})" for r in good.itertuples())
            insights.append(Insight(
                category="anomaly", severity="low",
                title=f"Mejora notable en {metric}",
                finding=f"{len(good)} zona(s) mejoraron más del {threshold:.0%}. Casos: {zones_str}.",
                impact="Oportunidad de identificar qué acción generó la mejora para replicarla.",
                recommendation="Investigar qué cambió en estas zonas (promo, operación, repartidores) y documentar para escalar.",
                data={},
            ))

    return insights[:10]


# ─────────────────────────────────────────────────────────────────────────────
# 2. TENDENCIAS PREOCUPANTES — deterioro 3+ semanas consecutivas
# ─────────────────────────────────────────────────────────────────────────────

def detect_trends(df: pd.DataFrame, min_weeks: int = 3) -> list[Insight]:
    insights = []
    recent_weeks = WEEK_ORDER[-5:]  # últimas 5 semanas

    def count_decline(row, metric: str) -> int:
        vals = [row.get(w) for w in recent_weeks if not pd.isna(row.get(w))]
        if len(vals) < 2:
            return 0
        count = 0
        for i in range(len(vals) - 1, 0, -1):
            improving = vals[i] > vals[i - 1]
            if metric in HIGHER_IS_BETTER and not improving:
                count += 1
            elif metric in LOWER_IS_BETTER and improving:
                count += 1
            else:
                break
        return count

    for metric in df["METRIC"].unique():
        sub = df[df["METRIC"] == metric]
        pivot = sub.pivot_table(
            index=["COUNTRY","CITY","ZONE","ZONE_TYPE"],
            columns="WEEK", values="VALUE", aggfunc="mean"
        ).reset_index()

        for w in recent_weeks:
            if w not in pivot.columns:
                pivot[w] = np.nan

        pivot["DECLINE_WEEKS"] = pivot.apply(lambda r: count_decline(r, metric), axis=1)
        declining = pivot[pivot["DECLINE_WEEKS"] >= min_weeks].nlargest(10, "DECLINE_WEEKS")

        if declining.empty:
            continue

        top5 = declining.head(5)
        zones_str = ", ".join(
            f"{r.ZONE} ({r.COUNTRY}, {int(r.DECLINE_WEEKS)}w)" for r in top5.itertuples()
        )
        severity = "critical" if len(declining) > 10 else "high"
        insights.append(Insight(
            category="trend", severity=severity,
            title=f"Tendencia negativa sostenida en {metric}",
            finding=f"{len(declining)} zona(s) llevan {min_weeks}+ semanas deteriorando en {metric}. Ejemplos: {zones_str}.",
            impact="Una tendencia sostenida indica un problema estructural. Sin intervención el deterioro continuará.",
            recommendation=f"Priorizar revisión en zonas afectadas. Cruzar con datos de órdenes para evaluar impacto en volumen.",
            data={"zones": top5[["COUNTRY","CITY","ZONE","DECLINE_WEEKS"]].to_dict("records")},
        ))

    return sorted(insights, key=lambda x: {"critical":0,"high":1,"medium":2,"low":3}[x.severity])[:6]


# ─────────────────────────────────────────────────────────────────────────────
# 3. BENCHMARKING — zonas muy por debajo de sus pares (mismo país + tipo)
# ─────────────────────────────────────────────────────────────────────────────

def detect_benchmarking(df: pd.DataFrame) -> list[Insight]:
    insights = []
    latest = _latest(df)

    for metric in df["METRIC"].unique():
        sub = latest[latest["METRIC"] == metric][
            ["COUNTRY","CITY","ZONE","ZONE_TYPE","VALUE"]
        ].dropna(subset=["VALUE"])

        if sub.empty:
            continue

        sub = sub.copy()
        sub["GROUP_MEDIAN"] = sub.groupby(["COUNTRY","ZONE_TYPE"])["VALUE"].transform("median")
        sub["GROUP_P25"]    = sub.groupby(["COUNTRY","ZONE_TYPE"])["VALUE"].transform(lambda x: x.quantile(0.25))

        if metric in HIGHER_IS_BETTER:
            laggards = sub[sub["VALUE"] < sub["GROUP_P25"]].copy()
        else:
            laggards = sub[sub["VALUE"] > sub["GROUP_P25"]].copy()

        laggards["GAP"] = (laggards["VALUE"] - laggards["GROUP_MEDIAN"]).abs()
        top3 = laggards.nlargest(3, "GAP")

        if len(top3) >= 2:
            zones_str = "; ".join(
                f"{r.ZONE} ({r.COUNTRY}, val={r.VALUE:.3f} vs mediana={r.GROUP_MEDIAN:.3f})"
                for r in top3.itertuples()
            )
            insights.append(Insight(
                category="benchmark", severity="medium",
                title=f"Zonas rezagadas en {metric} vs sus pares",
                finding=f"{len(laggards)} zona(s) están por debajo del percentil 25 de su grupo en {metric}. Críticas: {zones_str}.",
                impact="Estas zonas tienen potencial de mejora claro si se identifican las causas del gap.",
                recommendation="Comparar prácticas entre zonas de bajo y alto rendimiento del mismo país y tipo. Replicar mejores prácticas.",
                data={"zones": top3[["COUNTRY","CITY","ZONE","VALUE","GROUP_MEDIAN"]].round(4).to_dict("records")},
            ))

    return insights[:5]


# ─────────────────────────────────────────────────────────────────────────────
# 4. CORRELACIONES — relaciones fuertes entre métricas
# ─────────────────────────────────────────────────────────────────────────────

def detect_correlations(df: pd.DataFrame) -> list[Insight]:
    insights = []
    latest = _latest(df)

    pivot = latest.pivot_table(
        index=["COUNTRY","CITY","ZONE"],
        columns="METRIC", values="VALUE", aggfunc="mean"
    ).dropna(how="all")

    if pivot.shape[1] < 2:
        return []

    corr = pivot.corr(method="pearson", numeric_only=True)
    seen = set()

    for m1 in corr.columns:
        for m2 in corr.columns:
            if m1 >= m2:
                continue
            key = (m1, m2)
            if key in seen:
                continue
            seen.add(key)
            r = corr.loc[m1, m2]
            if pd.isna(r) or abs(r) < 0.55:
                continue

            direction = "positiva" if r > 0 else "negativa"
            if r > 0 and m1 in HIGHER_IS_BETTER and m2 in HIGHER_IS_BETTER:
                note = "Mejorar una tiende a impulsar la otra — intervenciones tienen efecto multiplicador."
            elif r < 0:
                note = "Hay un trade-off entre estas métricas que merece análisis estratégico."
            else:
                note = "Relación estadística significativa."

            insights.append(Insight(
                category="correlation", severity="low",
                title=f"Correlación {direction} fuerte: {m1[:30]} ↔ {m2[:30]}",
                finding=f"Correlación de Pearson = {r:.2f} entre '{m1}' y '{m2}' a nivel de zona.",
                impact=note,
                recommendation="Usar esta correlación para priorizar intervenciones con mayor ROI.",
                data={"metric1": m1, "metric2": m2, "r": round(r, 3)},
            ))

    return sorted(insights, key=lambda x: abs(x.data.get("r", 0)), reverse=True)[:5]


# ─────────────────────────────────────────────────────────────────────────────
# 5. OPORTUNIDADES — alto volumen de órdenes + métricas bajas = ROI alto
# ─────────────────────────────────────────────────────────────────────────────

def detect_opportunities(df: pd.DataFrame) -> list[Insight]:
    insights = []
    latest = _latest(df)

    # Dataset de órdenes (METRIC == "Orders" si existe, si no usamos volume proxy)
    orders_df = df[(df["METRIC"] == "Orders") & (df["WEEK"] == "L0W_ROLL")].copy()
    if orders_df.empty:
        return []

    top_zones_by_orders = (
        orders_df
        .sort_values("VALUE", ascending=False)
        .drop_duplicates(subset=["COUNTRY","CITY","ZONE"])
        .head(60)[["COUNTRY","CITY","ZONE","VALUE"]]
        .rename(columns={"VALUE":"ORDERS"})
    )

    key_metrics = ["Perfect Orders", "Non-Pro PTC > OP", "Lead Penetration"]
    for metric in key_metrics:
        sub = latest[latest["METRIC"] == metric][["COUNTRY","CITY","ZONE","VALUE"]].dropna()
        if sub.empty:
            continue

        overall_median = sub["VALUE"].median()
        merged = top_zones_by_orders.merge(sub, on=["COUNTRY","CITY","ZONE"], how="inner")
        low_perf = merged[merged["VALUE"] < overall_median].nlargest(5, "ORDERS")

        if low_perf.empty:
            continue

        zones_str = "; ".join(
            f"{r.ZONE} ({r.COUNTRY}, {r.ORDERS:,.0f} órdenes, {metric}={r.VALUE:.3f})"
            for r in low_perf.head(3).itertuples()
        )
        insights.append(Insight(
            category="opportunity", severity="high",
            title=f"Alto volumen + bajo {metric}: oportunidad de impacto",
            finding=f"Zonas con muchas órdenes pero {metric} bajo la mediana ({overall_median:.3f}): {zones_str}.",
            impact="Son zonas donde una pequeña mejora tiene un gran impacto por el volumen que manejan.",
            recommendation=f"Priorizar intervenciones focalizadas en {metric} en estas zonas. El ROI esperado es alto.",
            data={"zones": low_perf.to_dict("records"), "median": overall_median},
        ))

    return insights


# ─────────────────────────────────────────────────────────────────────────────
# GENERADOR PRINCIPAL DE REPORTE
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_insights(df: pd.DataFrame) -> list[Insight]:
    """Corre todos los detectores y retorna lista ordenada por severidad."""
    all_insights: list[Insight] = []
    all_insights.extend(detect_anomalies(df))
    all_insights.extend(detect_trends(df))
    all_insights.extend(detect_benchmarking(df))
    all_insights.extend(detect_correlations(df))
    all_insights.extend(detect_opportunities(df))

    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    return sorted(all_insights, key=lambda x: order[x.severity])


def generate_report(df: pd.DataFrame) -> str:
    """
    Genera el reporte ejecutivo completo en formato Markdown.
    Listo para guardar como .md o renderizar en Streamlit con st.markdown().
    """
    insights = generate_all_insights(df)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    sev_count = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for ins in insights:
        sev_count[ins.severity] += 1

    cat_icons = {
        "anomaly":     "⚠️",
        "trend":       "📉",
        "benchmark":   "🔍",
        "correlation": "🔗",
        "opportunity": "💡",
    }

    lines = [
        f"# 🛵 Rappi — Reporte Ejecutivo de Operaciones",
        f"**Generado:** {now}  |  **Insights totales:** {len(insights)}  |  "
        f"🔴 Críticos: {sev_count['critical']}  🟠 Altos: {sev_count['high']}  "
        f"🟡 Medios: {sev_count['medium']}  🟢 Bajos: {sev_count['low']}",
        "",
        "---",
        "",
        "## Resumen Ejecutivo — Top hallazgos críticos",
        "",
    ]

    # Top 5 hallazgos más severos
    top5 = [i for i in insights if i.severity in ("critical", "high")][:5]
    for n, ins in enumerate(top5, 1):
        icon = cat_icons.get(ins.category, "📌")
        lines.append(f"**{n}. {icon} {ins.title}**")
        lines.append(f"> {ins.finding}")
        lines.append("")

    if not top5:
        lines.append("*No se detectaron hallazgos críticos o altos en este período.*")
        lines.append("")

    # Detalle por categoría
    categories_order = ["anomaly", "trend", "benchmark", "correlation", "opportunity"]
    cat_names = {
        "anomaly":     "Anomalías (cambios bruscos WoW)",
        "trend":       "Tendencias preocupantes (3+ semanas)",
        "benchmark":   "Benchmarking (zonas rezagadas)",
        "correlation": "Correlaciones entre métricas",
        "opportunity": "Oportunidades de alto impacto",
    }

    lines += ["---", "", "## Detalle por categoría", ""]

    for cat in categories_order:
        cat_insights = [i for i in insights if i.category == cat]
        if not cat_insights:
            continue
        icon = cat_icons.get(cat, "📌")
        lines.append(f"### {icon} {cat_names[cat]}")
        lines.append("")
        for ins in cat_insights:
            sev_badge = {"critical":"🔴","high":"🟠","medium":"🟡","low":"🟢"}.get(ins.severity,"⚪")
            lines.append(f"#### {sev_badge} {ins.title}")
            lines.append(f"**Finding:** {ins.finding}")
            lines.append("")
            lines.append(f"**Impacto:** {ins.impact}")
            lines.append("")
            lines.append(f"**Recomendación:** {ins.recommendation}")
            lines.append("")

    lines += [
        "---",
        "",
        "*Reporte generado automáticamente por el sistema de IA de Rappi Operations Intelligence.*",
    ]

    return "\n".join(lines)
