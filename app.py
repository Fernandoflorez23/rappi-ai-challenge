"""
app.py — Rappi Operations Intelligence
=======================================
Chatbot conversacional + sistema de insights automáticos.

Ejecutar desde la raíz del proyecto:
    streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import plotly.express as px

from data_loader import load_and_prepare_data
from chatbot import answer_question, ConversationMemory
from insights import generate_all_insights, generate_report

# ─── Configuración ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Rappi — Operations Intelligence",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "raw_data.xlsx")

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-header{background:linear-gradient(135deg,#FF441F,#FF7043);
    padding:1.2rem 1.8rem;border-radius:12px;color:#fff;margin-bottom:1rem}
  .main-header h1{margin:0;font-size:1.6rem}
  .main-header p{margin:.3rem 0 0;opacity:.9;font-size:.9rem}
  .insight-card{border-left:4px solid #FF441F;background:#fff8f6;
    padding:.9rem 1rem;border-radius:0 8px 8px 0;margin-bottom:.7rem}
  .insight-card.critical{border-color:#C0392B;background:#fff0ee}
  .insight-card.high{border-color:#E67E22;background:#fff8f0}
  .insight-card.medium{border-color:#F1C40F;background:#fffdf0}
  .insight-card.low{border-color:#27AE60;background:#f0fff4}
</style>
""", unsafe_allow_html=True)

# ─── Carga de datos (cacheada) ────────────────────────────────────────────────
@st.cache_data(show_spinner="Cargando datos...")
def load_df():
    return load_and_prepare_data(DATA_PATH)

df = load_df()

# ─── Helper: renderizar gráfico automático ────────────────────────────────────
def _render_chart(result: pd.DataFrame, intent: str):
    """Genera un gráfico Plotly apropiado según el tipo de resultado."""
    if result is None or result.empty:
        return

    num_cols = result.select_dtypes(include="number").columns.tolist()
    cat_cols = result.select_dtypes(exclude="number").columns.tolist()

    if not num_cols:
        return

    val_col = num_cols[0]
    x_candidates = ["ZONE", "COUNTRY", "CITY", "ZONE_TYPE", "SEMANA"]

    # Trend → gráfico de línea
    if "SEMANA" in result.columns and val_col in result.columns:
        fig = px.line(
            result, x="SEMANA", y=val_col,
            markers=True,
            color_discrete_sequence=["#FF441F"],
            title="Evolución semanal",
        )
        fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)
        return

    # Barras para top_zones / comparisons / aggregations
    x_col = next((c for c in x_candidates if c in result.columns), None)
    if x_col and len(result) <= 25:
        fig = px.bar(
            result.head(20), x=x_col, y=val_col,
            color_discrete_sequence=["#FF441F"],
            title=f"{val_col} por {x_col}",
        )
        fig.update_layout(height=320, xaxis_tickangle=-35,
                          margin=dict(t=40,b=60,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

# ─── Estado de sesión ─────────────────────────────────────────────────────────
if "messages"     not in st.session_state: st.session_state.messages = []
if "memory"       not in st.session_state: st.session_state.memory   = ConversationMemory()
if "insights"     not in st.session_state: st.session_state.insights  = None
if "report_md"    not in st.session_state: st.session_state.report_md = None
if "inject_q"     not in st.session_state: st.session_state.inject_q  = None

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🛵 Rappi — Operations Intelligence</h1>
  <p>Consulta métricas operacionales en lenguaje natural · 9 países · 270+ ciudades · 960+ zonas</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Dataset")
    c1, c2 = st.columns(2)
    c1.metric("Zonas",   df["ZONE"].nunique())
    c2.metric("Países",  df["COUNTRY"].nunique())
    c1.metric("Ciudades",df["CITY"].nunique())
    c2.metric("Métricas",df["METRIC"].nunique())

    st.markdown("---")
    st.markdown("### 💡 Preguntas ejemplo")

    examples = [
        "Top 5 zonas con mayor Lead Penetration",
        "Compara Perfect Orders entre Wealthy y Non Wealthy en México",
        "Muestra la evolución de Gross Profit UE en Chapinero",
        "¿Cuál es el promedio de Lead Penetration por país?",
        "Zonas con alto Lead Penetration pero bajo Perfect Orders",
        "Top 3 zonas con peor Turbo Adoption en Colombia",
        "Tendencia de Perfect Orders en Polanco",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{ex[:18]}"):
            st.session_state.inject_q = ex

    st.markdown("---")
    show_code = st.toggle("🔍 Mostrar datos raw", value=False)

    if st.button("🗑️ Limpiar conversación", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory.clear()
        st.rerun()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_chat, tab_insights, tab_report, tab_data = st.tabs(
    ["💬 Chatbot", "🔍 Insights Automáticos", "📄 Reporte Ejecutivo", "📋 Datos"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CHATBOT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:

    # Historial
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🛵" if msg["role"] == "assistant" else None):
            st.markdown(msg["content"])
            if show_code and msg.get("df_result") is not None:
                st.dataframe(msg["df_result"], use_container_width=True, hide_index=True)
                _render_chart(msg["df_result"], msg.get("intent",""))

    # Input
    injected = st.session_state.pop("inject_q", None)
    user_input = st.chat_input("Pregunta sobre operaciones de Rappi...") or injected

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🛵"):
            with st.spinner("Analizando datos..."):
                text, df_result = answer_question(
                    user_input, df, st.session_state.memory
                )
            st.markdown(text)
            if df_result is not None and not df_result.empty:
                if show_code:
                    st.dataframe(df_result, use_container_width=True, hide_index=True)
                _render_chart(df_result, "")

        st.session_state.messages.append({
            "role": "assistant", "content": text,
            "df_result": df_result, "intent": ""
        })
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — INSIGHTS AUTOMÁTICOS
# ══════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.markdown("### 🔍 Análisis automático del dataset")
    st.caption("El sistema detecta anomalías, tendencias, benchmarks, correlaciones y oportunidades.")

    if st.button("🔄 Generar Insights", type="primary", use_container_width=False):
        with st.spinner("Analizando 960+ zonas en 9 países..."):
            st.session_state.insights  = generate_all_insights(df)
            st.session_state.report_md = generate_report(df)

    if st.session_state.insights is None:
        st.info("Haz clic en **Generar Insights** para iniciar el análisis automático.")
    else:
        insights = st.session_state.insights
        sev_cnt = {"critical":0,"high":0,"medium":0,"low":0}
        for ins in insights: sev_cnt[ins.severity] += 1

        k1,k2,k3,k4,k5 = st.columns(5)
        k1.metric("Total", len(insights))
        k2.metric("🔴 Críticos", sev_cnt["critical"])
        k3.metric("🟠 Altos",    sev_cnt["high"])
        k4.metric("🟡 Medios",   sev_cnt["medium"])
        k5.metric("🟢 Bajos",    sev_cnt["low"])

        st.markdown("---")

        f1, f2 = st.columns(2)
        cat_filter = f1.multiselect(
            "Categoría",
            ["anomaly","trend","benchmark","correlation","opportunity"],
            default=["anomaly","trend","benchmark","opportunity"],
        )
        sev_filter = f2.multiselect(
            "Severidad",
            ["critical","high","medium","low"],
            default=["critical","high","medium"],
        )

        filtered = [i for i in insights
                    if i.category in cat_filter and i.severity in sev_filter]

        icons = {"anomaly":"⚠️","trend":"📉","benchmark":"🔍",
                 "correlation":"🔗","opportunity":"💡"}
        sev_colors = {"critical":"🔴","high":"🟠","medium":"🟡","low":"🟢"}

        for ins in filtered:
            expanded = ins.severity in ("critical","high")
            label = f"{icons.get(ins.category,'📌')} {sev_colors.get(ins.severity,'')} {ins.title}"
            with st.expander(label, expanded=expanded):
                st.markdown(f"**Finding:** {ins.finding}")
                st.markdown(f"**Impacto:** {ins.impact}")
                st.markdown(f"**Recomendación:** {ins.recommendation}")
                if ins.data.get("zones"):
                    try:
                        st.dataframe(
                            pd.DataFrame(ins.data["zones"]),
                            use_container_width=True, hide_index=True
                        )
                    except Exception:
                        pass


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — REPORTE EJECUTIVO
# ══════════════════════════════════════════════════════════════════════════════
with tab_report:
    st.markdown("### 📄 Reporte Ejecutivo")

    if st.session_state.report_md is None:
        st.info("Genera los insights primero desde la pestaña **🔍 Insights Automáticos**.")
    else:
        st.download_button(
            "⬇️ Descargar Reporte (.md)",
            data=st.session_state.report_md,
            file_name="rappi_insights_report.md",
            mime="text/markdown",
        )
        st.markdown("---")
        st.markdown(st.session_state.report_md)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — EXPLORADOR DE DATOS
# ══════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown("### 📋 Explorador de Datos")

    c1, c2, c3, c4 = st.columns(4)
    f_country = c1.multiselect("País",     sorted(df["COUNTRY"].unique()))
    f_metric  = c2.multiselect("Métrica",  sorted(df["METRIC"].unique()))
    f_type    = c3.multiselect("Tipo zona",df["ZONE_TYPE"].unique())
    f_week    = c4.selectbox("Semana",
        ["Todas"] + [f"L{i}W_ROLL" for i in range(8,-1,-1)])

    view = df.copy()
    if f_country: view = view[view["COUNTRY"].isin(f_country)]
    if f_metric:  view = view[view["METRIC"].isin(f_metric)]
    if f_type:    view = view[view["ZONE_TYPE"].isin(f_type)]
    if f_week != "Todas": view = view[view["WEEK"] == f_week]

    st.caption(f"{len(view):,} registros")
    st.dataframe(view.head(1000), use_container_width=True, hide_index=True)

