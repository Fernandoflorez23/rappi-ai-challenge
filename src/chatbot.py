"""
chatbot.py
----------
Orquestador principal del bot conversacional.
Arquitectura: Scoring heurístico → LLM para clasificación e extracción → ejecución pandas.
"""

import logging
import json
import os
from difflib import get_close_matches

from dotenv import load_dotenv
from openai import OpenAI

from metrics_engine import (
    get_top_zones,
    get_trend,
    compare_zone_types,
    get_aggregation,
    get_multivariable,
)
from utils import normalize_country

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

ALL_METRICS = [
    "Lead Penetration", "Perfect Orders", "Gross Profit UE",
    "Turbo Adoption", "Pro Adoption (Last Week Status)",
    "MLTV Top Verticals Adoption", "% PRO Users Who Breakeven",
    "Non-Pro PTC > OP", "Restaurants Markdowns / GMV",
    "Restaurants SS > ATC CVR", "Restaurants SST > SS CVR",
    "Retail SST > SS CVR", "% Restaurants Sessions With Optimal Assortment",
]

# --------------------------------------------------------------------------- #
#  MEMORIA CONVERSACIONAL                                                      #
# --------------------------------------------------------------------------- #

class ConversationMemory:
    """Mantiene el historial de turnos para dar contexto al LLM."""
    def __init__(self, max_turns: int = 8):
        self.history: list[dict] = []
        self.max_turns = max_turns

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        # Ventana deslizante: evitar contextos infinitos
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-(self.max_turns * 2):]

    def get(self) -> list[dict]:
        return list(self.history)

    def clear(self):
        self.history = []


# --------------------------------------------------------------------------- #
#  NORMALIZACIÓN                                                               #
# --------------------------------------------------------------------------- #

def normalize_metric(metric: str, df=None) -> str | None:
    """
    Resuelve el nombre de métrica del usuario al nombre oficial del dataset.
    1. Exact match (case-insensitive)
    2. Fuzzy match con difflib
    3. Retorna None si no encuentra — nunca un silencioso fallback
    """
    if not metric:
        return None

    candidates = ALL_METRICS

    # Exact match
    for m in candidates:
        if metric.lower() == m.lower():
            return m

    # Fuzzy match
    matches = get_close_matches(metric.lower(), [m.lower() for m in candidates], n=1, cutoff=0.55)
    if matches:
        return next(m for m in candidates if m.lower() == matches[0])

    return None


# --------------------------------------------------------------------------- #
#  CLASIFICACIÓN DE INTENT (scoring + LLM fallback)                           #
# --------------------------------------------------------------------------- #

def classify_question(question: str) -> str:
    """
    Clasifica el intent en 5 categorías usando scoring ponderado.
    Solo invoca el LLM si el scoring no tiene confianza suficiente.
    """
    q = question.lower()
    scores = {
        "top_zones":    0,
        "trend":        0,
        "comparison":   0,
        "aggregation":  0,
        "multivariable": 0,
    }

    top_kw    = {"top": 2, "ranking": 2, "mayor": 1, "más": 1, "mejor": 1, "mas": 1, "peor": 1, "menor": 1}
    trend_kw  = {"tendencia": 2, "evolucion": 2, "evolución": 2, "historico": 2, "histórico": 2,
                 "semanas": 2, "trend": 2, "últimas": 1, "ultimas": 1}
    comp_kw   = {"comparar": 2, "compara": 2, "vs": 2, "versus": 2, "diferencia": 2,
                 "comparacion": 2, "comparación": 2, "wealthy": 2, "non wealthy": 2}
    agg_kw    = {"promedio": 2, "average": 2, "media": 2, "por país": 2, "por pais": 2,
                 "por ciudad": 2, "cuál es el": 1, "cual es el": 1}
    multi_kw  = {"pero": 2, "y bajo": 2, "y alto": 2, "combinado": 2, "mientras": 1,
                 "aunque": 1, "al mismo tiempo": 2}

    for w, wt in top_kw.items():
        if w in q: scores["top_zones"] += wt
    for w, wt in trend_kw.items():
        if w in q: scores["trend"] += wt
    for w, wt in comp_kw.items():
        if w in q: scores["comparison"] += wt
    for w, wt in agg_kw.items():
        if w in q: scores["aggregation"] += wt
    for w, wt in multi_kw.items():
        if w in q: scores["multivariable"] += wt

    max_score = max(scores.values())

    if max_score == 0:
        return _classify_with_llm(question)

    return max(scores, key=scores.get)


def _classify_with_llm(question: str) -> str:
    if not client:
        return "top_zones"
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content":
                f"Clasifica en una sola categoría (top_zones, trend, comparison, aggregation, multivariable): '{question}'. Solo la categoría."}],
            max_tokens=15,
            temperature=0,
        )
        return resp.choices[0].message.content.strip().lower()
    except Exception as e:
        logger.error(f"LLM classify error: {e}")
        return "top_zones"


# --------------------------------------------------------------------------- #
#  EXTRACCIÓN DE PARÁMETROS                                                    #
# --------------------------------------------------------------------------- #

def extract_parameters(question: str) -> dict:
    """
    Extrae metric, country, zone, top_n, group_by, metric_high, metric_low.
    Usa LLM con response_format=json_object para máxima fiabilidad.
    """
    if not client:
        return _manual_extract(question)

    system = f"""Eres un extractor de parámetros para Rappi Operations Intelligence.
Responde ÚNICAMENTE con JSON válido, sin markdown.

Métricas válidas (usa el nombre exacto):
{json.dumps(ALL_METRICS, ensure_ascii=False)}

Países válidos: MX, CO, BR, AR, CL, PE, EC, CR, UY

Schema de respuesta:
{{
  "metric": string|null,
  "metric_high": string|null,
  "metric_low": string|null,
  "country": string|null,
  "zone": string|null,
  "top_n": integer|null,
  "group_by": "COUNTRY"|"CITY"|"ZONE_TYPE"|"ZONE_PRIORITIZATION"|null
}}

- metric_high / metric_low: solo para preguntas multivariable ("alto X pero bajo Y")
- group_by: "COUNTRY" si dicen "por país", "CITY" si dicen "por ciudad", etc.
- top_n: número mencionado o null si no hay
- zone: nombre de zona/barrio si lo hay"""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": f"Pregunta: {question}"},
            ],
            response_format={"type": "json_object"},
            max_tokens=200,
            temperature=0,
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        logger.error(f"extract_parameters error: {e}")
        return _manual_extract(question)


def _manual_extract(question: str) -> dict:
    """Fallback sin LLM."""
    q = question.lower()
    country = None
    if "mexic" in q:   country = "MX"
    elif "colomb" in q: country = "CO"
    elif "ecuad" in q:  country = "EC"
    elif "brasil" in q or "brazil" in q: country = "BR"
    elif "argentin" in q: country = "AR"
    elif "chile" in q:  country = "CL"
    elif "peru" in q or "perú" in q: country = "PE"

    metric = "Lead Penetration"
    if "perfect" in q or "pedido" in q: metric = "Perfect Orders"
    elif "margen" in q or "profit" in q or "gross" in q: metric = "Gross Profit UE"
    elif "turbo" in q: metric = "Turbo Adoption"

    return {"metric": metric, "country": country, "top_n": 5,
            "zone": None, "group_by": None, "metric_high": None, "metric_low": None}


# --------------------------------------------------------------------------- #
#  SUGERENCIAS PROACTIVAS                                                      #
# --------------------------------------------------------------------------- #

PROACTIVE_SUGGESTIONS = {
    "top_zones":     [
        "¿Quieres ver la tendencia histórica de alguna de estas zonas?",
        "¿Comparamos Wealthy vs Non Wealthy para esta misma métrica?",
        "¿Filtro por algún país en particular?",
    ],
    "trend":         [
        "¿Comparamos esta zona con otra similar?",
        "¿Quieres ver el Top 5 de zonas para esta métrica en la semana actual?",
    ],
    "comparison":    [
        "¿Quieres ver el ranking completo de zonas para esta métrica?",
        "¿Repito el análisis filtrando por otro país?",
    ],
    "aggregation":   [
        "¿Profundizamos en algún país específico?",
        "¿Quieres ver el Top 5 de zonas para esta métrica?",
    ],
    "multivariable": [
        "¿Vemos la tendencia de alguna de estas zonas?",
        "¿Quieres agregar un tercer filtro (país o tipo de zona)?",
    ],
}

def get_suggestions(intent: str) -> str:
    import random
    suggestions = PROACTIVE_SUGGESTIONS.get(intent, [])
    if not suggestions:
        return ""
    picked = random.sample(suggestions, min(2, len(suggestions)))
    lines = "\n".join(f"  • {s}" for s in picked)
    return f"\n\n💡 **También puedes preguntar:**\n{lines}"


# --------------------------------------------------------------------------- #
#  FORMATEO DE RESPUESTA                                                       #
# --------------------------------------------------------------------------- #

def format_response(result, intent: str, metric: str = "", top_n: int = 5) -> str:
    """Convierte el DataFrame resultado a texto legible para el usuario."""
    if result is None or (hasattr(result, "empty") and result.empty):
        return "⚠️ No encontré datos para esa consulta. Intenta con otra métrica o zona."

    if intent == "comparison":
        return (
            f"📊 **Comparación por tipo de zona — {metric}:**\n\n"
            + result.to_string(index=False)
        )
    if intent == "trend":
        return (
            f"📈 **Evolución semanal — {metric}:**\n\n"
            + result[["SEMANA", "VALUE"]].to_string(index=False)
        )
    if intent == "aggregation":
        return (
            f"📊 **Promedio de {metric} por grupo:**\n\n"
            + result.to_string(index=False)
        )
    if intent == "multivariable":
        return (
            f"🔍 **Zonas con alto {metric[:20]} y bajo rendimiento en la métrica opuesta:**\n\n"
            + result.head(top_n).to_string(index=False)
        )
    # top_zones por defecto
    return (
        f"🏆 **Top {top_n} zonas — {metric}:**\n\n"
        + result.head(top_n).to_string(index=False)
    )


# --------------------------------------------------------------------------- #
#  FUNCIÓN PRINCIPAL                                                           #
# --------------------------------------------------------------------------- #

def answer_question(question: str, df, memory: ConversationMemory = None) -> tuple[str, object]:
    """
    Procesa una pregunta y retorna (texto_respuesta, dataframe_resultado).
    El dataframe es útil para que app.py genere gráficos.
    """
    memory = memory or ConversationMemory()

    # 1. Clasificar intent
    intent = classify_question(question)

    # 2. Extraer parámetros
    params = extract_parameters(question)

    logger.info(f"Intent: {intent} | Params: {params}")

    # 3. Normalizar métricas
    metric_raw  = params.get("metric")
    m_high_raw  = params.get("metric_high")
    m_low_raw   = params.get("metric_low")

    clean_metric = normalize_metric(metric_raw)
    clean_high   = normalize_metric(m_high_raw)
    clean_low    = normalize_metric(m_low_raw)

    # Para multivariable necesitamos las dos métricas
    if intent == "multivariable" and not (clean_high and clean_low):
        # Intentar inferir desde metric si solo vino una
        if clean_metric and not clean_high:
            clean_high = clean_metric
        if not (clean_high and clean_low):
            return ("⚠️ Para análisis multivariable necesito dos métricas. Ejemplo: "
                    "'Zonas con alto Lead Penetration pero bajo Perfect Orders'", None)

    if intent != "multivariable" and not clean_metric:
        return (f"⚠️ No reconozco la métrica '{metric_raw}'. "
                f"Métricas disponibles: {', '.join(ALL_METRICS[:5])}...", None)

    clean_country = normalize_country(params.get("country"))
    top_n = int(params.get("top_n") or 5)
    zone  = params.get("zone")
    group_by = params.get("group_by") or "COUNTRY"

    # 4. Ejecutar
    result = None
    try:
        if intent == "top_zones":
            result = get_top_zones(df, clean_metric, clean_country, top_n)

        elif intent == "comparison":
            result = compare_zone_types(df, clean_metric, clean_country)

        elif intent == "trend":
            if not zone:
                return ("📈 Para ver la tendencia necesito el nombre de la zona. "
                        "Ejemplo: '¿Cómo va la tendencia de Lead Penetration en Chapinero?'", None)
            result = get_trend(df, clean_metric, zone)

        elif intent == "aggregation":
            result = get_aggregation(df, clean_metric, group_by)

        elif intent == "multivariable":
            result = get_multivariable(df, clean_high, clean_low, clean_country, top_n)

        else:
            return ("No pude identificar el tipo de consulta. "
                    "Intenta con 'top', 'tendencia', 'compara' o 'promedio'.", None)

    except Exception as e:
        logger.error(f"Execution error: {e}")
        return (f"❌ Error al procesar la consulta: {str(e)}", None)

    # 5. Programación defensiva
    if result is None or (hasattr(result, "empty") and result.empty):
        msg = f"⚠️ No encontré datos para '{clean_metric or clean_high}'"
        if clean_country:
            msg += f" en {clean_country}"
        return (msg, None)

    # 6. Formatear + sugerencias proactivas
    text = format_response(result, intent, clean_metric or clean_high, top_n)
    text += get_suggestions(intent)

    # 7. Actualizar memoria
    memory.add("user", question)
    memory.add("assistant", text)

    return (text, result)

# ─── Parche: mapping de keywords cortos a métricas oficiales ─────────────────
# Se agrega al final del archivo y se inyecta en normalize_metric()

_KEYWORD_MAP = {
    "turbo":           "Turbo Adoption",
    "margen":          "Gross Profit UE",
    "profit":          "Gross Profit UE",
    "gross":           "Gross Profit UE",
    "ganancia":        "Gross Profit UE",
    "lead":            "Lead Penetration",
    "penetracion":     "Lead Penetration",
    "penetración":     "Lead Penetration",
    "perfect":         "Perfect Orders",
    "pedidos perfect": "Perfect Orders",
    "pro adoption":    "Pro Adoption (Last Week Status)",
    "pro":             "Pro Adoption (Last Week Status)",
    "mltv":            "MLTV Top Verticals Adoption",
    "verticals":       "MLTV Top Verticals Adoption",
    "breakeven":       "% PRO Users Who Breakeven",
    "ptc":             "Non-Pro PTC > OP",
    "conversion":      "Non-Pro PTC > OP",
    "markdowns":       "Restaurants Markdowns / GMV",
    "descuento":       "Restaurants Markdowns / GMV",
    "assortment":      "% Restaurants Sessions With Optimal Assortment",
    "surtido":         "% Restaurants Sessions With Optimal Assortment",
    "retail":          "Retail SST > SS CVR",
    "restaurants ss":  "Restaurants SS > ATC CVR",
    "restaurants sst": "Restaurants SST > SS CVR",
}

_original_normalize_metric = normalize_metric

def normalize_metric(metric: str, df=None) -> str | None:
    """
    Versión extendida con keyword mapping corto antes del fuzzy match.
    Reemplaza la función original en el módulo.
    """
    if not metric:
        return None
    ml = metric.lower().strip()

    # 1. Keyword map (palabras cortas y sinónimos en español)
    for key, official in _KEYWORD_MAP.items():
        if key in ml:
            return official

    # 2. Exact + Fuzzy (heredado)
    return _original_normalize_metric(metric, df)
