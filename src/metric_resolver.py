import re

# Diccionario de métricas y sus sinónimos
METRIC_SYNONYMS = {
    "Lead Penetration": [
        "lead penetration",
        "penetración de leads",
        "leads activos",
        "tiendas activas",
        "leads conversion"
    ],
    "Perfect Orders": [
        "perfect orders",
        "ordenes perfectas",
        "pedidos perfectos",
        "sin errores"
    ],
    "Gross Profit UE": [
        "gross profit",
        "profit",
        "ganancia",
        "margen"
    ]
}

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text

def resolve_metric(user_input: str) -> str:
    user_input = normalize_text(user_input)

    for metric, synonyms in METRIC_SYNONYMS.items():
        for synonym in synonyms:
            if synonym in user_input:
                return metric

    return None