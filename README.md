# 🛵 Rappi — Operations Intelligence

Sistema de análisis conversacional para operaciones de Rappi. Permite a equipos no técnicos consultar métricas operacionales en lenguaje natural y recibe insights automáticos sobre anomalías, tendencias y oportunidades.

## Cómo ejecutar

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Configurar API Key
cp .env.example .env
# Edita .env y agrega: OPENAI_API_KEY=sk-...

# 3. Ejecutar
streamlit run app.py
```

La app abre en `http://localhost:8501`

## Arquitectura

```
Usuario (lenguaje natural)
    ↓
classify_question()  — scoring heurístico (5 intents) + LLM fallback
    ↓
extract_parameters() — GPT-4o-mini con response_format=json_object
    ↓
metrics_engine.py    — pandas puro (get_top_zones, get_trend, compare_zone_types,
                                     get_aggregation, get_multivariable)
    ↓
format_response()    — texto + gráfico Plotly automático
```

## Tipos de consulta soportados

| Tipo | Ejemplo |
|---|---|
| Filtrado | "Top 5 zonas con mayor Lead Penetration" |
| Comparación | "Wealthy vs Non Wealthy en México" |
| Tendencia | "Evolución de Gross Profit UE en Chapinero" |
| Agregación | "Promedio de Lead Penetration por país" |
| Multivariable | "Zonas con alto Lead Penetration pero bajo Perfect Orders" |

## Insights automáticos (5 categorías)

- **Anomalías**: cambios >10% WoW
- **Tendencias**: deterioro 3+ semanas consecutivas
- **Benchmarking**: zonas por debajo del percentil 25 de sus pares
- **Correlaciones**: relaciones Pearson >0.55 entre métricas
- **Oportunidades**: alto volumen + métricas bajas = ROI alto

## Stack

- **LLM**: GPT-4o-mini (`~$0.02–0.05 / sesión de 10 preguntas`)
- **UI**: Streamlit
- **Datos**: pandas + openpyxl
- **Gráficos**: Plotly Express
