# Agente de soporte con RAG

Agente conversacional de atención al cliente, construido como **proyecto académico** inspirado en un caso del retail. Responde consultas usando documentos propios (RAG), puede buscar en la web, ejecutar tareas simples y recuerda la conversación. Se expone como API REST.

> Los documentos de ejemplo de `documents/` son ficticios. No se usan datos internos de ninguna empresa.

## Qué hace

- **Agente ReAct** (LangChain + LangGraph): decide qué herramienta usar, la ejecuta, observa el resultado y responde.
- **RAG**: indexa `.txt`, `.md` y `.pdf` en ChromaDB con embeddings locales (sin API) y recupera los fragmentos más relevantes con su fuente.
- **Búsqueda web** (opcional): SerpAPI, solo si configuras `SERPAPI_API_KEY`.
- **Ejecución de tareas**: guarda resúmenes o comparativas en `output/` (solo `.txt`/`.md`, con el nombre sanitizado para evitar escrituras fuera de la carpeta).
- **Memoria por sesión**: cada `session_id` conserva su historial mientras el servidor esté encendido (en memoria, no se persiste en disco).
- **Observabilidad**: logs estructurados en JSON, `trace_id` por request, registro de cada herramienta usada y duración, métricas agregadas en `/metrics`.

## Arquitectura

```
Pregunta -> API (FastAPI) -> Agente ReAct (Gemini)
                                 |-- search_knowledge_base -> ChromaDB (RAG)
                                 |-- web_search            -> SerpAPI (opcional)
                                 |-- save_text_file        -> output/
                              Memoria por sesión + observabilidad (logs / métricas)
```

## Stack

Python 3.12 · LangChain 1.x · LangGraph · ChromaDB · Google Gemini (capa gratuita) · embeddings locales · FastAPI · Pydantic · pypdf · pytest

## Cómo ejecutarlo

Necesitas una clave gratuita de Google AI Studio (https://aistudio.google.com, "Get API key"), sin tarjeta de crédito.

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env            # y completa GOOGLE_API_KEY
```

1. Coloca documentos en `documents/` e indexa:
   ```bash
   python -m src.ingestion.ingest --reset
   ```
2. Levanta la API:
   ```bash
   uvicorn src.main:app --reload
   ```
3. Consulta:
   ```bash
   curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -d '{"question": "¿Cuánto demora el despacho?", "session_id": "demo"}'
   ```
   La respuesta incluye `answer`, `tools_used`, `trace_id` y `latency_ms`.

También puedes usar el chat por consola: `python agent_main.py`.

Documentación interactiva de la API: `http://127.0.0.1:8000/docs`.

## Estructura

```
src/
  agent/support_agent.py     agente ReAct
  tools/                     RAG, búsqueda web, guardar archivos
  memory/session_memory.py   memoria por sesión
  ingestion/ingest.py        carga, fragmentación e indexación
  observability.py           logs, métricas, trace_id
  main.py                    API FastAPI
tests/                       pruebas
documents/                   documentos de ejemplo
```

## Pruebas

```bash
pytest
```

Las pruebas automáticas usan un modelo simulado y embeddings falsos, por lo que no usan ninguna API. Cubren herramientas, ingesta, el ciclo del agente (herramientas, memoria por sesión y modelo de respaldo) y la API.

### Verificación manual con Gemini (capa gratuita)

Se probó de punta a punta con Gemini real y 4 documentos de ejemplo:

- Consultas con RAG, citando el archivo correcto (por consola y por la API).
- Respuesta honesta cuando el dato no existe (no inventa precios).
- Memoria por sesión, con historial separado entre sesiones.
- Guardado de archivos en `output/`.
- API (`POST /chat`) y métricas (`/metrics`) con consultas, herramientas y tokens.

No se verificó la búsqueda web (SerpAPI) ni el cambio al modelo de respaldo con Gemini real; este último solo está cubierto por una prueba automática con un modelo simulado.

## Limitaciones

- La memoria es en RAM: se pierde al reiniciar el servidor.
- La calidad de las respuestas depende del modelo y de los documentos indexados.
- La búsqueda web requiere una clave de SerpAPI y no se probó.
- En la capa gratuita de Gemini, el tiempo de respuesta varía mucho (de 2 a más de 150 segundos en las pruebas) y puede haber errores 503/504 por alta demanda. Se configura un tiempo máximo (`LLM_TIMEOUT`, 45 s), pocos reintentos (`LLM_MAX_RETRIES`, 2) y, opcionalmente, un modelo de respaldo (`GEMINI_FALLBACK_MODEL`). Si todo falla, la API devuelve un 502.
- Los límites de la capa gratuita cambian, y Google puede usar los datos enviados para mejorar sus productos: usa solo documentos ficticios o públicos.
- Los embeddings locales (all-MiniLM-L6-v2) se descargan en la primera ejecución (~80 MB) y funcionan mejor en inglés que en español.
- No incluye autenticación ni límites de uso, por lo que no está pensado para exponerse públicamente tal cual.

## Autor

Claudio Castillo · [GitHub](https://github.com/ClaudioCastiDev) · [LinkedIn](https://www.linkedin.com/in/claudiocastilloh)
