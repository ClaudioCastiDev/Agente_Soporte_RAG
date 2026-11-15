"""Herramienta de búsqueda web mediante SerpAPI (opcional)."""
import httpx
from langchain_core.tools import tool

from src import config

SERPAPI_URL = "https://serpapi.com/search.json"


@tool
def web_search(query: str) -> str:
    """Busca información actual en internet (precios de mercado, noticias,
    datos que no estén en los documentos internos). Devuelve los 5 mejores resultados."""
    if not config.SERPAPI_API_KEY:
        return "La búsqueda web no está configurada (falta SERPAPI_API_KEY)."
    try:
        resp = httpx.get(
            SERPAPI_URL,
            params={"q": query, "api_key": config.SERPAPI_API_KEY, "hl": "es", "gl": "cl", "num": 5},
            timeout=15,
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        return f"No se pudo completar la búsqueda web: {exc}"

    results = resp.json().get("organic_results", [])[:5]
    if not results:
        return "La búsqueda no devolvió resultados."
    lines = []
    for r in results:
        lines.append(f"- {r.get('title', '')}: {r.get('snippet', '')} ({r.get('link', '')})")
    return "\n".join(lines)
