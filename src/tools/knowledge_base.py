"""Herramienta RAG: busca fragmentos relevantes en la base vectorial (ChromaDB)."""
from langchain_core.tools import tool

from src import config


def make_knowledge_base_tool(vectordb, k: int = config.RETRIEVAL_K):
    @tool
    def search_knowledge_base(query: str) -> str:
        """Busca en los documentos internos (catálogo, políticas, guías).
        Úsala primero para preguntas sobre productos, compatibilidades, despachos,
        garantías o políticas. Devuelve fragmentos con su archivo de origen."""
        results = vectordb.similarity_search(query, k=k)
        if not results:
            return "No se encontró información relevante en los documentos."
        parts = []
        for i, doc in enumerate(results, start=1):
            source = doc.metadata.get("source", "desconocido")
            parts.append(f"[{i}] (fuente: {source})\n{doc.page_content}")
        return "\n\n".join(parts)

    return search_knowledge_base
