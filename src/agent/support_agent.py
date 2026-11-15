"""Agente ReAct de atención al cliente.

Combina:
- RAG sobre documentos propios (ChromaDB, embeddings locales)
- Búsqueda web opcional (SerpAPI)
- Ejecución de tareas (guardar resultados en archivo)
- Memoria conversacional por sesión
- Observabilidad (logs, métricas, trace_id)
"""
import time
import uuid

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware

from src import config
from src.memory.session_memory import make_checkpointer
from src.observability import ObservabilityCallback, log_event, metrics
from src.tools.files import make_save_file_tool
from src.tools.knowledge_base import make_knowledge_base_tool
from src.tools.web_search import web_search

SYSTEM_PROMPT = """Eres un asistente de atención al cliente de una tienda de mejoramiento del hogar (caso académico).
Responde siempre en español, de forma clara y breve.

Reglas:
- Para preguntas sobre productos, compatibilidades, despachos, garantías o políticas, usa primero
  la herramienta search_knowledge_base y basa tu respuesta en lo que devuelva.
- Usa web_search solo para información actual que no esté en los documentos.
- Usa save_text_file únicamente si el usuario pide guardar o exportar algo.
- Si la información no está en los documentos ni en la web, dilo con honestidad. No inventes datos,
  precios ni políticas.
- Cuando uses los documentos, menciona de qué fuente proviene la información.
"""


class SupportAgent:
    @staticmethod
    def _make_gemini(model_name: str):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.1,
            timeout=config.LLM_TIMEOUT,
            max_retries=config.LLM_MAX_RETRIES,
        )

    def __init__(self, llm=None, vectordb=None, checkpointer=None, output_dir=None, fallback_llm=None):
        if llm is None:
            llm = self._make_gemini(config.GEMINI_MODEL)
            if fallback_llm is None and config.GEMINI_FALLBACK_MODEL:
                fallback_llm = self._make_gemini(config.GEMINI_FALLBACK_MODEL)
        # Si el modelo principal falla, se prueba automáticamente con el de respaldo.
        middleware = [ModelFallbackMiddleware(fallback_llm)] if fallback_llm is not None else []
        if vectordb is None:
            from src.ingestion.ingest import get_vectorstore

            vectordb = get_vectorstore()

        self.checkpointer = checkpointer or make_checkpointer()
        self.tools = [
            make_knowledge_base_tool(vectordb),
            web_search,
            make_save_file_tool(output_dir),
        ]
        self.graph = create_agent(
            model=llm,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self.checkpointer,
            middleware=middleware,
        )

    def ask(self, question: str, session_id: str = "default") -> dict:
        trace_id = uuid.uuid4().hex[:12]
        callback = ObservabilityCallback(trace_id)
        start = time.perf_counter()
        log_event("request_start", trace_id=trace_id, session_id=session_id)
        try:
            result = self.graph.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config={
                    "configurable": {"thread_id": session_id},
                    "callbacks": [callback],
                    "recursion_limit": config.MAX_AGENT_STEPS,
                },
            )
        except Exception as exc:
            latency = (time.perf_counter() - start) * 1000
            metrics.record_request(latency, error=True)
            log_event("request_error", trace_id=trace_id, error=str(exc)[:300])
            raise

        latency = (time.perf_counter() - start) * 1000
        metrics.record_request(latency)
        answer = result["messages"][-1].text
        log_event(
            "request_end",
            trace_id=trace_id,
            session_id=session_id,
            latency_ms=round(latency, 1),
            tools=callback.tools_used,
        )
        return {
            "answer": answer,
            "trace_id": trace_id,
            "tools_used": callback.tools_used,
            "latency_ms": round(latency, 1),
        }