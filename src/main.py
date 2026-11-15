"""API REST (FastAPI) del agente.

Endpoints:
    POST /chat     -> {"question": "...", "session_id": "opcional"}
    GET  /health   -> estado del servicio
    GET  /metrics  -> métricas agregadas
"""
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.support_agent import SupportAgent
from src.observability import log_event, metrics

app = FastAPI(title="Agente de soporte con RAG", version="1.0.0")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=64)


class ChatResponse(BaseModel):
    answer: str
    trace_id: str
    tools_used: list[str]
    latency_ms: float


@lru_cache
def get_agent() -> SupportAgent:
    return SupportAgent()


@app.post("/chat", response_model=ChatResponse)
def chat(data: ChatRequest, agent: SupportAgent = Depends(get_agent)):
    # Endpoint síncrono a propósito: el agente bloquea mientras espera al LLM,
    # y FastAPI ejecuta los `def` en un hilo aparte sin bloquear el servidor.
    try:
        return agent.ask(data.question, data.session_id)
    except Exception:
        log_event("chat_failed", session_id=data.session_id)
        raise HTTPException(status_code=502, detail="No se pudo procesar la consulta. Intenta de nuevo.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics():
    return metrics.snapshot()
