"""Observabilidad: logs estructurados (JSON), métricas en memoria y trazas por request.

- Cada request recibe un trace_id que aparece en todos sus logs.
- Se registra cada llamada a herramienta (nombre, duración, éxito/error) y el uso de tokens.
- Las métricas agregadas se exponen en GET /metrics.
"""
import json
import logging
import threading
import time
from collections import defaultdict
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from src import config


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("agente")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(config.LOG_LEVEL)
    return logger


logger = setup_logging()


def log_event(msg: str, **fields: Any) -> None:
    logger.info(msg, extra={"extra_fields": fields})


class Metrics:
    """Contadores simples y seguros entre hilos."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.requests = 0
            self.errors = 0
            self.total_latency_ms = 0.0
            self.tool_calls: dict[str, int] = defaultdict(int)
            self.tool_errors: dict[str, int] = defaultdict(int)
            self.input_tokens = 0
            self.output_tokens = 0

    def record_request(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self.requests += 1
            self.total_latency_ms += latency_ms
            if error:
                self.errors += 1

    def record_tool(self, name: str, error: bool = False) -> None:
        with self._lock:
            self.tool_calls[name] += 1
            if error:
                self.tool_errors[name] += 1

    def record_tokens(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens

    def snapshot(self) -> dict:
        with self._lock:
            avg = self.total_latency_ms / self.requests if self.requests else 0.0
            return {
                "requests": self.requests,
                "errors": self.errors,
                "avg_latency_ms": round(avg, 1),
                "tool_calls": dict(self.tool_calls),
                "tool_errors": dict(self.tool_errors),
                "tokens": {"input": self.input_tokens, "output": self.output_tokens},
            }


metrics = Metrics()


class ObservabilityCallback(BaseCallbackHandler):
    """Registra herramientas usadas y tokens de una ejecución del agente."""

    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.tools_used: list[str] = []
        self._starts: dict[UUID, tuple[str, float]] = {}

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._starts[run_id] = (name, time.perf_counter())
        log_event("tool_start", trace_id=self.trace_id, tool=name, input=str(input_str)[:200])

    def on_tool_end(self, output, *, run_id, **kwargs):
        name, start = self._starts.pop(run_id, ("tool", time.perf_counter()))
        self.tools_used.append(name)
        metrics.record_tool(name)
        log_event(
            "tool_end",
            trace_id=self.trace_id,
            tool=name,
            duration_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    def on_tool_error(self, error, *, run_id, **kwargs):
        name, start = self._starts.pop(run_id, ("tool", time.perf_counter()))
        self.tools_used.append(name)
        metrics.record_tool(name, error=True)
        log_event("tool_error", trace_id=self.trace_id, tool=name, error=str(error)[:200])

    def on_llm_end(self, response, **kwargs):
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except (AttributeError, IndexError):
            usage = {}
        if usage:
            metrics.record_tokens(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
