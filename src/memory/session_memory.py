"""Memoria conversacional por sesión.

El historial de cada sesión (session_id) se guarda en un checkpointer en memoria de
LangGraph. Mientras el servidor esté encendido, el agente recuerda lo conversado en esa sesión.
Al reiniciar el proceso se pierde (no hay persistencia en disco).
"""
from langgraph.checkpoint.memory import InMemorySaver


def make_checkpointer() -> InMemorySaver:
    return InMemorySaver()


def clear_session(checkpointer: InMemorySaver, session_id: str) -> None:
    checkpointer.delete_thread(session_id)
