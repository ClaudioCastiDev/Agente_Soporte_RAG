from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage

from src.agent.support_agent import SupportAgent
from src.ingestion.ingest import get_vectorstore, ingest
from src.observability import metrics
from tests.helpers import FailingChatModel, ScriptedChatModel, tool_call


def build_agent(tmp_path, responses):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "politicas.txt").write_text("Las devoluciones se aceptan dentro de 10 días.", encoding="utf-8")
    emb = DeterministicFakeEmbedding(size=32)
    ingest(docs, tmp_path / "chroma", embeddings=emb)
    llm = ScriptedChatModel(responses=responses, seen=[])
    agent = SupportAgent(
        llm=llm,
        vectordb=get_vectorstore(emb, tmp_path / "chroma"),
        output_dir=tmp_path / "out",
    )
    return agent, llm


def test_agent_uses_rag_tool_then_answers(tmp_path):
    metrics.reset()
    agent, _ = build_agent(
        tmp_path,
        [
            tool_call("search_knowledge_base", {"query": "devoluciones"}),
            AIMessage(content="Puedes devolver en 10 días (fuente: politicas.txt)."),
        ],
    )
    result = agent.ask("¿Cuánto tiempo tengo para devolver?", "s1")
    assert "10 días" in result["answer"]
    assert result["tools_used"] == ["search_knowledge_base"]
    snap = metrics.snapshot()
    assert snap["requests"] == 1 and snap["tool_calls"]["search_knowledge_base"] == 1


def test_agent_saves_file(tmp_path):
    agent, _ = build_agent(
        tmp_path,
        [
            tool_call("save_text_file", {"filename": "resumen.txt", "content": "Resumen"}),
            AIMessage(content="Listo, guardé el resumen."),
        ],
    )
    result = agent.ask("Guarda un resumen", "s1")
    assert result["tools_used"] == ["save_text_file"]
    assert (tmp_path / "out" / "resumen.txt").read_text() == "Resumen"


def test_memory_is_kept_per_session(tmp_path):
    agent, llm = build_agent(
        tmp_path,
        [AIMessage(content="r1"), AIMessage(content="r2"), AIMessage(content="r3")],
    )
    agent.ask("primera", "A")
    agent.ask("segunda", "A")  # misma sesión: el modelo ve el historial
    agent.ask("tercera", "B")  # sesión nueva: no ve nada anterior
    first, second_same_session, new_session = llm.seen
    assert second_same_session > first
    assert new_session == first


def test_fallback_model_is_used_when_primary_fails(tmp_path):
    metrics.reset()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "politicas.txt").write_text("Las devoluciones se aceptan dentro de 10 días.", encoding="utf-8")
    emb = DeterministicFakeEmbedding(size=32)
    ingest(docs, tmp_path / "chroma", embeddings=emb)
    agent = SupportAgent(
        llm=FailingChatModel(),
        fallback_llm=ScriptedChatModel(responses=[AIMessage(content="Respuesta del modelo de respaldo.")], seen=[]),
        vectordb=get_vectorstore(emb, tmp_path / "chroma"),
        output_dir=tmp_path / "out",
    )
    result = agent.ask("hola", "s1")
    assert result["answer"] == "Respuesta del modelo de respaldo."