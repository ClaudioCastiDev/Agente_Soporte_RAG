from langchain_core.embeddings import DeterministicFakeEmbedding

from src.ingestion.ingest import get_vectorstore, ingest, load_documents
from src.tools.knowledge_base import make_knowledge_base_tool


def make_docs(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "despacho.txt").write_text("El despacho a domicilio demora 3 días hábiles.", encoding="utf-8")
    (docs / "garantia.md").write_text("# Garantía\nLos productos tienen 6 meses de garantía.", encoding="utf-8")
    (docs / "ignorar.py").write_text("print('no debe indexarse')", encoding="utf-8")
    return docs


def test_load_documents_only_supported(tmp_path):
    loaded = load_documents(make_docs(tmp_path))
    assert sorted(d.metadata["source"] for d in loaded) == ["despacho.txt", "garantia.md"]


def test_ingest_and_search(tmp_path):
    emb = DeterministicFakeEmbedding(size=32)
    persist = tmp_path / "chroma"
    n = ingest(make_docs(tmp_path), persist, embeddings=emb)
    assert n >= 2

    store = get_vectorstore(emb, persist)
    tool = make_knowledge_base_tool(store, k=2)
    result = tool.invoke({"query": "despacho"})
    assert "fuente:" in result


def test_ingest_empty_folder(tmp_path):
    empty = tmp_path / "vacia"
    empty.mkdir()
    assert ingest(empty, tmp_path / "c", embeddings=DeterministicFakeEmbedding(size=8)) == 0
