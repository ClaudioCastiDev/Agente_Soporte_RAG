"""Ingesta: carga .txt, .md y .pdf desde documents/, los divide en fragmentos
y los guarda con embeddings en ChromaDB.

Uso:
    python -m src.ingestion.ingest            # agrega documentos
    python -m src.ingestion.ingest --reset    # borra la base y la reconstruye
"""
import argparse
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.observability import log_event

SUPPORTED = {".txt", ".md", ".pdf"}


def _load_file(path: Path) -> list[Document]:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [
            Document(page_content=page.extract_text() or "", metadata={"source": path.name, "page": i + 1})
            for i, page in enumerate(reader.pages)
        ]
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})]


def load_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(docs_dir.glob("**/*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            docs.extend(d for d in _load_file(path) if d.page_content.strip())
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


class LocalEmbeddings(Embeddings):
    """Embeddings locales y gratuitos (all-MiniLM-L6-v2 vía ONNX, incluido en ChromaDB).

    No usa API ni clave: el modelo (~80 MB) se descarga una sola vez en la primera ejecución.
    """

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embeddings():
    return LocalEmbeddings()


def get_vectorstore(embeddings=None, persist_directory: Path | None = None) -> Chroma:
    return Chroma(
        collection_name="documentos",
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(persist_directory or config.CHROMA_DIR),
    )


def ingest(
    docs_dir: Path | None = None,
    persist_directory: Path | None = None,
    embeddings=None,
    reset: bool = False,
) -> int:
    docs_dir = Path(docs_dir or config.DOCS_DIR)
    persist = Path(persist_directory or config.CHROMA_DIR)

    if reset and persist.exists():
        shutil.rmtree(persist)

    docs = load_documents(docs_dir)
    if not docs:
        log_event("ingest_empty", docs_dir=str(docs_dir))
        return 0

    chunks = split_documents(docs)
    store = get_vectorstore(embeddings, persist)
    store.add_documents(chunks)
    log_event("ingest_done", documents=len(docs), chunks=len(chunks))
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingesta de documentos a ChromaDB")
    parser.add_argument("--reset", action="store_true", help="reconstruye la base desde cero")
    args = parser.parse_args()
    n = ingest(reset=args.reset)
    print(f"Fragmentos indexados: {n}" if n else f"No se encontraron documentos en {config.DOCS_DIR}")
