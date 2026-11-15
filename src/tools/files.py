"""Herramienta de ejecución de tareas: guarda resultados (resúmenes, comparativas) en un archivo."""
import re
from pathlib import Path

from langchain_core.tools import tool

from src import config

ALLOWED_EXTENSIONS = {".txt", ".md"}


def safe_filename(name: str) -> str:
    """Deja solo el nombre del archivo (sin rutas) y valida la extensión."""
    base = Path(name).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not base or base.startswith("."):
        raise ValueError("Nombre de archivo inválido.")
    if Path(base).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Solo se permiten archivos .txt o .md.")
    return base


def make_save_file_tool(output_dir: Path | None = None):
    out = Path(output_dir or config.OUTPUT_DIR)

    @tool
    def save_text_file(filename: str, content: str) -> str:
        """Guarda un texto (resumen, comparativa, lista de compras) en un archivo .txt o .md
        dentro de la carpeta de salida. Úsala solo cuando el usuario pida guardar o exportar algo."""
        try:
            name = safe_filename(filename)
        except ValueError as exc:
            return f"No se pudo guardar: {exc}"
        out.mkdir(parents=True, exist_ok=True)
        path = out / name
        path.write_text(content, encoding="utf-8")
        return f"Archivo guardado: {path.name}"

    return save_text_file
