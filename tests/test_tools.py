import pytest

from src import config
from src.tools.files import make_save_file_tool, safe_filename
from src.tools.web_search import web_search


def test_safe_filename_removes_paths():
    assert safe_filename("../../etc/passwd.txt") == "passwd.txt"


def test_safe_filename_rejects_extension_and_hidden():
    with pytest.raises(ValueError):
        safe_filename("script.py")
    with pytest.raises(ValueError):
        safe_filename(".env")


def test_save_file_writes_only_inside_output_dir(tmp_path):
    tool = make_save_file_tool(tmp_path)
    result = tool.invoke({"filename": "../../fuera.txt", "content": "hola"})
    assert "fuera.txt" in result
    assert (tmp_path / "fuera.txt").read_text() == "hola"


def test_save_file_rejects_bad_extension(tmp_path):
    tool = make_save_file_tool(tmp_path)
    assert "No se pudo guardar" in tool.invoke({"filename": "x.exe", "content": "a"})
    assert not list(tmp_path.iterdir())


def test_web_search_without_key(monkeypatch):
    monkeypatch.setattr(config, "SERPAPI_API_KEY", "")
    assert "no está configurada" in web_search.invoke({"query": "taladro"})
