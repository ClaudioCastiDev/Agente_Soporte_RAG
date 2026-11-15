"""Configuración central. Todo se controla con variables de entorno (.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Modelo de lenguaje (Gemini, capa gratuita). Los nombres de modelo cambian con el tiempo:
# si falla, revisa los disponibles en https://aistudio.google.com y cámbialo en .env.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
# Modelo de respaldo si el principal falla (503/504, saturación). Vacío = sin respaldo.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
# Límites para que el agente falle rápido en vez de quedarse esperando minutos
# (la capa gratuita puede devolver errores temporales y la librería reintenta en silencio).
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "45"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

DOCS_DIR = Path(os.getenv("DOCS_DIR", BASE_DIR / "documents"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BASE_DIR / "chroma_db"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "output"))

SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "12"))