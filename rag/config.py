from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "docs"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "indexes"
SOURCES_FILE = DATA_DIR / "sources.json"
QUESTIONS_FILE = DATA_DIR / "questions.json"
PROBES_FILE = DATA_DIR / "retrieval_probes.json"
REPORT_DIR = ROOT / "reports"
ENV_FILE = ROOT / ".env"

ENCODER_NAME = "intfloat/multilingual-e5-small"
ENCODER_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CHUNK_STRATEGIES = ("fixed", "structured", "paragraph")
CHUNK_TOKENS = 320
OVERLAP_TOKENS = 40
TOP_K = 5
CONTEXT_CHARS = 12_000
AGENT_MAX_STEPS = 8
AGENT_MAX_TOOL_CALLS = 8
BM25_K1 = 1.5
BM25_B = 0.75

LLM_MODEL = "qwen3.8-27b"
LLM_REASONING_EFFORT = "low"  # none, low, medium, high
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 4000
LLM_TIMEOUT_SECONDS = 120
