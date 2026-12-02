"""
Central configuration & verified constants for Block 1 (WikiEval Reproduction)
and Block 2 (End-to-End Enterprise RAG Information Quality Pipeline).
"""
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
BLOCK1_DIR = RESULTS_DIR / "block1"
BLOCK2_DIR = RESULTS_DIR / "block2"
FIGURES_DIR = RESULTS_DIR / "figures"

for _d in (DATA_DIR, RESULTS_DIR, BLOCK1_DIR, BLOCK2_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Verified active Groq API models (checked via client.models.list())
JUDGE_MODEL = "openai/gpt-oss-120b"
GENERATOR_MODEL = "qwen/qwen3.8-27b"

# Local CPU Sentence-Transformers embedding models
EMBED_MINILM_L6 = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MPNET_BASE = "sentence-transformers/all-mpnet-base-v2"
EMBED_MULTILINGUAL_L12 = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

BLOCK1_PRIMARY_EMBED = EMBED_MINILM_L6
BLOCK1_ABLATION_EMBEDS = [
    EMBED_MINILM_L6,
    EMBED_MPNET_BASE,
    EMBED_MULTILINGUAL_L12,
]
BLOCK2_PRIMARY_EMBED = EMBED_MULTILINGUAL_L12

# Reproducibility seeds & sample sizes
RANDOM_SEED = 42
WIKIEVAL_TOTAL_SAMPLES = 50
AR_PROMPT_ABLATION_SAMPLES = 20
FIGURE1_CONSISTENCY_SAMPLES = 25  # 25 pairs = 50 answers x 2 runs x 2 modes (đúng chuẩn 25-30 mẫu / 50-60 câu)
FIGURE1_TEMPERATURE = 0.3
BOOTSTRAP_RESAMPLES = 2000

# Regulation PDF in data/
QUY_CHE_PDF = DATA_DIR / "Quy-che-DTDH-3626.pdf"
QUY_CHE_OCR_CACHE = DATA_DIR / "Quy-che-DTDH-3626_ocr_cache.json"
QUY_CHE_CLEAN_TXT = DATA_DIR / "Quy-che-DTDH-3626_clean.txt"
QUESTIONS_JSON = DATA_DIR / "questions.json"
HUMAN_AUDIT_CSV = RESULTS_DIR / "human_audit.csv"
EXPERIMENT_FACTS_JSON = RESULTS_DIR / "experiment_facts.json"
PROJECT_STATE_MD = ROOT_DIR / "PROJECT_STATE.md"


def find_tesseract_cmd() -> str | None:
    """Locate Tesseract binary on Windows (MSYS2 or standard installation)."""
    candidates = [
        r"C:\msys64\mingw64\bin\tesseract.exe",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        shutil.which("tesseract"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None
