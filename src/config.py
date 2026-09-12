from pathlib import Path
import os
import sys

# Ensure standard output and error use UTF-8 on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Optional python-dotenv import
try:
    from dotenv import load_dotenv
    _HAS_DOTENV = True
except ImportError:
    _HAS_DOTENV = False

# ============================================================
# DIRECTORY CONFIGURATION
# ============================================================

# Project Root is the parent of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

# Add project root and src directory to sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Documents and Vector Store Paths
DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "CSE"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
INDEX_FILE = VECTORSTORE_DIR / "index.faiss"
METADATA_FILE = VECTORSTORE_DIR / "metadata.pkl"

# Load .env file from project root if available
ENV_FILE = PROJECT_ROOT / ".env"
if _HAS_DOTENV and ENV_FILE.exists():
    load_dotenv(ENV_FILE)
elif _HAS_DOTENV:
    load_dotenv()

# ============================================================
# EMBEDDING & VECTOR STORE CONFIGURATION
# ============================================================

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5
CANDIDATE_MULTIPLIER = 8

# ============================================================
# LLM CONFIGURATION
# ============================================================

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock").strip().lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

# Mock mode: defaults to True if no provider key is available or explicitly set
raw_mock_mode = os.getenv("MOCK_MODE", "true").strip().lower()
MOCK_MODE = raw_mock_mode in ("true", "1", "yes")

# Auto-enable mock mode if credentials are missing
if LLM_PROVIDER == "gemini" and not GEMINI_API_KEY:
    MOCK_MODE = True
elif LLM_PROVIDER == "openai" and not OPENAI_API_KEY:
    MOCK_MODE = True

# ============================================================
# DEPARTMENT INFORMATION
# ============================================================

DEPARTMENT = "CSE"
DEPARTMENT_FULL = "Computer Science and Engineering"
COLLEGE_NAME = "Government College of Engineering, Chhatrapati Sambhajinagar (Aurangabad)"

# ============================================================
# PATH VALIDATION & HELPERS
# ============================================================

def ensure_directories():
    """Ensure essential directories exist."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
