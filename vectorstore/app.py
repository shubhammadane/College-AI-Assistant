"""
Backward compatibility forwarder for vectorstore/app.py.
The official Streamlit application is located at the project root: app.py.
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load and execute root app.py
root_app_path = PROJECT_ROOT / "app.py"

with open(root_app_path, "r", encoding="utf-8") as f:
    code = f.read()

exec(code, globals())