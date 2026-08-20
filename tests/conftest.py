import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

FLA_ROOT = os.environ.get("FLA_ROOT")
if FLA_ROOT is None:
    FLA_ROOT = str(REPO_ROOT.parent / "fla")
if os.path.isdir(FLA_ROOT):
    sys.path.insert(0, FLA_ROOT)