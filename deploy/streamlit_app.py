"""Entry point for Streamlit Community Cloud (main file path: deploy/streamlit_app.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import runpy  # noqa: E402

runpy.run_path(str(Path(__file__).resolve().parents[1] / "src" / "euregrag" / "app.py"), run_name="__main__")
