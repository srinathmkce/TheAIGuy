"""Execute notebooks headless and save outputs: uv run python scripts/run_nb.py 05_evaluation [more ...]"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

NB_DIR = Path(__file__).resolve().parents[1] / "examples" / "notebooks"

for name in sys.argv[1:]:
    path = NB_DIR / f"{name}.ipynb"
    nb = nbf.read(path, as_version=4)
    try:
        NotebookClient(nb, timeout=1500, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
    except Exception as e:
        print("FAILED", name, type(e).__name__); print(str(e)[-1800:])
        break
    nbf.write(nb, path)
    print("executed", name)
