"""Re-run every phase notebook in order, saving the executed outputs in place.

Usage:  python run_all.py            # all notebooks
        python run_all.py 01 02      # only notebooks whose name starts with these prefixes
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

NB_DIR = Path(__file__).resolve().parent / "notebooks"


def main(prefixes):
    notebooks = sorted(NB_DIR.glob("[0-9][0-9]_*.ipynb"))
    if prefixes:
        notebooks = [p for p in notebooks if p.name.startswith(tuple(prefixes))]
    for path in notebooks:
        print(f"Running {path.name} ...", flush=True)
        nb = nbformat.read(path, as_version=4)
        kernel = nb.metadata.get("kernelspec", {}).get("name", "python3")
        ExecutePreprocessor(timeout=3600, kernel_name=kernel).preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        nbformat.write(nb, path)
    print("Done.")


if __name__ == "__main__":
    main(sys.argv[1:])
