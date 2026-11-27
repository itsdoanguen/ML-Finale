"""Combine cell files in ./cells into densenet121_from_scratch_training.ipynb."""
import json
from pathlib import Path


def build_notebook(cells_dir: Path, out_ipynb: Path) -> None:
    cell_files = sorted(
        [p for p in cells_dir.iterdir() if p.is_file() and p.suffix in {".py", ".md"}]
    )
    if not cell_files:
        raise FileNotFoundError(f"No .py or .md cell files found in {cells_dir}")

    nb_cells = []
    for cf in cell_files:
        lines = cf.read_text(encoding="utf-8").splitlines(keepends=True)
        if cf.suffix == ".md":
            nb_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": lines,
            })
        else:
            nb_cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": lines,
            })

    notebook = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_ipynb.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {out_ipynb} with {len(nb_cells)} cells from {cells_dir}.")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    build_notebook(base / "cells", base / "densenet121_from_scratch_training.ipynb")
