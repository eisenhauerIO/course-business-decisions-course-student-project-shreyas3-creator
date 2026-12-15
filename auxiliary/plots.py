"""Access the original, saved research figures without retraining."""
from pathlib import Path

def figure_paths():
    return sorted((Path(__file__).resolve().parents[1] / "files").glob("*.png"))
