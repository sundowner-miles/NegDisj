"""Plot helpers. They write a figure only when called with real arrays."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def line_plot(path: Path, series: dict[str, list[float]], title: str, ylabel: str) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.2))
    for name, values in series.items():
        axis.plot(range(len(values)), values, label=name)
    axis.set_title(title)
    axis.set_xlabel("Layer")
    axis.set_ylabel(ylabel)
    axis.legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def heatmap(path: Path, matrix: list[list[float]], title: str) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    image = axis.imshow(matrix, aspect="auto", cmap="coolwarm")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
