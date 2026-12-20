"""Utilidades compartidas: resolución de rutas de datos y estilo visual unificado."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

RANDOM_STATE: int = 42

PALETTE = {
    "primary": "#257de0",
    "secondary": "#0e3d7e",
    "accent": "#e05225",
    "neutral": "#c2c2c2",
    "text": "#191919",
}


def get_project_root() -> Path:
    """Devuelve la raíz del repositorio a partir de la ubicación de `src/`."""
    return Path(__file__).resolve().parent.parent


def resolve_dataset_path(
    filename: str,
    subdir: str | None = None,
    extra_search_dirs: Iterable[str | Path] | None = None,
) -> Path:
    """Localiza un archivo de datos buscando en `data/<subdir>`, `../data`, `./` o raíz.

    Permite ejecutar el mismo código desde la raíz del repositorio, desde `notebooks/`
    o en entornos en la nube como Google Colab sin modificar rutas manualmente.
    """
    root = get_project_root()
    candidates: list[Path] = []

    if subdir:
        candidates.extend(
            [
                root / "data" / subdir / filename,
                Path.cwd() / "data" / subdir / filename,
                Path.cwd().parent / "data" / subdir / filename,
            ]
        )

    candidates.extend(
        [
            root / "data" / filename,
            Path.cwd() / "data" / filename,
            Path.cwd() / filename,
            root / filename,
        ]
    )

    if extra_search_dirs:
        for d in extra_search_dirs:
            candidates.append(Path(d) / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    expected = root / "data" / subdir / filename if subdir else root / "data" / filename
    raise FileNotFoundError(
        f"No se encontró '{filename}'. Colócalo en '{expected}' "
        "(consulta data/README.md para instrucciones de descarga desde Kaggle)."
    )


def configure_plot_style() -> dict[str, str]:
    """Configura Matplotlib con una estética limpia y uniforme en los tres casos."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c2c2c2",
            "axes.labelcolor": "#444444",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.grid": True,
            "grid.color": "#e7e7e7",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
        }
    )
    return PALETTE
