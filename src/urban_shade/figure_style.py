from __future__ import annotations

from pathlib import Path


BUILDING_COLOR = "#356FA3"
VEGETATION_COLOR = "#2A8F7B"
OVERLAP_COLOR = "#C66A3D"
TEXT_COLOR = "#24272E"
MUTED_TEXT_COLOR = "#666C78"
NEUTRAL_COLOR = "#A9AFB8"

METHOD_COLORS = {
    "bayer": "#0F4D92",
    "blue_noise": "#42949E",
    "threshold": "#B64342",
    "bernoulli_ensemble": "#7E9E87",
    "continuous": "#8B75A6",
}

METHOD_LABELS = {
    "bayer": "Bayer",
    "blue_noise": "Blue noise",
    "threshold": "Hard threshold",
    "bernoulli_ensemble": "Bernoulli ensemble",
    "continuous": "Continuous fraction",
}


def apply_nature_style(*, font_size: float = 8.0) -> None:
    """Apply compact, editable Nature-style matplotlib defaults."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size + 1,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": font_size - 0.5,
            "ytick.labelsize": font_size - 0.5,
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.frameon": False,
            "legend.fontsize": font_size - 0.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
        }
    )


def save_figure_bundle(
    figure,
    path: str | Path,
    *,
    dpi: int = 600,
    formats: tuple[str, ...] = ("png", "svg", "pdf", "tiff"),
) -> list[Path]:
    """Save raster previews and editable publication formats."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    base = destination.with_suffix("")
    outputs = []
    for extension in formats:
        output = base.with_suffix(f".{extension}")
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = dpi
        figure.savefig(output, **kwargs)
        outputs.append(output)
    return outputs
