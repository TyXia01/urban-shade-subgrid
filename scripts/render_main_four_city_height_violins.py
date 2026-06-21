from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "thermal_dose_response" / "pixel_thermal_summary.csv"
OUTPUT = (
    ROOT
    / "results"
    / "custom_figure_styles"
    / "main_four_city_style_run"
    / "height_violins"
)
PNG_DIR = OUTPUT / "figures_png"
TIF_DIR = OUTPUT / "figures_tif"

CITY_ORDER = ["Phoenix", "Madrid", "Paris", "New Delhi"]
CITY_LABELS = {
    "Phoenix": "Phoenix",
    "Madrid": "Madrid",
    "Paris": "Paris",
    "New Delhi": "New Delhi",
}
CITY_COLORS = {
    "Phoenix": "#CC6F47",
    "Madrid": "#A66AA2",
    "Paris": "#5B7ECF",
    "New Delhi": "#3FA37B",
}

TOKENS = {
    "surface": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "axis": "#000000",
    "edge": "#1F2430",
    "soft": "#F6F7FB",
}

METRICS = [
    ("vegetation_height_m", "Vegetation height", "m"),
    ("building_height_m", "Building height", "m"),
]

FIGURE_ID = "Figure_Morphology_main_four_city_height_violins"
DPI = 600
RNG_SEED = 20260621
SAMPLE_PER_CITY_METRIC = 26000


@dataclass
class ExportRecord:
    figure_id: str
    png_path: Path
    tif_path: Path
    png_width_px: int
    png_height_px: int
    tif_width_px: int
    tif_height_px: int
    dpi: int


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Aptos",
                "Segoe UI",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 9.0,
            "axes.linewidth": 1.0,
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "xtick.color": TOKENS["ink"],
            "ytick.color": TOKENS["ink"],
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["surface"],
            "savefig.facecolor": TOKENS["surface"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[mask]
    weights = weights[mask]
    if values.size == 0 or weights.sum() <= 0:
        return np.full(len(quantiles), np.nan)
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= cumulative[-1]
    return np.interp(np.asarray(quantiles, dtype=float), cumulative, values)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return float("nan")
    return float(np.average(values[mask], weights=weights[mask]))


def load_height_data() -> pd.DataFrame:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source table not found: {SOURCE}")
    columns = ["city", "city_fraction"] + [metric[0] for metric in METRICS]
    data = pd.read_csv(SOURCE, usecols=columns)
    data = data[data["city"].isin(CITY_ORDER)].copy()
    data = data[np.isfinite(data["city_fraction"]) & (data["city_fraction"] > 0)].copy()
    for column, _, _ in METRICS:
        data[column] = pd.to_numeric(data[column], errors="coerce").clip(lower=0)
    return data


def build_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for column, label, unit in METRICS:
        for city in CITY_ORDER:
            subset = data[data["city"] == city]
            values = subset[column].to_numpy(dtype=float)
            weights = subset["city_fraction"].to_numpy(dtype=float)
            mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
            values = values[mask]
            weights = weights[mask]
            q = weighted_quantile(values, weights, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            weight_sum = float(weights.sum()) if weights.size else float("nan")
            rows.append(
                {
                    "metric": column,
                    "metric_label": label,
                    "unit": unit,
                    "city": city,
                    "n_pixels": int(values.size),
                    "city_fraction_sum": weight_sum,
                    "weighted_mean": weighted_mean(values, weights),
                    "weighted_q01": float(q[0]),
                    "weighted_q05": float(q[1]),
                    "weighted_q25": float(q[2]),
                    "weighted_median": float(q[3]),
                    "weighted_q75": float(q[4]),
                    "weighted_q95": float(q[5]),
                    "weighted_q99": float(q[6]),
                    "weighted_zero_share_percent": float(weights[values <= 0].sum() / weight_sum * 100.0)
                    if weight_sum > 0
                    else float("nan"),
                    "raw_max": float(np.nanmax(values)) if values.size else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def build_weighted_sample(data: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    records: list[pd.DataFrame] = []
    for column, label, unit in METRICS:
        for city in CITY_ORDER:
            subset = data[data["city"] == city]
            values = subset[column].to_numpy(dtype=float)
            weights = subset["city_fraction"].to_numpy(dtype=float)
            mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
            values = values[mask]
            weights = weights[mask]
            if values.size == 0 or weights.sum() <= 0:
                continue
            probabilities = weights / weights.sum()
            sample_size = min(SAMPLE_PER_CITY_METRIC, max(6000, int(values.size * 2)))
            sampled = rng.choice(values, size=sample_size, replace=True, p=probabilities)
            records.append(
                pd.DataFrame(
                    {
                        "metric": column,
                        "metric_label": label,
                        "unit": unit,
                        "city": city,
                        "height_m": sampled,
                    }
                )
            )
    return pd.concat(records, ignore_index=True)


def _format_height(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if abs(value) < 0.05:
        return "0"
    return f"{value:.1f}"


def _panel_limit(summary: pd.DataFrame, metric: str) -> float:
    part = summary[summary["metric"] == metric]
    high = float(np.nanmax(part["weighted_q99"].to_numpy(dtype=float)))
    median_label_high = float(
        np.nanmax((part["weighted_q75"] + 0.12 * np.maximum(part["weighted_q99"], 1)).to_numpy(dtype=float))
    )
    return max(high, median_label_high, 1.0) * 1.16


def draw_panel(
    ax: plt.Axes,
    sample: pd.DataFrame,
    summary: pd.DataFrame,
    metric: str,
    title: str,
    panel_letter: str,
    ylim_top: float,
) -> None:
    parts = []
    positions = np.arange(1, len(CITY_ORDER) + 1)
    for city in CITY_ORDER:
        values = sample[(sample["metric"] == metric) & (sample["city"] == city)]["height_m"].to_numpy(float)
        parts.append(values)

    violin = ax.violinplot(
        parts,
        positions=positions,
        widths=0.78,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.22,
    )
    for body, city in zip(violin["bodies"], CITY_ORDER):
        body.set_facecolor(CITY_COLORS[city])
        body.set_edgecolor(CITY_COLORS[city])
        body.set_alpha(0.36)
        body.set_linewidth(1.2)

    for position, city in zip(positions, CITY_ORDER):
        row = summary[(summary["metric"] == metric) & (summary["city"] == city)].iloc[0]
        q25 = float(row["weighted_q25"])
        q50 = float(row["weighted_median"])
        q75 = float(row["weighted_q75"])
        q05 = float(row["weighted_q05"])
        q95 = float(row["weighted_q95"])
        mean = float(row["weighted_mean"])
        color = CITY_COLORS[city]
        ax.plot([position, position], [q05, q95], color=TOKENS["edge"], lw=1.0, zorder=4)
        ax.add_patch(
            plt.Rectangle(
                (position - 0.115, q25),
                0.23,
                max(q75 - q25, 0.035 * ylim_top),
                facecolor="white",
                edgecolor=TOKENS["edge"],
                linewidth=1.0,
                zorder=5,
            )
        )
        ax.plot([position - 0.17, position + 0.17], [q50, q50], color=TOKENS["axis"], lw=1.25, zorder=6)
        ax.scatter(
            [position],
            [mean],
            marker="D",
            s=23,
            facecolor="white",
            edgecolor=color,
            linewidth=1.2,
            zorder=7,
        )

        label_y = max(q75 + 0.065 * ylim_top, q50 + 0.075 * ylim_top, 0.07 * ylim_top)
        label_y = min(label_y, 0.92 * ylim_top)
        label_x = position + (0.18 if position < len(CITY_ORDER) else -0.18)
        ha = "left" if position < len(CITY_ORDER) else "right"
        ax.plot(
            [position, label_x],
            [q50, label_y - 0.012 * ylim_top],
            color=color,
            lw=0.65,
            alpha=0.8,
            zorder=6,
        )
        ax.text(
            label_x,
            label_y,
            _format_height(q50),
            ha=ha,
            va="center",
            fontsize=8.3,
            color=TOKENS["ink"],
            bbox={
                "boxstyle": "round,pad=0.18,rounding_size=0.03",
                "facecolor": "white",
                "edgecolor": color,
                "linewidth": 0.75,
                "alpha": 0.96,
            },
            zorder=8,
        )

    ax.set_title(title, loc="left", fontweight="bold", pad=7)
    ax.text(
        -0.12,
        1.06,
        panel_letter,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=TOKENS["ink"],
    )
    ax.set_xlim(0.42, len(CITY_ORDER) + 0.58)
    ax.set_ylim(0, ylim_top)
    ax.set_xticks(positions)
    ax.set_xticklabels([CITY_LABELS[city] for city in CITY_ORDER], rotation=16, ha="right")
    ax.set_ylabel("Height (m)")
    ax.tick_params(axis="both", which="major", length=3.2, width=0.9, color=TOKENS["axis"])
    ax.grid(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(TOKENS["axis"])
        ax.spines[side].set_linewidth(1.0)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def export_figure(fig: plt.Figure, figure_id: str) -> ExportRecord:
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    TIF_DIR.mkdir(parents=True, exist_ok=True)
    png_path = PNG_DIR / f"{figure_id}.png"
    tif_path = TIF_DIR / f"{figure_id}.tif"
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(tif_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05, format="tiff")
    with Image.open(png_path) as png_image:
        png_size = png_image.size
    with Image.open(tif_path) as tif_image:
        tif_size = tif_image.size
    return ExportRecord(
        figure_id=figure_id,
        png_path=png_path,
        tif_path=tif_path,
        png_width_px=png_size[0],
        png_height_px=png_size[1],
        tif_width_px=tif_size[0],
        tif_height_px=tif_size[1],
        dpi=DPI,
    )


def main() -> None:
    setup_style()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load_height_data()
    summary = build_summary(data)
    sample = build_weighted_sample(data)

    summary.to_csv(OUTPUT / "source_data_height_violin_summary.csv", index=False, encoding="utf-8-sig")
    sample.to_csv(OUTPUT / "source_data_height_violin_weighted_sample.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.75), constrained_layout=False)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.22, top=0.76, wspace=0.25)
    fig.text(
        0.085,
        0.955,
        "Urban height distributions across four case cities",
        ha="left",
        va="top",
        fontsize=15.0,
        fontweight="bold",
        color=TOKENS["ink"],
    )
    fig.text(
        0.085,
        0.890,
        "Violin densities use city-fraction weighted resampling; labels mark weighted medians and diamonds mark weighted means.",
        ha="left",
        va="top",
        fontsize=8.6,
        color=TOKENS["muted"],
    )

    for ax, (metric, title, _unit), letter in zip(axes, METRICS, ["a", "b"]):
        draw_panel(
            ax=ax,
            sample=sample,
            summary=summary,
            metric=metric,
            title=title,
            panel_letter=letter,
            ylim_top=_panel_limit(summary, metric),
        )

    record = export_figure(fig, FIGURE_ID)
    plt.close(fig)
    pd.DataFrame([record.__dict__]).to_csv(
        OUTPUT / "figure_export_audit.csv", index=False, encoding="utf-8-sig"
    )
    print(f"Saved {record.png_path}")
    print(f"Saved {record.tif_path}")
    print(summary[["metric_label", "city", "weighted_median", "weighted_mean", "weighted_q95", "weighted_q99", "raw_max"]].to_string(index=False))


if __name__ == "__main__":
    main()
