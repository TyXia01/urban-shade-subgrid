"""Render a Nature-style combined Bayer shade-LST dose-response figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
THERMAL_DIR = ROOT / "results" / "thermal_dose_response"
CURVES_PATH = THERMAL_DIR / "dose_response_curves.csv"
CONTRASTS_PATH = THERMAL_DIR / "dose_response_contrasts.csv"
OUT_DIR = THERMAL_DIR / "nature_combined_bayer_lst"
DPI = 600


CITY_ORDER = ("Phoenix", "Paris", "New Delhi", "Madrid")
CITY_COLORS = {
    "Phoenix": "#B9683C",
    "Paris": "#4D6FA8",
    "New Delhi": "#5F8D64",
    "Madrid": "#8A6F3C",
}
CITY_LABEL_OFFSETS = {
    "Phoenix": -0.03,
    "Paris": -0.01,
    "New Delhi": 0.02,
    "Madrid": 0.04,
}
FIGURE_WIDTH = 7.1
FIGURE_ASPECT_RATIO = 1.45
TOKENS = {
    "surface": "#FFFFFF",
    "ink": "#22252B",
    "muted": "#6E7485",
    "grid": "#E4E7ED",
    "axis": "#C8CCD4",
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "xtick.color": TOKENS["ink"],
            "ytick.color": TOKENS["ink"],
            "text.color": TOKENS["ink"],
            "legend.frameon": False,
            "figure.facecolor": TOKENS["surface"],
            "savefig.facecolor": TOKENS["surface"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_centered_curves() -> pd.DataFrame:
    curves = pd.read_csv(CURVES_PATH)
    curves = curves[
        curves["metric"].eq("LST")
        & curves["period"].eq("annual")
        & curves["model"].eq("morphology_adjusted")
        & curves["city"].isin(CITY_ORDER)
    ].copy()
    if curves.empty:
        raise RuntimeError("No annual morphology-adjusted LST curves found.")

    centered: list[pd.DataFrame] = []
    for city in CITY_ORDER:
        city_curve = curves[curves["city"].eq(city)].sort_values("shade_mean")
        if city_curve.empty:
            continue
        baseline = float(city_curve["prediction_c"].iloc[0])
        city_curve = city_curve.copy()
        city_curve["shade_pct"] = city_curve["shade_mean"] * 100.0
        city_curve["delta_lst_c"] = city_curve["prediction_c"] - baseline
        city_curve["delta_ci_low_c"] = city_curve["ci_low_c"] - baseline
        city_curve["delta_ci_high_c"] = city_curve["ci_high_c"] - baseline
        city_curve["baseline_prediction_c"] = baseline
        centered.append(city_curve)
    return pd.concat(centered, ignore_index=True)


def load_contrasts() -> pd.DataFrame:
    contrasts = pd.read_csv(CONTRASTS_PATH)
    contrasts = contrasts[
        contrasts["metric"].eq("LST")
        & contrasts["period"].eq("annual")
        & contrasts["model"].eq("morphology_adjusted")
        & contrasts["city"].isin(CITY_ORDER)
    ].copy()
    contrasts["city"] = pd.Categorical(
        contrasts["city"], categories=CITY_ORDER, ordered=True
    )
    return contrasts.sort_values("city")


def save_bundle(fig: plt.Figure, stem: str) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        OUT_DIR / f"{stem}.png",
        OUT_DIR / f"{stem}.tif",
        OUT_DIR / f"{stem}.pdf",
        OUT_DIR / f"{stem}.svg",
    ]
    for path in paths:
        if path.suffix.lower() in {".png", ".tif"}:
            fig.savefig(path, dpi=DPI, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
    return paths


def render() -> dict[str, Path | list[Path]]:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    curves = load_centered_curves()
    contrasts = load_contrasts()
    curves.to_csv(
        OUT_DIR / "source_data_centered_bayer_lst_curves.csv",
        index=False,
    )
    contrasts.to_csv(
        OUT_DIR / "source_data_annual_bayer_lst_contrasts.csv",
        index=False,
    )

    figure_height = FIGURE_WIDTH / FIGURE_ASPECT_RATIO
    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH, figure_height),
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.12, right=0.94, bottom=0.15, top=0.73)

    title = "Annual Bayer shade-LST dose-response"
    subtitle = (
        "Morphology-adjusted curves are centered to each city's lowest "
        "plotted annual radiation-weighted shade level."
    )
    fig.text(0.12, 0.94, title, fontsize=16, fontweight="bold", ha="left")
    fig.text(0.12, 0.89, subtitle, fontsize=10.5, color=TOKENS["muted"], ha="left")
    ax.set_title("LST", loc="left", fontsize=12, fontweight="bold", pad=10)

    for city in CITY_ORDER:
        city_df = curves[curves["city"].eq(city)].sort_values("shade_pct")
        if city_df.empty:
            continue
        color = CITY_COLORS[city]
        x = city_df["shade_pct"].to_numpy()
        y = city_df["delta_lst_c"].to_numpy()
        low = city_df["delta_ci_low_c"].to_numpy()
        high = city_df["delta_ci_high_c"].to_numpy()
        ax.fill_between(x, low, high, color=color, alpha=0.11, linewidth=0)
        ax.plot(
            x,
            y,
            color=color,
            linewidth=2.2,
            solid_capstyle="round",
            label=city,
            zorder=3,
        )
        label_x = float(x[-1])
        label_y = float(y[-1] + CITY_LABEL_OFFSETS.get(city, 0.0))
        ax.text(
            label_x + 1.2,
            label_y,
            city,
            color=color,
            fontsize=8.5,
            va="center",
            ha="left",
            path_effects=[pe.withStroke(linewidth=3.0, foreground="white")],
        )

    ax.axhline(0.0, color=TOKENS["ink"], linewidth=1.0, linestyle=(0, (1.2, 2.0)))
    ax.grid(False)
    ax.set_xlabel("Annual Bayer shade dose (%)")
    ax.set_ylabel("Change from lowest shade (deg C)")
    ax.set_xlim(0, min(96, curves["shade_pct"].max() + 9))

    y_min = float(curves["delta_ci_low_c"].min())
    y_max = float(curves["delta_ci_high_c"].max())
    pad = max(0.12, 0.08 * (y_max - y_min))
    ax.set_ylim(y_min - pad, y_max + pad)

    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(TOKENS["axis"])
    ax.tick_params(length=3, color=TOKENS["axis"])

    figure_paths = save_bundle(fig, "Figure_annual_bayer_shade_lst_combined_nature")
    plt.close(fig)

    readme = OUT_DIR / "README_CN.md"
    main = contrasts[[
        "city",
        "delta_p90_minus_p10_c",
        "ci_low_c",
        "ci_high_c",
        "p_negative",
    ]].copy()
    lines = [
        "# Annual Bayer shade-LST combined Nature-style figure",
        "",
        "本图使用 `dose_response_curves.csv` 中 annual / LST / morphology_adjusted 曲线。",
        "每座城市的预测曲线以该城市最低绘制遮阴剂量处为 0 进行中心化，阴影带为 95% CI。",
        "",
        "P90-P10 年 LST 对比：",
    ]
    for _, row in main.iterrows():
        lines.append(
            "- {city}: {effect:.2f} deg C (95% CI {low:.2f}, {high:.2f}; Pneg={p:.3g})".format(
                city=row["city"],
                effect=row["delta_p90_minus_p10_c"],
                low=row["ci_low_c"],
                high=row["ci_high_c"],
                p=row["p_negative"],
            )
        )
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "figure_paths": figure_paths,
        "curve_source_data": OUT_DIR / "source_data_centered_bayer_lst_curves.csv",
        "contrast_source_data": OUT_DIR / "source_data_annual_bayer_lst_contrasts.csv",
        "readme": readme,
    }


def main() -> None:
    outputs = render()
    print("Rendered Nature-style combined Bayer shade-LST figure.")
    for key, value in outputs.items():
        if isinstance(value, list):
            print(f"{key}:")
            for path in value:
                print(f"  {path}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
