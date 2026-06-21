from __future__ import annotations

import html
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from urban_shade.figure_style import apply_nature_style


OUTPUT = PROJECT_ROOT / "results" / "phoenix_lidar_validation"
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

COLORS = {
    "blue": "#5477C4",
    "blue_light": "#A3BEFA",
    "olive": "#71B436",
    "olive_light": "#A3D576",
    "orange": "#CC6F47",
    "orange_light": "#F0986E",
    "gold": "#B8A037",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "surface": "#FCFCFD",
}


def add_header(fig, title: str, subtitle: str) -> None:
    fig.text(
        0.08,
        0.985,
        title,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=COLORS["ink"],
    )
    fig.text(
        0.08,
        0.947,
        textwrap.fill(subtitle, 120),
        ha="left",
        va="top",
        fontsize=8.5,
        color=COLORS["muted"],
    )


def panel_label(axis, label: str) -> None:
    axis.text(
        -0.13,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
        color=COLORS["ink"],
    )


def weighted_mean(frame: pd.DataFrame, column: str, weights) -> float:
    return float(np.average(frame[column], weights=np.asarray(weights)))


def render_validation_figure(
    paired: pd.DataFrame,
    metrics: pd.DataFrame,
    doses: pd.DataFrame,
) -> Path:
    apply_nature_style(font_size=8.5)
    sns.set_style("white", {"axes.edgecolor": "#000000"})
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.3))
    figure.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.09,
        top=0.87,
        hspace=0.48,
        wspace=0.36,
    )
    add_header(
        figure,
        "Phoenix LiDAR external validation identifies a defensible 25 m operating scale",
        (
            "Corrected 2 m point-cloud cast shadows, 65 complete-city plots, "
            "12 matched solar positions and stratified population weights. "
            "Vegetation remains an opaque geometric upper bound."
        ),
    )

    complete_25 = paired.loc[
        (paired["city_coverage"] >= 0.95)
        & paired["resolution_m"].eq(25.0)
    ]
    metric_25 = metrics.loc[
        metrics["subset"].eq("complete_all_sun")
        & metrics["endpoint"].eq("combined_vs_opaque_upper_bound")
        & metrics["resolution_m"].eq(25.0)
    ].iloc[0]
    axis = axes[0, 0]
    sns.scatterplot(
        data=complete_25,
        x="total_shadow_frac",
        y="model_combined_blocked",
        color=COLORS["blue_light"],
        edgecolor=COLORS["blue"],
        linewidth=0.35,
        alpha=0.48,
        s=17,
        ax=axis,
    )
    limit = 0.95
    axis.plot(
        [0, limit],
        [0, limit],
        color=COLORS["ink"],
        linestyle=":",
        linewidth=1.0,
    )
    axis.set(xlim=(0, limit), ylim=(0, limit))
    axis.set_xlabel("LiDAR geometric total shadow fraction")
    axis.set_ylabel("Model combined shade ratio")
    axis.text(
        0.04,
        0.96,
        (
            f"$r$ = {metric_25.pearson_r:.2f}\n"
            f"bias = {metric_25.bias:+.3f}\n"
            f"MAE = {metric_25.mae:.3f}"
        ),
        transform=axis.transAxes,
        va="top",
        fontsize=8,
        color=COLORS["ink"],
    )
    panel_label(axis, "a")

    axis = axes[0, 1]
    dose = doses.loc[
        doses["weighting_scheme"].eq(
            "all_sun_horizontal_irradiance_proxy"
        )
    ].sort_values("resolution_m")
    positions = np.arange(len(dose))
    axis.plot(
        positions,
        dose["model_combined_dose"],
        color=COLORS["blue"],
        marker="o",
        markersize=5,
        linewidth=1.2,
        label="Bayer model",
    )
    axis.plot(
        positions,
        dose["lidar_total_opaque_dose"],
        color=COLORS["olive"],
        marker="s",
        markersize=4.5,
        linewidth=1.0,
        linestyle="--",
        label="LiDAR opaque envelope",
    )
    axis.set_xticks(positions, [f"{value:g}" for value in dose.resolution_m])
    axis.set_xlabel("Bayer subgrid resolution (m)")
    axis.set_ylabel("Irradiance-weighted total dose")
    axis.set_ylim(0.24, 0.52)
    axis.legend(loc="upper right", fontsize=7.5)
    for x, row in zip(positions, dose.itertuples(index=False)):
        first_point = x == positions[0]
        axis.text(
            x,
            row.model_combined_dose + (-0.010 if first_point else 0.012),
            f"{row.model_combined_dose - row.lidar_total_opaque_dose:+.3f}",
            ha="center",
            va="top" if first_point else "bottom",
            fontsize=7,
            color=COLORS["ink"],
        )
    panel_label(axis, "b")

    axis = axes[1, 0]
    building = doses.loc[
        doses["weighting_scheme"].eq("high_sun_equal_time")
    ].sort_values("resolution_m")
    axis.bar(
        positions - 0.17,
        building["lidar_building_dose"],
        width=0.34,
        color=COLORS["olive_light"],
        edgecolor=COLORS["olive"],
        linewidth=0.8,
        label="LiDAR cast shadow",
    )
    axis.bar(
        positions + 0.17,
        building["model_building_dose"],
        width=0.34,
        color=COLORS["orange_light"],
        edgecolor=COLORS["orange"],
        linewidth=0.8,
        label="Bayer building component",
    )
    axis.set_xticks(
        positions,
        [f"{value:g}" for value in building.resolution_m],
    )
    axis.set_xlabel("Bayer subgrid resolution (m)")
    axis.set_ylabel("High-sun building shade dose")
    axis.set_ylim(0, 0.33)
    axis.legend(loc="upper right", fontsize=7.2)
    panel_label(axis, "c")

    axis = axes[1, 1]
    errors = complete_25.assign(
        combined_error=lambda data: (
            data["model_combined_blocked"] - data["total_shadow_frac"]
        ),
        elevation_bin=lambda data: pd.cut(
            data["solar_elevation"],
            bins=[10, 20, 30, 40, 50, 60, 70, 80],
            include_lowest=True,
        ),
    )
    binned = (
        errors.groupby("elevation_bin", observed=True)
        .apply(
            lambda group: pd.Series(
                {
                    "elevation": np.average(
                        group["solar_elevation"],
                        weights=group["sampling_weight"],
                    ),
                    "error": np.average(
                        group["combined_error"],
                        weights=group["sampling_weight"],
                    ),
                    "q25": group["combined_error"].quantile(0.25),
                    "q75": group["combined_error"].quantile(0.75),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
    )
    axis.axhline(
        0,
        color=COLORS["ink"],
        linestyle=":",
        linewidth=1.0,
    )
    axis.fill_between(
        binned["elevation"],
        binned["q25"],
        binned["q75"],
        color=COLORS["blue_light"],
        alpha=0.45,
        linewidth=0,
    )
    axis.plot(
        binned["elevation"],
        binned["error"],
        color=COLORS["blue"],
        marker="o",
        markersize=4.5,
        linewidth=1.1,
    )
    axis.set_xlabel("Solar elevation (degrees)")
    axis.set_ylabel("25 m combined error (model - LiDAR)")
    axis.set_xlim(12, 80)
    panel_label(axis, "d")

    for axis in axes.flat:
        axis.grid(False)
        sns.despine(ax=axis)
    destination = FIGURES / "Figure1_Phoenix_LiDAR_validation.png"
    figure.savefig(destination, dpi=600, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".tif"), dpi=600, bbox_inches="tight")
    plt.close(figure)
    return destination


def render_component_distribution(reference: pd.DataFrame) -> Path:
    apply_nature_style(font_size=9.0)
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    figure.subplots_adjust(left=0.11, right=0.98, bottom=0.15, top=0.78)
    add_header(
        figure,
        "Point-cloud shadow components occupy distinct dose ranges",
        (
            "Phoenix 500 m plot-time observations (n = 864). Building values "
            "exclude each connected building's self-footprint; vegetation is "
            "the opaque geometric envelope and overlap is the cast-shadow intersection."
        ),
    )
    series = [
        ("Building cast shadow", "building_shadow_frac", COLORS["blue"]),
        ("Vegetation shadow", "vegetation_shadow_frac", COLORS["olive"]),
        ("Building-vegetation overlap", "overlap_shadow_frac", COLORS["orange"]),
    ]
    for label, column, color in series:
        sns.kdeplot(
            data=reference,
            x=column,
            color=color,
            fill=True,
            alpha=0.18,
            linewidth=1.4,
            common_norm=False,
            clip=(0, 1),
            ax=axis,
            label=label,
        )
        median = float(reference[column].median())
        axis.axvline(
            median,
            color=color,
            linestyle=":",
            linewidth=1.0,
        )
    axis.set_xlim(0, 0.95)
    axis.set_xlabel("Fraction of the 500 m plot")
    axis.set_ylabel("Probability density")
    axis.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    axis.legend(loc="upper right", fontsize=8)
    axis.grid(False)
    sns.despine(ax=axis)
    destination = FIGURES / "Figure2_LiDAR_component_distributions.png"
    figure.savefig(destination, dpi=600, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".tif"), dpi=600, bbox_inches="tight")
    plt.close(figure)
    return destination


def render_sample_map(samples: pd.DataFrame) -> Path:
    apply_nature_style(font_size=9.0)
    fields_path = (
        PROJECT_ROOT
        / "results"
        / "phoenix"
        / "phoenix_full_100m_fields.npz"
    )
    with np.load(fields_path) as fields:
        city = fields["city_fraction"]
        west, south, east, north = fields["bounds_projected"]
    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    figure.subplots_adjust(left=0.10, right=0.98, bottom=0.11, top=0.82)
    add_header(
        figure,
        "The validation sample covers the Phoenix urban extent but includes seven boundary plots",
        (
            "Centres of 72 stratified 1 km LiDAR tiles. Primary inference uses "
            "the 65 plots with at least 95% overlap with the modeled city boundary."
        ),
    )
    masked = np.ma.masked_where(city <= 0.0, city)
    axis.imshow(
        masked,
        origin="lower",
        extent=(west, east, south, north),
        cmap=sns.light_palette(COLORS["blue"], as_cmap=True),
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=0.7,
    )
    complete = samples["city_coverage"] >= 0.95
    centers_x = (samples["core_xmin"] + samples["core_xmax"]) / 2.0
    centers_y = (samples["core_ymin"] + samples["core_ymax"]) / 2.0
    axis.scatter(
        centers_x[complete],
        centers_y[complete],
        s=25,
        facecolor=COLORS["olive_light"],
        edgecolor=COLORS["olive"],
        linewidth=0.7,
        label="Primary plot (coverage >=95%)",
        zorder=3,
    )
    axis.scatter(
        centers_x[~complete],
        centers_y[~complete],
        s=30,
        marker="^",
        facecolor=COLORS["orange_light"],
        edgecolor=COLORS["orange"],
        linewidth=0.8,
        label="Boundary sensitivity plot",
        zorder=4,
    )
    scale_length = 20_000.0
    scale_x0 = west + 0.06 * (east - west)
    scale_y = south + 0.055 * (north - south)
    axis.plot(
        [scale_x0, scale_x0 + scale_length],
        [scale_y, scale_y],
        color=COLORS["ink"],
        linewidth=2.2,
    )
    axis.text(
        scale_x0 + scale_length / 2,
        scale_y + 1300,
        "20 km",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    north_x = east - 0.06 * (east - west)
    north_y = north - 0.16 * (north - south)
    axis.annotate(
        "N",
        xy=(north_x, north_y + 9000),
        xytext=(north_x, north_y),
        ha="center",
        fontsize=9,
        fontweight="bold",
        arrowprops={
            "arrowstyle": "-|>",
            "color": COLORS["ink"],
            "linewidth": 1.2,
        },
    )
    axis.set_xlabel("Easting (m), WGS 84 / UTM zone 12N")
    axis.set_ylabel("Northing (m), WGS 84 / UTM zone 12N")
    axis.set_aspect("equal")
    axis.legend(loc="lower right", fontsize=7.5)
    axis.grid(False)
    sns.despine(ax=axis, top=False, right=False)
    destination = FIGURES / "Figure3_Phoenix_validation_sample_map.png"
    figure.savefig(destination, dpi=600, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".tif"), dpi=600, bbox_inches="tight")
    plt.close(figure)
    return destination


def _metric_value(
    metrics: pd.DataFrame,
    subset: str,
    endpoint: str,
    resolution: float,
    column: str,
) -> float:
    return float(
        metrics.loc[
            metrics["subset"].eq(subset)
            & metrics["endpoint"].eq(endpoint)
            & metrics["resolution_m"].eq(resolution),
            column,
        ].iloc[0]
    )


def render_report(
    metrics: pd.DataFrame,
    doses: pd.DataFrame,
    audit: dict,
    bootstrap_ci: pd.DataFrame,
) -> Path:
    all_sun_25_bias = _metric_value(
        metrics,
        "complete_all_sun",
        "combined_vs_opaque_upper_bound",
        25.0,
        "bias",
    )
    all_sun_25_r = _metric_value(
        metrics,
        "complete_all_sun",
        "combined_vs_opaque_upper_bound",
        25.0,
        "pearson_r",
    )
    irradiance = doses.loc[
        doses["weighting_scheme"].eq(
            "all_sun_horizontal_irradiance_proxy"
        )
    ].copy()
    irradiance["dose_bias"] = (
        irradiance["model_combined_dose"]
        - irradiance["lidar_total_opaque_dose"]
    )
    building = metrics.loc[
        metrics["subset"].eq("primary_complete_high_sun")
        & metrics["endpoint"].eq("building_shadow_primary")
    ]
    ci_low = bootstrap_ci.loc[
        bootstrap_ci["quantile"].eq(0.025), "bias"
    ].iloc[0]
    ci_high = bootstrap_ci.loc[
        bootstrap_ci["quantile"].eq(0.975), "bias"
    ].iloc[0]
    rows = "".join(
        (
            "<tr>"
            f"<td>{row.resolution_m:g}</td>"
            f"<td>{row.lidar_total_opaque_dose:.3f}</td>"
            f"<td>{row.model_combined_dose:.3f}</td>"
            f"<td>{row.dose_bias:+.3f}</td>"
            "</tr>"
        )
        for row in irradiance.itertuples(index=False)
    )
    building_rows = "".join(
        (
            "<tr>"
            f"<td>{row.resolution_m:g}</td>"
            f"<td>{row.bias:+.3f}</td>"
            f"<td>{row.mae:.3f}</td>"
            f"<td>{row.pearson_r:.2f}</td>"
            f"<td>{row.lin_ccc:.2f}</td>"
            "</tr>"
        )
        for row in building.itertuples(index=False)
    )
    report = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>凤凰城点云外部验证技术报告</title>
  <style>
    body {{ margin:0; background:#FCFCFD; color:#1F2430; font-family:Arial,"Microsoft YaHei",sans-serif; }}
    main {{ max-width:980px; margin:0 auto; padding:42px 24px 72px; }}
    h1 {{ font-size:30px; line-height:1.2; margin:0 0 10px; }}
    h2 {{ font-size:21px; margin:38px 0 12px; border-bottom:1px solid #E6E8F0; padding-bottom:8px; }}
    h3 {{ font-size:16px; margin:24px 0 8px; }}
    p, li {{ font-size:15px; line-height:1.75; }}
    .lead {{ font-size:17px; color:#464C55; }}
    .verdict {{ border-left:5px solid #CC6F47; background:#FFEDDE; padding:16px 18px; margin:22px 0; }}
    .metric-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:20px 0; }}
    .metric {{ border:1px solid #D7DBE7; padding:14px; background:white; }}
    .metric strong {{ display:block; font-size:23px; color:#2E4780; }}
    figure {{ margin:24px 0 34px; }}
    figure img {{ width:100%; height:auto; display:block; background:white; }}
    figcaption {{ color:#6F768A; font-size:13px; line-height:1.55; margin-top:8px; }}
    table {{ border-collapse:collapse; width:100%; margin:14px 0 24px; background:white; }}
    th,td {{ border-bottom:1px solid #E6E8F0; padding:10px; text-align:right; }}
    th:first-child,td:first-child {{ text-align:left; }}
    th {{ background:#F4F5F7; }}
    code {{ background:#F4F5F7; padding:2px 5px; }}
    .note {{ color:#6F768A; font-size:13px; }}
    @media (max-width:700px) {{ .metric-grid {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
<main data-report-audience="technical">
  <header data-contract-section="title">
    <h1>凤凰城点云外部验证：Bayer城市遮阴降尺度</h1>
    <p class="lead">针对2019年原模型与2020年USGS机载点云的独立、同太阳角度配对验证。</p>
  </header>

  <section data-contract-section="technical-summary">
    <h2>技术结论</h2>
    <div class="verdict"><strong>结论等级：Needs revision（部分可行，但不足以支持全尺度H1）。</strong><br>
    25 m Bayer方案呈现剂量层面的可行性信号：采用水平直射辐射近似权重后，
    建筑分量偏差为
    {float(irradiance.loc[irradiance.resolution_m.eq(25),'model_building_dose'].iloc[0] - irradiance.loc[irradiance.resolution_m.eq(25),'lidar_building_dose'].iloc[0]):+.3f}，
    模型组合遮阴相对点云不透明上界的偏差为
    {irradiance.loc[irradiance.resolution_m.eq(25),'dose_bias'].iloc[0]:+.3f}。
    但5 m明显高估，50–100 m逐步低估；建筑分量的局地一致性较弱。因此当前证据支持
    “25 m值得作为默认尺度继续验证”，但不构成总遮阴光学验证，也不支持“5、25、50、100 m均准确”。</div>
    <div class="metric-grid">
      <div class="metric"><span>25 m总体相关</span><strong>{all_sun_25_r:.2f}</strong><span>完整城市样地，全部太阳时刻</span></div>
      <div class="metric"><span>25 m等时权重偏差</span><strong>{all_sun_25_bias:+.3f}</strong><span>模型减点云几何上界</span></div>
      <div class="metric"><span>有效主样地</span><strong>{audit['complete_city_tiles_95pct']}</strong><span>共{audit['sample_tiles']}个分层样地</span></div>
    </div>
  </section>

  <section data-contract-section="key-findings">
    <h2>25 m出现剂量可行性信号，但尺度外推不可接受</h2>
    <p>25 m在全部太阳位置上的组合遮阴相关系数为 {all_sun_25_r:.2f}，
    等时权重偏差为 {all_sun_25_bias:+.3f}。辐射权重结果进一步表明25 m几乎无总体偏差；
    50 m和100 m分别低估约
    {abs(irradiance.loc[irradiance.resolution_m.eq(50),'dose_bias'].iloc[0]):.3f}和
    {abs(irradiance.loc[irradiance.resolution_m.eq(100),'dose_bias'].iloc[0]):.3f}，
    而5 m高估 {irradiance.loc[irradiance.resolution_m.eq(5),'dose_bias'].iloc[0]:.3f}。[1,2]</p>
    <figure><img src="figures/Figure1_Phoenix_LiDAR_validation.png" alt="Phoenix LiDAR validation figure">
      <figcaption>图1｜同太阳角度外部验证。a，25 m组合遮阴；b，辐射权重总体剂量；
      c，高太阳角建筑分量；d，25 m误差随太阳高度角变化。[1,2]</figcaption>
    </figure>
    <table>
      <thead><tr><th>尺度 (m)</th><th>点云总剂量</th><th>模型总剂量</th><th>偏差</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </section>

  <section>
    <h2>建筑分量揭示了Bayer几何表达的限制</h2>
    <p>修正点云算法后，建筑自身占地不再被误计为自遮阴。25 m建筑分量偏差为
    {building.loc[building.resolution_m.eq(25),'bias'].iloc[0]:+.3f}
    （分层整群bootstrap 95%区间 {ci_low:+.3f} 至 {ci_high:+.3f}），
    但相关性仅为 {building.loc[building.resolution_m.eq(25),'pearson_r'].iloc[0]:.2f}。
    5 m将建筑像元分散为孤立微单元，产生过多外投阴影；50–100 m则无法表达短于网格尺度的建筑阴影。[1]</p>
    <table>
      <thead><tr><th>尺度 (m)</th><th>偏差</th><th>MAE</th><th>Pearson r</th><th>Lin CCC</th></tr></thead>
      <tbody>{building_rows}</tbody>
    </table>
    <figure><img src="figures/Figure2_LiDAR_component_distributions.png" alt="LiDAR component distributions">
      <figcaption>图2｜点云建筑投影阴影、植被几何阴影及其重叠的数值分布。植被曲线是
      不透明几何上界，不能直接等同于原模型的半透明辐射衰减。[1]</figcaption>
    </figure>
  </section>

  <section data-contract-section="scope-data-and-metric-definitions">
    <h2>范围、数据与指标定义</h2>
    <p>验证使用72个1 km点云瓦片的中心500 m样地，每个样地包含春分、夏至、秋分、
    冬至的09:00、12:00和15:00，共864个点云时刻；与5、25、50、100 m Bayer模型逐一匹配，
    形成3456组尺度配对。主空间样本限定为城市边界覆盖率不低于95%的65个样地。[1,2]</p>
    <p>主要诊断终点为“点云建筑投影阴影比例”与“模型建筑阻挡比例”；
    总遮阴只作为次要剂量终点，因为点云植被被视为不透明，而原模型使用Beer–Lambert半透明衰减。
    水平直射辐射近似权重为 <code>sin(solar elevation)</code>。</p>
    <figure><img src="figures/Figure3_Phoenix_validation_sample_map.png" alt="Phoenix sample map">
      <figcaption>图3｜点云验证样地及城市边界覆盖。边界样地仅用于敏感性分析。[1,2]</figcaption>
    </figure>
  </section>

  <section data-contract-section="methodology">
    <h2>验证方法</h2>
    <ol>
      <li>用地面点构建2 m DTM，以建筑类和植被类最高回波减DTM得到高度场。</li>
      <li>按太阳方位角和高度角进行栅格光线投影；通过连通建筑标签剔除同一建筑自身占地的假自遮阴。</li>
      <li>点云处理缓冲由100 m扩大到240 m；最大理论阴影超过缓冲的观测标记为边界风险。</li>
      <li>原模型使用相同样地、相同太阳角度、1.5 km上下文和原始2019年城市输入重新计算。</li>
      <li>按建筑回波比例×植被回波比例的九层抽样框加权；不确定性采用层内样地整群bootstrap。</li>
      <li>报告总体偏差、MAE、RMSE、Pearson相关、Lin一致性相关及校准斜率。</li>
    </ol>
  </section>

  <section data-contract-section="limitations-uncertainty-and-robustness-checks">
    <h2>局限性与稳健性</h2>
    <ul>
      <li>点云年份为2020年，模型植被与气象目标年为2019年，存在一年时相差异。</li>
      <li>原抽样代码将缺失class 6计数视为缺失而非零，导致{audit['tiles_excluded_missing_class6']}个瓦片未进入抽样框；
      因而推断严格适用于剩余{audit['sampling_frame_tiles']}个瓦片，而非全部点云覆盖。</li>
      <li>建筑分类借助独立建筑矢量，不是纯点云无监督分类；其误差会传递到建筑阴影参考。</li>
      <li>植被点云结果是不透明上界，不能用来声称半透明植被辐射参数已被独立验证。</li>
      <li>单城市外部验证只能支持凤凰城干旱型城市的可迁移性，不能证明全球城市普适性。</li>
    </ul>
  </section>

  <section data-contract-section="recommended-next-steps">
    <h2>方法修订建议</h2>
    <p>论文主分析应将25 m设为预注册默认尺度；5、50、100 m改为敏感性与失效边界，
    不再作为“等价准确”的共同假设。进一步应增加“形态保持型占地分配”对照，
    约束Bayer子像元连通性或建筑对象尺度，并在第二座高层高密城市重复同样的点云验证。</p>
  </section>

  <section data-contract-section="further-questions">
    <h2>仍需回答的问题</h2>
    <p>最关键的后续问题是：在保持500 m建筑覆盖率守恒的前提下，引入连通性和对象尺度约束，
    能否同时消除5 m过估与50–100 m短阴影缺失，并维持25 m的总体剂量优势？</p>
  </section>

  <section>
    <h2>数据来源</h2>
    <p class="note">[1] USGS 3DEP Phoenix/Maricopa–Pinal 2020 classified airborne LiDAR and reconstructed 2 m shadow reference。
    [2] Phoenix 2019 urban shading model inputs and matched Bayer ray-tracing outputs。
    [3] All tables and figures are generated from the companion reproducible notebook and cached CSV outputs。</p>
  </section>
</main>
</body>
</html>"""
    destination = OUTPUT / "Phoenix_LiDAR_external_validation_report.html"
    destination.write_text(report, encoding="utf-8")
    return destination


def main() -> None:
    paired = pd.read_csv(
        OUTPUT / "phoenix_lidar_paired_predictions.csv",
        parse_dates=["time"],
    )
    metrics = pd.read_csv(OUTPUT / "validation_metrics.csv")
    doses = pd.read_csv(OUTPUT / "dose_summary.csv")
    samples = pd.read_csv(OUTPUT / "sample_audit.csv")
    reference = pd.read_csv(OUTPUT / "phoenix_lidar_corrected_reference.csv")
    bootstrap_ci = pd.read_csv(OUTPUT / "bootstrap_primary_25m_ci.csv")
    audit = json.loads(
        (OUTPUT / "validation_audit.json").read_text(encoding="utf-8")
    )
    outputs = [
        render_validation_figure(paired, metrics, doses),
        render_component_distribution(reference),
        render_sample_map(samples),
        render_report(metrics, doses, audit, bootstrap_ci),
    ]
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
