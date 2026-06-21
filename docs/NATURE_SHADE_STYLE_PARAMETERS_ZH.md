# Nature-Shade 制图参数方案

本方案用于城市遮阴、建筑/植被遮阴分量、LST 剂量效应和多尺度 Bayer 地图。核心目标是让所有图件共享同一套视觉语义：日照、阴影、建筑、植被、重叠和降温效应在不同面板中保持一致。

## 1. 设计原则

- 版面遵循 Nature 常见风格：白底、细线、低饱和、少装饰、无右上边框。
- 字体采用 Arial 优先，保留 Helvetica、DejaVu Sans 和 Liberation Sans 作为后备。
- 总遮阴地图采用“日照浅黄 -> 冷阴影蓝”的连续色带，高值代表更强遮阴。
- 建筑遮阴使用冷蓝，植被遮阴使用青绿，建筑-植被重叠使用赭橙。
- LST 降温效应用冷蓝绿表达负向冷却，用暖赭色表达正向或非冷却。
- 统计图尽量用共享图例或直接标注，避免每个面板重复图例。

## 2. 推荐参数块

```python
STYLE = {
    "dpi": 600,
    "formats": ("png", "tif"),
    "font": {
        "family": "Arial",
        "fallbacks": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "sans-serif"],
        "base_size": 8.6,
        "small_size": 7.4,
        "axis_size": 8.8,
        "title_size": 10.6,
        "suptitle_size": 13.2,
        "map_title_size": 38,
        "map_subtitle_size": 19,
        "map_label_size": 18,
        "map_small_size": 15,
        "map_north_size": 28,
    },
    "colors": {
        "background": "#FFFFFF",
        "surface": "#FAFAF7",
        "ink": "#24272E",
        "muted": "#6F7683",
        "grid": "#E8E9E4",
        "zero": "#565C63",
        "total": "#254A66",
        "spatial": "#708C98",
        "morphology": "#1F6F8B",
        "building": "#3B6F96",
        "vegetation": "#2F7F68",
        "overlap": "#B36A46",
        "terrain": "#8B8F74",
        "cooling": "#1F6F8B",
        "warming": "#B36A46",
        "neutral": "#D8DDD8",
    },
    "line": {
        "curve_width": 1.55,
        "ci_alpha": 0.16,
        "grid_width": 0.45,
        "axis_width": 0.75,
        "zero_width": 0.85,
        "bar_edge_width": 0.45,
        "error_width": 1.15,
        "marker_size": 28,
    },
    "palettes": {
        "combined": ["#FFF4BC", "#E7D995", "#A7C6A1", "#5D9AA3", "#2F5F8A", "#1A2B49"],
        "building": ["#F7FAFC", "#E1ECF3", "#B8D0DF", "#7EA8BF", "#3B6F96", "#173D5D"],
        "vegetation": ["#F7FCF9", "#E2F0E8", "#B9DCCB", "#79B8A0", "#2F7F68", "#0F4B3F"],
        "overlap": ["#FEF9F3", "#F4E4D5", "#DDB997", "#C08761", "#B36A46", "#6F3B28"],
        "mechanism": ["#1F6F8B", "#F7F7F2", "#B36A46"],
    },
}
```

## 3. 图件对应关系

- 总遮阴地图：`palettes["combined"]`。低值为浅黄日照暴露，高值为深蓝冷阴影。
- 建筑遮阴地图：`palettes["building"]`。保持工程/硬质城市结构的冷蓝语义。
- 植被遮阴地图：`palettes["vegetation"]`。使用青绿表达冠层与生态遮阴。
- 重叠比例地图：`palettes["overlap"]`。赭橙用于提示建筑-植被相互作用。
- 机制热图：`palettes["mechanism"]`。负值为冷蓝，零值近白，正值为暖赭。

## 4. 使用建议

在 `notebooks/09_统一制图参数控制台.ipynb` 中，当前默认 `STYLE` 已替换为此方案。若要调得更“Nature 紧凑”，优先减少 `font.base_size`、`line.curve_width` 和 `map_title_size`；若用于组会展示，可只放大字体，不改变色带。

地图重绘需要 `rasterio` 和 `pyproj`，建议使用已有 GIS/CuPy 环境作为 Jupyter kernel。
