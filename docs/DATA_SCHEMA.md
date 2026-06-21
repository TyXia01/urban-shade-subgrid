# 数据契约

## NPZ字段

粗输入和高分辨率参考使用相同字段名。

| 字段 | 单位 | 范围 | 定义 |
|---|---:|---:|---|
| `built_fraction` | 1 | 0-1 | 像元平面建成覆盖比例 |
| `building_height_m` | m | >=0 | 建筑覆盖位置的代表高度 |
| `canopy_fraction` | 1 | 0-1 | 树冠水平覆盖比例 |
| `vegetation_height_m` | m | >=0 | 冠层覆盖位置的代表高度 |
| `lai` | m2 m-2 | >=0 | 默认是整个像元面积平均LAI |
| `terrain_height_m` | m | 任意有限值 | 统一垂直基准下的地面高程 |

所有数组：

- 必须是相同形状的二维数组。
- 必须已经配准。
- 内部约定第0维由南向北增加，第1维由西向东增加。
- GeoTIFF读取器会执行上下翻转，使其符合内部约定。
- 不允许NaN；预处理阶段必须填充或掩膜。

## 高分辨率参考

参考NPZ中的：

- `built_fraction`应为0或1，或接近精细栅格的真实覆盖比例。
- `canopy_fraction`应为0或1，或精细冠层覆盖比例。
- `lai`应为冠层局地LAI，而不是面积平均LAI。
- 配置中的`reference_resolution_m`必须与实际栅格一致。

## 从LiDAR构建

建议步骤：

1. 统一投影坐标和垂直基准。
2. 从分类点云构建DTM。
3. 从建筑点或地方建筑模型构建建筑高度。
4. 从非建筑高点构建CHM。
5. 以`CHM > 2 m`生成树冠掩膜。
6. 结合Sentinel-2 LAI或地方树冠数据赋予LAI。
7. 对变化建筑进行年份变化掩膜。
8. 保存精细参考NPZ。
9. 从同一精细数据聚合生成受控降质粗输入NPZ。
10. 另行准备实际GHSL等产品，生成端到端粗输入NPZ。

## 推荐目录

```text
data/
├── raw/
│   ├── rotterdam/
│   │   └── tile_001/
│   ├── new_york/
│   ├── helsinki/
│   ├── atlanta/
│   └── phoenix/
├── interim/
│   ├── rotterdam_tile_001_reference.npz
│   ├── rotterdam_tile_001_controlled_coarse.npz
│   └── rotterdam_tile_001_operational_coarse.npz
└── metadata/
    └── tile_manifest.csv
```

`tile_manifest.csv`至少包含：

```text
city,tile_id,center_x,center_y,crs,reference_year,
reference_resolution_m,coarse_product_year,morphology_class,
built_fraction,building_height_p90,canopy_fraction,vegetation_height_p90
```

