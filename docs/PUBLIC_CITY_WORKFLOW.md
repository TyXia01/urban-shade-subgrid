# 公开城市验证工作流

## 城市角色

| 城市 | 主要用途 | 公开数据 |
|---|---|---|
| New York City | 高层高密度建筑 | NYC LiDAR、NYC 3D Building Model |
| Rotterdam/Amsterdam | 高质量受控降质与建筑-绿地混合 | AHN、3DBAG |
| Helsinki | 低太阳高度角和季节性 | Helsinki 3D city model |
| Atlanta或其他3DEP城市 | 高冠层低中层形态 | USGS 3DEP |
| Phoenix或其他3DEP城市 | 干旱外部测试 | USGS 3DEP |

## 两条验证链

### 受控降质

高分辨率参考既用于产生参考阴影，也用于聚合粗输入。该实验隔离亚网格参数化误差。

### 真实产品

粗输入来自GHSL、全球植被高度和粗LAI；参考仍来自地方LiDAR或三维模型。该实验包含数据产品误差、时间差异和配准误差。

两条链必须分别报告。

## 抽样

每个开发城市12个1 km核心tile：

- 3个高密度或高层。
- 3个紧凑低中层。
- 3个开放低密度。
- 3个冠层丰富的建筑-植被混合区。

第五个城市作为参数冻结后的外部测试。

## 太阳条件

主要角度：

- 高度角：10、20、35、50和70度。
- 方位角：八个45度扇区。

太阳高度角低于10度作为压力测试，不与主分析混合。

## 统计

独立单元是tile：

```text
error ~ method * solar_elevation + method * morphology_class
        + city + (1 | tile)
```

报告tile聚类bootstrap置信区间、效应量、Holm校正和留一城市外推。

