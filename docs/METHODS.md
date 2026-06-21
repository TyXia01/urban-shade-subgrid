# 方法定义

当前建议用于 CEUS 稿件的精炼方法论见：

- `docs/CEUS_METHODS_REVISED_ZH.md`

旧版完整技术说明和英文草稿保留用于追溯：

- `docs/CEUS_FULL_METHODOLOGY_ZH.md`
- `docs/CEUS_FULL_METHODOLOGY_EN.md`

## 1. 任务

给定粗像元`q`的：

- 建成比例`f_b(q)`
- 建筑高度`H_b(q)`
- 冠层比例`f_v(q)`
- 植被高度`H_v(q)`
- 叶面积指数`LAI(q)`
- 地形高度`z_g(q)`

构造亚网格三维代理场景，并估计太阳方向`(azimuth, elevation)`下的直射透射率。

## 2. Bayer有序占据分配

对每个粗像元内的`N=s^2`个亚格，目标建筑数量为：

```text
n_b = round(f_b N)
```

按照8 x 8 Bayer矩阵的阈值顺序选择前`n_b`个亚格。因而粗像元建成比例误差满足：

```text
|f_b,reconstructed - f_b| <= 0.5 / N
```

当粗像元大于8 x 8亚格时，重复Bayer序列，并使用固定行列顺序解决相同阈值。

冠层占据只从非建筑亚格中选择。若请求冠层比例超过剩余开放面积，则截断到可用面积，并应在数据质量报告中标记。

## 3. 植被光学厚度

树冠仅占植被柱上部`crown_fraction`。如果输入LAI是粗像元面积平均，则先转换为树冠局地LAI：

```text
LAI_canopy = LAI_grid / f_v
```

树冠叶面积密度：

```text
LAD = LAI_canopy / crown_depth
```

单个垂直体素光学厚度：

```text
tau_cell = k * Omega * LAD * dz
```

其中`k`为消光系数，`Omega`为聚集指数。

光线穿过体素的实际长度为`L`时：

```text
tau_path = tau_cell * L / dz
T_v = exp(-sum(tau_path))
```

## 4. 光线追踪

光线从每个接收柱最高的不透明表面发出：

- 开放柱：地表。
- 建筑柱：屋顶。

采用Amanatides-Woo三维DDA遍历。每条光线独立记录：

```text
T_b = 0 or 1
T_t = 0 or 1
T_v = exp(-tau_v)
T_total = T_b * T_t * T_v
```

即使光线已命中建筑，仍继续遍历并累计植被光学厚度，从而允许识别建筑和植被是否同时出现在同一太阳光路上。

## 5. 联合衰减闭合

定义：

```text
B = 1 - T_b
V = 1 - T_v
R = 1 - T_t
```

总遮挡满足：

```text
F_total = B + V + R - BV - BR - VR + BVR
```

程序逐像元计算闭合误差，测试要求其接近机器精度。

## 6. 聚合

所有物理组合先在亚网格完成，再聚合：

```text
T_total,coarse = mean(T_b * T_t * T_v)
```

不能先分别平均后相乘，因为：

```text
mean(T_b T_v) != mean(T_b) mean(T_v)
```

二者的差异正是聚合后独立性消融所检验的内容。

## 7. 连续分数基线

连续分数法不生成硬边界，其建筑透射率定义为：

```text
T_b = (1 - f_b)^(1 / sin(elevation))
```

植被使用均质层：

```text
T_v = exp(-k Omega LAI / sin(elevation))
```

该基线保持粗统计量，但没有建筑方位结构，因此对太阳方位角无响应。

## 8. 主要评价量

- 方向性遮挡比例MAE、RMSE和bias。
- 遮挡分布Wasserstein距离。
- 不同邻域尺度的Fractions Skill Score。
- Bayer相位和Bernoulli随机种子方差。
- 不同城市形态和太阳高度角下的条件误差。
