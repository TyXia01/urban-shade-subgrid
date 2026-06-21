from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "MANU_CEUS1_results_revised.docx"
OUTPUT = ROOT / "MANU_CEUS1_results_revised_algorithm_implementation.docx"


def style_exists(document: Document, style_name: str) -> bool:
    return any(style.name == style_name for style in document.styles)


def main() -> None:
    document = Document(SOURCE)
    anchor = None
    for paragraph in document.paragraphs:
        if paragraph.text.strip() == "4 Results":
            anchor = paragraph
            break
    if anchor is None:
        raise RuntimeError("Could not find the '4 Results' anchor paragraph.")

    intro = (
        "为提高方法透明性和可复现性，本研究将每个计算步骤明确对应到具体算法、实现语言和代码模块。"
        "除 Google Earth Engine 中的云端栅格提取外，所有本地处理均以 Python 3.10 组织为 urban_shade 包，"
        "并可通过 Jupyter Notebook 或命令行脚本运行。依赖 GPU 的三维光线追踪在 cupy_env 内核中执行，"
        "CUDA C 内核由 CuPy RawKernel 调用；统计建模和制图在 Python 科学计算栈中完成。"
    )
    note = (
        "这种实现设计使主方法由确定性数组算法、物理光学模型和可审计统计模型组成。"
        "除 Bernoulli 集成和 bootstrap 不确定性估计外，所有核心遮阴计算均使用固定相位或固定随机种子，"
        "以保证重复运行得到一致结果。"
    )
    caption_text = "Table 2 Algorithmic and software implementation of the study workflow"
    headers = ["方法步骤", "采用的算法或统计模型", "实现语言、主要库与代码模块"]
    rows = [
        (
            "城市边界、投影和栅格对齐",
            "GUB2018 城市边界筛选；城市边界外缓冲；坐标转换；500 m 分析网格构建；面积权重 city-fraction 掩膜；连续变量双线性重采样，比例变量面积加权聚合。",
            "Google Earth Engine 用于部分源数据裁剪和导出；本地流程使用 Python 3.10、GeoPandas、Rasterio/GDAL、PyProj、NumPy 和 Pandas。主要模块包括 urban_shade.io、urban_shade.city_runner、urban_shade.thermal_response。",
        ),
        (
            "城市形态变量预处理",
            "建成比例、建筑高度、树冠比例、植被高度、LAI 和地形高程统一到城市 500 m 网格；植被高度大于 1 m 的源像元作为树冠；LAI 由面积平均值转换为局地冠层 LAI。",
            "Python 数组和栅格处理实现，主要使用 NumPy、Pandas、Rasterio 和 xarray；对应 run_daily_shade_2019.py、run_thermal_dose_response.py 和 urban_shade.voxel。",
        ),
        (
            "Bayer 有序抖动亚像元重构",
            "8 x 8 Bayer 阈值矩阵递归平铺；对每个粗像元选择 round(fN) 个亚格，保证面积误差不超过半个亚格；建筑和植被使用固定相位差，植被只在非建筑亚格中分配。",
            "Python/NumPy 实现，核心函数为 urban_shade.occupancy.allocate_fraction 和 allocate_fraction_avoiding。",
        ),
        (
            "基线方法与消融设计",
            "硬阈值法、连续分数近似、独立 Bernoulli 随机集成、非周期蓝噪声分配；蓝噪声采用环面距离下的确定性最远点排序；Bernoulli 结果按多次实现取均值。",
            "Python/NumPy 和 SciPy 实现，主要模块为 urban_shade.occupancy、urban_shade.baselines、urban_shade.sensitivity 和 urban_shade.ablations。",
        ),
        (
            "三维体素化与冠层透射",
            "二维亚格占据扩展为三维体素；建筑和地形设为不透明体素；树冠深度为植被高度的固定比例；植被体素光学厚度由 LAI、LAD、消光系数和穿行长度计算，并采用 Beer-Lambert 透射率。",
            "Python/NumPy 实现体素场构建，主要模块为 urban_shade.voxel 和 urban_shade.types。",
        ),
        (
            "太阳几何、辐射权重和逐日遮阴剂量",
            "逐日太阳方向与短波辐射权重积分；对低入射能量城市日设置统一缺失阈值；建筑、植被、地形和组合透射率按入射能量加权聚合为日尺度 shade ratio。",
            "Python/Pandas/NumPy/xarray 实现时间序列和辐射权重处理；主要模块为 urban_shade.thermal_response、run_daily_shade_2019.py 和 run_true_solar_period_analysis.py。",
        ),
        (
            "三维光线追踪",
            "三维数字微分分析算法逐体素遍历太阳射线；建筑和地形触发不透明阻挡；植被沿射线累计光学厚度；组合透射率使用乘法透射；分量贡献和重叠项在射线层计算后聚合。",
            "GPU 部分由 CUDA C 内核实现，并通过 Python/CuPy RawKernel 调用；核心模块为 urban_shade.raytrace_gpu。CPU 参考实现位于 urban_shade.raytrace。",
        ),
        (
            "Phoenix LiDAR 真值构建",
            "USGS LAZ 分类点云读取；地面点构建地形基准；建筑和植被高度归一化；2 m 体素网格；20 m 支持窗内脉冲间隙率反演有效 LAI；同一 DDA 光线追踪生成光学一致的 LiDAR reference。",
            "Python 实现，点云读入使用 laspy，数组处理使用 NumPy/Pandas，光线追踪使用 CuPy/CUDA；主要模块为 urban_shade.lidar_validation、run_phoenix_lidar_validation.py 和 render_phoenix_lidar_optical_validation.py。",
        ),
        (
            "多尺度和方法有效性检验",
            "5、25、50 和 100 m 亚网格尺度比较；面积加权 MAE、bias、RMSE、Pearson r、Lin 一致性相关、Fractions Skill Score 和 Wasserstein 距离；one-standard-error 规则选择主尺度；Holm 校正配对检验评价方法优势。",
            "Python/NumPy/SciPy/Pandas 实现，主要模块为 urban_shade.metrics、urban_shade.verification、urban_shade.sensitivity 和 urban_shade.thermal_response.evaluate_bayer_hypothesis。",
        ),
        (
            "不确定性估计",
            "LiDAR 验证中以样地为整群、在形态层内进行 bootstrap；Bernoulli 方法报告随机实现间差异；Bayer 和蓝噪声报告相位或种子敏感性。",
            "Python 随机数生成器使用 NumPy Generator；bootstrap 和置信区间由 Pandas/NumPy 聚合实现；相关脚本包括 run_phoenix_lidar_validation.py、run_bayer_sensitivity.py 和 run_thermal_dose_response.py。",
        ),
        (
            "遮阴-LST 物理机制验证",
            "LST 为唯一热环境结局；空间剂量-反应采用城市面积权重的三次 B 样条 WLS，并控制经纬度二次项和建筑/植被形态协变量；逐日天气调整模型控制短波辐射、云量、风速和降雨，标准误使用聚类稳健或 HAC 估计。",
            "Python/statsmodels/patsy/scipy 实现，主要模块为 urban_shade.thermal_response；Phoenix 点云遮阴与 LST 对照由 run_lidar_lst_dose_comparison.py 实现。",
        ),
        (
            "制图和结果导出",
            "WGS84 地图重投影；城市边界叠置；比例尺、指北针和统一色带；密度图、小提琴图、剂量-反应曲线和置信区间；所有主图导出为 600 dpi PNG 和 TIFF。",
            "Python/Matplotlib/Seaborn/Pillow/tifffile 实现，主要脚本包括 09_统一制图参数控制台.ipynb、create_figure_style_control_notebook.py、render_previous_high_quality_figures.py 和 render_main_four_city_height_violins.py。",
        ),
    ]

    heading = document.add_paragraph("3.7 算法与软件实现")
    heading.style = "Heading 2"
    anchor._p.addprevious(heading._p)

    paragraph = document.add_paragraph(intro)
    paragraph.style = "Normal"
    anchor._p.addprevious(paragraph._p)

    caption = document.add_paragraph(caption_text)
    caption.style = "TableTitle" if style_exists(document, "TableTitle") else "Normal"
    anchor._p.addprevious(caption._p)

    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        table.style = "Table Grid"
    except Exception:
        pass
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for cell_paragraph in cell.paragraphs:
            cell_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in cell_paragraph.runs:
                run.bold = True
                run.font.size = Pt(9)

    for row_values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row_values):
            cells[index].text = value
            cells[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            for cell_paragraph in cells[index].paragraphs:
                cell_paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                cell_paragraph.paragraph_format.space_after = Pt(2)
                for run in cell_paragraph.runs:
                    run.font.size = Pt(8)

    widths = [Cm(3.1), Cm(6.0), Cm(7.2)]
    for table_row in table.rows:
        for cell, width in zip(table_row.cells, widths):
            cell.width = width
    anchor._p.addprevious(table._tbl)

    paragraph2 = document.add_paragraph(note)
    paragraph2.style = "Normal"
    anchor._p.addprevious(paragraph2._p)

    document.save(OUTPUT)
    print(OUTPUT)
    print(f"Inserted implementation table rows: {len(rows)}")


if __name__ == "__main__":
    main()
