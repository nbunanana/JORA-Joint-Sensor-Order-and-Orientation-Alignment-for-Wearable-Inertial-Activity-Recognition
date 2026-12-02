# 数据索引

## 实验输入

| 路径 | 内容 |
| --- | --- |
| `inputs/stores/` | DSADS、PAMAP2、Opportunity、RealWorld、HARTH 的预处理加速度窗口。每库包含信号、活动标签、受试者编号、记录编号和通道元数据 |
| `inputs/checkpoints/` | 五库合成实验在 36 个划分中各自使用的冻结源分类器 |
| `inputs/realdisp/` | 42 条实际参与评价的佩戴记录，以及 1 条仅用于源训练的 ideal 记录。清单标注各记录的用途，NPZ 保存加速度窗口 `X`、活动标签 `y` 和连续活动段编号 `run_id` |

## 实验记录

| 文件或目录 | 对应论文结果 |
| --- | --- |
| `results/synthetic_cells.json` | 36 个划分 × 5 个条件的合成实验记录，供表 2–6 及正文相关比较使用 |
| `results/synthetic_comparison_accuracy.json` | 换位和旋转同时发生时四种方法的正确数、总数及宏 F1，供图 6 使用 |
| `results/predictions_synthetic/` | 图 4 的 180 组评估窗口标签及 JORA 预测。窗口索引对应预处理输入 |
| `results/realdisp_recording_metrics.json` | 表 7 和图 6 的 REALDISP 逐记录指标 |
| `results/predictions_realdisp_self/` | 图 7 的 15 组自行佩戴预测，含校正前后的标签 |
| `results/block_order.json` | 正文单独报告的 36 组顺序恢复比较 |
| `results/extended_rotation.json` | 正文用于统计离散校正效果的 324 条配对 F1 结果 |
| `results/orientation_uncertainty.json` | 表 6 连续校正的不确定度分量。跨划分分量取正式不确定度预算，数值重优化分量取配对复算的 RMS |

合成实验的 T0 仅交换传感器块顺序，S45、S60、S90、S180 在交换顺序的同时施加对应角度的旋转。JSON 中的 F1 和准确率使用 0–1 比例。五库混淆矩阵对全部评估划分和五种扰动的计数合并后按行归一化。Opportunity 使用实验中实际出现的四类活动。

## 图表源数据

| 路径 | 内容 |
| --- | --- |
| `tables/Table1.csv` 至 `Table7.csv` | 现稿各表正文的可读数据，分类百分数按稿件显示精度保存 |
| `figures/Fig1_*.csv` | 总体示意图中的示意波形 |
| `figures/Fig3_*.csv` | 方法章节的真实 PAMAP2 加速度示例及记录定位信息 |
| `figures/Fig4_matrices.json` | 五库混淆计数和行百分数 |
| `figures/Fig5_radar.csv` | 消融雷达图的五库宏 F1，使用 0–1 比例 |
| `figures/Fig6_comparison.csv` | 六库柱状图的准确率和宏 F1，使用 0–1 比例 |
| `figures/Fig7_matrix.json` | REALDISP 自行佩戴混淆计数、行百分数和 33 个活动的名称 |

图 2 为方法结构示意图。

## 原始数据集

- DSADS [10.24432/C5C59F](https://doi.org/10.24432/C5C59F)
- PAMAP2 [10.24432/C5NW2H](https://doi.org/10.24432/C5NW2H)
- Opportunity [10.24432/C5M027](https://doi.org/10.24432/C5M027)
- RealWorld [原始数据集页面](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/)
- HARTH [10.24432/C5NC90](https://doi.org/10.24432/C5NC90)
- REALDISP [10.24432/C5GP6D](https://doi.org/10.24432/C5GP6D)
