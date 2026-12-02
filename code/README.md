# 代码使用说明

以下命令从包的根目录运行，建议使用 Python 3.11–3.13。实验使用 CPU，入口从脚本位置解析数据路径，可在 Windows 或 Linux/WSL 下使用。五库实验加载随包提供的 36 个论文源模型。REALDISP 从随包提供的理想佩戴窗口按留一受试者划分拟合逻辑回归。完整实验用时随机器和所选数据集变化。

## 核对论文结果

只需要 NumPy。由存档记录重算表 2–7、图 4–7 的数据和正文中的顺序恢复、离散旋转对照结果。程序同时校验两张混淆矩阵、180 组主实验预测的宏 F1、15 条 REALDISP 自行佩戴记录的宏 F1 和准确率。表 1 是流程说明，原表收在 `data/tables/Table1.csv`。

```text
python -B code/reproduce_results.py --output output/tables_and_figures
```

## 运行实验

下例运行 DSADS 的第一个划分，分别给出四种方法和消融配置的结果。划分编号从 0 开始。省略 `--fold` 和 `--condition` 即运行指定数据集的所有划分、全部五种扰动。可分别选择 DSADS、PAMAP2、Opportunity、RealWorld 和 HARTH。

```text
python -B code/replay.py --output output/dsads_check.json synthetic --dataset DSADS --fold 0 --condition S45 --comparisons --ablations
python -B code/replay.py --output output/realdisp.json realdisp
python -B code/replay.py --output output/block_order.json order
```

REALDISP 可加 `--subject 1 --setup self` 只运行一条自行佩戴记录。输出 JSON 含重新计算的分数和与存档的差值。跨平台的优化器和线性代数实现可能产生数值差异，核对正式表图时可运行上面的存档汇总入口。

原五库实验使用 Linux 和 PyTorch 2.6.0。此次运行检查使用本机 WSL 的 PyTorch 2.12.1。JORA 复算覆盖 DSADS 全部 40 个条件和其余四库各一个抽查条件，另核验五库的消融入口。独立顺序恢复实验的全部 36 个划分和 REALDISP 的全部 42 条评价记录均复算一致。TENT 和 SHOT-IM 在新环境下的部分复算分数与存档有差异。正式表 5 和图 6 使用随包提供、已逐组核对的存档数据。

## 绘图、几何核验与 REALDISP 窗口提取

```text
python -B code/plot_results.py --output output/figures
python -B code/verify_geometry.py --output output/rotation_cover.txt
python -B code/prepare_realdisp.py PATH_TO_ORIGINAL_LOGS data/inputs/realdisp/recordings.csv output/realdisp_windows
```

绘图脚本生成图 1 和图 3 的波形，以及图 4–7 的数据图。稿件中的示意图、图标和 PowerPoint 排版保留在原项目。几何脚本从旋转组重新计算覆盖半径。窗口提取命令供需要从 REALDISP 原始日志重新准备输入时使用，实验入口直接读取包内窗口。

`engine/` 包含实验入口调用的模型、特征提取、匹配、优化与基线实现。
