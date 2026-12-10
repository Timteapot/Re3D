# scan9 几何计分与坐标对齐

入口从历史原生 OBJ/PLY 和 DTU 发布的扫描点、ObsMask、Plane 开始计算。运行时读取[冻结计划](../frozen-plan.json)、[历史结果](../historical-results.json)和[照片映射](../mapping/identity.json)。输入路径以两个可指定的根目录解析。历史 MapAnything 环境使用 Windows x64、CPython 3.12.14、NumPy 2.5.2、SciPy 1.18.1、plyfile 1.1.5。

从研究仓根目录运行。以下三个变量分别为保存 work/、outputs/ 的历史 Re3D 根目录、保存 gt/、calibration/ 的参考目录，以及新的 JSON 文件路径。

```powershell
python research/dtu_scan9_geometry/evaluation/score.py --archive-root $ArchiveRoot --reference-root $ReferenceRoot --model C49 --output $NewReceipt
```

`--model` 可以指定计划内一个或多个 ID，`all` 表示全部 12 个产物。评估一个模型只要求该模型与所属坐标系的共享相机。启动时核对相机对应、模型与官方三份几何输入的指纹。若匹配相机 NPZ 放在其他位置，用 `--official-cameras` 指定。不同压缩容器需通过所有 10 个数组的形状、dtype 及数据哈希校验。输出使用独占创建，留存输入以及旧计分文件仅读取。

仅需计算相机之间的相似变换时，可独立运行下列命令。

```powershell
python research/dtu_scan9_geometry/evaluation/align.py --estimated-cameras $EstimatedCameraNpz --official-cameras $MatchedOfficialCameraNpz --output $NewAlignmentJson
```

## 计算口径

1. 以文件名关联 OpenCV 相机到世界位姿，等权使用一套 SfM 坐标系中的全部相机中心，拟合含正尺度及正旋转的 Umeyama Sim(3)。每套 9 图或 49 图坐标系独立拟合一次，核对其 4×4 矩阵后供该坐标系下所有模型共用。目标为 DTU STL 左相机坐标系，单位毫米。不存在依赖模型分数的相机挑选或 ICP 步骤。
2. 在毫米坐标中按原三角形及索引顺序生成表面网格样本，与原顶点拼接。按原随机种子 20261106 洗牌，在 0.2 mm 半径内有序稀疏化。融合点云使用本来的点。NumPy 舍入规则、扩展包围盒与网格采样沿用[固定版 DTUeval-python](https://github.com/jzhangbs/DTUeval-python/blob/45b4fecbe02e8333f6653c6b655c3160eb8404a4/eval.py)；原代码 MIT 许可保留在 [metrics.py](metrics.py)。
3. 精度查询使用 ObsMask 内的重建点，目标是完整官方 STL 点云。完整性查询使用严格高于 Plane 的官方 STL 点，目标是扩展包围盒内的重建点。两个方向各自在距离严格小于 20 mm 的样本上求均值，再取两个均值的算术平均作为 Overall。结果同时保留全部距离的尾部分位、保留与超阈值计数及 1/2 mm 补充覆盖率。

## 本批实算

49 图 C 路线的 429,288 个 OBJ 顶点与 856,195 个三角面生成 2,555,728 个表面及顶点样本，稀疏化后保留 1,927,441 点。精度方向查询 1,302,573 点；完整性方向查询 2,608,615 点，其中 7,867 点达到或超过 20 mm。精度为 0.613917800069 mm，完整性为 0.835855268847 mm，Overall 为 0.724886534458 mm。

预定门槛为采样与域计数精确相同，Sim(3) 及浮点指标的绝对差不超过 1e-9，相对容差为 0。实测矩阵和 33 个浮点字段的最大差均为 0，18 个精确字段全部一致。两方向距离数组、精度查询索引、稀疏化点数组均重新计算，在内存中按 .npy 格式求 SHA-256，与四份历史指纹逐个相同。[C49 实算回执](verification_C49.json)

本包还保留相机配对、合法相似变换、毫米采样和 ObsMask/Plane/20 mm 边界的三项纯合成测试。

```powershell
python -m unittest discover -s research/dtu_scan9_geometry/evaluation -p 'test_*.py'
```
