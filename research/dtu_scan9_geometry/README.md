# DTU scan9 官方几何评估

在已有模型上复核 DTU scan9 的几何精度。使用 DTU 的结构光点云、观测掩膜、参考平面与公开标定，按已冻结的 Python 评估规约计算 accuracy、completeness 及 OVERALL，单位均为毫米。此包提供 Re3D 历史 Python 结果的复现；DTU 官方 MATLAB 实现使用的取整和搜索细节另有差异。[DTU 数据集](https://roboimagedata.compute.dtu.dk/?page_id=36) · [固定版本的 Python 评估参考](https://github.com/jzhangbs/DTUeval-python/blob/45b4fecbe02e8333f6653c6b655c3160eb8404a4/eval.py)

## 从哪里开始

| 已有材料 | 所需步骤 |
|---|---|
| 有原始 Re3D 模型归档及准备好的 DTU 参考目录 | 直接运行下方单模型评分。评分器核对模型、真值和相机身份 |
| 有原始 JPEG、模型和 COLMAP 相机，需要恢复参考目录 | 依次获取并核验官方成员、验证 49 张图的编号、生成标定，再评分 |
| 只查看原试验 | 阅读[冻结计划](frozen-plan.json)、[12 份历史结果](historical-results.json)和[C49 实测回执](evaluation/verification_C49.json) |

以下 PowerShell 示例从研究分支仓库根目录执行。将变量指向本机的解释器、资料和新的结果目录。原模型根目录下保留计划使用的 `work/` 和 `outputs/` 相对布局；数据、模型和结果可以位于不同磁盘。

```powershell
$pkg = 'research/dtu_scan9_geometry'
$archive = Read-Host '已有模型与 COLMAP 相机归档根目录'
$reference = Read-Host 'DTU 参考数据根目录'
$result = Read-Host '新的结果目录'
$geometryPython = Read-Host '标定与几何评估 Python 路径'
& $geometryPython "$pkg/evaluation/score.py" --archive-root $archive --reference-root $reference --model C49 --output "$result/C49.json"
```

标定与几何复核使用 CPython 3.12.14 和[几何环境依赖](requirements.txt)。JPEG 与 PNG 内容匹配使用单独的[图像环境依赖](mapping/requirements.txt)。两个清单分别对应已验证的环境。以下是从官方归档准备数据的步骤。

1. [官方成员恢复与校验](assets/README.md)。从已有 ZIP 提取指定成员，或按 HTTP Range 获取并核验。已有参考目录可运行 `assets/official_assets.py verify --reference-root <目录>`。清单绑定归档成员名、字节数、ZIP CRC32 和历史提取物的 SHA-256。SHA-256 来自当时实际提取的成员，DTU 未在这批资料中提供独立的发布方 SHA-256。
2. [验证编号映射](mapping/README.md)。用保留的 49 张原 JPEG 与官方 56 张 PNG 进行内容匹配，得到 `00000000.jpg…00000048.jpg` 对应官方 `001…049`，光照编号为 3。相机 001 有八份光照候选，供独立复查。现存记录可以确认图片内容和原 JPEG 的字节身份，历史 JPEG 所属的最初发布修订未知。
3. [恢复相机标定](assets/README.md)。从 cal18 投影矩阵导出 64 个公开相机和按上述编号匹配的 49 个相机。建议对新输出执行 `--exact-files` 核对历史 NPZ。资料未给出单列的 scan9→cal18 指派表；包内保留公共投影集的采用依据、坐标约定和残差。若 NPZ 位于另一目录，评分时用 `--official-cameras` 指定。
4. [坐标对齐与精度评分](evaluation/README.md)。模型与原 COLMAP 相机来自 Re3D 归档。使用对应的 9 图或 49 图相机中心拟合相似变换到 DTU STL-left 毫米坐标，核对冻结矩阵。同一组模型共用这一变换，拟合不读取真值表面。使用 `--model` 选择计划中一个或多个 ID。

## 评分口径

网格按作者方法以 0.2 mm 间距在三角面上采样并加入原顶点，使用种子 `20261106` 做打乱和半径去密。accuracy 从观测掩膜内的重建点查找最近的官方 STL 点；completeness 从参考平面以上的官方 STL 点查找扩展边界盒内的最近重建点。两项分别取严格小于 20 mm 的距离均值，OVERALL 取两者的算术平均。历史表同时保留未截断分布和排除计数，便于发现主均值掩盖的远端异常。

原冻结计划登记了两套相机和 12 项几何输入，其中 11 项为网格、1 项为融合点云。点云条目用于诊断融合到网格的损失。对比 9/49 图时，两套原 COLMAP 相机也是实验条件的一部分。[原始方案、方法和报告的文件指纹](SHA256SUMS.archive)

## 本批验收

C49 的原始 OBJ 有 429,288 个顶点、856,195 个三角面。本次从 OBJ 和官方真值重新计算，重建点到 STL 的平均误差为 **0.613917800069 mm**，STL 到重建点为 **0.835855268847 mm**，OVERALL 为 **0.724886534458 mm**。相机变换、采样计数及全部历史浮点分项最大差为零，四个重新生成的采样与距离数组均与历史 SHA-256 一致。其余 11 项沿用冻结的历史结果。[C49 复核回执](evaluation/verification_C49.json)

DTU 请求使用数据时引用 Rasmus Jensen、Anders Dahl、George Vogiatzis、Engin Tola 和 Henrik Aanæs 的 *Large Scale Multi-view Stereopsis Evaluation*，CVPR 2014。[数据集及引用说明](https://roboimagedata.compute.dtu.dk/?page_id=36)
