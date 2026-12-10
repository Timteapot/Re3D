# B-v2/C 接缝设置的跨场景评分

这套工具在已有模型上重算当时的固定视角指标，并逐项与随包保存的历史数值比较。输入是两版原生网格及图集、对应照片和相机。评分使用 CPU。三组实验共享部分读取和投影代码，各自保留原来的相机约定、接缝采样域和统计方式。

| 场景 | 比较设置（全局/局部） | 固定评分视角 | 细节与覆盖 |
|---|---|---|---|
| [DTU scan9](scan9/README.md) | B-v2、C 各比较 0/0 与 0/1，共用 49 张贴图照片及各分支固定几何 | 49 个已注册视角，照片 15 加测局部框 | 主体与屋面等局部 ROI、基线固定边与各自接缝、非退化 UV 面积。该场景提供同场景证据。 |
| [Palace187](palace/README.md) | B-v2 为 0/0 对 0/1；C 为 1/1 对 0/1 | 0018、0054、0072，三张独立留出图 | 窗格、瓦纹、共同可见与并集接缝、前景颜色和面积覆盖。C 的这组比较检验关闭全局处理的作用。 |
| [Lighthouse 300](lighthouse/README.md) | C 为 0/0 对 0/1 | 00087、00155，两张通过独立匹配点核对的留出图 | 砖纹等固定框、共同可见与并集接缝、颜色及覆盖。九张待定位图的核对记录随包保存。 |

## 使用方法

从研究分支检出本目录，按各场景说明设置本机资产路径。这些路径可以指向其他盘符或挂载位置。历史模型、照片和原生二进制由现有归档提供。每个入口都可以指定一个视角先复核；完整评分和历史数值位于相应场景目录。

Windows x64 的核对使用 CPython 3.12.14。scan9 和 Palace187 使用[共享依赖版本](requirements.txt)。Lighthouse 的历史评分使用[独立依赖版本](lighthouse/requirements.txt)。两套环境应分别安装。清单记录既有解释器的直接依赖；从零安装未列入本轮复核。

```powershell
& $Scan9PalacePython -m pip install -r research/seam_scoring/requirements.txt
& $LighthousePython -m pip install -r research/seam_scoring/lighthouse/requirements.txt
```

指标应在同一场景、同一分支、同一采样域内比较。scan9 的固定基线边与 Palace187、Lighthouse 的可见边定义不同。历史 Palace187 C 记录接缝到 P90，B-v2 和 Lighthouse 另有 P95。窗格和瓦纹分别保留，便于观察颜色更一致时局部反差的代价。

## 原始证据

[原始文件指纹](SHA256SUMS.archive)登记了移植评分方法所依据的 28 份脚本、协议、相机证据和结果。路径相对于旧 Re3D 资产根目录。有原始归档时，可用 Python 3.11 或以上核对原文件字节。

```powershell
python research/seam_scoring/check_archive.py --archive-root $Re3DArchive
```

评分入口读取包内方法和历史结果。原始文件指纹校验用于追溯，逐视角数值复核另见[本次复核记录](verification.md)。
