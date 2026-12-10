# scan9 跨批尺度诊断

49 张图像按文件名排序，以共享 COLMAP 相机中心的六个近邻组成 294 个有向对。源图为 1600×1200，从 (16,16) 起每 32 像素取样，每对 1850 个点。原诊断使用交付深度图的坐标映射，包括 A-v4 的历史裁剪近似。遮挡候选留在可观测分母内。相对深度误差取两深度之差的绝对值除以二者最大值。支持点需要相对深度误差 ≤0.04 且往返投影误差 ≤2 个原图像素。

## 一次最小复核

从仓库根运行。环境变量 `RE3D_ARCHIVE` 指向保留原始 `work/` 的目录。数据已迁移时可以分别指定 `--cameras`、`--a-root`、`--da3-root`，后两项分别指向含有 `raw/` 和 `depth-sparse-calibrated/` 的分支目录。仅需原共享相机 NPZ、两份分支的预测与校准清单，以及 02、06 两视图的原始已对齐和校准深度与掩码。保留清单原始字节即可，脚本忽略清单中旧机器的绝对路径。

```powershell
python -B research/scan9_shared49/scale/check_pair.py --archive-root $env:RE3D_ARCHIVE --output ./new-check/pair17.json
```

[冻结参考](pair17_reference.json)取自历史完成报告中 **A、DA3 同时跨批的第一对**，即零基 #17，00000002.jpg → 00000006.jpg。A 从批 1 到批 2，DA3 从批 0 到批 1。相机、两份预测清单及两份校准清单的原始哈希来自历史冻结记录。16 份选中深度/掩码的哈希按本次保留文件冻结，其中 DA3 的原始已对齐深度与掩码另有历史清单逐文件校验。脚本检查输入身份和校准前后网格、掩码、记录的每图尺度，再逐项对照原报告。

原报告在 Python 3.12.14、OpenCV 5.0.0 下生成。此次 CPU 复核使用 Python 3.12.14、NumPy 2.5.2、OpenCV 5.0.0、Pillow 12.3.0。[复核记录](pair17_receipt.json)中 56 个计数完全相等，132 个浮点量最大绝对差为 0，通过预先指定的绝对容差 1e-8、相对容差 0。四行来自同一有向对。此复核确认归档数据与计算可以重现该对，不能独立估计全部 294 对或新场景的精度。

## 历史 294 对

[历史汇总](historical_scale_summary.json)保留各分支核心批次、所有批内/跨批类别的样本数和残差、过滤后统计、六个 DA3 批次及五次尾批重叠的尺度记录。A 的核心批为 12×4+1，DA3 的核心批为 5×9+4，DA3 尾批另有五个上下文视图。A 原运行没有保存可供同图跨批比较的上下文预测。

在**双方同时跨批的同一组 53 个有向对**中，以下中位相对深度误差汇总各自所有可观测像素；两分支的有效掩码与可观测像素数仍有差异。

| 归档阶段 | A-v4 中位误差 | DA3 中位误差 | A-v4 支持/可观测 | DA3 支持/可观测 |
| --- | ---: | ---: | ---: | ---: |
| 原始已对齐 | 12.0540% | 1.1568% | 0.4624% | 13.5904% |
| 稀疏校准后、过滤前 | 0.9733% | 0.4172% | 16.1039% | 37.1342% |

历史 DA3 尾批五个重复视图对齐 COLMAP 后，上下文/核心深度比中位数范围为 0.98275–1.01280。它只覆盖尾批与部分先前批的重叠。批组尺度受输入相机距离归一化影响，邻视差异还受遮挡、视角及重叠面积影响。过滤后的数字只描述幸存像素。这里的指标用于检验内部一致性，几何真值精度应使用独立的 DTU 评估。

## 完整诊断入口

[完整 CPU 诊断](diagnose_batch_scale_49.py)沿用历史实现。本次仅复核上述有向对。若以后需生成 294 对完整报告，环境另需原 49 张图像、双方完整深度与掩码、DA3 的 `inference_report.json` 及 `raw_model/batch_*.npz`。为复现过滤后补充指标，还要提供双方完整过滤深度与掩码。下例从保留原归档相对结构的目录读取，输出目录应为新目录。

```powershell
$a = Join-Path $env:RE3D_ARCHIVE 'work/a4-vs-da3-scan9-49v-20261105-v1/branches/a_mapanything'
$scene = Join-Path $env:RE3D_ARCHIVE 'work/da3-large11-scan9-49v-20261105-v1'
$da3 = Join-Path $scene 'branches/da3_large11'
python -B research/scan9_shared49/scale/diagnose_batch_scale_49.py `
  --cameras "$scene/shared/cameras_refined.npz" --images "$scene/input/images" `
  --a-raw "$a/raw" --a-calibrated "$a/depth-sparse-calibrated" --a-filtered "$a/depth-v4" `
  --da3-raw "$da3/raw" --da3-calibrated "$da3/depth-sparse-calibrated" --da3-filtered "$da3/depth-crossview" `
  --output ./new-full-diagnostic
```
