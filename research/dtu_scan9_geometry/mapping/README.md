# scan9 的 49 张图片编号

[identity.json](identity.json) 保存每张历史评分 JPEG 的文件名、字节数、编码与解码 RGB 的 SHA-256、对应官方 PNG 的 ZIP 成员名、CRC32、SHA-256 和实际误差。所有 JPEG 共用一套采样与量化表。相机标定与几何评估读取其中的 `images`。官方视点和 `pos_###` 用 1 起始编号，`official_camera_index_zero_based` 单独给出数组下标。

## 在已有图片上复核

从研究分支根目录运行。将 `$JpegDir` 指向实际使用的 49 张原始 JPEG 所在目录，将 `$PngDir` 指向含 56 张官方 scan9 PNG 的解包目录。[资产说明](../assets/README.md)提供官方文件的获取与校验方法。

```powershell
python research/dtu_scan9_geometry/mapping/verify.py --jpeg-dir $JpegDir --png-dir $PngDir --output scan9-mapping-check.json
```

可省略 `--output`，复核结果将打印到终端。指定输出时使用新文件名。历史资产的 JPEG 默认相对核心仓的位置为 `data/scenes/dtu_hf/scan9/image`；PNG 相对官方参考目录的位置为 `image_identity/official_rectified/Rectified/Rectified/scan9`。两组图片均为 1600 × 1200。上游 PNG 能按清单恢复；既有 JPEG 的提供者、下载修订和原始编码命令尚未确定，精确复核依赖保留的 JPEG 字节或等哈希副本。

## 对应关系的证据

1. 核对 49 张 JPEG 和 49 张 light3 PNG 的文件与解码像素指纹。用 OpenCV `INTER_AREA` 将每幅图缩到 128 × 96，计算全部 2,401 对 RGB MAE。完整矩阵按小端 float64 行优先的字节序与历史矩阵比对。
2. 对每个 JPEG 按缩略图 MAE 排序，并从官方图反向查找最佳 JPEG。全部形成一对一互选。再以全分辨率计算赢家和缩略图第二名的误差。原阈值为赢家 RGB MAE ≤ 3、缩略图第二名与赢家之差 ≥ 5。结果得到 `00000000.jpg` 至 `00000048.jpg` 对应 `rect_001_3_r5000.png` 至 `rect_049_3_r5000.png`。
3. 在相机 001 的全部 8 种照明（0 至 6 与 max）中，与相同 JPEG 的全帧误差最小者为 light3，第二名为 light2。其余 48 个视点与各自的官方 light3 PNG 核对，仅相机 001 测过全部照明。匹配使用原像素，未进行姿态拟合、图像配准或光度拟合。固定纹理块上的相位相关平移只记作诊断，不用于修改图像或选择编号。

[本批复核记录](verification.json)来自 49 张 JPEG 和 56 张官方 PNG。完整内容矩阵指纹一致，逐图 392 个指标与历史值的最大绝对差为 0。匹配图的最大全帧 RGB MAE 为 1.868073，最小缩略图间隔为 19.096300，相机 001 最佳与第二种照明的全帧误差相差 2.787695。照明锚点保留旧单精度汇总值，本次采用整数差按像素通道数归一化，8 个数值的最大差为 0.0000017924。复核环境为 Python 3.12.14、NumPy 1.26.4、OpenCV 4.10.0.84、Pillow 13.0.0。

历史映射原件为 `image_identity/image-mapping-receipt.json`，其 SHA-256 为 `d4cfea1a1c5781c1306d57d6a0056ee6194bd1e94b1d0d7b4a201ca0d1b71e33`。原目录另有同内容的 `metadata/identity-mapping.json`。协议记录了冻结的匹配脚本、矩阵、下载成员清单和照明回执的原始字节指纹。官方发布资料提供公用 cal18 投影矩阵；本包没有独立的 scan9 到 cal18 逐场次指派表。
