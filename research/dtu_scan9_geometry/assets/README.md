# 官方成员与标定恢复

[成员清单](manifest.json)登记官方 ZIP 的 URL、历史大小和 ETag，以及 136 个成员的原名、相对输出位置、大小、ZIP CRC-32 和 SHA-256。每个 CRC-32 均与当时读取的官方 ZIP 中央目录比对，SHA-256 来自解压后实物。历史采集记录未提供发布者的 SHA-256。数据按 DTU ReadMe 的 citeware 说明引用 Rasmus Jensen、Anders Dahl、George Vogiatzis、Engin Tola、Henrik Aanæs 的 *Large Scale Multi-view Stereopsis Evaluation*，CVPR 2014。[DTU 官方数据索引](https://roboimagedata.compute.dtu.dk/?page_id=36)

| 组名 | 成员数 | 内容 |
|---|---:|---|
| `geometry` | 3 | scan9 官方 STL 参考点云 `stl009_total.ply`、可观测体素 `ObsMask9_10.mat`、裁剪平面 `Plane9.mat` |
| `calibration` | 66 | 公共 cal18 的 64 份投影矩阵和左相机标定的两份配套文件 |
| `images` | 56 | 49 摄影位的 light3 照片；摄影位 001 另有灯光 0、1、2、4、5、6、max，共同用于判定光照条件 |
| `reference-code` | 11 | 官方 ReadMe 与 10 份 MATLAB 评估文件，供追溯官方约定 |

## 校验或获取

在研究分支根目录运行。将 `$Ref` 设为已有 reference 根目录或新资产目录。如果已有文件内容不同，恢复程序会报错并保留原件。成员按清单逐个校验，通过后才发布到目标路径。

```powershell
$Assets = 'research/dtu_scan9_geometry/assets'
python "$Assets/official_assets.py" verify --reference-root $Ref
python "$Assets/official_assets.py" restore --reference-root $Ref --archives $ZipDir
```

本地 ZIP 模式在 `$ZipDir` 中按需打开原始 `Points.zip`、`SampleSet.zip`、`Rectified.zip`。也可按需从清单的 HTTPS 端点读取 ZIP 目录和成员，按 1 MiB 范围请求，服务器须返回匹配的 HTTP 206。使用 `--group` 可缩小范围，多组参数可重复。省略 `--cache` 时不保留传输块。网络中断后用相同参数继续，已恢复的成员会重新校验。

```powershell
python "$Assets/official_assets.py" restore --reference-root $Ref --download --cache $RangeCache --group geometry --group calibration
```

## 生成相机

下列命令从官方 64 个 `pos_###.txt` 分解内参和相机到世界旋转/平移，再依据[49 图编号映射](../mapping/identity.json)取出匹配的相机。默认单位为毫米，世界坐标是原始 STL 左相机参考系，投影目标是校正后的右相机图像，OpenCV 约定为相机前方正 Z。分解保留原 P、比例和 1600×1200 成像尺寸；未引入相似变换或主点平移。历史资料未找到逐扫描明确指定 scan9 对应 cal18 的单独官方表，采用官方公开的公共标定与已核实的图像编号。

```powershell
& $CalibrationPython "$Assets/calibrate.py" --reference-root $Ref --output-dir (Join-Path $Ref calibration) --exact-files
```

`--compare-dir` 可以单独核对现有 NPZ 的字段与数组，也能和 `--output-dir` 联用。新建输出用 `--exact-files` 要求容器字节也匹配清单，适合后续冻结评估。Windows x64 的原 MapAnything Python 3.12.14 环境（NumPy 2.5.2，opencv-python 5.0.0.93）已验证可重建两份字节相同的 NPZ。其它 OpenCV/NumPy 组合可能产生末位或容器序列化差异。运行 `official_assets.py` 只需 Python 标准库。

## 本轮验证

已有的 136 个文件共 229,049,694 字节，逐项通过大小、CRC-32 与 SHA-256 核对。生成 64 相机和 49 匹配相机时重新读取了原始投影矩阵，所有 NPZ 字段和历史数值完全相同，最大相对投影重构误差为 1.23 × 10⁻¹⁵。临时生成的两个 NPZ 文件也通过历史 SHA-256。归档指纹及复核值见[校验记录](verification.json)。

使用本地合成 ZIP 和模拟 Range 响应检验了成员提取、缓存复用、坏数据拒绝及保留已有文件。服务器返回完整归档时会在读取响应体前中止。另向三个官方 ZIP 各请求了首字节，三者均返回 HTTP 206，归档长度、ETag 和首字节与清单吻合。136 个成员的实物核验使用本地历史数据。

```powershell
python "$Assets/test_official_assets.py" -v
```
