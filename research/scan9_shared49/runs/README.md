# scan9 49 图共享相机运行入口

从当前研究分支仓库根目录运行 `replay.py`。普通 Python 3.10+ 可以打印计划和校验输入。令 `RE3D_ARCHIVE` 指向包含历史 `work`、`models` 和 `vendor` 的 Re3D 归档目录，`RE3D_TRIALS` 指向仓库外的实验父目录。下面两条命令只打印各自 12 个处理阶段的实参数组，不启动外部工具、不创建 Scene。

```powershell
$runner = "research/scan9_shared49/runs/replay.py"
python -B $runner da3  --archive-root $env:RE3D_ARCHIVE --new-scene "$env:RE3D_TRIALS/scan9-da3"
python -B $runner a-v4 --archive-root $env:RE3D_ARCHIVE --new-scene "$env:RE3D_TRIALS/scan9-a4"
```

- 给任一条命令加 `--verify-inputs`，逐文件核对两条路线共用的 99 个 input 文件、123 个 shared 文件和 50 个 C 模板文件。清单指纹覆盖相对路径、大小和 SHA-256，相机 NPZ 另有独立指纹。
- 给各自的命令加 `--verify-runtime`，只读检查本路线的工具、权重、源代码及 Python 核心依赖。检查使用解释器的包元数据和 Git，不加载模型或探测 CUDA。
- 未来需要实际运行时才加 `--execute`。它在全新 Scene 内产生 `work`、`outputs`、`logs`，每一阶段保存实际参数、耗时、退出码和日志。执行中断时保留现场，另选新目录才能再运行。需要整卡显存和进程树监控时，使用[资源监控入口](../monitor/README.md)包裹对应的执行命令。

## 比较条件

双方均从历史 DA3 Scene 物理复制相同的原图、OpenMVS RGB/遮罩、稀疏重建、相机和 C 模板。DA3 历史运行先从 `scan9_hf` 复制相机，再由阶段 `10-c-interface` 和 `11-c-densify` 生成 `scene.mvs` 与 49 个 DMAP。历史 A-v4 随后复制了这些模板。两侧输入与共享目录的历史清单完全相等，模板图像引用使用 `../../shared/openmvs_input/images/`。本入口直接使用归档模板，使两条路线在任意新位置都能获得相同的输入字节。原始两项模板准备命令仍保存在 [DA3 回执参数](da3.json)，仅供追溯。

| 条件 | DA3-Large-1.1 | 原 A-v4 |
| --- | --- | --- |
| 深度阶段 | 已发布的 `scripts/run_depthanything3_batched.py`，本地模型，给定位姿，`process-res=504`、`output-max-size=504`、`conf-percentile=0` | 已发布的 `scripts/run_mapanything_batched.py`，保留 `--skip-tsdf`，相机用于分组和后续对齐 |
| 分批 | 9 个图位，6 批；末批 4 个新视图 + 5 个上下文 | 4 个图位，13 批；末批 1 个新视图 + 3 个上下文 |
| 稀疏尺度及跨视角 | 逐图尺度，至少 30 个稀疏点。7 邻居、内部/边缘支持 1/2、相对深度阈值 0.05、重投影阈值 2 px | 同左 |
| 融合、网格、贴图 | 2 视图融合，16 线程；网格去杂 4、补洞 30、平滑 2。8192 图集、全局/局部接缝均关闭、锐化权重 0.25 | 同左 |
| 正式交付 | 使用历史 OBJ/MTL 归一化、复制纹理、`trimesh` 导出 GLB，核对 OBJ/GLB 面数和材质引用 | 同左 |

当前正式管线使用保留源图集字节及原法线的导出策略。历史归一化和验证采用 `c5533bd` 的两份脚本，原始 SHA-256 可在 [identity.json](identity.json) 核对。这里按历史语义比较。B-v2/C 后续启用的局部接缝设置与本包独立。

## 移机与版本

`--paths <json>` 只覆盖需要移动的位置。相对值以 JSON 文件所在目录为基准；也支持绝对路径。可用键和默认相对布局见 [locations](replay.py)。相机和模板可分别通过 `camera_scene` 和 `template_scene` 指定，均需通过相同的归档指纹。示例覆盖文件如下。

```json
{
  "map_python": "../envs/mapanything/python.exe",
  "da3_python": "../envs/da3/Scripts/python.exe",
  "openmvs": "../tools/openmvs/Release",
  "texturemesh": "../tools/openmvs-texture/TextureMesh.exe",
  "map_model": "../weights/mapanything",
  "da3_model": "../weights/DA3-LARGE-1.1",
  "map_source": "../src/map-anything",
  "da3_source": "../src/depth-anything-3",
  "torch_home": "../cache/torch"
}
```

运行条件为历史 Windows 工具链、两套独立 Python 环境以及本地权重。OpenMVS 的融合与网格工具来自 2.4.0 vc17，TextureMesh 来自 2.4.0-33d9484 vc18。执行前逐一校验所用 EXE、模型配置与权重，以及各处理脚本。A-v4 还需要本地 `torch_home/hub/facebookresearch_dinov2_main` 源码缓存，入口将所需 DINOv2 源码复制到新 Scene 的缓存中。

DA3 上游代码为 `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`，模型修订为 `0e109ae307c5982f319a67cf6f9f99ccdc0ec97c`。A-v4 历史环境的 editable 安装记录为 `3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9`。当时未对整个 MapAnything vendor 目录单独做树哈希。本包将实际加载的 `map_source/mapanything` 和 `map_source/configs` 中 314 个源码/配置文件绑定到已发布 Re3D 基座 `66f1dfb`，便于检查无独立 Git 元数据的归档副本。

两路线的 `run_fingerprints`、权重和核心依赖版本均在 [identity.json](identity.json)。完整历史 Python 包清单保存在原 DA3 Scene 的 `da3-offline/da3-environment-binding.json`、`da3-offline/tool-environment-binding.json`，以及 A-v4 Scene 的 `a4-comparison/mapanything-environment-binding.json`。共有的实验参数与顺序来自两份完成日志，详见 [DA3](da3.json) 和 [A-v4](a-v4.json)。
