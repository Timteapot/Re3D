# DA3-Large-1.1 离线实验

在 Windows 上用独立 Python 环境运行 DA3-Large-1.1。它从共享 COLMAP 相机估计深度，按相机校准尺度，再调用 Re3D 的 OpenMVS 融合、网格、贴图与导出步骤。实验入口使用新的 Scene。Re3D 本机路径和 OpenMVS 工具沿用仓库的环境配置。[Re3D 环境配置](../../environments/README.md)

## 准备本地依赖

从 Re3D 仓库根目录执行。已验证的环境使用 Python 3.12、PyTorch 2.7.1+cu128 和 torchvision 0.22.1+cu128。首次准备环境和权重需要联网。已有这些资产的机器可以将配置文件中的 `source_dir`、`model` 和 `da3_python` 指向现有副本。

```powershell
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git vendor/depth-anything-3
git -C vendor/depth-anything-3 checkout --detach 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
py -3.12 -m venv environments/runtime/da3-large-1.1
$Da3Python = '.\environments\runtime\da3-large-1.1\Scripts\python.exe'
& $Da3Python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r environments/da3-large11-pip-lock.txt
& $Da3Python -m pip check
```

安装清单使用仓库相对路径引用指定的上游检出。实测的 xformers 版本为 0.0.31，Windows wheel 的 SHA-256 为 `88e145ec5c846db79046625b388a146a18968ca87a7a1c02843acba40ddf1d6a`。本次 Large 深度推理使用 PyTorch SDPA。

```powershell
$Model = '.\models\depth-anything-3\DA3-LARGE-1.1'
$Revision = '0e109ae307c5982f319a67cf6f9f99ccdc0ec97c'
& '.\environments\runtime\da3-large-1.1\Scripts\hf.exe' download depth-anything/DA3-LARGE-1.1 config.json model.safetensors README.md --revision $Revision --local-dir $Model
$Expected = [ordered]@{
    'model.safetensors' = '739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64'
    'config.json' = '744dcaf53859490ed92fc6cb98d68d3daf624b8c54533aaf604bdb53f06321f5'
}
foreach ($Name in $Expected.Keys) {
    if ((Get-FileHash -LiteralPath (Join-Path $Model $Name) -Algorithm SHA256).Hash -ne $Expected[$Name]) {
        throw "Model file hash mismatch: $Name"
    }
}
```

上述版本的上游模型表将 DA3-LARGE-1.1 标为 CC BY-NC 4.0，模型卡列为 Apache-2.0。本仓库仅提供离线研究适配代码，权重由使用者从上游单独获取。[上游模型表](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/README.md) · [固定版本模型卡](https://huggingface.co/depth-anything/DA3-LARGE-1.1/blob/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c/README.md)

## 运行

```powershell
.\run-da3-offline.ps1 -Scene da3-trial-01 -Images '.\data\scenes\my-source\images'
.\run-da3-offline.ps1 -Scene da3-trial-01 -Images '.\data\scenes\my-source\images' -Execute
```

第一条打印实际命令。第二条执行，输出到 `outputs/<Scene>/DA3-Large-1.1`。深度推理仅从本地模型目录读取权重。默认输入最长边为 504 像素，批长为 9，接缝处理继承 DA3 的原有配置。可以通过 `-StopAfter raw` 停在深度清单，通过 `-Config` 传入自定义离线配置。继续同一 Scene 时使用 `-Resume`，程序会检查输入、版本、运行环境和已完成文件的哈希。

已有源照片与 `cameras_refined.npz` 时，可以单独调用 `scripts/run_depthanything3_batched.py`，无需创建新的 COLMAP 模型。它要求至少三个具有平移基线且不共线的相机。用 `--help` 查看参数；`--output` 指向新的或空的目录。推理完成后读取 `prediction_manifest.json` 和 `inference_report.json`。
