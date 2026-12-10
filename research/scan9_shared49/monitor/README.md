# Resource observation

`historical.json` records the November 5, 2026 receipts for 49 registered DTU scan9 photographs. Paths in `archive_path` are relative to the archived Re3D directory. The file lists all 31 stage timings, all 19 inference calls, and the three process-tree observations. Each source profile and observation includes its SHA-256.

| Historical measurement | DA3-Large-1.1 | A-v4 |
| --- | ---: | ---: |
| Depth stage wall time, s | 40.219 | 190.828 |
| Subsequent branch stages, s | 170.922 | 131.517 |
| Depth through final validation, s | 211.141 | 322.345 |
| Allocated peak, GiB | 5.176 | 7.443 |
| Reserved peak, GiB | 7.398 | 8.295 |
| Sampled device-wide peak, MiB | 7,839 | 7,869 |
| Minimum available system RAM during the branch observation, GiB | 13.68 | 13.10 |

The stage comparison starts from identical camera and template inputs. Adding the shared 152.625 s C-template stage gives 363.766 s and 474.970 s respectively. This sum excludes SfM, copy and identity checks. The separate process observations spanned 160.344 s for template preparation, 219.484 s for DA3 completion and 337.000 s for A-v4 completion. Each route has one run. A-v4's 13 batches use four views each. DA3's six batches use nine views each. The DA3 API includes preprocessing and alignment, while the A-v4 inference call starts after image loading.

PyTorch reports allocator statistics over instrumented calls. The observer samples the first GPU in `nvidia-smi` at approximately two-second intervals, including the desktop and other processes. The recorded RTX 4060 Laptop GPU had 8,188 MiB capacity. Short peaks can fall between samples. Process-tree RSS sums can count shared pages multiple times. Both runs completed with zero reported OOMs and no RAM guard stops. The receipts do not measure WDDM paging or establish available headroom on another scene.

## Command

From the repository root, this PowerShell example observes a plan using the Python environment containing `psutil`. Supply local paths for the existing archive, a new Scene and a separate new observation directory. The target interpreter defaults to the observer's interpreter and can be selected with `--python`.

```powershell
python research/scan9_shared49/monitor/observe.py --output-dir "$observationDir" -- research/scan9_shared49/runs/replay.py da3 --archive-root "$archiveRoot" --new-scene "$newScene" --paths "$pathsJson"
```

Use the route driver's execution options when intentionally running a new experiment. Windows Job Objects contain descendants before the driver starts. The observer preserves the driver's exit code, returns 90 on the available-RAM guard, and refuses an existing observation directory. The default guard is 8 GiB. The observation includes `samples.jsonl`, combined child output and `observation.json`. Missing GPU telemetry is reported as unavailable. The historical observer used the first listed GPU on a single-GPU host.

The A-v4 driver uses `profile_mapanything_original.py` inside the MapAnything environment. It records durations and peak allocated/reserved bytes around each original `MapAnything.infer` call, verifies the depth completion manifest, and requires a fresh report under the new Scene. DA3's existing offline adapter writes its own per-batch inference report. The observer itself requires Windows, Python 3.10+ and `psutil`. Device telemetry uses `nvidia-smi`.
