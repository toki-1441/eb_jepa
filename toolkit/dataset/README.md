# MCAP to JEPA Dataset (Windows / No ROS2)

This toolkit converts rosbag2 MCAP data into JEPA pretraining samples using:

- camera: `sensor_msgs/msg/Image`
- 2D lidar: `sensor_msgs/msg/LaserScan`
- imu: `sensor_msgs/msg/Imu`
- gnss (optional, for logging only): `sensor_msgs/msg/NavSatFix`

The implementation does not require ROS2 runtime (`ros2` command is unnecessary).

## Environment

Conda env used:

- env name: `eb_jepa`
- python: `3.12`
- base package: editable install of this repository (`pip install -e .`)
- extra packages: `mcap`, `mcap-ros2-support`, `rosbags`

If `conda` is not in `PATH`, use your absolute executable path:

```powershell
D:\Raica\miniconda3\Scripts\conda.exe run -n eb_jepa python -V
```

## 1) Analyze bag / synchronization quality

```powershell
conda run -n eb_jepa python toolkit/dataset/analyze_mcap.py `
  --bag-dir data/data1 `
  --output-json data/extracted/analysis_data1.json
```

What it reports:

- topic list, message counts, effective Hz
- camera-centric nearest sync gap to scan / imu / gnss
- ratio within tolerance (default: scan 30ms, imu 20ms, gnss 100ms)

## 2) Build JEPA dataset (`L=5`, `delta=1`)

```powershell
conda run -n eb_jepa python toolkit/dataset/make_jepa_dataset.py `
  --bag-dir data/data1 `
  --output-dir data/extracted `
  --history-len 5 `
  --delta 1 `
  --image-width 320 `
  --image-height 180 `
  --scan-tol-ms 30 `
  --imu-tol-ms 20 `
  --gnss-tol-ms 100 `
  --expected-dt-ms 100 `
  --dt-tol-ms 40 `
  --overwrite
```

For long-horizon targets (`delta>1`, e.g. Stage J3 `delta=3,5`), use relaxed sync window:

```powershell
conda run -n eb_jepa python toolkit/dataset/make_jepa_dataset.py `
  --bag-dir data/data1 `
  --output-dir data/extracted_j3_d5 `
  --history-len 5 `
  --delta 5 `
  --scan-tol-ms 30 `
  --imu-tol-ms 20 `
  --gnss-tol-ms 100 `
  --expected-dt-ms 100 `
  --dt-tol-ms 40 `
  --relax-window-sync `
  --overwrite
```

Generated files:

- `data/extracted/sample_000001.npz` ...
- `data/extracted/index.csv`
- `data/extracted/dataset_summary.json`

Each `.npz` contains:

- `img_hist` `[L, 3, H, W]`
- `scan_hist` `[L, N]`
- `scan_mask_hist` `[L, N]`
- `ego_hist` `[L, 3]` (`[yaw_rate, ax, ay]`)
- `img_t1` `[3, H, W]`
- `scan_t1` `[N]`
- `scan_mask_t1` `[N]`
- `ego_t1` `[3]`
- `stamp_t`, `stamp_t1`
- `gnss_hist`, `gnss_valid_hist`, `gnss_t1`, `gnss_valid_t1` (logging/evaluation support)

## Notes

- LaserScan preprocessing:
  - invalid (`nan/inf` or out of range) -> replaced with `range_max`
  - clipped to `[range_min, range_max]`
  - normalized by `range_max`
  - valid mask preserved
- Image preprocessing:
  - `bgr8/rgb8` -> RGB
  - resize to fixed resolution
  - ImageNet normalization enabled by default
- Default (`strict`) mode: samples are dropped when required sync (scan+imu) is missing in any frame within the `(L + delta)` window.
- With `--relax-window-sync`, only history frames and target frame must satisfy sync;
  intermediate frames between `t` and `t+delta` may be unsynced.
- Samples are also dropped when camera frame gaps deviate from `expected_dt_ms` more than `dt_tol_ms`.
