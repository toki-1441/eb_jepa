# JEPA t+1 Training Pipeline

This folder contains:

- `split_dataset.py`: creates `train/val/test` manifests from `data/extracted/index.csv`
- `train_jepa_t1.py`: trains JEPA for `t -> t+1`
- `infer_jepa_t1.py`: runs inference on test split and reports prediction quality in latent space

## 1) Split dataset

```powershell
conda run -n eb_jepa python toolkit/train_t1/split_dataset.py `
  --index-csv data/extracted/index.csv `
  --data-dir data/extracted `
  --out-dir data/splits/t1 `
  --train-ratio 0.8 `
  --val-ratio 0.1 `
  --test-ratio 0.1 `
  --mode chronological
```

## 2) Train (t -> t+1)

```powershell
conda run -n eb_jepa python toolkit/train_t1/train_jepa_t1.py `
  --data-dir data/extracted `
  --split-dir data/splits/t1 `
  --out-dir runs/jepa_t1 `
  --epochs 10 `
  --batch-size 16 `
  --lr 2e-4 `
  --latent-dim 256 `
  --ema-m 0.99 `
  --lambda-var 1.0 `
  --lambda-cov 1.0
```

Training outputs:

- `runs/jepa_t1/best.pt`
- `runs/jepa_t1/checkpoint_epoch_*.pt`
- `runs/jepa_t1/metrics_train.csv`
- `runs/jepa_t1/metrics_val.csv`
- `runs/jepa_t1/train_summary.json`

## 3) Inference on test split

```powershell
conda run -n eb_jepa python toolkit/train_t1/infer_jepa_t1.py `
  --data-dir data/extracted `
  --split-csv data/splits/t1/test.csv `
  --checkpoint runs/jepa_t1/best.pt `
  --out-dir runs/jepa_t1/infer_test
```

Inference outputs:

- `runs/jepa_t1/infer_test/predictions_t1.csv`
- `runs/jepa_t1/infer_test/infer_summary.json`

## 4) Detailed inference benchmark

```powershell
conda run -n eb_jepa python toolkit/train_t1/benchmark_infer_t1.py `
  --data-dir data/extracted `
  --split-csv data/splits/t1/test.csv `
  --checkpoint runs/jepa_t1/best.pt `
  --out-dir runs/jepa_t1/benchmark_infer `
  --batch-sizes 1,2,4,8,16,32 `
  --warmup-batches 5 `
  --timed-batches 30 `
  --model-only-iters 120
```

Benchmark outputs:

- `runs/jepa_t1/benchmark_infer/benchmark_summary.json`
- `runs/jepa_t1/benchmark_infer/benchmark_table.csv`

## 5) Camera + 2D LiDAR visualization (t vs t+1)

```powershell
conda run -n eb_jepa python toolkit/train_t1/plot_camera_lidar_t_t1.py `
  --data-dir data/extracted `
  --split-csv data/splits/t1/test.csv `
  --out-dir runs/jepa_t1/figures_camera_lidar_t_t1_test `
  --num-samples 12 `
  --pairs-per-figure 6 `
  --selection even
```

Visualization outputs:

- `runs/jepa_t1/figures_camera_lidar_t_t1_test/camera_lidar_t_t1_*.png`
- `runs/jepa_t1/figures_camera_lidar_t_t1_test/summary.json`

## 6) Stage J1 analysis and plots

```powershell
conda run -n eb_jepa python toolkit/train_t1/analyze_j1_training.py `
  --run-dir runs/jepa_t1_stage_j1 `
  --smoothing-window 50
```

Analysis outputs:

- `runs/jepa_t1_stage_j1/loss_train_step.png`
- `runs/jepa_t1_stage_j1/diagnostics_train_step.png`
- `runs/jepa_t1_stage_j1/val_epoch_metrics.png`
- `runs/jepa_t1_stage_j1/stage_j1_report.json`

## 7) Frozen-Encoder Probe (yaw_rate)

```powershell
conda run -n eb_jepa python toolkit/train_t1/probe_yaw_rate.py `
  --data-dir data/extracted `
  --split-dir data/splits/t1 `
  --checkpoint runs/jepa_t1_stage_j1_lam03_cos/best.pt `
  --out-dir runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate `
  --probe-type linear `
  --epochs 300 `
  --batch-size 64 `
  --lr 1e-3
```

Probe outputs:

- `runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate/probe_yaw_rate_summary.json`
- `runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate/probe_loss_curve.png`
- `runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate/probe_scatter_test.png`
- `runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate/probe_residual_hist_test.png`
- `runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate/probe_timeseries_test.png`
- `runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate/predictions_test.csv`

## 8) Stage J2 (modality dropout + missing flags)

```powershell
conda run -n eb_jepa python toolkit/train_t1/train_jepa_t1.py `
  --data-dir data/extracted `
  --split-dir data/splits/t1 `
  --out-dir runs/jepa_t1_stage_j2_moddrop `
  --epochs 20 `
  --batch-size 32 `
  --lr 1e-4 `
  --weight-decay 1e-4 `
  --latent-dim 256 `
  --ema-m 0.99 `
  --lambda-var 0.3 `
  --lambda-cov 0.3 `
  --lr-scheduler cosine `
  --min-lr 1e-5 `
  --drop-p-cam 0.2 `
  --drop-p-scan 0.2 `
  --drop-p-ego 0.1
```

Run Stage diagnostics and probe:

```powershell
conda run -n eb_jepa python toolkit/train_t1/analyze_j1_training.py `
  --run-dir runs/jepa_t1_stage_j2_moddrop

conda run -n eb_jepa python toolkit/train_t1/infer_jepa_t1.py `
  --data-dir data/extracted `
  --split-csv data/splits/t1/test.csv `
  --checkpoint runs/jepa_t1_stage_j2_moddrop/best.pt `
  --out-dir runs/jepa_t1_stage_j2_moddrop/infer_test

conda run -n eb_jepa python toolkit/train_t1/probe_yaw_rate.py `
  --data-dir data/extracted `
  --split-dir data/splits/t1 `
  --checkpoint runs/jepa_t1_stage_j2_moddrop/best.pt `
  --out-dir runs/jepa_t1_stage_j2_moddrop/probe_yaw_rate `
  --probe-type linear `
  --epochs 300 `
  --batch-size 64 `
  --lr 1e-3
```

## 9) J1 vs J2 comparison report

```powershell
conda run -n eb_jepa python toolkit/train_t1/compare_stage_runs.py `
  --run-a runs/jepa_t1_stage_j1_lam03_cos `
  --run-b runs/jepa_t1_stage_j2_moddrop `
  --name-a J1 `
  --name-b J2 `
  --probe-subdir probe_yaw_rate `
  --out-dir runs/compare_j1_j2
```

Comparison outputs:

- `runs/compare_j1_j2/compare_summary.json`
- `runs/compare_j1_j2/compare_report.md`
- `runs/compare_j1_j2/compare_train_diagnostics.png`

## 10) Stage J3 (mixed deltas: 3,5)

Create delta-specific datasets first (from the same bag), then split each one:

```powershell
conda run -n eb_jepa python toolkit/dataset/make_jepa_dataset.py `
  --bag-dir data/data1 `
  --output-dir data/extracted_j3_d3 `
  --history-len 5 `
  --delta 3 `
  --scan-tol-ms 30 --imu-tol-ms 20 --gnss-tol-ms 100 `
  --expected-dt-ms 100 --dt-tol-ms 40 `
  --relax-window-sync `
  --overwrite

conda run -n eb_jepa python toolkit/dataset/make_jepa_dataset.py `
  --bag-dir data/data1 `
  --output-dir data/extracted_j3_d5 `
  --history-len 5 `
  --delta 5 `
  --scan-tol-ms 30 --imu-tol-ms 20 --gnss-tol-ms 100 `
  --expected-dt-ms 100 --dt-tol-ms 40 `
  --relax-window-sync `
  --overwrite

conda run -n eb_jepa python toolkit/train_t1/split_dataset.py `
  --index-csv data/extracted_j3_d3/index.csv `
  --data-dir data/extracted_j3_d3 `
  --out-dir data/splits/j3_d3 `
  --mode chronological

conda run -n eb_jepa python toolkit/train_t1/split_dataset.py `
  --index-csv data/extracted_j3_d5/index.csv `
  --data-dir data/extracted_j3_d5 `
  --out-dir data/splits/j3_d5 `
  --mode chronological
```

Train mixed-delta JEPA:

```powershell
conda run -n eb_jepa python toolkit/train_t1/train_jepa_j3_mix.py `
  --data-dirs data/extracted_j3_d3,data/extracted_j3_d5 `
  --split-dirs data/splits/j3_d3,data/splits/j3_d5 `
  --deltas 3,5 `
  --out-dir runs/jepa_j3_mix_d35 `
  --epochs 20 `
  --batch-size 32 `
  --lr 1e-4 `
  --lambda-var 0.3 `
  --lambda-cov 0.3 `
  --drop-p-cam 0.2 `
  --drop-p-scan 0.2 `
  --drop-p-ego 0.1
```

Weighted sampling for high-yaw + delta5 hard cases:

```powershell
conda run -n eb_jepa python toolkit/train_t1/train_jepa_j3_mix.py `
  --data-dirs data/extracted_j3_d3,data/extracted_j3_d5 `
  --split-dirs data/splits/j3_d3,data/splits/j3_d5 `
  --deltas 3,5 `
  --out-dir runs/jepa_j3_mix_d35_es_seed42_hardv1 `
  --epochs 20 --batch-size 32 --lr 1e-4 `
  --lambda-var 0.3 --lambda-cov 0.3 `
  --drop-p-cam 0.2 --drop-p-scan 0.2 --drop-p-ego 0.1 `
  --early-stop-patience 4 --early-stop-min-delta 1e-4 `
  --train-sampler weighted_hard `
  --weight-delta5 1.4 `
  --weight-high-yaw 1.6 `
  --weight-delta5-hard 1.8 `
  --high-yaw-quantile 0.8 `
  --delta5-hard-quantile 0.8 `
  --seed 42
```

Sampling profile visualization:

```powershell
conda run -n eb_jepa python toolkit/train_t1/visualize_j3_sampling_profile.py `
  --profile-npz runs/jepa_j3_mix_d35_es_seed42_hardv1/train_sampling_profile.npz `
  --sampler-stats-json runs/jepa_j3_mix_d35_es_seed42_hardv1/sampler_stats.json `
  --out-dir runs/jepa_j3_mix_d35_es_seed42_hardv1/sampling_viz
```

Evaluate and visualize test comparisons:

```powershell
conda run -n eb_jepa python toolkit/train_t1/eval_jepa_j3_mix.py `
  --checkpoint runs/jepa_j3_mix_d35/best.pt `
  --data-dirs data/extracted_j3_d3,data/extracted_j3_d5 `
  --split-dirs data/splits/j3_d3,data/splits/j3_d5 `
  --deltas 3,5 `
  --out-dir runs/jepa_j3_mix_d35/eval_test `
  --num-qualitative 6
```

J3 test artifacts:

- `runs/jepa_j3_mix_d35/eval_test/predictions_test_mixed.csv`
- `runs/jepa_j3_mix_d35/eval_test/test_mse_box_by_delta.png`
- `runs/jepa_j3_mix_d35/eval_test/test_cos_hist_by_delta.png`
- `runs/jepa_j3_mix_d35/eval_test/test_summary_bar_by_delta.png`
- `runs/jepa_j3_mix_d35/eval_test/test_qualitative_delta3_delta5.png`

## 11) J3 reproducibility + delta(3/5) probes

Train additional seeds:

```powershell
conda run -n eb_jepa python toolkit/train_t1/train_jepa_j3_mix.py `
  --data-dirs data/extracted_j3_d3,data/extracted_j3_d5 `
  --split-dirs data/splits/j3_d3,data/splits/j3_d5 `
  --deltas 3,5 `
  --out-dir runs/jepa_j3_mix_d35_seed123 `
  --epochs 20 --batch-size 32 --lr 1e-4 `
  --lambda-var 0.3 --lambda-cov 0.3 `
  --drop-p-cam 0.2 --drop-p-scan 0.2 --drop-p-ego 0.1 `
  --seed 123

conda run -n eb_jepa python toolkit/train_t1/train_jepa_j3_mix.py `
  --data-dirs data/extracted_j3_d3,data/extracted_j3_d5 `
  --split-dirs data/splits/j3_d3,data/splits/j3_d5 `
  --deltas 3,5 `
  --out-dir runs/jepa_j3_mix_d35_seed777 `
  --epochs 20 --batch-size 32 --lr 1e-4 `
  --lambda-var 0.3 --lambda-cov 0.3 `
  --drop-p-cam 0.2 --drop-p-scan 0.2 --drop-p-ego 0.1 `
  --seed 777
```

Run delta-specific frozen probes per run:

```powershell
conda run -n eb_jepa python toolkit/train_t1/probe_yaw_rate.py `
  --data-dir data/extracted_j3_d3 --split-dir data/splits/j3_d3 `
  --checkpoint runs/jepa_j3_mix_d35/best.pt `
  --out-dir runs/jepa_j3_mix_d35/probe_yaw_rate_d3 `
  --probe-type linear --epochs 300 --batch-size 64 --lr 1e-3

conda run -n eb_jepa python toolkit/train_t1/probe_yaw_rate.py `
  --data-dir data/extracted_j3_d5 --split-dir data/splits/j3_d5 `
  --checkpoint runs/jepa_j3_mix_d35/best.pt `
  --out-dir runs/jepa_j3_mix_d35/probe_yaw_rate_d5 `
  --probe-type linear --epochs 300 --batch-size 64 --lr 1e-3
```

Aggregate reproducibility and probe comparison:

```powershell
conda run -n eb_jepa python toolkit/train_t1/summarize_j3_repro_and_probe.py `
  --run-dirs runs/jepa_j3_mix_d35,runs/jepa_j3_mix_d35_seed123,runs/jepa_j3_mix_d35_seed777 `
  --run-labels seed42,seed123,seed777 `
  --deltas 3,5 `
  --out-dir runs/j3_repro_probe_summary
```

Artifacts:

- `runs/j3_repro_probe_summary/repro_probe_table.csv`
- `runs/j3_repro_probe_summary/repro_probe_summary.json`
- `runs/j3_repro_probe_summary/repro_probe_summary.md`
- `runs/j3_repro_probe_summary/latent_metrics_by_seed.png`
- `runs/j3_repro_probe_summary/probe_metrics_by_seed.png`
- `runs/j3_repro_probe_summary/val_repro_by_seed.png`
