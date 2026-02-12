# JEPA表現事前学習（ROS2 / E2E Racing）実装進捗レポート

最終更新: 2026-02-12  
対象プロジェクト: `eb_jepa`  
実装方針: ユーザー設計書（JEPA, 単独走行, L=5, Δ段階拡張, 崩壊診断必須）準拠

## 1. 目的と前提

- 目的: Front camera + 2D LiDAR + IMU を使って、JEPAで運転有効な潜在表現を学習する。
- 非目的の順守:
  - 回避/追い越し/MPC/下流運転モデル本学習は未実施（プローブ評価のみ）。
  - GNSS絶対座標はJEPA入力に未使用。評価・幾何プローブ用途に限定。
- 開発環境:
  - Windows環境（ROS2 runtimeなし）。
  - `rosbags`経由で`mcap`を直接読み込み。
  - 実装は`toolkit/`配下に集約。

## 2. データパイプライン実装（mcap → 学習データ）

### 2.1 トピック解決と同期

- 実装: `toolkit/dataset/make_jepa_dataset.py`
  - `metadata.yaml`からトピック解決（camera/scan/imu/gnss）。
  - カメラ基準時刻で近傍同期:
    - scan許容: ±30ms
    - imu許容: ±20ms
    - gnss許容: ±100ms（入力未使用、保存のみ）
  - `--relax-window-sync`により、Δ>1で中間フレーム同期を緩和可能。
  - 10Hz想定（`expected_dt_ms=100`, `dt_tol_ms=40`）の時系列整合チェックを実装。

### 2.2 前処理

- 画像:
  - `320x180`へリサイズ
  - ImageNet正規化（ON/OFF切替可）
  - `CHW float32`
- LaserScan:
  - `preprocess_scan`で`range`正規化＋mask化
  - `scan_norm`と`scan_mask`を保存
- Ego:
  - IMUから`[yaw_rate, ax, ay]`（`D=3`）

### 2.3 生成データ

- サンプル形式（`.npz`）:
  - `img_hist [L,3,H,W]`
  - `scan_hist [L,N]`, `scan_mask_hist [L,N]`
  - `ego_hist [L,3]`
  - `img_t1 [3,H,W]`, `scan_t1 [N]`, `scan_mask_t1 [N]`, `ego_t1 [3]`
  - `stamp_t`, `stamp_t1`
  - `gnss_hist`, `gnss_t1`（評価用）
- 生成実績:
  - `data/extracted` (Δ=1): 1249 samples
  - `data/extracted_j3_d3` (Δ=3): 1248 samples
  - `data/extracted_j3_d5` (Δ=5): 1248 samples
- 代表同期品質（Δ=1 summary）:
  - camera→scan mean 11.11ms, p95 20ms
  - camera→imu mean 11.11ms, p95 20ms

### 2.4 分割

- 実装: `toolkit/train_t1/split_dataset.py`（chronological split）
- 分割実績:
  - t+1: train/val/test = 999/124/126
  - j3_d3: 998/124/126
  - j3_d5: 998/124/126

## 3. モデル構造（実装仕様）

実装本体: `toolkit/train_t1/train_jepa_t1.py`, `toolkit/train_t1/train_jepa_j3_mix.py`

### 3.1 JEPA基本構成

- Online Encoder: `Enc_online(obs_history) -> z_t`
- Target Encoder (EMA): `Enc_target(obs_future) -> z_target`
- Predictor:
  - J1/J2: `Predictor(z_t) -> z_hat`
  - J3: `DeltaPredictor(z_t, delta_embed) -> z_hat_delta`

### 3.2 各モダリティエンコーダ

- 画像 (`ImgEncoder`)
  - Conv2dブロック×4 + GAP + FC
  - 時系列方向はフレーム埋め込みを平均プーリング
- LiDAR (`ScanEncoder`)
  - 2ch入力（`scan_norm`, `scan_mask`）
  - Conv1dブロック + GAP + FC
  - 時系列方向は平均プーリング
- Ego (`EgoEncoder`)
  - 2層MLP
- Fusion (`MultiModalEncoder`)
  - `concat(img, scan, ego[, modality_flags]) -> MLP -> latent_dim(=256)`

### 3.3 損失（崩壊対策込み）

- `L_pred = MSE(z_hat, stopgrad(z_target))`
- `L_var`（VICReg variance）
- `L_cov`（VICReg covariance）
- 合成:
  - `L_total = L_pred + lambda_var * L_var + lambda_cov * L_cov`
- EMA更新:
  - `theta_target = m*theta_target + (1-m)*theta_online`

### 3.4 J2/J3の追加要素

- Modality Dropout（設計書準拠）:
  - camera=0.2 / scan=0.2 / ego=0.1
  - ゼロ埋め + 欠落フラグ3次元をfusion入力に追加
- J3混合Δ:
  - `deltas=3,5`
  - `DeltaPredictor`でΔ埋め込み（embedding）を利用

### 3.5 追加実装: 難例重み付きサンプリング（最新）

- 実装: `toolkit/train_t1/train_jepa_j3_mix.py`
- 新モード: `--train-sampler weighted_hard`
- 重み付け対象:
  - `delta=5`
  - 高yaw変化（quantile閾値）
  - delta5内hard領域（yaw/scan/image変化の合成スコア上位）
- 出力:
  - `sampler_stats.json`
  - `train_sampling_profile.npz`
- 可視化:
  - `toolkit/train_t1/visualize_j3_sampling_profile.py`

## 4. 学習・評価・可視化ツール群（toolkit配置）

### dataset関連

- `toolkit/dataset/analyze_mcap.py`
- `toolkit/dataset/make_jepa_dataset.py`
- `toolkit/dataset/common.py`

### train/eval関連

- 学習:
  - `toolkit/train_t1/train_jepa_t1.py`（J1/J2）
  - `toolkit/train_t1/train_jepa_j3_mix.py`（J3）
- 分析:
  - `toolkit/train_t1/analyze_j1_training.py`
  - `toolkit/train_t1/compare_stage_runs.py`
  - `toolkit/train_t1/summarize_j3_es_geo.py`
  - `toolkit/train_t1/analyze_j3_failure_alignment.py`
- 推論/速度:
  - `toolkit/train_t1/infer_jepa_t1.py`
  - `toolkit/train_t1/benchmark_infer_t1.py`
- 可視化:
  - `toolkit/train_t1/plot_camera_lidar_t_t1.py`
  - `toolkit/train_t1/eval_jepa_j3_mix.py`
  - `toolkit/train_t1/visualize_j3_sampling_profile.py`
- プローブ:
  - `toolkit/train_t1/probe_yaw_rate.py`
  - `toolkit/train_t1/probe_geo_targets.py`（curvature/lateral_offset）

## 5. 実施結果（要約）

### 5.1 Stage J1（Δ=1, dropoutなし）

- Run: `runs/jepa_t1_stage_j1_lam03_cos`
- 崩壊診断:
  - `stage_j1_pass = true`
  - `std_min_tail_min_raw = 0.0497`
  - `cos_p95_tail_mean = 0.7985`
- yaw_rateプローブ（test）:
  - R2 = `0.4728`
  - RMSE = `0.2580`

### 5.2 Stage J2（modality dropout）

- Run: `runs/jepa_t1_stage_j2_moddrop`
- 崩壊診断:
  - `stage_j1_pass = true`
  - `std_min_tail_min_raw = 0.0509`
  - `cos_p95_tail_mean = 0.7535`
- yaw_rateプローブ（test）:
  - R2 = `0.4941`
  - RMSE = `0.2528`

### 5.3 推論時間調査（CPU）

- Run: `runs/jepa_t1/benchmark_infer/benchmark_table.csv`
- 代表値（end-to-end throughput）:
  - bs=1: `36.0 samples/s`
  - bs=4: `39.1 samples/s`
  - bs=16: `41.1 samples/s`
  - bs=32: `44.0 samples/s`
- model-only throughputは別計測で、バッチ増加とともに改善傾向（CPU上）。

### 5.4 Stage J3（Δ=3,5混合, 5seed, early-stopping）

- 集約: `runs/j3_es_geo_summary/j3_es_geo_summary.json`
- 5seed aggregate:
  - best_val_loss_total mean±std = `0.289139 ± 0.000853`
  - latent mse:
    - d3 `0.008455 ± 0.001898`
    - d5 `0.007528 ± 0.001646`
  - probe R2:
    - curvature d3 `0.0941 ± 0.0531`
    - curvature d5 `0.0012 ± 0.0679`
    - lateral_offset d3 `0.4821 ± 0.0213`
    - lateral_offset d5 `0.3933 ± 0.0429`
- 解釈:
  - lateral_offsetは安定して有効
  - curvatureは特にd5で不安定

### 5.5 失敗サンプル分析（qualitative突合）

- 実装: `toolkit/train_t1/analyze_j3_failure_alignment.py`
- 集約: `runs/j3_failure_alignment/failure_alignment_summary.json`
- core失敗条件:
  - 高latent-MSE（q80）
  - 高probe誤差（q80）
  - low-R2設定
- 5seed全体:
  - core失敗 `77`
  - qualitative図に一致 `8`
  - 主因傾向:
    - `long_horizon_turn_dynamics`
    - `mixed_small_errors_or_centerline_noise`

### 5.6 高yaw・delta5難例サンプリング（hardv1）再検証

- Run: `runs/jepa_j3_mix_d35_es_seed42_hardv1`
- サンプル比率変化（期待値）:
  - delta5: `0.500 -> 0.637`
  - high_yaw: `0.200 -> 0.350`
  - delta5_hard: `0.100 -> 0.240`
- seed42 uniform比較（`runs/j3_hard_sampling_compare/hard_sampling_revalidation_report.md`）:
  - latent mse:
    - d3 `0.010735 -> 0.008756` 改善
    - d5 `0.009067 -> 0.005909` 改善
  - probe R2:
    - curvature d3 `0.1060 -> 0.0442` 悪化
    - curvature d5 `-0.1118 -> -0.0712` 改善
    - lateral_offset d3 `0.4544 -> 0.4593` 改善
    - lateral_offset d5 `0.3403 -> 0.3799` 改善
- 解釈:
  - delta5 / lateral_offset改善に効く一方で、curvature d3とのトレードオフがある。

## 6. EB-JEPA基盤の活用状況

### 6.1 何を活用したか

- リポジトリ基盤（`eb_jepa`）をそのまま利用し、追加実装は`toolkit/`へ配置。
- JEPAの基本設計思想（joint-embedding, target EMA, latent prediction）を本タスクへ転用。
- 開発環境は`toolkit/environment.eb_jepa.yml`を用いて整備。

### 6.2 何を独自実装したか

- ROS2 runtime非依存のmcap dataset生成（`rosbags.AnyReader`）。
- Camera基準同期・時系列窓生成・Δ混合学習パイプライン。
- 2D LiDAR 1D入力（scan+mask）エンコーディング。
- J1/J2/J3段階学習フロー、崩壊診断ログ、probe拡張、失敗突合分析。
- 高yaw / delta5難例の重み付きサンプリング。

### 6.3 現状の整理

- EB-JEPA本体example群（image/video/ac_video）を直接改造するより、
  本タスクでは`toolkit/`に特化実装して速度と検証性を優先。
- ただし学習原理はJEPA標準に整合している。

## 7. 主要成果物パス

- データ:
  - `data/extracted`
  - `data/extracted_j3_d3`
  - `data/extracted_j3_d5`
- Stage結果:
  - J1: `runs/jepa_t1_stage_j1_lam03_cos`
  - J2: `runs/jepa_t1_stage_j2_moddrop`
  - J3 5seed集約: `runs/j3_es_geo_summary`
  - J3失敗分析: `runs/j3_failure_alignment`
  - hard sampling比較: `runs/j3_hard_sampling_compare`
- サンプリング可視化:
  - `runs/jepa_j3_mix_d35_es_seed42_hardv1/sampling_viz`

## 8. 現在地と次の技術課題

- 現在地:
  - 設計書のJ1/J2/J3実装・評価・可視化・失敗分析まで完了。
  - 崩壊回避は継続して達成。
- 課題:
  - `curvature`の安定向上（特にd5）。
  - 高難度サンプリング時のタスク間トレードオフ最適化。
- 次ステップ候補（設計書順守）:
  - hard sampling条件を5seedへ拡張して分散確認。
  - 重みパラメータ小規模探索でcurvature d3悪化を緩和。
  - `s`進捗bin/速度帯binの均等化（設計書8）を追加し、再評価。

