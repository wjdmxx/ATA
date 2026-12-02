# H20 实验记录索引

本文件仅记录 **H20 机器**（`/data1/buaa/liyuanxi/projects/ATA/outputs/`）上运行过的实验，用于快速核查“某实验在哪台机器跑过、跑了什么设置、目录在哪里”。

## 记录规范
- **双机隔离**：H20 只更新 `EXPERIMENTS_H20.md`，4090 只更新 `EXPERIMENTS_4090.md`，避免两机同步时产生 Git 冲突。
- **粒度简洁**：每批实验记一行，不记录逐域/逐 batch 细节；需要完整数据时按最后一列目录名到对应机器 `outputs/` 下查 `comparison.csv` 或 `summary.json`。
- **状态标记**：`done`（已完成）、`running`（运行中）、`partial`（中断/部分完成，注明原因）。
- **未列说明**：数据协议默认 ImageNet-C severity 5、batch size 64、FP32、SGD（momentum=0.9, wd=0）、task 重置、`before_update`；特殊协议在备注/关键超参中写明。

---

## 一、ViTTT 正式评测（Standard 15 域 50K）

| 日期 | 模型 | 方法 | Seeds | 关键超参 | 均值 Top-1 | 状态 | 输出目录（`outputs/` 下） |
|---|---|---|---:|---|---:|---|---|
| 2026-11-25 | ViTTT-S | `eata` | 0,1,2 | `lr=1e-4, alpha=2000` | 53.15 | done | `baselines_test_50k_seeds012_3gpu_20261125-002740` |
| 2026-11-25 | ViTTT-S | `sar` | 0,1,2 | `lr=1e-3` | 45.90 | done | `baselines_test_50k_seeds012_3gpu_20261125-002740` |
| 2026-11-25 | ViTTT-S | `deyo` | 0,1,2 | `lr=1e-4` | 41.55 | done | `baselines_test_50k_seeds012_3gpu_20261125-002740` |
| 2026-11-25 | ViTTT-B | `eata` | 0,1,2 | `lr=1e-4, alpha=2000` | 54.08 | done | `baselines_test_50k_seeds012_3gpu_20261125-002740` |
| 2026-11-25 | ViTTT-B | `sar` | 0,1,2 | `lr=1e-3` | 48.96 | done | `baselines_test_50k_seeds012_3gpu_20261125-002740` |
| 2026-11-25 | ViTTT-B | `deyo` | 0,1,2 | `lr=1e-4` | 49.65 | done | `baselines_test_50k_seeds012_3gpu_20261125-002740` |
| 2026-11-25 | ViTTT-S | `lambda_w0` | 0,1,2 | `lr=0.1, w0_lr=1e-3` | 57.85 | done | `lambda_w0_test_50k_seeds012_3gpu_20261125-023035` |
| 2026-11-25 | ViTTT-S | `lambda_w0` | 0,1,2 | `lr=0.3, w0_lr=1e-3` | 57.16 | done | `lambda_w0_test_50k_seeds012_3gpu_20261125-023035` |
| 2026-11-25 | ViTTT-B | `lambda_w0` | 0,1,2 | `lr=0.3, w0_lr=1e-3` | 63.42 | done | `lambda_w0_test_50k_seeds012_3gpu_20261125-023035` |
| 2026-11-26 | ViTTT-S | `lambda_w0_first6` | 0,1,2 | `lr=0.1, w0_lr=1e-3` | 60.09 | done | `lambda_w0_first6_test_50k_seeds012_3gpu_20261126-170914` |
| 2026-11-26 | ViTTT-B | `lambda_w0_first6` | 0,1,2 | `lr=0.3, w0_lr=1e-3` | 63.28 | done | `lambda_w0_first6_test_50k_seeds012_3gpu_20261126-170914` |
| 2026-11-28 | ViTTT-S | `lambda_w0_last6` | 0,1,2 | `lr=0.1, w0_lr=1e-3` | 55.15 | done | `lambda_w0_last6_test_50k_seeds012_5gpu_20261128-210701` |
| 2026-11-28 | ViTTT-B | `lambda_w0_last6` | 0,1,2 | `lr=1.0, w0_lr=1e-3` | 61.59 | done | `lambda_w0_last6_test_50k_seeds012_5gpu_20261128-210701` |
| 2026-11-29 | ViTTT-S | `lambda_eata` | 0,1,2 | `lr=0.03, alpha=1.0` | 57.08 | done | `overnight_lambda_eata_and_w0_3gpu_20261129-034937/runs/stage1_vittt_s_lambda_eata_test50k` |
| 2026-11-29 | ViTTT-S | `w0` | 0,1,2 | `lr=1e-3` | 58.20 | done | `w0_all_first6_test_50k_seeds012_3gpu_20261129-115830` |
| 2026-11-29 | ViTTT-S | `w0_first6` | 0,1,2 | `lr=1e-3` | 58.47 | done | `w0_all_first6_test_50k_seeds012_3gpu_20261129-115830` |
| 2026-11-29 | ViTTT-B | `w0` | 0,1,2 | `lr=3e-3` | 62.46 | done | `w0_all_first6_test_50k_seeds012_3gpu_20261129-115830` |
| 2026-11-29 | ViTTT-B | `w0_first6` | 0,1,2 | `lr=3e-3` | 61.04 | done | `w0_all_first6_test_50k_seeds012_3gpu_20261129-115830` |
| 2026-11-30 | ViTTT-S | `eta` | 0,1,2 | `lr=0.3`（`1+tanh(theta)`，GPUs 6,7；s1/s2 contrast 崩溃） | 54.16 | done | `eta_and_lambda_test_50k_2gpu_20261130-020800` |
| 2026-11-30 | ViTTT-B | `eta` | 0,1,2 | `lr=0.3`（`1+tanh(theta)`，GPUs 6,7） | 60.20 | done | `eta_and_lambda_test_50k_2gpu_20261130-020800` |
| 2026-11-30 | ViTTT-S | `lambda` | 0 | `lr=0.3`（补录 `learned_params` 分布） | 57.20 | done | `eta_and_lambda_test_50k_2gpu_20261130-020800` |
| 2026-11-30 | ViTTT-B | `lambda` | 0 | `lr=1.0`（补录 `learned_params` 分布） | 61.48 | done | `eta_and_lambda_test_50k_2gpu_20261130-020800` |
| 2026-11-30 | ViTTT-S | `lambda_tent` | 0 | `lr=0.01`（补录 `learned_params` 分布，GPU 6；fog 崩溃至 1.48） | 45.15 | done | `lambda_tent_dist_test50k_20261130-133100` |

---

## 二、ViTTT 验证调参 / 网格搜索（Extra 4 域 50K，seed 0）

| 日期 | 模型 | 方法 | 搜索范围 | 验证最优 | 状态 | 输出目录（`outputs/` 下） |
|---|---|---|---|---|---|---|
| 2026-11-24 | ViTTT-S/B | `eata`, `sar`, `deyo` | `lr ∈ [1e-5..3e-3]`（6 点，共 36 runs） | S: eata 60.19@1e-4 / sar 57.57@1e-3 / deyo 56.54@1e-4；B: 63.49 / 61.01 / 61.60 | done | `sweep_baselines_val_50k_seed0_7gpu_20261124-222833` |
| 2026-11-25 | ViTTT-S/B | `lambda_w0` | `lr ∈ [0.03..1.0]` × `w0_lr ∈ [3e-4,1e-3,3e-3]`（24 runs） | S: 60.35@(0.1,3e-3) / 60.15@(0.03,1e-3)；B: 65.44@(0.3,3e-3) | done | `lambda_w0_val_50k_seed0_grid_20261125-004001` |
| 2026-11-28 | ViTTT-S/B | `lambda_w0_last6` | `lr ∈ [0.03,0.1,0.3,1.0]`, `w0_lr=1e-3`（8 runs） | S: 58.43@0.1；B: 63.94@1.0 | done | `lambda_w0_last6_val_50k_seed0_8gpu_20261128-201458` |
| 2026-11-29 | ViTTT-S | `lambda_eata` | `alpha=0`, `lr ∈ [0.003..1.0]`（6 点） | 59.37 @ `lr=0.03` | done | `lambda_eata_alpha0_val_50k_seed0_3gpu_20261129-020520` |
| 2026-11-29 | ViTTT-S | `lambda_eata` | `lr ∈ {0.01,0.03,0.1}`, `alpha ∈ {0.3,1,3,10}`（含单域 2000 探针） | 59.70@`(0.03,0.3)` / 59.61@`(0.03,1)`（`0.3~3` 平坦） | done | `lambda_eata_fisher_probe_val50k_20261129-024335`、`lambda_eata_fisher_refine_val50k_20261129-025922`、`lambda_eata_fisher_probe_20261129-023541` |
| 2026-11-29 | ViTTT-B | `lambda_eata` | `lr ∈ [0.01..1.0]` × `alpha ∈ [0,0.1,0.3,1,3,10]`（30 runs） | 63.83@`(0.03,0.1)` / 63.73@`(0.03,1)`（`0~10` 平坦） | done | `overnight_lambda_eata_and_w0_3gpu_20261129-034937/runs/stage2_vittt_b_lambda_eata_val50k` |
| 2026-11-29 | ViTTT-S/B | `w0`, `w0_first6`, `w0_last6` | `lr ∈ [1e-4..3e-2]`（6 点 × 6 组 = 36 runs） | S: w0 60.48@1e-3 / first6 60.68@1e-3 / last6 56.71@3e-3；B: 64.87@3e-3 / 62.73@3e-3 / 58.33@1e-2 | done | `overnight_lambda_eata_and_w0_3gpu_20261129-034937/runs/stage3_w0_val50k` |
| 2026-11-30 | ViTTT-S/B | `eta` | `lr ∈ [3e-3..3.0]`（7 点 × 2 模型 = 14 runs，`1+tanh(theta)`，GPUs 6,7） | S: 58.53@0.1 / 58.53@0.3；B: 62.91@0.3 | done | `eta_val_50k_seed0_2gpu_20261130-001230` |

*(注：`sweep_baselines_val_50k_seed0_20261124-222202` 为早期中止队列，已被同日 `7gpu_20261124-222833` 完整取代。)*

---

## 三、专项诊断与其他分支实验

| 日期 | 分支 / 主题 | 模型 | 内容说明 | 状态 | 输出目录（`outputs/` 下） |
|---|---|---|---|---|---|
| 2026-11-26 | `codex/add-deit-models` | DeiT-S/B | Source（clean 50K & standard 15 域 50K：S 79.83/39.40，B 81.80/46.66） | done | `20261126-225012_deit_source_s_b_50k` |
| 2026-11-26 | `codex/add-deit-models` | DeiT-S/B | 速度诊断与基线计时 | done | `20261126-230500_deit_speed_diagnosis`、`20261126-232029_deit_baseline_timing` |
| 2026-11-26~27 | `codex/add-deit-models` | DeiT-S/B | 5 基线（tent/infomax/eata/sar/deyo）extra 4 域 50K 调参（seeds 0,1） | done | `20261126-235815_deit_baselines_val50k_120runs`、`20261127-121527_deit_val12_test14` |
| 2026-11-27 | `codex/add-deit-models` | DeiT-S/B | 5 基线 standard 15 域 50K 完整 3 seeds（0,1,2） | done | `20261127-121527_deit_val12_test14`、`20261127-222349_deit_test_3seeds_supplement16` |
| 2026-11-28 | `exp/write-vs-read` | ViTTT-S/B | Write-vs-Read 机制诊断（standard 15 域 5K，常规与 frozen 协议） | done | `20261128-033855_write_read_vittt_small_5k_4ac7ca`、`20261128-033859_write_read_vittt_base_5k_7ed54f`、`20261128-180156_write_read_frozen_vittt_small_5k_729674`、`20261128-180158_write_read_frozen_vittt_base_5k_fb539e` |
| 2026-11-27 | 辅助缓存 | — | ImageNet val 5K 缓存文件（供诊断复用） | cache | `clean_cache/` |
