# 4090 实验记录索引

本文件仅记录 **4090 机器**（`/mnt/bit/users/liyuanxi/projects/ATA/outputs/`）上运行过的实验，用于快速核查“某实验在哪台机器跑过、跑了什么设置、目录在哪里”。H20 上的记录见 [EXPERIMENTS_H20.md](EXPERIMENTS_H20.md)。

## 记录规范

- **双机隔离**：4090 只更新 `EXPERIMENTS_4090.md`，H20 只更新 `EXPERIMENTS_H20.md`，避免两机同步时产生 Git 冲突。
- **粒度简洁**：同一批次按模型、方法和超参归并 seeds，不记录逐域/逐 batch 细节；需要完整数据时按最后一列目录名到对应机器 `outputs/` 下查 `config.yaml`、`comparison.csv` 或 `summary.json`。批次根目录没有汇总时，按表内的 `runs/`、`queue/runs/` 或各 GPU 子目录查询。
- **状态标记**：`done`（已完成）、`running`（运行中）、`partial`（中断/部分完成，注明原因）。`done` 以完整的 `summary.json` 和实际评测图片数为准；队列包装进程失败与实验结果完整性分别核查。
- **未列说明**：数据协议默认 ImageNet-C severity 5、每域 50K、batch size 64、FP32、SGD（momentum=0.9, wd=0）、task 重置、`before_update`；ImageNet-C 不 Resize，clean 使用 Resize(256, bicubic)。Source 不做外层更新。
- **数值口径**：Top-1 单位为 %；正式评测先取每个 seed 的 15 域均值，再对表内 seeds 求均值（clean 为单次准确率）。验证表对每个超参先平均该行列出的 seeds，再在已完整完成的候选中取最优；`分数@lr` 表示该验证分数及学习率，不据正式测试分数选超参。
- **核查日期**：2026-12-02。已覆盖本机所有 26 个实验顶层目录；296 次完整 `run.py` 实验（含 7 次 smoke、1 次旧预处理参考和 1 次存权重的 seed 0 复跑），另含 1 组 `v_stats` 专项统计分析、6 个无完整摘要的启动中断目录、1 次只完成 3/4 域的 DeYO。本索引没有仍在运行的实验。

---

## 一、ViTTT 正式评测（Standard 15 域 / Clean 50K）

| 日期 | 模型 | 方法 | Seeds | 关键超参 | 均值 Top-1 | 状态 | 输出目录（`outputs/` 下） |
|---|---|---|---:|---|---:|---|---|
| 2026-11-23 | ViTTT-S | `source` | 0 | clean 50K | 81.72 | done | `20261123-222518_vittt_s_source_imagenet_50k_seed0_39a743` |
| 2026-11-23 | ViTTT-S | `source` | 0 | standard 15 域，CenterCrop(224) | 46.10 | done | `20261123-225920_vittt_s_source_imagenetc15_s5_50k_seed0_crop224_367b99` |
| 2026-11-23 | ViTTT-S | `tent` | 1,2 | `lr=1e-05`；本机未找到 seed 0 完整结果 | 47.12 | done | `20261123-233521_vittt_s_tent_sgd1e-5_imagenetc15_s5_50k_seed1_8a6273`、`20261123-233631_vittt_s_tent_sgd1e-5_imagenetc15_s5_50k_seed2_34825f` |
| 2026-11-23 | ViTTT-S | `infomax` | 1,2 | `lr=0.001`；本机未找到 seed 0 完整结果 | 50.35 | done | `20261123-233740_vittt_s_infomax_sgd1e-3_imagenetc15_s5_50k_seed1_98f1e7`、`20261123-233810_vittt_s_infomax_sgd1e-3_imagenetc15_s5_50k_seed2_02da6f` |
| 2026-11-24 | ViTTT-B | `tent` | 0,1,2 | `lr=1e-05` | 49.14 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `tent` | 0,1,2 | `lr=3e-05` | 50.21 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `tent` | 0,1,2 | `lr=0.0001` | 48.28 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `infomax` | 0,1,2 | `lr=0.0003` | 56.31 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `infomax` | 0,1,2 | `lr=0.001` | 56.89 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `infomax` | 0,1,2 | `lr=0.003` | 50.24 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `lambda` | 0,1,2 | `lr=0.1` | 59.26 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `lambda` | 0,1,2 | `lr=0.3` | 61.08 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `lambda` | 0,1,2 | `lr=1` | 61.43 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-S | `lambda` | 0,1,2 | `lr=0.1` | 56.01 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-S | `lambda` | 0,1,2 | `lr=0.3` | 57.17 | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-S | `lambda` | 0,1,2 | `lr=1` | 56.75 | done | `sweep_50k_20261124/runs` |
| 2026-11-28 | ViTTT-S | `lambda_tent` | 0,1,2 | `lr=0.01`（extra 验证最优），全部层 θ、两路开启 | 44.85 | done | `sweep_lambda_tent_deyo_small_test50k_20261128-010859/queue/runs` |
| 2026-11-28 | ViTTT-S | `lambda_deyo` | 0,1,2 | `lr=0.01`（extra 验证最优），全部层 θ、两路开启 | 48.05 | done | `sweep_lambda_tent_deyo_small_test50k_20261128-010859/queue/runs` |
| 2026-11-28 | ViTTT-S | `tent_no_norm1` | 0,1,2 | `lr=1e-5`；冻结 TTT 前 LN；更新 norm2 + 最终 norm | 46.35 | done | `sweep_tent_ln_ablation_small_test50k_20261128-013453/gpu0/queue/runs` |
| 2026-11-28 | ViTTT-S | `tent_no_norm2` | 0,1,2 | `lr=1e-5`；冻结 MLP 前 LN；更新 norm1 + 最终 norm | 47.13 | done | `sweep_tent_ln_ablation_small_test50k_20261128-013453/gpu1/queue/runs` |
| 2026-12-01 | ViTTT-S | `inner_bias` | 0,1,2 | `lr=0.1`（InfoMax，仅一阶偏置 `b`，5,376 标量） | 57.71 | done | `overnight_qkv_and_bias_small_20261201/q_g0_test_a/runs` |
| 2026-12-01 | ViTTT-S | `lambda_bias` | 0,1,2 | `lr=0.3, b_lr=0.1`（InfoMax，θ+b 分开学习率） | 56.95 | done | `overnight_qkv_and_bias_small_20261201/q_g0_test_b/runs`、`q_g1_test_a/runs` |
| 2026-12-01 | ViTTT-S | `lambda_bias` | 0,1,2 | `lr=1, b_lr=0.1`（InfoMax，θ+b 分开学习率） | 53.66 | done | `overnight_qkv_and_bias_small_20261201/q_g1_test_b/runs` |
| 2026-12-01 | ViTTT-S | `inner_bias_tanh` | 0,1,2 | `b_max=1.0, lr=0.1`（InfoMax，有界一阶偏置 `b`，5,376 标量；std=0.02） | 58.65 | done | `test_inner_bias_tanh_bmax1_small_test50k_20261201`（`q_g0/runs` + `q_g1/runs`） |
| 2026-12-02 | ViTTT-B | `inner_bias_tanh` | 0,1,2 | `b_max=1.0, lr=0.3`（extra 验证最优；9,984 标量，std=0.13；同批另跑 `lr=0.01/0.03/0.1/1/3`：56.41 / 59.74 / 60.36 / 61.22 / 57.24） | 62.37 | done | `overnight_vstats_and_vittt_b_20261202/vittt_b_test/runs` |
| 2026-12-02 | ViTTT-S | `q/k/o_bias`, `q/k/o_bias_tanh` | 0,1,2 | 按 extra 最优 lr 跑 6 组位置消融（18 runs）：`q` 0.03 (`55.53`)、`k` 0.3 (`53.69`)、`o` 0.01 (`58.01`)；有界 `b_max=1.0`：`q_tanh` 0.1 (`56.06`)、`k_tanh` 0.3 (`56.10`)、`o_tanh` 0.01 (`58.32`) | 见左（最高 `o_tanh` 58.32） | done | `overnight_qkvo_ablation_small_20261202/test_queue/runs` |

以上 11-24 网格的正式部分共 36 runs，同批验证部分见下表；11-28 的 Lambda 组合与 Tent 消融分别完成 6 runs，均未使用 GPU holder。`lambda` 的外层目标是 InfoMax；`lambda_tent` / `lambda_deyo` 仅更新 θ。

---

## 二、ViTTT 验证调参 / 网格搜索（Extra 4 域 50K）

| 日期 | 模型 | 方法 | 搜索范围 | 验证最优 | 状态 | 输出目录（`outputs/` 下） |
|---|---|---|---|---|---|---|
| 2026-11-24 | ViTTT-B | `tent` | `lr ∈ [1e-5,3e-5,1e-4]`，seeds 0,1,2（9 runs） | 56.22@0.0001（3 seeds 均值） | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `infomax` | `lr ∈ [3e-4,1e-3,3e-3]`，seeds 0,1,2（9 runs） | 62.42@0.001（3 seeds 均值） | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-B | `lambda` | `lr ∈ [0.1,0.3,1]`，seeds 0,1,2（9 runs） | 63.59@1（3 seeds 均值） | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-S | `lambda` | `lr ∈ [0.1,0.3,1]`，seeds 0,1,2（9 runs） | 59.73@0.3（3 seeds 均值） | done | `sweep_50k_20261124/runs` |
| 2026-11-24 | ViTTT-S/B（计划）；完整结果仅 B | `eata`, `sar`, `deyo` | seeds 0，`lr ∈ [1e-5,3e-5,1e-4,3e-4,1e-3,3e-3]`（计划 36 runs） | 已完成子集：B SAR 61.04@1e-3（6/6 点）；B DeYO 58.67@3e-5（仅 1 个完整点）；S / EATA 无完整结果 | partial：仅 7 次完整结果，另 1 次 DeYO 完成 3/4 域；CUDA 故障 | `sweep_baselines_val_50k_20261124/runs` |
| 2026-11-26 | ViTTT-S | `lambda_tent`, `lambda_deyo` | `lr ∈ [1e-5,3e-5,1e-4,3e-4,0.001,0.003]`，seed 0（12 runs） | lambda_tent 52.62@0.003 / lambda_deyo 55.57@0.003 | done | `sweep_lambda_tent_deyo_small_val50k_20261126-134445`（汇总）；各 `gpu*/runs`（原始结果） |
| 2026-11-26 | ViTTT-S | `lambda_tent`, `lambda_deyo` | `lr ∈ [0.01,0.03,0.1,0.3,1,3]`，seed 0（12 runs） | lambda_tent 53.41@0.01 / lambda_deyo 55.77@0.01 | done | `sweep_lambda_tent_deyo_small_val50k_highlr_20261126-140245`（汇总）；各 `gpu*/runs`（原始结果） |
| 2026-11-26 | ViTTT-S/B | `lambda_w0_first6` | `lr ∈ [0.03,0.1,0.3,1]`，`w0_lr=1e-3`，seed 0（8 runs） | S: 61.94@0.03；B: 65.14@0.3 | done | `sweep_lambda_w0_first6_sb_val50k_20261126-163522`（汇总）；各 `gpu*/runs`（原始结果） |
| 2026-12-01 | ViTTT-S | `lambda_centered`, `lambda_centered_tent` | `lr ∈ [0.001,0.003,0.01,0.03,0.1,0.3,1]`，seed 0（14 runs） | lambda_centered 58.34@0.3 / lambda_centered_tent 52.57@0.01 | done | `sweep_lambda_centered_small_val50k_20261201`（`queue/runs` + `queue_rest/runs`） |
| 2026-12-01 | ViTTT-S | `lambda_bias`, `lambda_bias_tent` | `lr ∈ [0.001,0.003,0.01,0.03,0.1,0.3,1]`，seed 0（14 runs） | lambda_bias 60.87@0.1 / lambda_bias_tent 54.41@0.003 | done | `sweep_lambda_bias_small_val50k_20261201`（`queue_g01/runs` + `queue_g27/runs`） |
| 2026-12-01 | ViTTT-S | `inner_bias`, `inner_bias_tent` | `inner_bias` `lr ∈ [1e-3..1]`、`inner_bias_tent` `lr ∈ [3e-4..0.3]`，seed 0（14 runs） | inner_bias 60.82@0.1 / inner_bias_tent 54.43@0.003 | done | `sweep_inner_bias_small_val50k_20261201`（`queue_g01/runs` + `queue_g27/runs`） |
| 2026-12-01 | ViTTT-S | `q_bias`, `k_bias` | `lr ∈ [0.001,0.003,0.01,0.03,0.1,0.3,1]`，seed 0（14 runs） | q_bias 58.56@0.03 / k_bias 58.56@0.3 | done | `overnight_qkv_and_bias_small_20261201`（`q_g0_val/runs` + `q_g1_val/runs`） |
| 2026-12-01 | ViTTT-S | `lambda_bias` | `b_lr=0.1`，`lr ∈ [0.3,1]`，seed 0（2 runs） | 59.54@`(0.3,0.1)` | done | `overnight_qkv_and_bias_small_20261201/q_g1_val/runs` |
| 2026-12-01 | ViTTT-S | `inner_bias_tanh` | `b_max=1.0`，`lr ∈ [0.01,0.03,0.1,0.3,1,3]`，seed 0（6 runs） | 60.85@0.1（`0.03~0.3` 均 >60%） | done | `sweep_inner_bias_tanh_bmax1_small_val50k_20261201/queue/runs` |
| 2026-12-01 | ViTTT-S | `inner_bias_tanh_tent` | `b_max=1.0`，`lr ∈ [0.001,0.003,0.01,0.03,0.1,0.3]`，seed 0（6 runs） | 54.90@0.003 | done | `sweep_inner_bias_tanh_tent_bmax1_small_val50k_20261201/queue/runs` |
| 2026-12-02 | ViTTT-B | `inner_bias_tanh` | `b_max=1.0`，`lr ∈ [0.01,0.03,0.1,0.3,1,3]`，seed 0（6 runs） | 64.52@0.3 | done | `overnight_vstats_and_vittt_b_20261202/vittt_b_val/runs` |
| 2026-12-02 | ViTTT-S | `o_bias`, `q/k/o_bias_tanh` | `o_bias` `lr ∈ [1e-3..1]`；`*_tanh` `b_max=1.0, lr ∈ [3e-3..3]`，seed 0（28 runs） | o 60.63@0.01 / q_tanh 59.48@0.1 / k_tanh 59.17@0.3 / o_tanh 60.59@0.01 | done | `overnight_qkvo_ablation_small_20261202/val_queue/runs` |
| 2026-12-03 | ViTTT-S | `lambda_w0_first6`, `inner_bias_tanh_w0_first6` | 二维扫参 `w0_lr ∈ [3e-4,1e-3,3e-3,1e-2]` × `lr ∈ [0.01,0.03,0.1,0.3]`（`b_max=1.0`），seed 0（32 runs，完成后自动跑 Standard 15 域 3 seeds） | — | running | `sweep_lambda_and_btanh_w0_first6_small_20261203`（`val_queue/runs` + `test_queue/runs`） |

本机 11-24 的 baseline 队列仅有 4 项包装命令成功、32 项失败，但其中 3 项在完整保存实验结果后因 holder 恢复失败返回 3，因此可核查到 7 次完整 `summary.json`。DeYO `lr=1e-5` 的旧摘要仍写 `running`，实际以退出码 134 结束，仅 3/4 域，不能作完整验证结果。H20 上另有同类 36-run 完整搜索，见 H20 索引；两批独立保留。

LambdaTent / LambdaDeYO 的两轮搜索合计各 12 个学习率，验证最优均为 `lr=0.01`，随后用于第一节正式评测。`lambda_w0_first6` 本机只做过上述验证，其正式 3-seed 结果在 H20。

---

## 三、专项诊断、旧协议与未完成队列

| 日期 | 分支 / 主题 | 模型 | 内容说明 | 状态 | 输出目录（`outputs/` 下） |
|---|---|---|---|---|---|
| 2026-11-23 | 初始一致性与 GPU smoke | ViTTT-T | Source / Tent / InfoMax 各做 ImageNet-C gaussian_noise 与 clean 的 16 图检查，另一次 ImageNet-C 回归，共 7 runs；batch 8，旧 ImageNet-C Resize(256)，不作正式成绩 | done | `smoke/`；`verification.json`、`verification_imagenet.json` |
| 2026-11-23 | 旧 ImageNet-C 预处理参考 | ViTTT-S | Source，standard 15 域各 50K、seed 0；Resize(256) → CenterCrop(224)，均值 43.70%；已由不 Resize 的 46.10% 参考替代 | done（旧协议） | `20261123-222522_vittt_s_source_imagenetc15_s5_50k_seed0_c119ca` |
| 2026-11-24 | 72-run 网格早期启动 | ViTTT-S/B（计划） | 0 次完成；学习率字符串类型错误导致 2 次启动失败、6 次中断、64 项未执行。中断目录无完整摘要，同日正式 72-run 队列已全部重跑完成 | partial（已被完整批次取代） | `sweep_50k_20261124_startup`（含 `status.json`、`logs/`、`runs/`）；完整批次为 `sweep_50k_20261124` |
| 2026-12-02 | `v`-bias 源域统计 / Oracle / 在线统计对比 | ViTTT-S | 10K ImageNet train 算 $\mu^{\text{src}}$；15 域 50K 逐层 Oracle $b^\star$（均值 `23.33%`）、在线统计累计/EMA（`24.07%`/`23.69%`）；与 `inner_bias_tanh` seed 0（`save_weights=task` 复跑）对比全局余弦 `+0.0054`（正交） | done | `overnight_vstats_and_vittt_b_20261202`（`v_stats/` + `learned_s_seed0/`） |
| 2026-12-02 | Continual TTA (`protocol.reset=never`) 对比 | ViTTT-S | standard 15 域 50K 连续流，seed 0（6 runs，各沿用单域最优 lr）：`inner_bias_tanh` **53.80** / `lambda` **53.50** / `o_bias` 52.30 / `inner_bias` 39.25（`contrast` 崩） / `o_bias_tanh` 37.89（`contrast` 崩） / `infomax` 37.88（`contrast` 崩） | done | `continual_vo_ablation_small_test50k_20261202/queue/runs` |

截至核查日，本机未找到 `lambda_w0`、`lambda_w0_last6`、`w0` / `w0_first6` / `w0_last6`、`lambda_eata` 的完整实验结果；相关已完成记录及其他分支诊断请查 [H20 索引](EXPERIMENTS_H20.md)。索引中的“未找到”仅针对本机现有 `outputs/`，不代表另一台机器没有运行。
