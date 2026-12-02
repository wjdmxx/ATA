# ATA 项目上下文

## 项目与代码

本项目研究分类任务中针对 TTT 模型的 TTA：通过外层适应来调整 TTT 的内层 loss。当前使用普通 ViTTT（Tiny / Small / Base），主要实验使用 ViTTT-S。

保持适合科研的简单结构，优先复用现有模块，按语义分段，代码简洁易读。

- `run.py`：实验入口，组织评测、重置、记录和 checkpoint。
- `data.py`：ImageNet / ImageNet-C、固定图片清单、预处理。
- `methods.py`：Source、Tent、InfoMax、Lambda、Eta、LambdaW0、EATA、SAR、DeYO；`sam.py` 为 SAR 官方两步优化器。
- `models/vittt.py`、`models/ttt_block.py`：官方原文件，SHA256 记录在 `models/UPSTREAM.json`。保持原始架构和计算规则。
- `models/lambda_ttt.py`、`models/eta_ttt.py`：Lambda 内层导数与 Eta 软归一化后步长缩放模块，复用源模型权重并继承原始 forward。
- `utils.py`：配置、两台机器的路径回退、随机数、运行目录、代码快照、状态保存。
- `configs/`：数据和方法 YAML；`summarize.py` 汇总实验。

## 方法约定

- Source 保留模型内层 TTT，只是不进行外层 TTA。
- Tent 最小化预测熵；InfoMax 使用 `mean(H(p)) - H(mean(p))`。两者默认只更新全部 LayerNorm 的 weight / bias，包含最终 LN。
- Tent 的 LN 位置消融：`tent_no_norm1` 冻结全部 block 的 TTT 前 LN（`norm1`），更新 `norm2` 和最终 `norm`；`tent_no_norm2` 冻结 MLP 前 LN（`norm2`），更新 `norm1` 和最终 `norm`。两者只支持 `method.parameters=norm`，ViTTT-S 各更新 9,984 个标量，复用原 Tent 熵目标、重置和 checkpoint 流程；原 Tent 不变。配置继承 base 学习率，未单独调优，尚未启动消融实验。
- Lambda 外层同样使用 InfoMax，始终只更新 θ，全部原始参数和 LN 冻结。
- 新增 `lambda_tent` / `lambda_deyo`：分别复用 Tent 的熵目标、DeYO 的完整筛选/扰动/加权更新流程，只优化 Lambda θ。原有方法和配置保持不变；新方法沿用 Lambda 的层/分支选择，默认全部层、两路开启，不使用 DeYO 的 LN 排除层设置。重置恢复 θ=0 并清空动量；两者支持 checkpoint，额外在方法状态中校验 Lambda 设置，不改旧恢复逻辑。学习率沿用 base 起点，需单独调优。
- 新增 `lambda_eata`：复用 EATA 的熵/余弦相似度筛选、加权熵与 2000 张 clean 图伪标签 Fisher 正则及更新流程，只优化 Lambda θ（冻结全部原参数和 LN），沿用 Lambda 的 `lambda_max`/`branches`/`layers`（默认全部层、两路开启）。`run.py` 按与 `eata` 相同流程估计 Fisher（即使 `fisher_alpha=0` 也保持一致），重置恢复 θ=0、清空动量和历史概率 EMA 并保留内存中的 Fisher；checkpoint 暂同 EATA 后置（默认 `run.save_weights=none`）。学习率与 `fisher_alpha` 沿用 base 起点，需单独调优。
- Lambda 内层 loss 为 `scale/N * sum(-v_hat*v + 0.5*lambda*v_hat²)`；导数为 `(lambda*v_hat-v)/N*scale`，保持原始梯度归一化和内层步长 1。
- 新增 `lambda_centered` / `lambda_centered_tent`：将内层二次项改为沿 token 维中心化后的平方，即 `scale/N * sum(-v_hat*v + 0.5*lambda*(v_hat - mean_t(v_hat))²)`（SwiGLU 沿 token 维 `N`、3×3 卷积沿空间维 `H×W` 求均值），对应导数为 `(lambda*(v_hat - mean_t(v_hat)) - v)/N*scale`；外层分别使用 InfoMax 和 Tent 熵目标，均只优化 θ（冻结全部原参数和 LN），沿用 Lambda 的 `lambda_max`/`branches`/`layers`、重置与 checkpoint Lambda 设置校验。原有 `lambda`/`lambda_tent` 及其他方法不变。学习率沿用 base 起点，需单独调优。
- 新增 `lambda_bias` / `lambda_bias_tent`：在原 Lambda 内层 loss 中加入每通道一阶偏置项 `b`（初始为 0，与 θ 同形状，ViTTT-S 默认 θ+b 共 10,752 个可训练标量），即 `scale/N * sum(-v_hat*(v + b) + 0.5*lambda*v_hat²)`，对应导数为 `(lambda*v_hat - v - b)/N*scale`；外层分别使用 InfoMax 和 Tent 熵目标，仅优化 θ 和 `b`（冻结全部原参数和 LN），θ=0, b=0 时与 Source 完全一致，沿用 Lambda 的 `lambda_max`/`branches`/`layers`、重置与 checkpoint Lambda 设置校验。支持可选 `method.b_lr`（默认 `null` 表示 `b` 与 θ 共用 `method.optimizer.lr`；设为正数时优化器拆分为 θ 组与 `b` 组独立学习率，恢复时校验 `b_lr` 且兼容旧配置）。原有方法和配置保持不变。
- 新增 `inner_bias` / `inner_bias_tent`：作为 `lambda_bias` 的纯一阶偏置消融（固定 λ=0，不注册 θ），内层 loss 为 `scale/N * sum(-v_hat*(v + b))`，对应导数为 `(-v - b)/N*scale`；外层分别为 InfoMax 和 Tent，仅优化 `b`（ViTTT-S 默认 5,376 个标量，与纯 `lambda` 参数量一致），b=0 时与 Source 完全一致，沿用层/分支开关、重置与 checkpoint 校验。另新增有界版 `inner_bias_tanh` / `inner_bias_tanh_tent`（`configs/inner_bias_tanh.yaml`、`configs/inner_bias_tanh_tent.yaml`，外层分别为 InfoMax 和 Tent），参数化为 `b = b_max * tanh(phi)`（默认 `method.b_max=1.0`），用于抑制无界 `b` 在长流浅层的幅值爆炸，校验并保存 `b_max`。
- 新增 `inner_bias_tanh_w0_first6`（`configs/inner_bias_tanh_w0_first6.yaml`）：与 `lambda_w0_first6` 对称，外层 InfoMax，全层适应有界内层 $v$-bias（`b = b_max * tanh(phi)`，默认 `b_max=1.0`，λ=0）并同时更新前六层 blocks.0～5 对应开启分支的快权重初值 W0（SwiGLU 的 w1/w2、卷积的 w3）；`method.optimizer.lr` 控制 `b`，`method.w0_lr` 独立控制 W0（起点 0.001），其余参数及 LN 冻结。重置恢复 `b=0`、预训练 W0 及两组动量；checkpoint 校验 `b_max` 与 Lambda 层/分支设置。
- 新增 `q_bias` / `k_bias` / `o_bias` 及有界版 `q_bias_tanh` / `k_bias_tanh` / `o_bias_tanh`：分别在 TTT 的 `q` 投影后、`k` 投影后、或内层读出后 `self.proj` 之前对两个分支逐通道加可学习偏置 `b_swiglu` / `b_conv`（初始为 0、形状与 `inner_bias` 完全一致，ViTTT-S 共 5,376 个标量；`*_tanh` 版参数化为 `b_max * tanh(phi)`，默认 `method.b_max=1.0` 并校验保存），外层 InfoMax，保持原始内层 TTT 规则并冻结其余全部参数和 LN，支持 `branches`/`layers`、重置与 checkpoint 校验（普通 ViTTT 无 RoPE，`v` 偏置即 `inner_bias` / `inner_bias_tanh`）。
- `lambda = lambda_max * tanh(theta)`，θ 初始为 0，`lambda_max` 默认 1。θ=0 时输出与 Source 完全一致。
- `method.branches.swiglu/conv` 独立控制在哪一路加入 Lambda，默认均开启；关闭后该路仍执行原始 TTT。
- `method.layers: all` 按实际模型层数选择，也可指定从 0 开始的 block 编号。SwiGLU 每头每输出通道独立 θ，卷积每通道独立 θ；ViTTT-S 默认共 5,376 个可训练标量。
- `eta`（`configs/eta.yaml`、`models/eta_ttt.py`）：同参数量内层步长消融。外层同样使用 InfoMax，保持原始 TTT 内层 loss 与软归一化不变，仅在软归一化后逐通道缩放更新量：`eta = 1 + eta_max * tanh(theta)`（`eta_max` 默认 1.0，范围 `(0, 2)`，θ 初始为 0 时 `eta=1` 与 Source 完全一致）。SwiGLU 的 `w1`/`w2` 共享每头每输出通道 `eta_swiglu`，卷积每通道独立 `eta_conv`；ViTTT-S/B 可训练标量数与 Lambda 完全一致（5,376 / 9,984）。支持 `branches`/`layers`、任务重置和 checkpoint（校验 Eta 设置）。
- `lambda_w0` 在同一 InfoMax 目标下更新 θ 与选中层/分支的快权重初值：SwiGLU 的 w1/w2、卷积的 w3。`method.optimizer.lr` 控制 θ，`method.w0_lr` 独立控制 W0；其余参数冻结。任务重置恢复 θ=0、预训练 W0 和两组动量。
- `lambda_w0_first6` 继承原 `lambda_w0`，只将 W0 适应限制到 blocks.0～5，θ 仍由 `method.layers` 选择、默认全部层。两路默认开启；W0 学习率配置起点为 0.001。原 `lambda_w0`、其他已有方法和配置保持原样；新方法复用原 InfoMax、重置与更新流程，并在 checkpoint 方法状态中校验 Lambda 设置。
- `lambda_w0_last6` 与 `lambda_w0_first6` 对称，只将 W0 适应限制到后六层 blocks.6～11，θ 仍由 `method.layers` 选择、默认全部层。两路默认开启，W0 学习率配置起点为 0.001；同样复用原 InfoMax、重置、更新与 checkpoint Lambda 设置校验流程。
- `w0` / `w0_first6` / `w0_last6` 在 InfoMax 目标下仅更新原始 TTT 的快权重初值 W0（SwiGLU 的 w1/w2、卷积的 w3），不引入 Lambda θ，其余原参数及全部 LN 冻结；分别覆盖 `method.layers`（默认全部 12 层）、blocks.0～5 和 blocks.6～11。直接使用 `method.optimizer.lr` 控制 W0 学习率（配置起点 0.001），复用现有重置与 checkpoint 流程并在方法状态中校验 `branches`/`layers`。
- EATA 更新全部 LN，使用熵/非冗余筛选和 Fisher 正则；启动时以 2000 张随机 clean 图片及模型伪标签计算 batch 梯度平方平均，Fisher 仅驻内存，清单写入 fisher_samples.json。
- SAR、DeYO 更新 blocks.0～8 的 LN，冻结 blocks.9～11 及最终 norm，全部 block 仍参与前向。SAR 使用官方 SAM+SGD；内部恢复保留官方 SGD 动量与新 EMA，外部跨域重置完整清空。DeYO 使用熵/PLPD 筛选与相加的两项权重，默认 4×4 patch 重排。
- 全部方法统一 eval；当前模型 Dropout=0、DropPath=Identity。EATA / SAR 的扩展 checkpoint 和旧 checkpoint 兼容后置，当前按默认不保存 checkpoint 使用。官方版本、移植细节和许可证见 THIRD_PARTY.md，完整 loss/超参数见 README。

## 数据与评测

- ImageNet-C：标准 15 corruption 正式评测，extra 4 corruption（speckle_noise、gaussian_blur、spatter、saturate）用于验证。默认 severity 5，支持 5K / 50K，每个域、每个 severity 分别计算图片数。
- ImageNet-C 预处理：`CenterCrop(224) → ToTensor → ImageNet Normalize`，`data.resize: null`。
- 干净 ImageNet：`Resize(256, bicubic) → CenterCrop(224) → ToTensor → ImageNet Normalize`；作为一个 clean 任务。
- 正式实验 batch size 64、FP32、eval 模式；适应前向保留梯度。标签只用于计分。
- 一个 `run.seed` 同时控制选图、打乱顺序和运行随机数。每个实验生成 `samples.json`，各域沿用同一份清单；`data.manifest` 可跨实验复用清单。
- 默认每个 batch 先预测计分，再更新一步；每个 domain+severity 重置源状态及优化器动量，Lambda 同时回到 θ=0。最后一个 batch 保留。
- 本机 ViTTT-S Source 参考：clean 50K Top-1 为 81.72%；ImageNet-C 标准 15 域、severity 5、50K 平均为 46.0952%。
- 已跑 Tent SGD lr=1e-5、InfoMax SGD lr=1e-3、momentum=0.9，seed 1 / 2；这些实验通过命令行覆盖学习率，方法 YAML 没有固化调参结果。Lambda 当前沿用 base 的 lr=0.001，尚未调优。

## 运行与记录

配置顺序：`configs/base.yaml` → `--config` 文件从左到右覆盖 → `--set key=value`。默认模型是 Tiny；切换 Small / Base 时同时指定模型名和相应权重。

```bash
conda activate vittt
python run.py --config configs/test_50k.yaml configs/lambda.yaml \
  --set model.name=small model.checkpoint=weights/pretrained/vittt_small.pth \
  run.name=lambda_small --dry-run
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -B -m unittest discover -s tests -v
```

去掉 `--dry-run` 即执行实验。环境安装和权重下载见 `README.md`、`requirements.txt`；下载入口为 `python run.py --download small base`。

批量实验入口为 `sweep.py --config configs/sweep_50k.yaml --gpus ...`，当前网格是 B 的 Tent / InfoMax / Lambda 和 S 的 Lambda，各 3 个学习率、seed 0/1/2、test/val 两组，共 72 次。GPU 在启动时选择，`--gpus all` 使用全部可见显卡，也可指定列表，例如 `--gpus 0 1 2`；不自动判断占用情况，不对任何卡号做特殊处理。旧运行 YAML 的 `gpus` 列表仍兼容，命令行优先。队列按预计耗时均衡分配，各卡按 seed 顺序独立执行，完成当前任务就开始下一项，不设跨卡 seed 分界。默认通过 holder 的 exec 自动释放和恢复显卡，`--no-holder` 则直接执行；失败记录后继续剩余任务。队列目录保存实际 `sweep.yaml`、`status.json`、每项启动日志及 `runs/` 下的完整实验目录。

`configs/sweep_baselines_val_50k.yaml` 是 EATA / SAR / DeYO 的首轮学习率搜索：S/B、extra 4 域每域 50K、severity 5、batch 64、seed 0，学习率 [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]，共 36 次。其他方法超参数保持官方默认，SAR 使用 SAM+SGD；EATA 的 Fisher 默认 clean 2000 张。沿用同一个 sweep.py 排队，配置只描述实验网格，不保存机器当前的卡号或占用状态。

每次实验写入 `outputs/<时间_名字_唯一标识>/`：最终配置、环境和参数信息、样本清单、代码快照、逐 batch 指标、逐域结果、汇总和日志。对于 `eta` 及全部 `lambda*` 方法，每个任务结束后（重置前）额外写出 `learned_params.json`（整体/分分支/分层分布统计）与 `learned_params.npz`（逐任务、逐层/分支的有效 `eta`/`lambda` 原始浮点数组，不调用 `torch.save`）。`run.save_weights: none` 为默认值，不保存 checkpoint；显式开启后保存模型、θ、优化器和恢复状态。

实验结束后，终端、`run.log` 和 `top1.txt` 输出空格分隔、两位小数的 Top-1 数字行：各 corruption 后接均值；clean 只有一个数字。`python summarize.py` 汇总到 `outputs/comparison.csv`。

检查覆盖原模型一致性、数据协议、冻结范围、状态重置与恢复，以及两路 Lambda 手推更新和 θ 梯度与显式 loss 自动微分的一致性。

## 当前机器

4090 机器项目位于 `/mnt/bit/users/liyuanxi/projects/ATA`，环境 Python 为 `/mnt/bit/users/liyuanxi/miniconda3/envs/vittt/bin/python`。ImageNet-C 位于 `/mnt/bit/data/imagenet-c`，clean 验证集位于 `/mnt/bit/data/imagenet/images/val`。

H20 机器项目位于 `/data1/buaa/liyuanxi/projects/ATA`，环境 Python 为 `/data1/conda_envs/liyuanxi/vittt/bin/python`，ImageNet-C 位于 `/data1/buaa/datasets/imagenet-c`，clean 验证集位于 `/data1/buaa/datasets/imagenet/val`。`utils.resolve_machine_path` 优先使用指定路径，不存在时在两台机器的已知路径之间双向回退，覆盖评测数据和 EATA Fisher；相对路径按项目根目录解析，自定义路径不回退，实际执行时找不到路径则报错。两台机器切换无需改 YAML。权重统一使用项目相对路径 `weights/pretrained/vittt_{tiny,small,base}.pth`。

GPU 占用工具的两机路径是相邻的 `../g/g.py` 和 `../gpu-holder/gpu_hold.py`，状态目录是 `/run/user/$(id -u)/gpu-holder` 和 `/tmp/gpu-holder-$(id -u)`，均支持已知路径之间回退。默认跑 GPU 实验时使用 holder 的 `exec --gpus ... -- <实验命令>`；直接运行时加 `--no-holder`，不检查 holder 脚本或状态目录。`--gpus` 编号遵循当前进程的 `CUDA_VISIBLE_DEVICES`，holder 模式下保持相同的可见设备设置。显式 `GPU_HOLDER_STATE_DIR` 优先，多实例用当前 PID 指定 `--controller-pid`。

长实验放在 `tmux` 的 `ata` session 中，启动后通过日志查看进度。当前机器的 GPU、holder PID 和 tmux 状态在运行前查询。

## Git 与接手

远程仓库为 `git@github.com:wjdmxx/ATA.git`（https://github.com/wjdmxx/ATA），主分支为 `main`。

Git 跟踪代码、配置、依赖、README、本文件和上游来源信息。数据、预训练权重、实验输出及机器专用配置独立存放；换设备时从 Git 恢复代码，再下载权重、配置数据路径。要复现某次实验，另外同步该实验目录中的配置和 `samples.json`。

仅启动实验或临时调整 GPU、种子、学习率时，使用命令行或输出目录中的临时配置，保存实际运行记录，不为此修改受 Git 跟踪的配置或创建提交。双机实验索引分文件维护：H20 只更新 `EXPERIMENTS_H20.md`，4090 只更新 `EXPERIMENTS_4090.md`，用于跨机速查且避免合并冲突；每批实验占一行、只保留速查核心信息（不堆砌逐域明细）。每次实验跑完、用户查询结果时，顺手核对近期本机实验是否都已登记到本机对应的 `EXPERIMENTS_*.md`（更新 `running` 状态与均值/最优，并补录漏记的近期批次）。完成一组相关代码修改后，运行适用检查，提交代码和相关文档。方法、协议或运行方式变化时同步更新本文件，详细使用说明放在 README；本文件保留当前事实和接手需要的信息。
