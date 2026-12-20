# SHD 项目状态

## 1. 当前项目在做什么

这个仓库当前的核心研究主线是：

- fast/slow 双时间尺度输入
- 三仓室脉冲神经元
- astro 慢调制

原始工作主要在 CIFAR-10 上开展，但当前论文叙事已经明确转向 SHD，因为这套机制从生物建模与时间结构角度都更适合原生时序脉冲任务。

当前 SHD 路线的核心目标不是简单把代码跑通，而是回答：

1. 三仓室 + astro 主线在原生时序任务上是否更自然
2. 初始 SHD 主模型学不起来时，真正瓶颈在哪里
3. 如何在不改写三仓室核心和 astro 核心方程的前提下，把正式 SHD 主模型精度做起来

## 2. 已确认的约束

本文工作严格保持以下约束：

- 不修改 `multicomp_cifar10/models/compartment.py` 的核心动力学
- 不修改 `multicomp_cifar10/models/astrocyte.py` 的核心动力学
- 不破坏 CIFAR 主线训练脚本与 deployment evaluator

实际工程改动主要集中在 SHD 外围：

- `multicomp_cifar10/models/shd_multicompartment_host.py`
- `multicomp_cifar10/configs/shd_multicompartment_config.py`
- `train_shd_host.py`
- SHD 结果汇总、图表和文档资产

## 3. 关键诊断链

### 3.1 初始现象

最初 SHD 正式主模型长期接近随机猜测，说明这不是“模型慢热”，而是链路中存在硬性阻塞。

### 3.2 第一层诊断：输入 probe

- `debug_linear_probe_on_input` 可以学起来

结论：

- SHD 数据本身没有坏
- 标签链路没有坏
- 输入张量里确实含有可分信息

### 3.3 第二层诊断：hidden-input probe

- 修正后的 `debug_linear_probe_on_hidden_input` 显式经过 `W_in_fast / W_in_slow`
- 它在 tiny subset 上显著学习

结论：

- 输入前端没有坏
- fast/slow 投影没有坏
- 到达 hidden 之前的信息仍然很强

### 3.4 第三层诊断：true-compartment probe

一开始，直接从真实三仓室内部状态读出的 probe 表现很差。

结论：

- 信息不是没有了
- 真正的问题是三仓室状态低方差、尺度敏感
- 正式主读出没有把这些状态稳定读出来

### 3.5 第四层诊断：工作点与标准化

在以下设置下，true-compartment probe 可以在 tiny subset 上接近完全过拟合：

- `probe_state_mode=all`
- `normalize_compartment_probe_features=True`
- `shd_fast_input_scale=0.25`
- `shd_slow_input_scale=0.25`

结论：

- 真实三仓室内部状态中确实有强可分信息
- 问题主要在正式主读出，而不是在三仓室状态本身

## 4. 已完成的关键工程修正

### 4.1 正式 `compartment_fusion` 读出接入

已经确认：

- `readout_mode=compartment_fusion` 不是表面参数，而是真实进入 SHD host `forward`
- 状态来源包括：
  - `V_soma_mean`
  - `V_dist_mean`
  - `Ca_dist_local_mean`
  - `spike_count`

### 4.2 fusion 标准化与成功 probe 对齐

已完成的最小修正：

- 把 `normalize_compartment_fusion_features=True` 时的正式 fusion 标准化，改成与成功的 true-compartment debug probe 同一套按特征标准化逻辑

这一步是 SHD 正式主模型恢复可训练性的关键修正。

### 4.3 默认工作点对齐

已完成：

- `shd_fast_input_scale` 默认改为 `0.25`
- `shd_slow_input_scale` 默认改为 `0.25`

### 4.4 tiny-overfit 验证

已确认：

- 正式 `compartment_fusion` 主模型在 64 条训练样本上可达到 `100%` 训练级拟合

这说明正式主读出已经具备继续进入主实验的资格。

## 5. 当前实验推进状态

### 阶段 A：host-only 正式主模型筛选

已完成：

- `T in {64,100,128}`
- `hidden_dim in {128,256,384}`
- `scale in {0.1,0.25,0.5}` 的有边界搜索
- 先短跑筛选，再全量确认

当前已得到的强 host-only 配置候选包括：

- `T=64`
- `hidden_dim=384`
- `readout_mode=compartment_fusion`
- `normalize_compartment_fusion_features=True`
- `fast/slow scale=0.5/0.5`

### 阶段 B：host-only 多 seed

`compartment_fusion(all)` 与 `compartment_fusion(v_soma_only)` 的 3-seed 对照已经完成。

当前结论：

- `v_soma_only` 是一个很强的正式读出候选
- 但在当前配置下，它仍未在均值上超过 `all`
- 因此 host-only 的当前正式主配置仍保持 `all`

### 阶段 C：astro 两条主线

当前已完成：

- spike-only astro（all-state 版本）单 seed 与 3-seed
- proxy astro（all-state 版本）单 seed 与 3-seed

当前还在继续评估：

- `v_soma_only` 是否值得作为三条主线共享的新正式读出工作点

### 阶段 D：关键消融

已完成的关键消融包括：

- `voltage_sum` vs `compartment_fusion`
- 状态来源消融
- fusion 标准化开/关
- 输入缩放工作点消融
- 一轮额外的外围搜索：
  - 输入前端
  - 编码方式
  - 时间离散化 / `T`

### 阶段 E：图表与表格

已完成：

- 自动聚合脚本
- 主结果表 CSV
- 候选读出表 CSV
- 关键消融表 CSV
- 主曲线图
- 多 seed 柱状图
- 消融柱状图

### 阶段 F：论文资产

当前已落地：

- `PROJECT_STATUS_SHD.md`
- `SHD_MAIN_RESULTS.md`
- `SHD_ABLATIONS.md`
- `SHD_FIGURES.md`
- `PAPER_TABLES_SHD.md`
- `FINAL_REPRO_COMMANDS.md`
- `PAPER_OUTLINE_CN.md`
- `METHODS_FORMULAS_CN.md`

## 6. 当前最重要的中间结论

1. SHD 初始失败并不是数据、标签或 fast/slow 投影坏了。
2. 真正瓶颈在正式主读出没有有效利用真实三仓室内部状态。
3. 正式 `compartment_fusion` + 与成功 probe 同构的标准化，是把 SHD 主模型重新拉回可训练状态的关键。
4. `voltage_sum` 在当前 SHD 主线上明显不足，说明只读输出层电压并不能充分利用三仓室内部信息。
5. `v_soma_only` 在正式主模型中确实是一个强候选，但补完 3-seed 后，它仍未超过 `all` 的主结果均值。
6. 从公开 SHD 参考水平看，我们当前 clean test 仍明显偏低。Zenke Lab 官方 SHD 页面收录的结果里，早期 RSNN 基线约在 `71%~83%`，更强方法普遍在 `90%+`：
   - https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/

## 7. 当前风险与待确认点

1. 在当前 `all` / `v_soma_only`、输入前端、编码方式和时间离散化这些已搜索范围内，新的精度突破点都还没有出现
2. 当前 clean 结果是否足以支撑“接近主流水平”这一叙事，还是需要在文中更谨慎地表述为“明显摆脱随机、达到论文可分析水平但仍低于最强公开 SOTA”
3. 由于当前结果仍低于公开主流水平，后续如果还要继续提分，就需要更明确地决定是否放宽外围改动范围，而不是继续重复同一类小搜索

## 8. 当前资产位置

### 原始运行目录

- `runs/`

### 汇总 CSV

- `paper_assets/shd/summaries/`
- `paper_assets/shd/tables/`

### 图表

- `paper_assets/shd/figures/`

### 自动化脚本

- `paper_assets/shd/scripts/build_shd_paper_assets.py`
- `paper_assets/shd/scripts/run_vsoma_followup_queue.py`
- `paper_assets/shd/scripts/run_conditional_vsoma_astro_followup.py`
- `paper_assets/shd/scripts/run_extended_host_frontend_search.py`
- `paper_assets/shd/scripts/run_conditional_stageE_multiseed.py`
- `paper_assets/shd/scripts/run_stageF_temporal_search.py`

## 9. 下一步

当前下一步不是回头改核心动力学，而是：

1. 接受当前 `identity + count + compartment_fusion(all)` 作为本轮约束下的最优 host-only 正式主配置
2. 基于这个 host-only 最优配置整理最终三条主线、消融、图表和文档
3. 在论文文本中明确说明：一轮额外外围搜索并未超过当前 baseline
4. 如果未来还要继续提分，再单独立项决定是否放宽外围改动范围
