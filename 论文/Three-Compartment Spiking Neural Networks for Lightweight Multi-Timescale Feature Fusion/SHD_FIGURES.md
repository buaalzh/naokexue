# SHD 图表说明

本文所有 SHD 图表统一放在：

- `paper_assets/shd/figures/`

配套表格放在：

- `paper_assets/shd/tables/`

## 图 1：主结果 seed-0 验证曲线

文件：

- `paper_assets/shd/figures/main_regimes_seed0_val_curves.png`

用途：

- 展示三条主线在同一工作点下的验证集学习轨迹：
  - host-only
  - spike-only astro
  - proxy astro

建议图注草稿：

> 在相同 SHD 主配置下，host-only、spike-only astro 与 proxy astro 的 seed-0 验证精度曲线。该图主要用于展示三条主线的收敛速度、峰值位置与后期过拟合形态。

## 图 2：主结果 seed-0 测试曲线

文件：

- `paper_assets/shd/figures/main_regimes_seed0_test_curves.png`

用途：

- 与图 1 配套，观察三条主线在测试集上的轨迹变化
- 辅助说明“按 best-val 选 checkpoint”与“最后一轮结果”之间的差异

建议图注草稿：

> 与主结果验证曲线对应的 seed-0 测试精度曲线。该图用于观察不同主线在训练中后期的泛化稳定性。

## 图 3：host-only 两种正式读出候选的验证曲线

文件：

- `paper_assets/shd/figures/host_candidate_seed0_val_curves.png`

用途：

- 比较 `compartment_fusion(all)` 与 `compartment_fusion(v_soma_only)` 在 host-only 下的验证集走势
- 支撑“tiny-probe 最优状态组合”和“正式主模型泛化最优状态组合”可能不一致这一结论

建议图注草稿：

> host-only 条件下，两种正式 `compartment_fusion` 状态来源候选在 seed-0 上的验证精度曲线。该图用于说明正式主模型中不同状态读出策略的泛化差异。

## 图 4：host-only 两种正式读出候选的测试曲线

文件：

- `paper_assets/shd/figures/host_candidate_seed0_test_curves.png`

用途：

- 与图 3 配套
- 观察 `all` 与 `v_soma_only` 在测试集上的实际收益差异

建议图注草稿：

> host-only 条件下，两种正式 `compartment_fusion` 读出候选在 seed-0 上的测试精度曲线。该图用于判断是否需要将 `v_soma_only` 提升为正式主配置候选。

## 图 5：三条主线的多 seed 主结果柱状图

文件：

- `paper_assets/shd/figures/main_regimes_best_test_mean_std.png`

用途：

- 展示三条主线在多 seed 下的主结果均值与标准差
- 作为论文主图或主结果补图的优先候选

当前读法：

- 柱高对应“按 best validation checkpoint 选出的 test accuracy 均值”
- 误差线对应 seed 间标准差

建议图注草稿：

> SHD 三条主线在多 seed 下的主结果统计。柱高为 best-val checkpoint 对应的测试精度均值，误差线为标准差。

## 图 6：host-only 正式读出候选的多 seed 柱状图

文件：

- `paper_assets/shd/figures/host_candidate_best_test_mean_std.png`

用途：

- 比较 `host_all` 与 `host_v_soma_only` 两个正式读出候选
- 如果 `v_soma_only` 最终多 seed 更强，可将该图升级为正文图；否则作为消融图使用

建议图注草稿：

> host-only 条件下，不同正式读出候选在多 seed 下的测试精度比较。该图用于判断正式 SHD 主模型应采用的状态来源。

## 图 7：状态来源消融柱状图

文件：

- `paper_assets/shd/figures/ablation_state_modes_best_test.png`

用途：

- 比较：
  - `all`
  - `v_soma_only`
  - `v_dist_only`
  - `ca_only`
  - `spike_count_only`

结论用途：

- 证明“不是任意三仓室状态都有效”
- 说明 `v_dist_only`、`ca_only`、`spike_count_only` 明显不足
- 同时揭示 `all` 与 `v_soma_only` 之间的关键差异

建议图注草稿：

> `compartment_fusion` 的状态来源消融。结果表明，并非所有单状态都能支撑有效分类，其中 `v_dist_only`、`ca_only` 和 `spike_count_only` 明显不足，而 `all` 与 `v_soma_only` 构成主要竞争候选。

## 图 8：读出与工作点关键消融柱状图

文件：

- `paper_assets/shd/figures/ablation_readout_norm_scale_best_test.png`

用途：

- 比较以下关键条件：
  - `compartment_fusion` 基线
  - `voltage_sum`
  - fusion 特征标准化关闭
  - 输入缩放过小（如 `0.1/0.1`）

结论用途：

- 支撑两条重要主张：
  1. 正式主读出必须直接读真实三仓室状态，而不能退回输出层电压求和
  2. 对低方差状态做合适标准化与工作点控制是必要条件

建议图注草稿：

> 正式读出和工作点的关键消融。结果显示，`voltage_sum`、取消 fusion 标准化、或将输入缩放设置到过弱工作点都会显著破坏 SHD 主模型性能。

## 图表使用建议

正文优先使用：

1. `main_regimes_best_test_mean_std.png`
2. `ablation_readout_norm_scale_best_test.png`
3. `ablation_state_modes_best_test.png`

补充材料优先使用：

1. `main_regimes_seed0_val_curves.png`
2. `main_regimes_seed0_test_curves.png`
3. `host_candidate_seed0_val_curves.png`
4. `host_candidate_seed0_test_curves.png`
5. `host_candidate_best_test_mean_std.png`
6. `stageE_extended_host_frontend_short_screen_best_val.png`
7. `stageF_temporal_short_screen_best_val.png`

## 额外附录图：扩展 host-only 前端搜索

文件：

- `paper_assets/shd/figures/stageE_extended_host_frontend_short_screen_best_val.png`

用途：

- 展示在不改动三仓室和 astro 核心的前提下，进一步尝试输入前端、特征维度和编码方式时，host-only 的短跑筛选结果
- 用于证明“我们并没有停在单一工作点，而是继续把允许改的 SHD 外围搜索向前推进”

## 额外附录图：时间离散化搜索

文件：

- `paper_assets/shd/figures/stageF_temporal_short_screen_best_val.png`

用途：

- 展示在当前最佳 host-only 主配置周围，对 `T` 与时间离散化方式做的 bounded search
- 作为“即便继续扩展外围搜索，当前 baseline 依然最稳”的证据之一

## 需要随最终结果更新的地方

若后续 `v_soma_only` 多 seed 结果最终超过当前 `all` 主配置，需要同步更新：

- 图 5 的主结果定义
- 图 6 的结论描述
- 文中对“最终正式 host-only 配置”的表述
