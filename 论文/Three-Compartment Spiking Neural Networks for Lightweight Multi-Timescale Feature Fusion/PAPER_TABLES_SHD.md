# SHD 论文表格整理

所有自动生成的 SHD 表格位于：

- `paper_assets/shd/tables/`

## 表 1：SHD 主结果表

推荐来源：

- `paper_assets/shd/tables/main_regimes_agg.csv`
- `paper_assets/shd/tables/main_regimes_per_seed.csv`

建议正文表头：

| Method | Readout | Astro Mode | Best Val Acc (%) | Test Acc @ Best Val (%) | Final Test Acc (%) |
| --- | --- | --- | ---: | ---: | ---: |

建议填入三条主线：

1. Host-only
2. Spike-only astro
3. Proxy astro

正文版本建议写 mean ± std。

补充材料版本可再附：

- 每个 seed 的单独结果
- 对应 run 目录名

## 表 2：host-only 正式读出候选比较

推荐来源：

- `paper_assets/shd/tables/host_candidate_agg.csv`
- `paper_assets/shd/tables/host_candidate_per_seed.csv`

建议正文表头：

| Host Readout Candidate | State Mode | Best Val Acc (%) | Test Acc @ Best Val (%) | Notes |
| --- | --- | ---: | ---: | --- |

建议包含：

- `compartment_fusion(all)`
- `compartment_fusion(v_soma_only)`

该表的作用是回答：

- 正式 SHD 主模型最终应采用 `all` 还是 `v_soma_only`

## 表 3：关键消融表

推荐来源：

- `paper_assets/shd/tables/ablations_core.csv`

建议正文表头：

| Ablation | Setting | Best Val Acc (%) | Test Acc @ Best Val (%) | Conclusion |
| --- | --- | ---: | ---: | --- |

建议至少列入：

1. `compartment_fusion` baseline
2. `voltage_sum`
3. fusion normalization off
4. scale `0.1/0.1`
5. `v_soma_only`
6. `v_dist_only`
7. `ca_only`
8. `spike_count_only`

## 表 4：host-only 搜索过程摘要表

推荐来源：

- `paper_assets/shd/tables/host_screen_th_ranked.csv`
- `paper_assets/shd/tables/host_screen_scale_ranked.csv`
- `paper_assets/shd/tables/stageE_extended_host_frontend_search_ranked.csv`
- `paper_assets/shd/tables/stageF_temporal_search_ranked.csv`

建议用途：

- 附录表
- 说明为什么最终锁定 `T=64`、`hidden_dim=384` 以及当前输入缩放工作点

建议表头：

| T | Hidden Dim | Fast Scale | Slow Scale | Short-run Best Val (%) | Decision |
| ---: | ---: | ---: | ---: | ---: | --- |

## 表 5：多 seed 详细表

推荐来源：

- `paper_assets/shd/tables/main_regimes_per_seed.csv`
- `paper_assets/shd/tables/host_candidate_per_seed.csv`

建议用途：

- 补充材料
- 让审稿人可直接看到 seed 间波动

建议表头：

| Method | Seed | Best Epoch | Best Val Acc (%) | Test Acc @ Best Val (%) | Final Test Acc (%) |
| --- | ---: | ---: | ---: | ---: | ---: |

## 当前推荐的正文表组合

正文优先建议：

1. 表 1：三条主线主结果
2. 表 2：host-only 正式读出候选
3. 表 3：关键消融

附录建议：

1. 表 4：host-only 搜索过程摘要
2. 表 5：多 seed 详细表

## 当前需要在最终定稿前再确认的点

1. `host-only` 的正式主配置是否最终切到 `v_soma_only`
2. astro 两条线是否沿用 `all` 读出，还是在 `v_soma_only` 下另起正式对照
3. 主表里究竟采用：
   - 每条主线的各自最优配置
   - 还是统一共享同一套读出设置

如果最终选择“统一共享设置”，主表需要强调公平性。  
如果最终选择“各自主配置最优”，主表需要强调这是 regime-wise best configuration comparison。
