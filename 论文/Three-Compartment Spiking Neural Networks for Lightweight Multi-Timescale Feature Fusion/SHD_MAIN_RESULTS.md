# SHD 主结果整理

## 1. 主结果比较口径

当前 SHD 主结果统一采用以下评价口径：

- 每个 seed 训练到固定 epoch
- 以 validation accuracy 最优的 checkpoint 作为主选择点
- 报告该 checkpoint 对应的 test accuracy
- 同时补充最后一轮 final accuracy 作为泛化稳定性参考

除特别说明外，当前主结果主配置为：

- `T=64`
- `hidden_dim=384`
- `readout_mode=compartment_fusion`
- `compartment_fusion_state_mode=all`
- `normalize_compartment_fusion_features=True`
- `shd_fast_input_scale=0.5`
- `shd_slow_input_scale=0.5`
- `input_frontend_type=identity`
- `input_norm_type=none`
- `sample_duration_ms=1000`
- `spike_encoding=count`

## 2. 当前已完成的三条主线结果

### 2.1 多 seed 汇总

基于 `paper_assets/shd/tables/main_regimes_agg.csv`，当前 3-seed 主结果如下：

| Method | Best Val Mean (%) | Best Val Std | Test @ Best Val Mean (%) | Test @ Best Val Std | Final Test Mean (%) | Final Test Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Host-only | 61.9281 | 1.8760 | 56.9494 | 2.4423 | 53.9164 | 7.1409 |
| Spike-only astro | 60.8660 | 2.9241 | 55.8157 | 1.0912 | 54.7556 | 5.0006 |
| Proxy astro | 60.7843 | 1.8545 | 54.4317 | 3.7724 | 53.3863 | 6.2544 |

当前结论：

1. 在 `all-state compartment_fusion` 这一正式主配置下，host-only 的 mean clean test 结果最好。
2. spike-only astro 非常接近 host-only，但当前均值仍略低。
3. proxy astro 在当前配置下没有超过 host-only，也没有超过 spike-only。

### 2.3 与公开 SHD 参考水平的关系

需要明确说明的是：当前这些结果虽然已经明显摆脱随机猜测，但距离公开 SHD 主流水平仍有显著差距。

根据 Zenke Lab 官方 SHD 页面收录的参考结果：

- 早期 RSNN / recurrent baseline 已约在 `71%~83%`
- 更强方法通常在 `90%+`

参考链接：

- https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/

因此，当前 SHD 主线的结论应该谨慎表述为：

- “正式主模型已经被成功打通，且具备论文级诊断与消融价值”

而不是：

- “已经达到 SHD 最强主流水平”

### 2.2 seed-0 直观对照

seed-0 的 best-val 对应 test 结果为：

| Method | Best Epoch | Best Val Acc (%) | Test @ Best Val (%) |
| --- | ---: | ---: | ---: |
| Host-only | 29 | 60.9069 | 54.1519 |
| Spike-only astro | 29 | 58.8235 | 54.8145 |
| Proxy astro | 23 | 59.3137 | 51.0159 |

说明：

- spike-only astro 在 seed-0 的 raw best-test 略高于 host-only，但对应的 best-val 更低。
- 按统一的 validation-selection 口径，host-only 仍是更稳的主结果。

## 3. host-only 正式读出候选

当前最重要的新发现不是 astro，而是 host-only 的正式读出候选已经被系统比较清楚。

### 3.1 `all` 配置

当前已完成的 3-seed `all` 配置结果：

| Candidate | Seeds | Best Val Mean (%) | Test @ Best Val Mean (%) |
| --- | ---: | ---: | ---: |
| `compartment_fusion(all)` | 3 | 61.9281 | 56.9494 |

### 3.2 `v_soma_only` 配置

当前已完成的 3-seed 结果：

| Candidate | Seeds | Best Val Mean (%) | Test @ Best Val Mean (%) | Best Test Std |
| --- | ---: | ---: | ---: | ---: |
| `compartment_fusion(v_soma_only)` | 3 | 61.2337 | 55.7568 | 0.6345 |

当前解释：

- `v_soma_only` 在 seed-0 上一度表现得像更强候选，但补完多 seed 后，它在均值上仍略低于 `all`。
- 它的优势主要是：
  - 方差更小
  - 结果更稳
- 但当前最好均值仍然属于 `compartment_fusion(all)`。

因此，当前主结果采用：

- 三条主线主表仍以 `all-state` 版本为主
- `v_soma_only` 作为一个非常强、但暂未超过主配置的正式读出候选保留在消融与分析部分

## 4. 当前主结果叙事

基于已经完成的 SHD clean 实验，当前最稳妥的主结果表述是：

1. 正式 `compartment_fusion` 主读出已经让 SHD 模型脱离近随机状态，并进入可训练、可比较的范围。
2. 在当前共享配置下，host-only 是最强 clean 主线。
3. astro 两条线在 SHD clean 任务上目前没有稳定超过 host-only，但 spike-only 接近 host-only，说明 astro 主线并非无效，只是当前收益更像“可解释的生物慢调制候选”，而不是稳定的 clean-accuracy 提升器。
4. 在继续尝试输入编码、线性前端和时间离散化之后，当前 `identity + count + compartment_fusion(all)` 仍然是最强且最稳的正式主配置。

## 5. 当前定稿结论

在当前这组约束下，可以定稿的结论是：

1. `v_soma_only` 已经完成多 seed 验证，并未超过 `all`，因此 host-only 正式主配置不切换
2. 一轮额外的前端、编码与时间离散化搜索也未能超过当前主配置，因此当前最优 SHD host-only 正式配置仍保持 `identity + count + compartment_fusion(all)`
