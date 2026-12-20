# SHD 关键消融整理

## 1. 消融目标

当前 SHD 消融不是为了堆数量，而是为了回答四个直接影响主结论的问题：

1. 正式主读出为什么必须是 `compartment_fusion`
2. 哪些真实三仓室状态来源真正有用
3. 为什么 fusion 特征标准化是必要条件
4. 输入缩放工作点为什么会显著影响正式主模型

口径说明：

- `voltage_sum`、fusion normalization、`v_dist_only`、`ca_only`、`spike_count_only` 等属于 20-epoch 的正式消融筛选
- `all` baseline 与 `v_soma_only` 因为表现更有竞争力，随后又延长到 40 epoch 做了候选确认

因此，文中在引用这些结果时应区分：

- “统一消融预算下的相对结论”
- “延长确认后最有竞争力候选的最终表现”

## 2. 读出消融

### 2.1 `voltage_sum` vs `compartment_fusion`

在相同 host-only 框架下，`voltage_sum` 的结果几乎退回接近随机水平，而 `compartment_fusion` 可以稳定学起来。

关键结果：

| Setting | Best Val Acc (%) | Test @ Best Val (%) |
| --- | ---: | ---: |
| `compartment_fusion(all)` baseline | 60.9069 | 54.1519 |
| `voltage_sum` | 10.2941 | 11.1307 |

结论：

- 只读输出层电压时间和并不能有效读出真实三仓室内部的判别信息。
- SHD 当前主线真正需要的是“从真实内部状态直接读出”，而不是继续依赖传统 readout。

## 3. 状态来源消融

### 3.1 单状态 vs 多状态

关键结果：

| State Mode | Best Val Acc (%) | Test @ Best Val (%) |
| --- | ---: | ---: |
| `all` | 60.9069 | 54.1519 |
| `v_soma_only` | 63.3578 | 55.0353 |
| `v_dist_only` | 29.2892 | 25.2208 |
| `ca_only` | 31.9853 | 25.9717 |
| `spike_count_only` | 19.4853 | 15.9894 |

当前解释：

1. `v_dist_only`、`ca_only` 和 `spike_count_only` 都不足以支撑有效分类。
2. `all` 和 `v_soma_only` 是当前真正有竞争力的正式主读出候选。
3. 这与最初 tiny true-compartment probe 的结论形成了一个值得单独讨论的现象：
   - tiny probe 上，`all` 更容易做到几乎完全过拟合
   - 正式主模型上，`v_soma_only` 可能在泛化上更稳

这说明：

- “局部线性可分性最强”并不一定等于“正式分类器泛化最好”

## 4. 标准化消融

### 4.1 fusion 特征标准化开 / 关

关键结果：

| Setting | Best Val Acc (%) | Test @ Best Val (%) |
| --- | ---: | ---: |
| `normalize_compartment_fusion_features=True` baseline | 60.9069 | 54.1519 |
| `normalize_compartment_fusion_features=False` | 16.9118 | 16.2102 |

结论：

- 对真实三仓室低方差、多尺度特征做按特征标准化不是可有可无的技巧，而是正式主模型能否学起来的关键条件。
- 这与 earlier true-compartment debug probe 的诊断结论完全一致。

## 5. 工作点消融

### 5.1 输入缩放

已完成的正式工作点对照表明：

- `0.1 / 0.1` 显著偏弱
- `0.25 / 0.25` 可以学起来
- `0.5 / 0.5` 在当前 host-only 路线上更强

关键结果：

| Fast / Slow Scale | Setting Type | Best Val Acc (%) | Test @ Best Val (%) | 说明 |
| --- | --- | ---: | ---: | --- |
| `0.1 / 0.1` | full-data ablation | 46.3235 | 44.1696 | 明显偏弱 |
| `0.25 / 0.25` | confirmed host candidate | 58.9461 | 51.8110 | 可学但弱于 `0.5 / 0.5` |
| `0.5 / 0.5` | confirmed host candidate | 60.9069 | 54.1519 | 当前更优 |

说明：

- `0.25 / 0.25` 是把正式主模型从失败状态拉回来的关键保守工作点。
- 在正式 host-only 全量训练中，`0.5 / 0.5` 继续带来了更高的最终性能，因此当前主实验优先使用 `0.5 / 0.5`。

## 6. 为什么保留这些消融，而没有做全排列

本文没有做所有组合的笛卡尔积遍历，原因是：

1. 当前最重要的问题不是暴力调参，而是定位正式主读出的真正决定因素。
2. `voltage_sum`、fusion 标准化、状态来源、输入缩放，已经覆盖了当前主线最关键的四个因果问题。
3. 一旦这些核心问题回答清楚，再继续扩展到更大规模的全排列搜索，边际收益会明显下降。

因此，当前保留的消融是“足以支撑论文结论”的最小集合，而不是“把所有开关都扫一遍”的工程清单。

## 7. 当前最强的消融结论

可以直接写进论文讨论部分的结论包括：

1. 正式 SHD 主模型的核心瓶颈确实在 readout，而不是在数据或输入前端。
2. 真实三仓室内部状态必须通过 `compartment_fusion` 这类直接读出方式进入正式分类头。
3. 特征标准化是把低方差状态变成可训练正式读出的必要条件。
4. 输入缩放工作点并非次要超参数，而是决定系统是否处于可分区间的重要控制量。
5. `all` 与 `v_soma_only` 的差异揭示了“probe 可分性”和“正式主模型泛化”之间并不完全一致，这为后续分析提供了有价值的讨论点。

## 8. 扩展外围搜索：前端、编码与时间离散化

在完成主线消融之后，又做了一轮更偏工程外围、但仍不改三仓室和 astro 核心的扩展搜索，目的是确认当前主配置是不是只是局部偶然最优。

### 8.1 输入前端与编码方式

短跑筛选比较了：

- `identity + count`
- `identity + binary`
- `linear(384) + count`
- `linear(384) + layernorm + count`
- `linear(256) + count`
- `linear(256) + layernorm + count`

关键观察：

1. `linear + layernorm` 两个版本都明显失效。
2. `linear + no norm` 虽然在某个 6-epoch subset short-run 上偶然拿到略高的 validation，但一进入全量确认就明显掉队。
3. `identity + binary` 在 short-run 上略优于 `identity + count`，但全量确认到 12 epoch 左右时仍显著落后于当前正式主配置，因此提前停止。

结论：

- 在当前 SHD 主线下，重线性前端和简单 `LayerNorm` 都没有带来收益。
- 当前最佳正式主配置仍然是轻量、直接的 `identity + count` 输入路径。

### 8.2 时间离散化与自适应时间归一化

进一步比较了：

- `T=64, fixed 1000 ms`
- `T=64, adaptive per-sample`
- `T=128, fixed 1000 ms`
- `T=128, adaptive per-sample`

短跑结果显示：

- `T=64, fixed 1000 ms` 依然是最稳的 current baseline 参照
- `adaptive` 在 short-run validation 上偶尔略高，但 test 更差
- `T=128` 在当前实现下没有显出优势

随后对 `T=64, adaptive` 做了全量确认，但在前若干 epoch 就明显落后于当前 baseline，因此提前停止。

结论：

- 当前 SHD 路线下，fixed-duration 的 `T=64` 仍然是更稳的工作点
- 简单改成 adaptive per-sample time normalization 并没有把性能推高，反而更容易伤害 test 表现

### 8.3 这轮扩展搜索的意义

这轮负结果非常重要，因为它说明：

1. 当前最佳结果不是因为“我们还没试过最基本的前端或时间离散化”
2. 在不改三仓室核心和 astro 核心的前提下，很多看起来合理的外围改动并不会自动带来更好的 SHD 主结果
3. 如果后续还要继续提分，下一步就不能再只是机械地换前端或换时间归一化，而需要更谨慎地判断哪些外围改动真的与当前三仓室主线兼容
