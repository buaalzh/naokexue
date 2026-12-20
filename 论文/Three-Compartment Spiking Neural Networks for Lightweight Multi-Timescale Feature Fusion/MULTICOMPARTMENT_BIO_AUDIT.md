# MultiCompartment Biological Audit

## 1. 当前三仓室架构中真实存在的生物启发元素

### Soma / Prox / Dist

- 明确存在三仓室状态：`V_soma / V_prox / V_dist`
- 仓室之间有显式耦合项 `I_sp / I_pd`

### Na/K

- 明确存在 `m_Na / h_Na / n_K`
- 明确计算 `I_Na / I_K`

### distal Ca

- 明确存在 distal 侧的 `m_Ca`
- 明确计算 `I_Ca`

### NMDA

- 明确存在 `g_nmda_state`
- 明确实现了带 Mg block 的 `I_NMDA`

### local Ca pool

- 明确存在 `Ca_dist_local`
- 有 influx / decay 动力学

### I_CAN

- 明确存在 `Ca_act`
- 明确计算 `I_CAN`

### BAP

- 明确存在 `bap_trace`
- 明确存在 `I_bap_prox / I_bap_dist`

## 2. 这些元素在代码里分别位于哪里

- 三仓室主结构：`multicomp_cifar10/models/compartment.py:10-11`, `62-71`, `159-165`
- Soma / Prox / Dist 状态初始化：`multicomp_cifar10/models/compartment.py:89-99`
- Na/K 门控与电流：`multicomp_cifar10/models/compartment.py:133-145`, `185-206`
- distal Ca 门控与电流：`multicomp_cifar10/models/compartment.py:136`, `209`
- NMDA 状态与电流：`multicomp_cifar10/models/compartment.py:54`, `99`, `142-148`
- local Ca pool：`multicomp_cifar10/models/compartment.py:70`, `97`, `150-153`
- `I_CAN`：`multicomp_cifar10/models/compartment.py:153-154`
- BAP：`multicomp_cifar10/models/compartment.py:71`, `98`, `156-157`, `180`
- CIFAR host 中的 fast/slow 编码与三仓室输入组织：`multicomp_cifar10/models/cifar10_multicompartment_host.py:68-80`, `120-153`
- SHD host 中的 fast/slow、recurrent、compartment_fusion、debug probe：`multicomp_cifar10/models/shd_multicompartment_host.py:44-55`, `83-112`, `268-410`

## 3. 生物合理性分类

结论：生物启发但有明显简化。

原因：

- 它不是“只是借用了生物术语”。代码里确实有三仓室电位、Na/K 门控、distal Ca、NMDA、local Ca pool、I_CAN、BAP 这些真实机制变量和耦合项
- 但它也不是“高度生物真实”。原因是：
- 参数是高度共享和向量化的，没有细胞形态学重建
- 没有真实树突电缆方程或空间连续结构
- NMDA、Ca、BAP 都是任务导向的简化动力学
- 训练目标和读出仍然是标准机器学习式监督训练

所以它明显高于“只借术语”的层次，但也明显低于多室生物物理仿真的精细程度。

## 4. 只从架构上看，是否具备发表文章的基本水平

结论：具备发表潜力，但需要实验和机制分析支撑。

更具体地说：

- 仅从架构本身看，这套设计已经具备可写成“生物启发多仓室 SNN 架构”的基本材料
- 原因是它不是空泛命名，而是把三仓室、电压依赖电流、Ca pool、I_CAN、NMDA、BAP 真正放进了可训练模型
- 但如果要形成一篇站得住的论文，不能只靠“模块名字多”；仍然需要：
- 明确的任务收益
- 机制消融
- 状态可解释性分析
- 与 simpler host 的对照

## 5. 合理抽象与工程化简化

### 合理抽象

- 用 `Soma / Prox / Dist` 把输入整合、耦合与读出分层，这是合理的结构抽象
- 用 `Ca_dist_local` 和 `I_CAN` 表示慢变量与持续性调制，这是合理的功能抽象
- 用 `g_nmda_state + Mg block` 表示慢兴奋性突触贡献，这是合理的机制抽象
- 用 `bap_trace` 表示 spike 回传对近端/远端的影响，也是合理抽象

### 工程化简化

- 没有真实形态学或树突分枝拓扑
- 没有按细胞类型分别建模的参数集
- `FullMultiCompartmentNeuron` 仍是批量向量化、任务训练友好的实现
- host 层的 `W_in_fast / W_in_slow / W_rec / W_out` 仍是标准可训练权重矩阵
- CIFAR/SHD 的 readout、loss、optimizer、scheduler 仍然是典型工程训练框架

综合判断：

- 这套架构是“有真实机制骨架的生物启发模型”
- 不是高保真神经科学仿真
- 也不是仅靠术语包装的普通 SNN
