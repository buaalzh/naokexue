# 方法公式说明（SHD 主线）

## 1. 记号约定

- 输入脉冲序列记为 `x_t \in R^{C}`，其中 `t=1,...,T`，`C=700` 为 SHD 输入通道数。
- 输入前端输出记为 `f_t \in R^{D}`，`D=feature_dim`。
- 隐层三仓室神经元个数记为 `H=hidden_dim`。
- 上一时刻隐层脉冲记为 `s_{t-1} \in {0,1}^{H}`。
- fast/slow 两条输入投影分别使用矩阵 `W_in_fast`、`W_in_slow`，循环连接为 `W_rec`。
- 三仓室内部主要状态包括：
  - `V_soma`
  - `V_prox`
  - `V_dist`
  - `Ca_dist_local`
- 星形胶质细胞调制信号记为 `m_astro`。

## 2. SHD 输入前端与 fast/slow 双时间尺度

当前 SHD 主线默认使用 `identity` 输入前端，因此：

```text
f_t = x_t
```

若启用线性前端，则为：

```text
f_t = W_proj x_t
```

在输入前端之后，可选做 `LayerNorm` 或保持 `none`。当前最佳 SHD 路线默认使用 `input_norm_type=none`。

slow 分支不是单独卷积，而是对输入特征做指数平滑：

```text
u_t = u_{t-1} + alpha_slow (f_t - u_{t-1})
```

其中 `u_t` 为 slow 状态，`alpha_slow = slow_alpha`。

然后 fast/slow 两条支路分别投影到隐层：

```text
I_fast,t = scale_fast * (f_t W_in_fast)
I_slow,t = scale_slow * (u_t W_in_slow)
I_rec,t  = s_{t-1} W_rec
```

当前 SHD 经验上更稳定的工作点是：

```text
scale_fast = 0.25 或 0.5
scale_slow = 0.25 或 0.5
```

在本轮主实验里，正式主配置筛选后以 `0.5 / 0.5` 为主跑工作点，并保留 `0.1 / 0.25 / 0.5` 消融。

## 3. 三仓室神经元结构

三仓室核心位于 `multicomp_cifar10/models/compartment.py`，本文没有改动其核心动力学方程。每个隐层神经元包含：

- soma compartment
- proximal dendrite
- distal dendrite
- distal local calcium pool
- CAN 电流
- 轻量 NMDA 电流
- back-propagating action potential trace

形式上，三仓室膜电位更新可以写成：

```text
C_m dV_soma/dt = -(I_Na + I_K + I_L,s) - I_sp + I_ext,soma
C_m dV_prox/dt = -I_L,prox + I_pd + p I_sp + I_ext,prox + I_BAP,prox
C_m dV_dist/dt = -(I_Ca + I_L,dist + I_CAN + I_NMDA) - I_pd + I_ext,dist,eff + I_BAP,dist
```

其中：

- `I_sp` 表示 soma-prox 耦合电流
- `I_pd` 表示 prox-dist 耦合电流
- `I_NMDA` 是 distal 侧的轻量 NMDA 电流
- `I_CAN` 由 distal 局部钙浓度驱动
- `I_ext,dist,eff = m_astro * I_ext,dist`

也就是说，astro 调制不是重写神经元动力学，而是以乘性方式作用在 distal 外部输入上，并可通过 `astro_soma_scale` 间接调制 soma 输入。

## 4. NMDA、钙和 CAN 的关系

在当前实现中，NMDA 与钙池的关系可概括为：

```text
dg_NMDA/dt = -g_NMDA / tau_NMDA + alpha_NMDA * drive_NMDA
I_NMDA = g_bar_NMDA * g_NMDA * MgBlock(V_dist) * (V_dist - E_exc)
```

局部钙浓度由钙电流与 NMDA 电流共同驱动：

```text
Ca_influx = alpha_Ca * relu(-I_Ca) + k_NMDA->Ca * relu(-I_NMDA)
dCa_dist_local/dt = Ca_influx - (Ca_dist_local - Ca_rest) / tau_Ca
```

随后钙激活 CAN 电流：

```text
Act_CAN = Ca^2 / (K_CAN^2 + Ca^2)
I_CAN = g_CAN * Act_CAN * (V_dist - E_CAN)
```

这条链路体现了 distal 分支的慢变量整合能力，也是 SHD 迁移叙事中最重要的生物建模基础之一。

## 5. 星形胶质细胞机制

astro 核心位于 `multicomp_cifar10/models/astrocyte.py`，本文同样不改动其核心方程。

本仓库的 astro 路线由两层组成：

1. `FullBiologicalAstrocyte`
   - 维护 astro 内部 `Ca / IP3 / Ca_ER / h`
   - 其动力学近似可写为：

```text
dIP3/dt = J_PLC(glutamate) - J_deg(IP3)
dCa/dt  = J_chan + J_leak - J_pump + J_in - J_out
dCa_ER/dt = (J_pump - J_chan - J_leak) / c1
dh/dt = (h_inf(Ca) - h) / tau_h(Ca)
```

2. `LocalTripartiteAstrocyte`
   - 将若干神经元划入同一个 astro domain
   - 先把神经元侧信号池化到 astro 域，再把 astro 调制广播回神经元

当前两条 astro 路线分别是：

- spike-only astro
  - 只使用脉冲到达 `spike_arrival`
- proxy astro
  - 除脉冲外，还额外使用内部代理量：
    - `V_dist`
    - `Ca_dist_local`

在 `LocalTripartiteAstrocyte` 中，astro 的瞬时谷氨酸驱动可写成：

```text
glu_neuron = w_spike * spike_arrival
           + 1[proxy] * w_dend * proxy_dist(V_dist)
           + 1[proxy] * w_ca   * proxy_ca(Ca_dist_local)
```

随后先池化到 astro domain，再做指数平滑：

```text
glu_astro_inst = PoolDomain(glu_neuron)
glu_trace <- glu_trace + alpha_glu (glu_astro_inst - glu_trace)
```

astro 输出调制在当前实现中主要来自 activity-based modulation：

```text
z = (glu_trace - ema(glu_trace)) / (ema(glu_trace) + eps)
m_act = 1 - beta_act * tanh(z / act_scale)
```

最后通过可训练 gain 控制调制强度：

```text
m_astro = 1 + tanh(gain) * (m_base - 1)
```

并裁剪到 `[clamp_min, clamp_max]`。

## 6. 三仓室前向与 astro 的耦合方式

在 SHD host 中，每个时间步的主要计算流程是：

```text
I_fast,t, I_slow,t, I_rec,t -> astro_mod_t -> FullMultiCompartmentNeuron
```

更具体地：

```text
I_ext,soma = (I_fast,t + I_rec,t) * m_soma,t
I_ext,prox = 0
I_ext,dist = I_slow,t
```

其中：

```text
m_soma,t = clamp(1 + astro_soma_scale * (m_astro,t - 1))
```

因此，astro 主要通过两条通路影响网络：

- 直接调制 distal 输入
- 通过 `astro_soma_scale` 间接调制 soma 输入

## 7. 输出层与传统读出

在正式 SHD 主模型里，隐层脉冲会先投影到输出层：

```text
I_out,t = s_t W_out
dV_out/dt = (-V_out + I_out) / tau_out
```

然后输出层再经阈值产生 readout spikes。

历史上实现过多种读出：

- `spike`
- `voltage`
- `voltage_sum`
- `hybrid`

但在 SHD 上，最关键的新主线是 `compartment_fusion`。

## 8. 正式主读出：compartment_fusion

这是当前 SHD 正式主模型的关键改动，也是把 debug probe 成功路径迁回正式模型的核心。

对整个时间窗 `1...T` 内的真实三仓室状态做时间汇总：

```text
V_soma_mean        = (1/T) sum_t V_soma,t
V_dist_mean        = (1/T) sum_t V_dist,t
Ca_dist_local_mean = (1/T) sum_t Ca_dist_local,t
spike_count        = sum_t s_t
```

然后根据 `compartment_fusion_state_mode` 选取特征：

- `all`
  - 使用四项全部拼接
- `v_soma_only`
  - 只使用 `V_soma_mean`
- `v_dist_only`
  - 只使用 `V_dist_mean`
- `ca_only`
  - 只使用 `Ca_dist_local_mean`
- `spike_count_only`
  - 只使用 `spike_count`

若使用 `all`，则融合特征为：

```text
z_fuse = Concat[V_soma_mean, V_dist_mean, Ca_dist_local_mean, spike_count]
```

## 9. fusion 特征标准化

SHD 的关键诊断结论之一是：真实三仓室状态并非没有类别信息，而是“低方差、尺度敏感”。因此，正式主读出必须与成功的 debug probe 路径尽量同构。

当前正式 `compartment_fusion` 在开启 `normalize_compartment_fusion_features=True` 时，采用与成功 debug probe 相同的按特征标准化：

```text
mu = Mean_Batch(z_fuse)
sigma = Std_Batch(z_fuse)
z_norm = (z_fuse - mu) / (sigma + 1e-5)
```

最后接线性分类头：

```text
logits = W_fuse z_norm + b_fuse
```

这一步是当前 SHD 主线能真正学起来的关键工程点。

## 10. 当前方法叙事的研究含义

当前 SHD 主线不是去发明一个全新前端，而是在不修改三仓室核心和 astro 核心的前提下，验证以下命题：

1. fast/slow 双时间尺度是否更适合原生时序脉冲任务
2. 三仓室内部状态是否比单纯输出层电压更能承载判别信息
3. astro 的慢调制是否能在共享同一生物主线的前提下，为 SHD clean 任务带来额外收益

因此，本文的主贡献应当被描述为：

- 保留真实三仓室前向
- 不重写核心神经元与 astro 动力学
- 把已被 debug probe 证明有效的真实状态读出，迁回正式 SHD 主模型
- 在 SHD 上系统比较 host-only、spike-only astro、proxy astro
